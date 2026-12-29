package main

import (
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"
)

const testGroundingJSON = `{"groundingChunks":[{"web":{"title":"go.dev","uri":"https://vertexaisearch.cloud.google.com/grounding-api-redirect/AAA="}},{"web":{"title":"github.com","uri":"https://vertexaisearch.cloud.google.com/grounding-api-redirect/BBB=="}}],"webSearchQueries":["latest go"]}`

func testUsage() agyUsage {
	return agyUsage{InputTokens: 10, OutputTokens: 5, ThinkingTokens: 2, CacheReadTokens: 4, TotalTokens: 15}
}

const testUsageMetadataJSON = `{"cachedContentTokenCount":4,"candidatesTokenCount":3,"promptTokenCount":10,"thoughtsTokenCount":2,"totalTokenCount":15}`

func testGrounding(t *testing.T) map[string]any {
	t.Helper()
	var g map[string]any
	if err := json.Unmarshal([]byte(testGroundingJSON), &g); err != nil {
		t.Fatal(err)
	}
	return g
}

func TestPluginDeclaresGeminiOutputOnly(t *testing.T) {
	caps := pluginRegistration().Capabilities
	if !reflect.DeepEqual(caps.ExecutorInputFormats, []string{"chat-completions", "openai-image"}) {
		t.Fatalf("input formats must stay chat-completions and openai-image, got %v", caps.ExecutorInputFormats)
	}
	if !reflect.DeepEqual(caps.ExecutorOutputFormats, []string{"chat-completions", "gemini", "openai-image"}) {
		t.Fatalf("output formats must include chat-completions, gemini, openai-image, got %v", caps.ExecutorOutputFormats)
	}
}

func TestGeminiOutputDetection(t *testing.T) {
	for format, want := range map[string]bool{"gemini": true, "GEMINI": true, "openai": false, "chat-completions": false, "gemini-cli": false, "": false} {
		if got := geminiOutput(rpcExecutorRequest{Format: format}); got != want {
			t.Fatalf("geminiOutput(%q) = %v, want %v", format, got, want)
		}
	}
}

func TestMakeGeminiResponseText(t *testing.T) {
	raw, err := makeGeminiResponse("agy/gemini-4-hydrogen", nil, agyResult{Response: "Go 1.27.4", Usage: testUsage()}, testGrounding(t))
	if err != nil {
		t.Fatal(err)
	}
	want := `{"candidates":[{"content":{"parts":[{"text":"Go 1.27.4"}],"role":"model"},"finishReason":"STOP","groundingMetadata":` + testGroundingJSON +
		`,"index":0}],"model":"agy/gemini-4-hydrogen","usageMetadata":` + testUsageMetadataJSON + `}`
	if string(raw) != want {
		t.Fatalf("gemini response =\n%s\nwant\n%s", raw, want)
	}
	plain, err := makeGeminiResponse("agy/gemini-4-hydrogen", nil, agyResult{Response: "hi", Usage: agyUsage{InputTokens: 3, OutputTokens: 1}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(plain), "groundingMetadata") || !strings.Contains(string(plain), `"usageMetadata":{"candidatesTokenCount":1,"promptTokenCount":3,"totalTokenCount":4}`) {
		t.Fatalf("response without grounding must omit groundingMetadata and derive totalTokenCount, got %s", plain)
	}
}

func TestMakeGeminiResponseFunctionCall(t *testing.T) {
	result := agyResult{Response: "<function_calls>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Paris</parameter>\n</invoke>\n<invoke name=\"get_time\">\n</invoke>\n</function_calls>", Usage: testUsage()}
	tools := []json.RawMessage{
		json.RawMessage(`{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}`),
		json.RawMessage(`{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}}`),
	}
	raw, err := makeGeminiResponse("agy/m", tools, result, nil)
	if err != nil {
		t.Fatal(err)
	}
	var resp struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					Text         *string `json:"text"`
					FunctionCall struct {
						ID   string         `json:"id"`
						Name string         `json:"name"`
						Args map[string]any `json:"args"`
					} `json:"functionCall"`
				} `json:"parts"`
			} `json:"content"`
			FinishReason string `json:"finishReason"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		t.Fatal(err)
	}
	parts := resp.Candidates[0].Content.Parts
	if len(parts) != 2 || resp.Candidates[0].FinishReason != "STOP" {
		t.Fatalf("tool call reply must become two functionCall parts with STOP, got %s", raw)
	}
	if parts[0].Text != nil || parts[0].FunctionCall.Name != "get_weather" || parts[0].FunctionCall.Args["city"] != "Paris" || parts[0].FunctionCall.ID == "" {
		t.Fatalf("first functionCall wrong: %s", raw)
	}
	if parts[1].FunctionCall.Name != "get_time" || parts[1].FunctionCall.Args == nil || len(parts[1].FunctionCall.Args) != 0 {
		t.Fatalf("a call without parameters must carry empty args: %s", raw)
	}
}

func TestMakeGeminiResponseRejectsEmptyReply(t *testing.T) {
	_, err := makeGeminiResponse("agy/m", nil, agyResult{Response: "  "}, nil)
	var pe *pluginError
	if !errors.As(err, &pe) || pe.Code != "transient_transport" || pe.HTTPStatus != 502 || !pe.Retryable {
		t.Fatalf("an empty reply must fail with retryable 502 transient_transport, got %#v", err)
	}
}

func captureStream(out *chatStream) *[]string {
	events := &[]string{}
	out.emitChunk = func(_ string, payload []byte) error {
		*events = append(*events, string(payload))
		return nil
	}
	out.closeStream = func(_ string, err error) {
		if err != nil {
			*events = append(*events, "CLOSE:"+err.Error())
			return
		}
		*events = append(*events, "CLOSE")
	}
	return events
}

func geminiStreamRequest() rpcExecutorRequest {
	return rpcExecutorRequest{
		Format:          "gemini",
		Model:           "agy/m",
		StreamID:        "s1",
		Metadata:        map[string]any{"request_path": "/v1beta/models/agy/m:streamGenerateContent"},
		OriginalRequest: []byte(`{"tools":[{"googleSearch":{}}]}`),
	}
}

func TestGeminiStreamTextWithGrounding(t *testing.T) {
	useTempStagingDir(t)
	spool, err := ensureSearchSpoolDir()
	if err != nil {
		t.Fatal(err)
	}
	turn := &searchTurn{spool: spool, started: time.Now().Add(-time.Minute), grounding: true}
	writeSpoolFixture(t, spool, "a", "conv-s", "latest go", goSearchResult, 2)
	out := newChatStream(geminiStreamRequest(), "")
	events := captureStream(out)
	out.reportSearch(turn)
	turn.setConversation("conv-s")
	stop := "stop"
	for _, step := range []struct {
		delta  map[string]any
		finish *string
		usage  map[string]any
	}{
		{map[string]any{"content": "Go "}, nil, nil},
		{map[string]any{"content": "1.27.4"}, nil, nil},
		{map[string]any{}, &stop, nil},
		{map[string]any{}, nil, openAIUsage(testUsage())},
	} {
		if err := out.emit(step.delta, step.finish, step.usage); err != nil {
			t.Fatal(err)
		}
	}
	out.finish()
	want := []string{
		`{"candidates":[{"content":{"parts":[],"role":"model"},"index":0}],"model":"agy/m"}`,
		`{"candidates":[{"content":{"parts":[{"text":"Go "}],"role":"model"},"index":0}],"model":"agy/m"}`,
		`{"candidates":[{"content":{"parts":[{"text":"1.27.4"}],"role":"model"},"index":0}],"model":"agy/m"}`,
		`{"candidates":[{"content":{"parts":[],"role":"model"},"finishReason":"STOP","groundingMetadata":` + testGroundingJSON + `,"index":0}],"model":"agy/m"}`,
		`{"candidates":[],"model":"agy/m","usageMetadata":` + testUsageMetadataJSON + `}`,
		"CLOSE",
	}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("gemini stream =\n%s\nwant\n%s", strings.Join(*events, "\n"), strings.Join(want, "\n"))
	}
}

func TestGeminiStreamFunctionCallsLandOnFinishChunk(t *testing.T) {
	useTempStagingDir(t)
	req := geminiStreamRequest()
	req.OriginalRequest = []byte(`{"contents":[]}`)
	out := newChatStream(req, "")
	events := captureStream(out)
	calls := []openAIToolCall{{ID: "call_1", Type: "function", Function: openAIFunctionCallDesc{Name: "get_weather", Arguments: `{"city":"Paris"}`}}}
	if err := out.emit(map[string]any{"tool_calls": calls}, nil, nil); err != nil {
		t.Fatal(err)
	}
	finish := "tool_calls"
	if err := out.emit(map[string]any{}, &finish, nil); err != nil {
		t.Fatal(err)
	}
	out.finish()
	want := []string{
		`{"candidates":[{"content":{"parts":[],"role":"model"},"index":0}],"model":"agy/m"}`,
		`{"candidates":[{"content":{"parts":[{"functionCall":{"args":{"city":"Paris"},"id":"call_1","name":"get_weather"}}],"role":"model"},"finishReason":"STOP","index":0}],"model":"agy/m"}`,
		"CLOSE",
	}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("gemini tool stream =\n%s\nwant\n%s", strings.Join(*events, "\n"), strings.Join(want, "\n"))
	}
}

func TestGeminiStreamKeepaliveIsAValidChunk(t *testing.T) {
	out := newChatStream(geminiStreamRequest(), "")
	events := captureStream(out)
	if err := out.emitKeepalive(make(chan struct{})); err != nil {
		t.Fatal(err)
	}
	if len(*events) != 2 || (*events)[1] != `{"candidates":[{"content":{"parts":[{"text":""}],"role":"model"},"index":0}],"model":"agy/m"}` {
		t.Fatalf("keepalive must be a Gemini chunk with an empty text part, got %v", *events)
	}
}

func TestOpenAIStreamKeepsSSEFraming(t *testing.T) {
	req := geminiStreamRequest()
	req.Format = "openai"
	out := newChatStream(req, "")
	events := captureStream(out)
	if err := out.emit(map[string]any{"content": "hi"}, nil, nil); err != nil {
		t.Fatal(err)
	}
	out.finish()
	if len(*events) != 4 || !strings.HasPrefix((*events)[1], "data: {") || (*events)[2] != "data: [DONE]\n\n" {
		t.Fatalf("chat-completions output on a translated route must keep SSE framing and [DONE], got %q", *events)
	}
}

func TestGeminiStreamCarriesThoughtsAsThoughtParts(t *testing.T) {
	out := newChatStream(geminiStreamRequest(), "")
	events := captureStream(out)
	for _, delta := range []map[string]any{{"reasoning_content": "checking go.dev"}, {"reasoning_content": ""}, {"content": "Go 1.27.4"}} {
		if err := out.emit(delta, nil, nil); err != nil {
			t.Fatal(err)
		}
	}
	want := []string{
		`{"candidates":[{"content":{"parts":[],"role":"model"},"index":0}],"model":"agy/m"}`,
		`{"candidates":[{"content":{"parts":[{"text":"checking go.dev","thought":true}],"role":"model"},"index":0}],"model":"agy/m"}`,
		`{"candidates":[{"content":{"parts":[{"text":"Go 1.27.4"}],"role":"model"},"index":0}],"model":"agy/m"}`,
	}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("thoughts must stream as thought parts, as the host translator does:\n%s", strings.Join(*events, "\n"))
	}
}

func TestExecutorOutputCompletionFollowsFormat(t *testing.T) {
	result := agyResult{Response: "hi", Usage: agyUsage{InputTokens: 3, OutputTokens: 1}}
	gemini, err := outputFor(rpcExecutorRequest{Format: "gemini", Model: "agy/m"}).completion(rpcExecutorRequest{Format: "gemini", Model: "agy/m"}, result, nil)
	if err != nil || !strings.HasPrefix(string(gemini), `{"candidates":`) {
		t.Fatalf("gemini output must render a GenerateContentResponse, got %s (%v)", gemini, err)
	}
	chat, err := outputFor(rpcExecutorRequest{Format: "openai", Model: "agy/m"}).completion(rpcExecutorRequest{Format: "openai", Model: "agy/m"}, result, map[string]any{"webSearchQueries": []string{"q"}})
	if err != nil || !strings.Contains(string(chat), `"object":"chat.completion"`) || strings.Contains(string(chat), "groundingMetadata") {
		t.Fatalf("chat-completions output must stay a chat completion without grounding, got %s (%v)", chat, err)
	}
}

func TestACPToGeminiUsageAccounting(t *testing.T) {
	tests := []struct {
		name           string
		rawACP         string
		wantPrompt     int
		wantCandidates int
		wantThoughts   int
		wantCachedRead int
		wantCacheWrite int
		wantTotal      int
	}{
		{
			name:           "inclusive ACP output with heavy thinking",
			rawACP:         `{"inputTokens":2000,"cachedReadTokens":98000,"outputTokens":30946,"thoughtTokens":30868,"totalTokens":130946}`,
			wantPrompt:     100000,
			wantCandidates: 78,
			wantThoughts:   30868,
			wantCachedRead: 98000,
			wantTotal:      130946,
		},
		{
			name:           "inclusive ACP output without totalTokens",
			rawACP:         `{"inputTokens":10,"cachedReadTokens":5,"outputTokens":4,"thoughtTokens":1}`,
			wantPrompt:     15,
			wantCandidates: 3,
			wantThoughts:   1,
			wantCachedRead: 5,
			wantTotal:      19,
		},
		{
			name:           "all output is thinking",
			rawACP:         `{"inputTokens":100,"outputTokens":50,"thoughtTokens":50,"totalTokens":150}`,
			wantPrompt:     100,
			wantCandidates: 0,
			wantThoughts:   50,
			wantTotal:      150,
		},
		{
			name:           "no thinking tokens",
			rawACP:         `{"inputTokens":40,"cachedReadTokens":60,"outputTokens":25,"totalTokens":125}`,
			wantPrompt:     100,
			wantCandidates: 25,
			wantCachedRead: 60,
			wantTotal:      125,
		},
		{
			name:           "defensive exclusive output smaller than thoughts",
			rawACP:         `{"inputTokens":100,"outputTokens":20,"thoughtTokens":50,"totalTokens":170}`,
			wantPrompt:     100,
			wantCandidates: 20,
			wantThoughts:   50,
			wantTotal:      170,
		},
		{
			name:           "defensive exclusive output proven by totalTokens",
			rawACP:         `{"inputTokens":100,"outputTokens":60,"thoughtTokens":40,"totalTokens":200}`,
			wantPrompt:     100,
			wantCandidates: 60,
			wantThoughts:   40,
			wantTotal:      200,
		},
		{
			name:           "cache writes excluded from inputTokens",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":800,"cachedWriteTokens":200,"outputTokens":50,"thoughtTokens":20,"totalTokens":1150}`,
			wantPrompt:     1100,
			wantCandidates: 30,
			wantThoughts:   20,
			wantCachedRead: 800,
			wantCacheWrite: 200,
			wantTotal:      1150,
		},
		{
			name:           "cache writes already included in inputTokens",
			rawACP:         `{"inputTokens":300,"cachedReadTokens":800,"cachedWriteTokens":200,"outputTokens":50,"thoughtTokens":20,"totalTokens":1150}`,
			wantPrompt:     1100,
			wantCandidates: 30,
			wantThoughts:   20,
			wantCachedRead: 800,
			wantCacheWrite: 200,
			wantTotal:      1150,
		},
		{
			name:           "tie: cache reads equal thoughts",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":20,"outputTokens":30,"thoughtTokens":20,"totalTokens":150}`,
			wantPrompt:     120,
			wantCandidates: 10,
			wantThoughts:   20,
			wantCachedRead: 20,
			wantTotal:      150,
		},
		{
			name:           "tie: reads plus writes equal thoughts",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":12,"cachedWriteTokens":8,"outputTokens":30,"thoughtTokens":20,"totalTokens":150}`,
			wantPrompt:     120,
			wantCandidates: 10,
			wantThoughts:   20,
			wantCachedRead: 12,
			wantCacheWrite: 8,
			wantTotal:      150,
		},
		{
			name:           "tie: larger reads equal thoughts",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":50,"outputTokens":80,"thoughtTokens":50,"totalTokens":230}`,
			wantPrompt:     150,
			wantCandidates: 30,
			wantThoughts:   50,
			wantCachedRead: 50,
			wantTotal:      230,
		},
		{
			name:           "tie: cache writes equal thoughts",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":60,"cachedWriteTokens":50,"outputTokens":80,"thoughtTokens":50,"totalTokens":290}`,
			wantPrompt:     210,
			wantCandidates: 30,
			wantThoughts:   50,
			wantCachedRead: 60,
			wantCacheWrite: 50,
			wantTotal:      290,
		},
		{
			name:           "tie: writes inside input with reads equal to thoughts",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":20,"cachedWriteTokens":5,"outputTokens":30,"thoughtTokens":20,"totalTokens":150}`,
			wantPrompt:     120,
			wantCandidates: 10,
			wantThoughts:   20,
			wantCachedRead: 20,
			wantCacheWrite: 5,
			wantTotal:      150,
		},
		{
			name:           "exclusive output with cache reads and writes",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":8,"cachedWriteTokens":9,"outputTokens":30,"thoughtTokens":20,"totalTokens":167}`,
			wantPrompt:     117,
			wantCandidates: 30,
			wantThoughts:   20,
			wantCachedRead: 8,
			wantCacheWrite: 9,
			wantTotal:      167,
		},
		{
			name:           "exclusive output with writes inside input",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":8,"cachedWriteTokens":9,"outputTokens":30,"thoughtTokens":20,"totalTokens":158}`,
			wantPrompt:     108,
			wantCandidates: 30,
			wantThoughts:   20,
			wantCachedRead: 8,
			wantCacheWrite: 9,
			wantTotal:      158,
		},
		{
			name:           "exclusive output below thoughts with cache writes equal to thoughts",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":10,"cachedWriteTokens":50,"outputTokens":20,"thoughtTokens":50,"totalTokens":180}`,
			wantPrompt:     110,
			wantCandidates: 20,
			wantThoughts:   50,
			wantCachedRead: 10,
			wantCacheWrite: 50,
			wantTotal:      180,
		},
		{
			name:           "exclusive output below thoughts without a total",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":8,"cachedWriteTokens":9,"outputTokens":30,"thoughtTokens":40,"totalTokens":0}`,
			wantPrompt:     117,
			wantCandidates: 30,
			wantThoughts:   40,
			wantCachedRead: 8,
			wantCacheWrite: 9,
			wantTotal:      187,
		},
		{
			name:           "inclusive output with cache writes and a zero total",
			rawACP:         `{"inputTokens":100,"cachedReadTokens":60,"cachedWriteTokens":30,"outputTokens":50,"thoughtTokens":20,"totalTokens":0}`,
			wantPrompt:     190,
			wantCandidates: 30,
			wantThoughts:   20,
			wantCachedRead: 60,
			wantCacheWrite: 30,
			wantTotal:      240,
		},
		{
			name:           "cache write only does not populate cachedContentTokenCount",
			rawACP:         `{"inputTokens":500,"cachedWriteTokens":4096,"outputTokens":30,"thoughtTokens":10}`,
			wantPrompt:     4596,
			wantCandidates: 20,
			wantThoughts:   10,
			wantCacheWrite: 4096,
			wantTotal:      4626,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			agyU := acpUsageToAgy(json.RawMessage(tc.rawACP))
			openAI := openAIUsage(agyU)
			if openAI["prompt_tokens"] != tc.wantPrompt {
				t.Fatalf("openAI prompt_tokens = %v, want %d", openAI["prompt_tokens"], tc.wantPrompt)
			}
			if openAI["completion_tokens"] != tc.wantCandidates+tc.wantThoughts {
				t.Fatalf("openAI completion_tokens = %v, want %d", openAI["completion_tokens"], tc.wantCandidates+tc.wantThoughts)
			}
			if openAI["total_tokens"] != tc.wantTotal {
				t.Fatalf("openAI total_tokens = %v, want %d", openAI["total_tokens"], tc.wantTotal)
			}
			if tc.wantCacheWrite > 0 {
				details, ok := openAI["prompt_tokens_details"].(map[string]any)
				if !ok || details["cache_write_tokens"] != tc.wantCacheWrite {
					t.Fatalf("openAI cache_write_tokens = %#v, want %d", openAI["prompt_tokens_details"], tc.wantCacheWrite)
				}
			}

			meta := geminiUsageMetadata(openAI)
			if meta["promptTokenCount"] != tc.wantPrompt {
				t.Fatalf("promptTokenCount = %v, want %d", meta["promptTokenCount"], tc.wantPrompt)
			}
			if meta["candidatesTokenCount"] != tc.wantCandidates {
				t.Fatalf("candidatesTokenCount = %v, want %d", meta["candidatesTokenCount"], tc.wantCandidates)
			}
			if meta["totalTokenCount"] != tc.wantTotal {
				t.Fatalf("totalTokenCount = %v, want %d", meta["totalTokenCount"], tc.wantTotal)
			}
			gotThoughts, hasThoughts := meta["thoughtsTokenCount"]
			if tc.wantThoughts > 0 {
				if !hasThoughts || gotThoughts != tc.wantThoughts {
					t.Fatalf("thoughtsTokenCount = %v (present=%v), want %d", gotThoughts, hasThoughts, tc.wantThoughts)
				}
			} else if hasThoughts {
				t.Fatalf("unexpected thoughtsTokenCount = %v", gotThoughts)
			}
			gotCached, hasCached := meta["cachedContentTokenCount"]
			if tc.wantCachedRead > 0 {
				if !hasCached || gotCached != tc.wantCachedRead {
					t.Fatalf("cachedContentTokenCount = %v (present=%v), want %d", gotCached, hasCached, tc.wantCachedRead)
				}
			} else if hasCached {
				t.Fatalf("cachedContentTokenCount must be omitted when cache reads are zero, got %v", gotCached)
			}
			// Core Gemini invariant: prompt + candidates + thoughts == total.
			if tc.wantPrompt+tc.wantCandidates+tc.wantThoughts != tc.wantTotal {
				t.Fatalf("invariant broken: %d + %d + %d != %d", tc.wantPrompt, tc.wantCandidates, tc.wantThoughts, tc.wantTotal)
			}
		})
	}
}

func TestUsageAddTurnAndPrintCacheWrite(t *testing.T) {
	u := agyUsage{InputTokens: 100, OutputTokens: 20, ThinkingTokens: 5, CacheReadTokens: 40, CacheWriteTokens: 10, TotalTokens: 120}
	u.addTurn(agyUsage{InputTokens: 50, OutputTokens: 10, ThinkingTokens: 3, CacheReadTokens: 20, CacheWriteTokens: 5, TotalTokens: 60})
	if u.CacheWriteTokens != 15 || u.TotalTokens != 180 || u.ThinkingTokens != 8 {
		t.Fatalf("addTurn lost fields: %+v", u)
	}
	p := agyUsage{InputTokens: 100, OutputTokens: 20, CacheReadTokens: 50, CacheWriteTokens: 30, TotalTokens: 120}
	p.includePrintCache()
	if p.InputTokens != 180 || p.TotalTokens != 200 {
		t.Fatalf("includePrintCache = %+v, want input=180 total=200", p)
	}
}
