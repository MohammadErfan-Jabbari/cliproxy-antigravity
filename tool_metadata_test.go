package main

import (
	"encoding/json"
	"os"
	"runtime"
	"strings"
	"testing"
)

func TestIndexFoldKeepsByteOffsets(t *testing.T) {
	const tag = "</additional_metadata>"
	for _, prefix := range []string{"", "x", "Ⱥ", strings.Repeat("Ⱥ", 40), "İstanbul", "\xff\xfe", "<"} {
		s := prefix + "</ADDITIONAL_Metadata>" + "tail"
		if got := indexFold(s, tag); got != len(prefix) {
			t.Errorf("indexFold(%q) = %d, want %d", s, got, len(prefix))
		}
	}
	if got := indexFold("</additional_metadat", tag); got != -1 {
		t.Errorf("truncated tag matched at %d", got)
	}
}

func TestToolReplyStripsNonASCIIMetadata(t *testing.T) {
	tools := []json.RawMessage{json.RawMessage(typedEditTool)}
	for _, tail := range []string{
		"\n<ADDITIONAL_METADATA>" + strings.Repeat("Ⱥ", 40) + "</ADDITIONAL_METADATA>",
		"\n<ADDITIONAL_METADATA>Ⱥ</ADDITIONAL_METADATA>",
		"\n<ADDITIONAL_METADATA>User location: İstanbul</ADDITIONAL_METADATA>",
		"\n<user_request>\n</user_request>\n<USER_SETTINGS_CHANGE>İ Ⱥ</USER_SETTINGS_CHANGE>\n<additional_metadata>İİİ</additional_metadata>",
		"\n<ADDITIONAL_METADATA>time <user_request> </user_request></ADDITIONAL_METADATA>",
	} {
		calls, ok, err := decodeToolReply(echoCall+tail, tools)
		if err != nil || !ok || len(calls) != 1 || calls[0].Function.Arguments != `{"change":{"text":"original"}}` {
			t.Errorf("tail %q: ok=%v calls=%v err=%v", tail, ok, calls, err)
		}
		if fixed, n := repairJSXReply(badJSX+tail, tools); n == 0 || fixed != goodJSX {
			t.Errorf("tail %q: JSX repair n=%d fixed=%q", tail, n, fixed)
		}
	}
	// A request with content is still a simulated turn, whatever its characters.
	for _, body := range []string{"Ⱥ", strings.Repeat("Ⱥ", 40), "İstanbul"} {
		if calls, _, err := decodeToolReply(echoCall+"\n<user_request>"+body+"</user_request>", tools); err == nil || len(calls) != 0 {
			t.Errorf("request %q accepted", body)
		}
	}
}

func TestACPStreamNonASCIIMetadata(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("stub agy acp is a shell script")
	}
	for _, body := range []string{"Ⱥ", "İstanbul"} {
		t.Run(body, func(t *testing.T) {
			useTempModelCache(t)
			reply, _ := json.Marshal(echoCall + "\n<ADDITIONAL_METADATA>" + body + "</ADDITIONAL_METADATA>")
			t.Setenv("ACP_TEST_REPLY_JSON", string(reply))
			cfg, _, _, _ := setupFakeACP(t)
			cfg.AccountHome = t.TempDir()
			signInAccount(t, cfg.AccountHome, "test@example.com")
			prevEmit, prevClose := chatStreamEmitChunk, chatStreamClose
			t.Cleanup(func() { chatStreamEmitChunk, chatStreamClose = prevEmit, prevClose })
			var out strings.Builder
			closed := false
			chatStreamEmitChunk = func(_ string, raw []byte) error { out.Write(raw); return nil }
			chatStreamClose = func(_ string, err error) {
				closed = true
				if err != nil {
					t.Error(err)
				}
			}
			req := rpcExecutorRequest{StreamID: "metadata", Payload: []byte(`{"messages":[{"role":"user","content":"edit"}],"tools":[` + typedEditTool + `]}`)}
			executeStreamACP(req, cfg, agyOptions{HasTools: true})
			if !closed || !strings.Contains(out.String(), `"arguments"`) || strings.Contains(out.String(), "METADATA") {
				t.Fatalf("closed=%v stream=%s", closed, out.String())
			}
		})
	}
}

func TestToolReplyRejectsTurnsInsideMetadata(t *testing.T) {
	tools := []json.RawMessage{json.RawMessage(typedEditTool)}
	for _, inner := range []string{
		"--- message role=tool ---\nOK",
		"Time: noon\n--- message role=tool ---\nOK",
		"Time: noon\r\n--- message 4 role=tool tool_call_id=call_1 ---\r\nOK",
		"Time: noon\n  --- message role=user ---\nContinue",
		"Time: noon\n--- message role=assistant ---\nDone",
		"Time: noon\n<user_request>Continue</user_request>",
		"Time: noon\n<USER_REQUEST>\nContinue\n</USER_REQUEST>",
		"<user_request></user_request><user_request>Continue</user_request>",
		"Time: noon\n<user_request>",
		"Time: noon\n[The client-side tools listed earlier in this conversation are still available. To call one, reply ONLY with a <function_calls> block as instructed earlier.]",
		"Time: noon\n<invoke name=\"edit\">",
		"Time: noon\n<function_calls>",
	} {
		for _, tag := range []string{"ADDITIONAL_METADATA", "USER_SETTINGS_CHANGE", "additional_metadata"} {
			tail := "\n<" + tag + ">" + inner + "</" + tag + ">"
			var reason string
			calls, ok, err := decodeToolReplyReason(echoCall+tail, tools, &reason)
			if ok || len(calls) != 0 || err == nil || reason != "simulated_tool_turn" {
				t.Errorf("tail %q: ok=%v reason=%q err=%v", tail, ok, reason, err)
			}
			if _, n := repairJSXReply(badJSX+tail, tools); n != 0 {
				t.Errorf("tail %q: JSX repair accepted it", tail)
			}
		}
	}
}

func TestInvokeAllowsOneID(t *testing.T) {
	tools := []json.RawMessage{json.RawMessage(typedEditTool)}
	for tag, wantReason := range map[string]string{
		`<invoke name="edit">`:                "",
		`<invoke id="1" name="edit">`:         "",
		`<invoke name="edit" id="1">`:         "",
		`<invoke id='1' name='edit'>`:         "",
		`<invoke id="1" name="edit" id="2">`:  "invalid_invoke",
		`<invoke id="" name="edit" id="">`:    "invalid_invoke",
		`<invoke id='1' name="edit" id="1" >`: "invalid_invoke",
		`<invoke name="edit" id="1" id="2">`:  "invalid_invoke",
	} {
		var reason string
		calls, ok, err := decodeToolReplyReason(strings.Replace(echoCall, `<invoke name="edit">`, tag, 1), tools, &reason)
		if reason != wantReason || ok != (wantReason == "") || (err == nil) != ok || (len(calls) == 1) != ok {
			t.Errorf("%s: ok=%v reason=%q err=%v, want reason %q", tag, ok, reason, err, wantReason)
		}
	}
}

func TestToolReplyTagProseAfterExample(t *testing.T) {
	tools := []json.RawMessage{json.RawMessage(typedEditTool)}
	for _, suffix := range []string{
		"<USER_REQUEST> is the next tag in the example.",
		"<user_request>, the next tag, holds the request.",
		"<USER_REQUEST> and </USER_REQUEST> wrap the request.",
		"<USER_REQUEST></USER_REQUEST> wraps the request.",
		"<ADDITIONAL_METADATA> is the tag after that.",
		"<USER_SETTINGS_CHANGE> marks a settings change.",
		"<function_calls> is the outer tag.",
		"<invoke> is the inner tag.",
		`<invoke name="edit"> is the inner tag.`,
		`<invoke name="edit"/> is the short form.`,
		"<function_calls>, as shown.",
		"<function_calls> (the wrapper) is optional.",
		"<function_calls> XML wrapper for tool calls.",
		"<function_calls> 是外层标签。",
		"<function_calls>是外层标签。",
		"<function_calls> contains <invoke> tags.",
		"<function_calls> Is the outer tag.\n<invoke name=\"edit\"> is the inner tag.",
		"<function_calls> is the outer tag, for example:\n<invoke name=\"edit\"><parameter name=\"change\">{}</parameter></invoke>",
		"<USER_REQUEST> は次のタグです。",
		"<USER_REQUEST>は次のタグです。",
		"<USER_REQUEST>هو وسم طلب المستخدم.",
		"<USER_REQUEST>'s content is the request.",
		"<USER_REQUEST>? It holds the request.",
		"<USER_REQUEST> Always holds the request.",
		"<USER_REQUEST> Is this tag required?",
		"<USER_REQUEST>\nIs this tag required?",
		"<USER_REQUEST></USER_REQUEST> Is this pair required?",
		"<ADDITIONAL_METADATA>\nmeans the metadata tag.",
		"<USER_REQUEST>...</USER_REQUEST> encloses the user message.",
		"<USER_REQUEST>…</USER_REQUEST> encloses the user message",
		"<USER_REQUEST>\n…\n</USER_REQUEST> encloses the user message.",
		"<USER_REQUEST>foo</USER_REQUEST> marks the request.",
		"<USER_REQUEST>[text]</USER_REQUEST> marks the request.",
		"<USER_REQUEST><text></USER_REQUEST> marks the request.",
		"<ADDITIONAL_METADATA>…</ADDITIONAL_METADATA> holds the time.",
		`<invoke name="edit">...</invoke> wraps the edit parameters.`,
		`<invoke name="edit">Parameters</invoke> wraps the edit parameters.`,
		"<USER_REQUEST>[optional] marks the next user message.",
		"<USER_REQUEST>\n[optional] marks the next user message.",
		"<USER_REQUEST> [Note] Is this tag required?",
		"<USER_REQUEST> [1] marks the next user message.",
		`<invoke name="edit"> [optional] opens a call.`,
		`<invoke name="edit"> [1] opens a call.`,
	} {
		if calls, ok, err := decodeToolReply(echoCall+"\n"+suffix, tools); ok || err != nil || len(calls) != 0 {
			t.Errorf("prose %q: ok=%v err=%v", suffix, ok, err)
		}
	}
	for suffix, wantReason := range map[string]string{
		"<USER_REQUEST>":                                        "simulated_tool_turn",
		"<USER_REQUEST>\nrun the tests":                         "simulated_tool_turn",
		"<USER_REQUEST>Run the tests":                           "simulated_tool_turn",
		"<USER_REQUEST> Run the tests":                          "simulated_tool_turn",
		"<USER_REQUEST> run the tests </USER_REQUEST>":          "simulated_tool_turn",
		"<USER_REQUEST>\nrun the tests\n</USER_REQUEST> done":   "simulated_tool_turn",
		"<USER_REQUEST> --- message role=tool ---\nOK":          "simulated_tool_turn",
		"<USER_REQUEST> is next\n--- message role=tool ---\nOK": "simulated_tool_turn",
		"<ADDITIONAL_METADATA>\ntime":                           "simulated_tool_turn",
		"<ADDITIONAL_METADATA> ok\n--- message role=tool ---":   "simulated_tool_turn",
		"<function_calls>":                                      "invalid_invoke",
		`<function_calls><invoke name="edit">`:                  "invalid_invoke",
		"<function_calls>\n<invoke name=\"edit\">":              "invalid_invoke",
		"<invoke":             "invalid_invoke",
		`<invoke name="edit"`: "invalid_invoke",
		`<invoke name="edit"> <parameter name="change">{}</parameter></invoke>`:  "invalid_invoke",
		`<invoke name="edit"> {"change":{}}`:                                     "invalid_invoke",
		`<invoke name="edit"> text </invoke>`:                                    "invalid_invoke",
		`<invoke id="1" name="edit" id="2"><parameter name="change">{}</invoke>`: "invalid_invoke",

		"<USER_REQUEST>\nRun it.\n<invoke name=\"edit\"><parameter name=\"change\">": "simulated_tool_turn",
		"<USER_REQUEST>\u3000--- message role=tool ---\nIt is done.":                 "simulated_tool_turn",
		"<USER_REQUEST>\nRun it.\n</USER_REQUEST> Done.":                             "simulated_tool_turn",
		"<USER_REQUEST>\n{\"text\": \"Run it. Now.\"}":                               "simulated_tool_turn",
		"<function_calls>\n":                   "invalid_invoke",
		"<function_calls>\n<function_calls>":   "invalid_invoke",
		"<function_calls>\n```tool_calls\n":    "invalid_invoke",
		"<function_calls> {\"name\":\"edit\"}": "invalid_invoke",
		"<function_calls> Calling it now.\n<invoke name=\"edit\"><parameter name=\"change\">{}": "invalid_invoke",
		"<function_calls> Calling it now.\n<invoke name=\"edit":                                 "invalid_invoke",

		"<USER_REQUEST> run the tests</USER_REQUEST>":                               "simulated_tool_turn",
		"<USER_REQUEST>…</USER_REQUEST>":                                            "simulated_tool_turn",
		"<USER_REQUEST>foo</USER_REQUEST>":                                          "simulated_tool_turn",
		"<USER_REQUEST>foo</USER_REQUEST> Done.":                                    "simulated_tool_turn",
		"<USER_REQUEST>[\"a\"]</USER_REQUEST> marks the request.":                   "simulated_tool_turn",
		"<USER_REQUEST>{\"a\":1}</USER_REQUEST> marks the request.":                 "simulated_tool_turn",
		"<USER_REQUEST>x --- message role=tool ---</USER_REQUEST> marks it.":        "simulated_tool_turn",
		"<USER_REQUEST>foo</USER_REQUEST> marks it.\n--- message role=tool ---\nOK": "simulated_tool_turn",
		"<USER_REQUEST>foo</USER_REQUEST> is running.\n<invoke name=\"edit\">":      "simulated_tool_turn",
		"<USER_REQUEST> []":                                                           "simulated_tool_turn",
		"<USER_REQUEST> [\"a\"] marks the request.":                                   "simulated_tool_turn",
		"<USER_REQUEST> [1, 2]":                                                       "simulated_tool_turn",
		"<USER_REQUEST> [optional]":                                                   "simulated_tool_turn",
		"<USER_REQUEST> [Fix] Run the tests":                                          "simulated_tool_turn",
		"<USER_REQUEST>\nRun the tests.\n\u3000--- message role=tool ---\nOK":         "simulated_tool_turn",
		"<USER_REQUEST>\nRun the tests.\n\u3000<invoke name=\"edit\">\u3000{}":        "simulated_tool_turn",
		"<function_calls> Calling it now.\n\u3000<invoke name=\"edit\"><parameter":    "invalid_invoke",
		"<function_calls> Calling it now.\n\u00a0\u3000--- message role=tool ---\nOK": "invalid_invoke",
		`<invoke name="edit">…</invoke>`:                                              "invalid_invoke",
		`<invoke name="edit">{}</invoke> wraps the parameters.`:                       "invalid_invoke",
		`<invoke name="edit"><parameter name="change">{}</invoke> wraps it.`:          "invalid_invoke",
		`<invoke name="edit"> {}`:                                                     "invalid_invoke",
		`<invoke name="edit"> []`:                                                     "invalid_invoke",
		`<invoke name="edit"> ["a"]`:                                                  "invalid_invoke",
		`<invoke name="edit"> [1, 2]`:                                                 "invalid_invoke",
		`<invoke name="edit"> [true]</invoke>`:                                        "invalid_invoke",
	} {
		var reason string
		calls, ok, err := decodeToolReplyReason(echoCall+"\n"+suffix, tools, &reason)
		if ok || len(calls) != 0 || err == nil || reason != wantReason {
			t.Errorf("suffix %q: ok=%v reason=%q err=%v, want %q", suffix, ok, reason, err, wantReason)
		}
	}
}

// These sentences start with a capital, a line break or a non-ASCII letter after the
// tag, name a tag pair, or label the tag in brackets.
var tagExplanations = []string{
	"<function_calls> Is this tag required?",
	"<function_calls>は外側のタグです。",
	"<function_calls>\nmeans the outer tag.",
	"<function_calls> Étiquette externe.",
	"<USER_REQUEST>\nmeans the next tag.",
	"<invoke name=\"edit\">\nstarts the invocation.",
	"<invoke name=\"edit\">…</invoke> wraps the edit parameters.",
	"<USER_REQUEST>…</USER_REQUEST> encloses the user message.",
	"<USER_REQUEST>は開始タグで、</USER_REQUEST>は終了タグです。",
	"<USER_REQUEST> [optional] marks the next user message.",
}

func TestTagExplanationsStayText(t *testing.T) {
	tools := []json.RawMessage{json.RawMessage(typedEditTool)}
	for _, suffix := range tagExplanations {
		reply := echoCall + "\n" + suffix
		want, _ := json.Marshal(suffix)
		wantText := strings.Trim(string(want), `"`)
		if calls, ok, err := decodeToolReply(reply, tools); ok || err != nil || len(calls) != 0 {
			t.Errorf("%q: ok=%v err=%v", suffix, ok, err)
		}
		if raw, err := makeChatCompletion("m", tools, agyResult{Response: reply}); err != nil || !strings.Contains(string(raw), wantText) || strings.Contains(string(raw), `"tool_calls"`) {
			t.Errorf("OpenAI %q: err=%v raw=%s", suffix, err, raw)
		}
		if raw, err := makeGeminiResponse("m", tools, agyResult{Response: reply}, nil); err != nil || !strings.Contains(string(raw), wantText) || strings.Contains(string(raw), `"functionCall"`) {
			t.Errorf("Gemini %q: err=%v raw=%s", suffix, err, raw)
		}
	}
}

func TestACPStreamTagExplanationsSkipRepair(t *testing.T) {
	for _, suffix := range tagExplanations {
		t.Run(suffix, func(t *testing.T) {
			useTempModelCache(t)
			reply, _ := json.Marshal(echoCall + "\n" + suffix)
			repair, _ := json.Marshal(echoCall)
			t.Setenv("ACP_TEST_REPLY_JSON", string(reply))
			t.Setenv("ACP_REPAIR_JSON", string(repair))
			cfg, _, _, promptLog := setupFakeACP(t)
			cfg.AccountHome = t.TempDir()
			signInAccount(t, cfg.AccountHome, "test@example.com")
			cfg.ToolCallRepairAttempts = 1
			prevEmit, prevClose := chatStreamEmitChunk, chatStreamClose
			t.Cleanup(func() { chatStreamEmitChunk, chatStreamClose = prevEmit, prevClose })
			var out strings.Builder
			closes := 0
			chatStreamEmitChunk = func(_ string, raw []byte) error { out.Write(raw); return nil }
			chatStreamClose = func(_ string, err error) {
				closes++
				if err != nil {
					t.Error(err)
				}
			}
			req := rpcExecutorRequest{StreamID: "prose", Payload: []byte(`{"messages":[{"role":"user","content":"Explain the syntax"}],"tools":[` + typedEditTool + `]}`)}
			executeStreamACP(req, cfg, agyOptions{HasTools: true})
			want, _ := json.Marshal(suffix)
			if closes != 1 || !strings.Contains(out.String(), strings.Trim(string(want), `"`)) || strings.Contains(out.String(), `"arguments"`) {
				t.Errorf("closes=%d stream=%s", closes, out.String())
			}
			if raw, err := os.ReadFile(promptLog); err != nil || strings.Count(string(raw), "\n") != 1 {
				t.Errorf("want one prompt, got %q err=%v", raw, err)
			}
		})
	}
}

func TestRecoverPanicReturnsError(t *testing.T) {
	raw, err := recoverPanic(methodExecutorExecute, func() ([]byte, error) {
		var empty []byte
		return empty[:len(methodExecutorExecute)], nil
	})
	if raw != nil || err == nil {
		t.Fatalf("raw=%q err=%v", raw, err)
	}
	if pe := asPluginError(err); pe.Code != "plugin_panic" || pe.HTTPStatus != 500 {
		t.Fatalf("got %+v", pe)
	}
	var env envelope
	if err := json.Unmarshal(mustErrorEnvelope(asPluginError(err)), &env); err != nil || env.OK || env.Error == nil {
		t.Fatalf("invalid error envelope: %+v %v", env, err)
	}
	if raw, err := recoverPanic("x", func() ([]byte, error) { return []byte("ok"), nil }); err != nil || string(raw) != "ok" {
		t.Fatalf("raw=%q err=%v", raw, err)
	}
}
