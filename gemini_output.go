package main

import (
	"encoding/json"
	"strings"
)

// executorOutput renders every executor response in the output format CLIProxyAPI selected for
// the call. Each response kind is a method, so a new one cannot miss a format.
type executorOutput interface {
	completion(req rpcExecutorRequest, result agyResult, grounding map[string]any) ([]byte, error)
	streamChunk(s *chatStream, delta map[string]any, finishReason *string, usage map[string]any) ([]byte, bool)
	tokenCount(total int) []byte
}

// geminiOutput reports whether CLIProxyAPI asked this call for Gemini output: it does so for
// every Gemini client, because the plugin declares that output format.
func geminiOutput(req rpcExecutorRequest) bool {
	return strings.EqualFold(strings.TrimSpace(req.Format), "gemini")
}

func outputFor(req rpcExecutorRequest) executorOutput {
	if geminiOutput(req) {
		return geminiResponseOutput{}
	}
	return chatCompletionsOutput{}
}

type chatCompletionsOutput struct{}

func (chatCompletionsOutput) completion(req rpcExecutorRequest, result agyResult, _ map[string]any) ([]byte, error) {
	return makeChatCompletion(req.Model, declaredTools(req.Payload), result)
}

func (chatCompletionsOutput) streamChunk(s *chatStream, delta map[string]any, finishReason *string, usage map[string]any) ([]byte, bool) {
	chunk := makeChatChunk(s.completionID, s.created, s.model, delta, finishReason, usage, s.conversationID)
	if !s.rawChunks {
		chunk = append(append([]byte("data: "), chunk...), '\n', '\n')
	}
	return chunk, true
}

func (chatCompletionsOutput) tokenCount(total int) []byte {
	payload, _ := json.Marshal(map[string]int{"total_tokens": total})
	return payload
}

// geminiResponseOutput builds the GenerateContentResponse that CLIProxyAPI's chat-completions to
// Gemini translator would, plus groundingMetadata when the turn searched the web.
type geminiResponseOutput struct{}

func (geminiResponseOutput) completion(req rpcExecutorRequest, result agyResult, grounding map[string]any) ([]byte, error) {
	return makeGeminiResponse(req.Model, declaredTools(req.Payload), result, grounding)
}

func (geminiResponseOutput) tokenCount(total int) []byte {
	payload, _ := json.Marshal(map[string]int{"totalTokens": total})
	return payload
}

// streamChunk holds tool calls until the finish event, which carries them with the finish
// reason, as the host translator does.
func (geminiResponseOutput) streamChunk(s *chatStream, delta map[string]any, finishReason *string, usage map[string]any) ([]byte, bool) {
	var body map[string]any
	switch {
	case usage != nil:
		body = map[string]any{"candidates": []any{}, "model": s.model, "usageMetadata": geminiUsageMetadata(usage)}
	case finishReason != nil:
		parts := geminiFunctionCallParts(s.pendingToolCalls)
		s.pendingToolCalls = nil
		body = map[string]any{"candidates": []any{geminiCandidate(parts, geminiFinishReason(*finishReason), s.search.groundingMetadata())}, "model": s.model}
	case delta["tool_calls"] != nil:
		calls, _ := delta["tool_calls"].([]openAIToolCall)
		s.pendingToolCalls = append(s.pendingToolCalls, calls...)
		return nil, false
	case delta["role"] != nil:
		body = map[string]any{"candidates": []any{geminiCandidate(nil, "", nil)}, "model": s.model}
	case delta["reasoning_content"] != nil:
		thought, _ := delta["reasoning_content"].(string)
		if thought == "" {
			return nil, false
		}
		body = map[string]any{"candidates": []any{geminiCandidate([]any{map[string]any{"text": thought, "thought": true}}, "", nil)}, "model": s.model}
	default:
		text, ok := delta["content"].(string)
		if !ok {
			return nil, false
		}
		body = map[string]any{"candidates": []any{geminiCandidate([]any{map[string]any{"text": text}}, "", nil)}, "model": s.model}
	}
	raw, err := json.Marshal(body)
	return raw, err == nil
}

func makeGeminiResponse(requestedModel string, tools []json.RawMessage, result agyResult, grounding map[string]any) ([]byte, error) {
	toolCalls, isToolCall, err := decodeToolReply(result.Response, tools)
	if err != nil {
		return nil, err
	}
	if !isToolCall && strings.TrimSpace(result.Response) == "" {
		return nil, emptyResponseError()
	}
	parts := []any{map[string]any{"text": result.Response}}
	if isToolCall {
		parts = geminiFunctionCallParts(toolCalls)
	}
	return json.Marshal(map[string]any{
		"candidates":    []any{geminiCandidate(parts, "STOP", grounding)},
		"model":         displayModel(requestedModel),
		"usageMetadata": geminiUsageMetadata(openAIUsage(result.Usage)),
	})
}

func geminiCandidate(parts []any, finishReason string, grounding map[string]any) map[string]any {
	if parts == nil {
		parts = []any{}
	}
	candidate := map[string]any{
		"content": map[string]any{"parts": parts, "role": "model"},
		"index":   0,
	}
	if finishReason != "" {
		candidate["finishReason"] = finishReason
	}
	if grounding != nil {
		candidate["groundingMetadata"] = grounding
	}
	return candidate
}

func geminiFunctionCallParts(calls []openAIToolCall) []any {
	parts := make([]any, 0, len(calls))
	for _, call := range calls {
		fc := map[string]any{"name": call.Function.Name, "args": geminiArgs(call.Function.Arguments)}
		if call.ID != "" {
			fc["id"] = call.ID
		}
		parts = append(parts, map[string]any{"functionCall": fc})
	}
	return parts
}

func geminiArgs(arguments string) json.RawMessage {
	var obj map[string]json.RawMessage
	if json.Unmarshal([]byte(arguments), &obj) != nil || obj == nil {
		return json.RawMessage("{}")
	}
	return json.RawMessage(arguments)
}

func geminiFinishReason(openAIReason string) string {
	switch openAIReason {
	case "length":
		return "MAX_TOKENS"
	case "content_filter":
		return "SAFETY"
	default:
		return "STOP"
	}
}

func usageInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		return int(n), true
	default:
		return 0, false
	}
}

// geminiUsageMetadata converts the usage object built by openAIUsage into
// Gemini GenerateContentResponseUsageMetadata semantics:
//   - promptTokenCount: total prompt tokens (including cached reads)
//   - cachedContentTokenCount: cached read tokens only (excluding cache writes)
//   - thoughtsTokenCount: reasoning tokens
//   - candidatesTokenCount: visible candidate tokens (excluding thoughts)
//   - totalTokenCount: promptTokenCount + candidatesTokenCount + thoughtsTokenCount
func geminiUsageMetadata(usage map[string]any) map[string]any {
	prompt, hasPrompt := usageInt(usage["prompt_tokens"])
	completion, hasCompletion := usageInt(usage["completion_tokens"])
	total, hasTotal := usageInt(usage["total_tokens"])
	var thoughts int
	if details, ok := usage["completion_tokens_details"].(map[string]any); ok {
		if r, ok := usageInt(details["reasoning_tokens"]); ok && r > 0 {
			thoughts = r
		}
	}
	candidates := completion
	if hasCompletion && thoughts > 0 {
		// OpenAI completion_tokens includes reasoning_tokens, whereas Gemini
		// candidatesTokenCount excludes thoughtsTokenCount.
		if !(hasTotal && hasPrompt && total == prompt+completion+thoughts) {
			candidates = max(0, completion-thoughts)
		}
	}
	if !hasTotal || (hasPrompt && hasCompletion && total < prompt+candidates+thoughts) {
		total = prompt + candidates + thoughts
	}
	meta := map[string]any{
		"promptTokenCount":     usage["prompt_tokens"],
		"candidatesTokenCount": candidates,
		"totalTokenCount":      total,
	}
	if !hasCompletion {
		meta["candidatesTokenCount"] = usage["completion_tokens"]
	}
	if thoughts > 0 {
		meta["thoughtsTokenCount"] = thoughts
	}
	if details, ok := usage["prompt_tokens_details"].(map[string]any); ok {
		if cached, ok := usageInt(details["cached_tokens"]); ok && cached > 0 {
			meta["cachedContentTokenCount"] = cached
		}
	}
	return meta
}
