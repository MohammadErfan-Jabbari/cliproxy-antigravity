package main

import (
	"encoding/json"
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
	} {
		var reason string
		calls, ok, err := decodeToolReplyReason(echoCall+"\n"+suffix, tools, &reason)
		if ok || len(calls) != 0 || err == nil || reason != wantReason {
			t.Errorf("suffix %q: ok=%v reason=%q err=%v, want %q", suffix, ok, reason, err, wantReason)
		}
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
