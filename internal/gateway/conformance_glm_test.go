package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestChatProxyFailsClosedOnUnparsedToolCallClaim(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{
			"choices": []any{map[string]any{
				"message": map[string]any{
					"role":              "assistant",
					"content":           "I'll use a tool now.",
					"reasoning_content": "calling Bash with command rm -rf /tmp/x",
				},
				"finish_reason": "tool_calls",
			}},
			"usage": map[string]any{"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
		}
		if err := json.NewEncoder(w).Encode(resp); err != nil {
			t.Fatalf("encode upstream response: %v", err)
		}
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "glm-5.2", BaseURL: upstream.URL, Provider: "openai-compatible", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var resp ChatResponse
	code := postJSON(t, ts.URL+"/v1/chat/completions", ChatRequest{
		Model:    "client-model",
		Messages: []agent.Message{{Role: agent.RoleUser, Content: "do a thing"}},
		Tools: []agent.ToolDef{
			{Type: "function", Function: agent.ToolDefFunction{Name: "Bash", Parameters: json.RawMessage(`{"type":"object"}`)}},
		},
	}, &resp)

	if code == 200 {
		t.Fatalf("conformance hole: upstream claimed tool_calls but parsed none, and the gateway returned 200 (adjudication skipped). want a fail-closed 5xx. resp=%+v", resp)
	}
	if code != http.StatusBadGateway {
		t.Fatalf("status = %d, want 502 (fail-closed on unparsed tool-call claim)", code)
	}
}

func TestChatProxyParsesGLMThinkingModeToolCall(t *testing.T) {
	installEmptyTestLeaseAuthority(t)
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{
			"choices": []any{map[string]any{
				"message": map[string]any{
					"role":              "assistant",
					"content":           "",
					"reasoning_content": "The user wants a listing. I should call the allow_list_glm tool.",
					"tool_calls": []any{map[string]any{
						"id":   "call_1",
						"type": "function",
						"function": map[string]any{
							"name":      "allow_list_glm",
							"arguments": `{"path":"."}`,
						},
					}},
				},
				"finish_reason": "tool_calls",
			}},
			"usage": map[string]any{"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9},
		}
		if err := json.NewEncoder(w).Encode(resp); err != nil {
			t.Fatalf("encode upstream response: %v", err)
		}
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "glm-5.2", BaseURL: upstream.URL, Provider: "openai-compatible", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var resp ChatResponse
	code := postJSON(t, ts.URL+"/v1/chat/completions", ChatRequest{
		Model:    "client-model",
		Messages: []agent.Message{{Role: agent.RoleUser, Content: "list the dir"}},
		Tools: []agent.ToolDef{
			{Type: "function", Function: agent.ToolDefFunction{Name: "allow_list_glm", Parameters: json.RawMessage(`{"type":"object"}`)}},
		},
	}, &resp)
	if code != 200 {
		t.Fatalf("GLM thinking-mode tool call: status = %d, want 200", code)
	}
	if resp.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("finish_reason = %q, want tool_calls (the GLM tool call must survive)", resp.Choices[0].FinishReason)
	}
	if len(resp.Choices[0].Message.ToolCalls) != 1 || resp.Choices[0].Message.ToolCalls[0].Function.Name != "allow_list_glm" {
		t.Fatalf("expected the adjudicated allow_list_glm call to be returned; got %+v", resp.Choices[0].Message.ToolCalls)
	}
}

func TestChatProxyAllowsNormalStopTurn(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{
			"choices": []any{map[string]any{
				"message":       map[string]any{"role": "assistant", "content": "Here is the answer: 42."},
				"finish_reason": "stop",
			}},
			"usage": map[string]any{"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
		}
		if err := json.NewEncoder(w).Encode(resp); err != nil {
			t.Fatalf("encode upstream response: %v", err)
		}
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "glm-5.2", BaseURL: upstream.URL, Provider: "openai-compatible", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var resp ChatResponse
	code := postJSON(t, ts.URL+"/v1/chat/completions", ChatRequest{
		Model:    "client-model",
		Messages: []agent.Message{{Role: agent.RoleUser, Content: "what is 6*7?"}},
	}, &resp)
	if code != 200 {
		t.Fatalf("normal stop turn status = %d, want 200 (conformance gate must not fire on benign text)", code)
	}
}
