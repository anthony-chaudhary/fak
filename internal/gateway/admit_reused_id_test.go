package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// TestAdmitInboundResultsBindsReusedCallIDToNearestPrecedingCall proves a tool result
// binds to the nearest assistant call that precedes it, not to the last call with the
// same id in the whole transcript. Upstreams that repeat call_text_0 every turn would
// otherwise attribute the first turn's result to the second turn's call.
func TestAdmitInboundResultsBindsReusedCallIDToNearestPrecedingCall(t *testing.T) {
	srv, _ := newAdmitOnceServer(t)
	messages := []agent.Message{
		{Role: agent.RoleUser, Content: "list then read"},
		{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{ID: "call_text_0", Type: "function", Function: agent.Func{Name: "Bash", Arguments: `{"command":"ls"}`}}}},
		{Role: agent.RoleTool, ToolCallID: "call_text_0", Content: "alpha beta gamma listing"},
		{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{ID: "call_text_0", Type: "function", Function: agent.Func{Name: "Read", Arguments: `{"file_path":"a.go"}`}}}},
		{Role: agent.RoleTool, ToolCallID: "call_text_0", Content: "package a"},
	}
	adms, err := srv.admitInboundResults(context.Background(), messages, nil, "trace-reused-id-binding")
	if err != nil {
		t.Fatalf("admitInboundResults: %v", err)
	}
	if len(adms) != 2 {
		t.Fatalf("admissions = %d, want 2", len(adms))
	}
	if adms[0].Tool != "Bash" {
		t.Fatalf("first result bound to tool %q, want Bash (its nearest preceding call)", adms[0].Tool)
	}
	if adms[1].Tool != "Read" {
		t.Fatalf("second result bound to tool %q, want Read", adms[1].Tool)
	}
}

// TestChatCompletionsRemintsUpstreamCallIDReusedFromHistory proves the OpenAI chat
// surface does not hand a client a tool_call id that already names a call in the
// transcript. The inkling2 upstream returns call_text_0 on every turn; turn two's call
// must carry a fresh id, so the client never sees two calls with one id, and its
// tool result pairs to the minted id the client echoes back.
func TestChatCompletionsRemintsUpstreamCallIDReusedFromHistory(t *testing.T) {
	srv := newQwenTestServer(t)
	turns := 0
	srv.planner = dupIDPlanner(&turns)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	tools := []map[string]any{{
		"type": "function",
		"function": map[string]any{
			"name":       "read_file",
			"parameters": map[string]any{"type": "object"},
		},
	}}
	post := func(messages []map[string]any) string {
		t.Helper()
		raw, _ := json.Marshal(map[string]any{"model": "qwen2.5-coder", "messages": messages, "tools": tools})
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("POST /v1/chat/completions: %v", err)
		}
		defer resp.Body.Close()
		var out struct {
			Choices []struct {
				Message struct {
					ToolCalls []struct {
						ID string `json:"id"`
					} `json:"tool_calls"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatalf("decode chat completion: %v", err)
		}
		if len(out.Choices) != 1 || len(out.Choices[0].Message.ToolCalls) != 1 {
			t.Fatalf("want one tool call in the completion, got %+v", out)
		}
		return out.Choices[0].Message.ToolCalls[0].ID
	}

	first := post([]map[string]any{{"role": "user", "content": "Read a file"}})
	if first == "" {
		t.Fatal("first turn tool call carried no id")
	}
	second := post([]map[string]any{
		{"role": "user", "content": "Read a file"},
		{"role": "assistant", "content": nil, "tool_calls": []map[string]any{{
			"id": first, "type": "function",
			"function": map[string]any{"name": "read_file", "arguments": `{"path":"file-a.go"}`},
		}}},
		{"role": "tool", "tool_call_id": first, "content": "package a"},
		{"role": "user", "content": "Read another file"},
	})
	if second == "" {
		t.Fatal("second turn tool call carried no id")
	}
	if second == first {
		t.Fatalf("second turn reused call id %q already present in the transcript", first)
	}
}
