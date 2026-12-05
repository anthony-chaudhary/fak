package gateway

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type strictResponsesUpstream struct {
	mu       sync.Mutex
	lastBody []byte
}

func (u *strictResponsesUpstream) handler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.lastBody = body
		u.mu.Unlock()

		var req struct {
			Input []struct {
				Type   string `json:"type"`
				ID     string `json:"id"`
				CallID string `json:"call_id"`
			} `json:"input"`
		}
		if err := json.Unmarshal(body, &req); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprintf(w, `{"error":{"message":"undecodable body: %s"}}`, err)
			return
		}
		for i, it := range req.Input {
			if it.ID != "" && !strings.HasPrefix(it.ID, "fc_") {
				w.WriteHeader(http.StatusBadRequest)
				fmt.Fprintf(w, `{"error":{"message":"Invalid 'input[%d].id': '%s'. Expected an ID that begins with 'fc'."}}`, i, it.ID)
				return
			}
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"status":"completed","model":"gpt-5.6-sol","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`)
	}
}

func (u *strictResponsesUpstream) body() []byte {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.lastBody
}

func TestResponsesGuardedCodexContinuationSurvivesStrictUpstream(t *testing.T) {
	upstream := &strictResponsesUpstream{}
	up := httptest.NewServer(upstream.handler())
	defer up.Close()

	planner, err := agent.NewProviderHTTPPlanner("openai-responses", up.URL, "gpt-5.6-sol", "test-key")
	if err != nil {
		t.Fatalf("build responses planner: %v", err)
	}

	srv := newTestServer(t)
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	const callID = "call_E9wv3KvrwBNMbZ9nEJKFNq0J"
	code, resp := postResponses(t, ts.URL, map[string]any{
		"model": "gpt-5.6-sol",
		"input": []map[string]any{
			{"type": "message", "role": "user", "content": "run a tool"},
			{
				"type":      "function_call",
				"id":        "fc_realProviderItemId",
				"call_id":   callID,
				"name":      "shell_command",
				"arguments": `{"command":"Get-Location"}`,
			},
			{"type": "function_call_output", "call_id": callID, "output": `{"ok":true}`},
		},
		"tools": []map[string]any{
			{"type": "function", "name": "shell_command"},
		},
	})

	if code != http.StatusOK {
		t.Fatalf("gateway status = %d, want 200 (guarded-Codex turn-2 continuation must not 400 upstream); this is the #3865 crash if the outbound item id carries the call_ value", code)
	}
	if resp.Status != "completed" {
		t.Fatalf("response status = %q, want completed", resp.Status)
	}

	raw := upstream.body()
	if len(raw) == 0 {
		t.Fatal("upstream captured no body: the gateway never reached the real outbound adapter")
	}
	var out struct {
		Input []struct {
			Type   string `json:"type"`
			ID     string `json:"id"`
			CallID string `json:"call_id"`
			Name   string `json:"name"`
		} `json:"input"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("decode captured upstream body: %v\n%s", err, raw)
	}
	var sawCall bool
	for i, it := range out.Input {
		if it.Type != "function_call" {
			continue
		}
		sawCall = true
		if it.CallID != callID {
			t.Errorf("outbound input[%d].call_id = %q, want %q (the result binder must be preserved)", i, it.CallID, callID)
		}
		if it.ID != "" && !strings.HasPrefix(it.ID, "fc_") {
			t.Errorf("outbound input[%d].id = %q: a non-fc_ item id is the #3865 400 (call_id must not leak into the item id)", i, it.ID)
		}
	}
	if !sawCall {
		t.Fatalf("no function_call item in the outbound continuation; the assistant tool call was dropped: %s", raw)
	}
}
