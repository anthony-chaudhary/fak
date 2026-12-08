package agent

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
)

// TestToolCallTruncationRetryBoost pins the retry cap for a tool call cut off at the 8192
// default output cap. The retry must not auto-bump to 16384 (a raw tool-call retry at that
// cap stalled over 230s on Inkling-2-Mini); it retries under the same cap with split-call
// feedback, so the second request keeps max_tokens 8192.
func TestToolCallTruncationRetryBoost(t *testing.T) {
	agentHardenFastRetry(t)
	const truncated = `<|message_model|>write_file<|content_invoke_tool_json|>{"name":"write_file","args":{"content":"aaaaaaaa`
	var mu sync.Mutex
	var reqs []agentHardenRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req agentHardenRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "bad", http.StatusBadRequest)
			return
		}
		mu.Lock()
		reqs = append(reqs, req)
		mu.Unlock()
		body, _ := json.Marshal(map[string]any{
			"choices": []any{map[string]any{"index": 0, "finish_reason": "length",
				"message": map[string]any{"role": "assistant", "content": truncated}}},
			"usage": map[string]int{"prompt_tokens": 5, "completion_tokens": req.MaxTokens, "total_tokens": 5 + req.MaxTokens},
		})
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(body)
	}))
	defer srv.Close()
	p := agentHardenPlanner(srv, 0)
	p.MaxTokens = 8192
	_, err := RunArm(agentHardenCtx(t), p, "fixture task", false, 5, nil)
	if !errors.Is(err, ErrTruncatedToolCall) {
		t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(reqs) != 2 {
		t.Fatalf("POSTs = %d, want 2", len(reqs))
	}
	if reqs[0].MaxTokens != 8192 || reqs[1].MaxTokens != 8192 {
		t.Fatalf("max_tokens = %d then %d, want 8192 then 8192 (no auto-bump past the default cap)", reqs[0].MaxTokens, reqs[1].MaxTokens)
	}
}
