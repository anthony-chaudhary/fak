package agent

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// TestToolCallTruncationRetryBoost pins the retry cap for a tool call cut off at the 8192
// default output cap. The retry runs under the same cap as the cut-off turn, so the second
// request keeps max_tokens 8192, and the feedback asks for a split call.
//
// Subtests also pin that the retry does not replay an oversized dead payload in full, and
// that an operator-configured MaxTokens is never overridden on retry.
func TestToolCallTruncationRetryBoost(t *testing.T) {
	const truncated = `<|message_model|>write_file<|content_invoke_tool_json|>{"name":"write_file","args":{"content":"aaaaaaaa`

	// runTruncated serves the same cut-off completion for every request, under the cap the
	// request asked for, and returns the recorded requests plus the arm error.
	runTruncated := func(t *testing.T, content string, maxTokens int) ([]agentHardenRequest, error) {
		t.Helper()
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
					"message": map[string]any{"role": "assistant", "content": content}}},
				"usage": map[string]int{"prompt_tokens": 5, "completion_tokens": req.MaxTokens, "total_tokens": 5 + req.MaxTokens},
			})
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(body)
		}))
		defer srv.Close()
		agentHardenFastRetry(t)
		p := agentHardenPlanner(srv, 0)
		p.MaxTokens = maxTokens
		_, err := RunArm(agentHardenCtx(t), p, "fixture task", false, 5, nil)
		mu.Lock()
		defer mu.Unlock()
		return append([]agentHardenRequest(nil), reqs...), err
	}

	t.Run("default_cap_retries_at_same_cap", func(t *testing.T) {
		reqs, err := runTruncated(t, truncated, 8192)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if len(reqs) != 2 {
			t.Fatalf("POSTs = %d, want 2", len(reqs))
		}
		if reqs[0].MaxTokens != 8192 || reqs[1].MaxTokens != 8192 {
			t.Fatalf("max_tokens = %d then %d, want 8192 then 8192 (no auto-bump past the default cap)", reqs[0].MaxTokens, reqs[1].MaxTokens)
		}
	})

	t.Run("oversized_payload_is_elided_on_retry", func(t *testing.T) {
		big := truncated + strings.Repeat("a", 20000)
		reqs, err := runTruncated(t, big, 8192)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if len(reqs) != 2 {
			t.Fatalf("POSTs = %d, want 2", len(reqs))
		}
		var asst *Message
		for i := range reqs[1].Messages {
			if reqs[1].Messages[i].Role == RoleAssistant {
				asst = &reqs[1].Messages[i]
			}
		}
		if asst == nil {
			t.Fatalf("retry request has no assistant message: %+v", reqs[1].Messages)
		}
		if len(asst.Content) >= 2048 {
			t.Fatalf("retry replayed %d bytes of the dead payload, want under 2KB", len(asst.Content))
		}
		if !strings.Contains(asst.Content, "<|content_invoke_tool_json|>") {
			t.Fatalf("elided assistant content lost the opening marker: %.200q", asst.Content)
		}
		if !strings.Contains(asst.Content, "write_file") {
			t.Fatalf("elided assistant content lost the tool name: %.200q", asst.Content)
		}
		if !strings.Contains(asst.Content, "more bytes omitted]") {
			t.Fatalf("elided assistant content lacks the omitted-bytes marker: %.200q", asst.Content)
		}
	})

	t.Run("configured_cap_is_not_overridden", func(t *testing.T) {
		reqs, err := runTruncated(t, truncated, 64)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if len(reqs) != 2 {
			t.Fatalf("POSTs = %d, want 2", len(reqs))
		}
		if reqs[0].MaxTokens != 64 || reqs[1].MaxTokens != 64 {
			t.Fatalf("max_tokens = %d then %d, want 64 then 64 (operator cap must hold on retry)", reqs[0].MaxTokens, reqs[1].MaxTokens)
		}
	})
}
