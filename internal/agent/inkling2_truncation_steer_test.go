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

func TestInkling2TruncationAt8192AbortsBumpAndSteersEditHunk(t *testing.T) {
	cases := []struct {
		name    string
		content string
	}{
		{
			name:    "edit_unclosed_inkling_marker",
			content: `<|message_model|>Edit<|content_invoke_tool_json|>{"name":"Edit","args":{"file_path":"a.go","old_string":"` + strings.Repeat("x", 4096),
		},
		{
			name:    "write_truncated_json_args",
			content: `<|message_model|>Write<|content_invoke_tool_json|>{"name":"Write","arguments":{"file_path":"b.go","content":"` + strings.Repeat("y", 4096),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			agentHardenFastRetry(t)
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
					"choices": []any{map[string]any{
						"index":         0,
						"finish_reason": "length",
						"message":       map[string]any{"role": "assistant", "content": tc.content},
					}},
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
				t.Fatalf("max_tokens = %d then %d, want 8192 then 8192 (must not bump to 16384)", reqs[0].MaxTokens, reqs[1].MaxTokens)
			}
			last := reqs[1].Messages[len(reqs[1].Messages)-1]
			if last.Role != RoleUser || !strings.Contains(last.Content, "smaller, targeted Edit hunk") {
				t.Fatalf("retry steer = %+v, want user steer for smaller, targeted Edit hunk", last)
			}
		})
	}
}
