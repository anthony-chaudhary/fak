package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type cachedTokensTestPlanner struct {
	usage agent.Usage
}

func (p *cachedTokensTestPlanner) Model() string            { return "test-model" }
func (p *cachedTokensTestPlanner) StreamingSupported() bool { return true }
func (p *cachedTokensTestPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		FinishReason: "stop",
		Usage:        p.usage,
	}, nil
}
func (p *cachedTokensTestPlanner) CompleteStream(_ context.Context, sink agent.StreamSink, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	if err := sink("ok"); err != nil {
		return nil, err
	}
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		FinishReason: "stop",
		Usage:        p.usage,
	}, nil
}

func TestAnthropicMessagesMapsCachedPromptTokens(t *testing.T) {
	t.Setenv("FAK_EP_FANOUT_ADDRS", "")
	cases := []struct {
		name          string
		usage         agent.Usage
		wantInput     int
		wantCacheRead int
	}{
		{
			name: "openai_prompt_tokens_details",
			usage: agent.Usage{
				PromptTokens:     1000,
				CompletionTokens: 25,
				PromptTokensDetails: &agent.UsageTokenDetails{
					CachedTokens: 800,
				},
			},
			wantInput:     200,
			wantCacheRead: 800,
		},
		{
			name: "anthropic_native_usage",
			usage: agent.Usage{
				PromptTokens:         20,
				CompletionTokens:     15,
				CacheReadInputTokens: 80,
			},
			wantInput:     20,
			wantCacheRead: 80,
		},
	}

	for _, tc := range cases {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", tc.name, stream), func(t *testing.T) {
				srv := newTestServer(t)
				srv.planner = &cachedTokensTestPlanner{usage: tc.usage}
				ts := httptest.NewServer(srv.Handler())
				defer ts.Close()

				ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
				defer cancel()
				body := fmt.Sprintf(`{"model":"test-model","max_tokens":64,"stream":%t,"messages":[{"role":"user","content":"hi"}]}`, stream)
				req, err := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/v1/messages", strings.NewReader(body))
				if err != nil {
					t.Fatal(err)
				}
				req.Header.Set("Content-Type", "application/json")
				resp, err := http.DefaultClient.Do(req)
				if err != nil {
					t.Fatal(err)
				}
				defer resp.Body.Close()
				raw, err := io.ReadAll(resp.Body)
				if err != nil {
					t.Fatal(err)
				}
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status=%d body=%s", resp.StatusCode, raw)
				}

				if !stream {
					var out struct {
						Usage struct {
							InputTokens          int `json:"input_tokens"`
							CacheReadInputTokens int `json:"cache_read_input_tokens"`
						} `json:"usage"`
					}
					if err := json.Unmarshal(raw, &out); err != nil {
						t.Fatal(err)
					}
					if out.Usage.InputTokens != tc.wantInput || out.Usage.CacheReadInputTokens != tc.wantCacheRead {
						t.Fatalf("usage=%+v, want input=%d cache_read=%d", out.Usage, tc.wantInput, tc.wantCacheRead)
					}
					return
				}

				var gotInput, gotCacheRead int
				var sawDelta bool
				for _, line := range strings.Split(string(raw), "\n") {
					if !strings.HasPrefix(line, "data: ") {
						continue
					}
					var event struct {
						Type  string `json:"type"`
						Usage *struct {
							InputTokens          int `json:"input_tokens"`
							CacheReadInputTokens int `json:"cache_read_input_tokens"`
						} `json:"usage"`
					}
					if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &event); err != nil {
						t.Fatal(err)
					}
					if event.Type == "message_delta" && event.Usage != nil {
						sawDelta = true
						gotInput = event.Usage.InputTokens
						gotCacheRead = event.Usage.CacheReadInputTokens
					}
				}
				if !sawDelta {
					t.Fatalf("missing message_delta usage event: %s", raw)
				}
				if gotInput != tc.wantInput || gotCacheRead != tc.wantCacheRead {
					t.Fatalf("stream usage=(%d, %d), want (%d, %d)", gotInput, gotCacheRead, tc.wantInput, tc.wantCacheRead)
				}
			})
		}
	}
}
