// fak-test:runtime fast est=1s lane=default
package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestMessagesPlannerSampleOptsWireReplayTemperature(t *testing.T) {
	s := &Server{}
	omitted := s.plannerSampleOpts(&agent.AnthropicMessagesRequest{
		Model:     "test-model",
		MaxTokens: 128,
	}, servedSessionTurn{})

	var sp agent.SampleParams
	for _, opt := range omitted {
		if opt != nil {
			opt(&sp)
		}
	}
	if sp.Temperature != nil || !sp.InheritUpstreamTemperature {
		t.Fatalf("omitted temperature: got Temperature=%v InheritUpstreamTemperature=%v, want nil and true", sp.Temperature, sp.InheritUpstreamTemperature)
	}

	explicit := s.plannerSampleOpts(&agent.AnthropicMessagesRequest{
		Model:       "test-model",
		MaxTokens:   128,
		Temperature: 0.7,
	}, servedSessionTurn{})
	sp = agent.SampleParams{}
	for _, opt := range explicit {
		if opt != nil {
			opt(&sp)
		}
	}
	if sp.Temperature == nil || *sp.Temperature != 0.7 || sp.InheritUpstreamTemperature {
		t.Fatalf("explicit temperature: got Temperature=%v InheritUpstreamTemperature=%v, want 0.7 and false", sp.Temperature, sp.InheritUpstreamTemperature)
	}
}

// This recorder witnesses the public Messages handler's selected planner options.
// Its content callbacks are software controls, not native latency measurements.
type messagesPerTokenPlanner struct {
	mu                           sync.Mutex
	supported                    bool
	streamParams, bufferedParams []agent.SampleParams
}

func (p *messagesPerTokenPlanner) Model() string            { return "test-model" }
func (p *messagesPerTokenPlanner) StreamingSupported() bool { return p.supported }
func (p *messagesPerTokenPlanner) record(stream bool, opts []agent.SampleOpt) {
	var sp agent.SampleParams
	for _, opt := range opts {
		if opt != nil {
			opt(&sp)
		}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if stream {
		p.streamParams = append(p.streamParams, sp)
	} else {
		p.bufferedParams = append(p.bufferedParams, sp)
	}
}
func messagesPerTokenCompletion() *agent.Completion {
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "Hello world"},
		FinishReason: "stop",
		Usage:        agent.Usage{PromptTokens: 2, CompletionTokens: 2, TotalTokens: 4},
	}
}
func (p *messagesPerTokenPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	p.record(false, opts)
	return messagesPerTokenCompletion(), nil
}
func (p *messagesPerTokenPlanner) CompleteStream(_ context.Context, sink agent.StreamSink, _ []agent.Message, _ []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	p.record(true, opts)
	for _, text := range []string{"Hello ", "world"} {
		if err := sink(text); err != nil {
			return nil, err
		}
	}
	return messagesPerTokenCompletion(), nil
}

// fak-test:runtime medium est=1s lane=default
// Unmeasured estimate. Loopback HTTP/SSE and a scripted planner; no native model.
func TestAnthropicMessagesNativePerTokenOptionIsLiveOnly(t *testing.T) {
	t.Setenv("FAK_EP_FANOUT_ADDRS", "")
	for _, tc := range []struct {
		name              string
		stream, supported bool
	}{
		{"live", true, true},
		{"unsupported-stream-fallback", true, false},
		{"buffered", false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := newTestServer(t)
			p := &messagesPerTokenPlanner{supported: tc.supported}
			srv.planner = p
			ts := httptest.NewServer(srv.Handler())
			defer ts.Close()
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			body := fmt.Sprintf(`{"model":"test-model","max_tokens":64,"stream":%t,"messages":[{"role":"user","content":"hi"}]}`, tc.stream)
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
			p.mu.Lock()
			streams, buffered := append([]agent.SampleParams(nil), p.streamParams...), append([]agent.SampleParams(nil), p.bufferedParams...)
			p.mu.Unlock()
			if tc.stream && tc.supported {
				if len(streams) != 1 || len(buffered) != 0 || streams[0].PerTokenStream == nil || !*streams[0].PerTokenStream {
					t.Fatalf("missing selected live override: stream=%+v buffered=%+v", streams, buffered)
				}
			} else if len(streams) != 0 || len(buffered) != 1 || buffered[0].PerTokenStream != nil {
				t.Fatalf("buffered/fallback options changed: stream=%+v buffered=%+v", streams, buffered)
			}
			if tc.stream {
				var text string
				deltas, terminal := 0, 0
				for _, line := range strings.Split(string(raw), "\n") {
					if !strings.HasPrefix(line, "data: ") {
						continue
					}
					var event struct {
						Type  string                                  `json:"type"`
						Delta struct{ Type, Text, StopReason string } `json:"delta"`
					}
					if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &event); err != nil {
						t.Fatal(err)
					}
					if event.Type == "content_block_delta" && event.Delta.Type == "text_delta" {
						text += event.Delta.Text
						deltas++
					}
					if event.Type == "message_stop" {
						terminal++
					}
				}
				if text != "Hello world" || terminal != 1 || (tc.supported && deltas < 2) {
					t.Fatalf("SSE content/terminal changed: text=%q deltas=%d stops=%d body=%s", text, deltas, terminal, raw)
				}
			} else {
				var result struct {
					Content    []struct{ Type, Text string } `json:"content"`
					StopReason string                        `json:"stop_reason"`
				}
				if err := json.Unmarshal(raw, &result); err != nil {
					t.Fatal(err)
				}
				if len(result.Content) != 1 || result.Content[0].Text != "Hello world" || result.StopReason != "end_turn" {
					t.Fatalf("buffered response changed: %s", raw)
				}
			}
		})
	}
}
