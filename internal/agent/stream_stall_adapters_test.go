package agent

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

// TestStreamStallExplicitPlannerAdapters proves (#13608) that both real streaming adapters
// (CompleteStream on OpenAI-compatible SSE and StreamAnthropicRaw on Anthropic SSE) consume
// each HTTPPlanner's explicit StreamStallTimeout field directly rather than ambient process
// state, honor the inclusive [5s, 600s] validation band, and fall back to 60s outside it.
//
// fak-test:runtime slow est=12s lane=default
func TestStreamStallExplicitPlannerAdapters(t *testing.T) {
	t.Run("bounds and fallback", func(t *testing.T) {
		cases := []struct {
			name string
			in   time.Duration
			want time.Duration
		}{
			{"unset zero", 0, 60 * time.Second},
			{"negative", -time.Second, 60 * time.Second},
			{"below floor", 5*time.Second - time.Millisecond, 60 * time.Second},
			{"exact 5s floor", 5 * time.Second, 5 * time.Second},
			{"in-band 90s", 90 * time.Second, 90 * time.Second},
			{"exact 600s ceiling", 600 * time.Second, 600 * time.Second},
			{"above ceiling", 600*time.Second + time.Millisecond, 60 * time.Second},
		}
		for _, tc := range cases {
			p := &HTTPPlanner{StreamStallTimeout: tc.in}
			if got := p.streamStallWindow(); got != tc.want {
				t.Fatalf("%s: (&HTTPPlanner{StreamStallTimeout: %s}).streamStallWindow() = %s, want %s", tc.name, tc.in, got, tc.want)
			}
			if got := ResolveStreamStallTimeout(tc.in); got != tc.want {
				t.Fatalf("%s: ResolveStreamStallTimeout(%s) = %s, want %s", tc.name, tc.in, got, tc.want)
			}
		}
		var nilPlanner *HTTPPlanner
		if got := nilPlanner.streamStallWindow(); got != 60*time.Second {
			t.Fatalf("nil HTTPPlanner streamStallWindow() = %s, want 60s", got)
		}
	})

	t.Run("first-token explicit bounds and sources", func(t *testing.T) {
		cases := []struct {
			name       string
			in         time.Duration
			cpu        bool
			wantWindow time.Duration
			wantSource FirstTokenWatchdogSource
		}{
			{"default non-cpu", 0, false, 60 * time.Second, FirstTokenWatchdogSourceDefault},
			{"default cpu", 0, true, 600 * time.Second, FirstTokenWatchdogSourceCPUBackend},
			{"floor 5s on cpu", 5 * time.Second, true, 5 * time.Second, FirstTokenWatchdogSourceExplicit},
			{"ceiling 600s off cpu", 600 * time.Second, false, 600 * time.Second, FirstTokenWatchdogSourceExplicit},
			{"below 5s falls back off cpu", 4 * time.Second, false, 60 * time.Second, FirstTokenWatchdogSourceDefault},
			{"below 5s falls back on cpu", 4 * time.Second, true, 600 * time.Second, FirstTokenWatchdogSourceCPUBackend},
			{"above 600s falls back off cpu", 601 * time.Second, false, 60 * time.Second, FirstTokenWatchdogSourceDefault},
			{"above 600s falls back on cpu", 601 * time.Second, true, 600 * time.Second, FirstTokenWatchdogSourceCPUBackend},
		}
		for _, tc := range cases {
			p := &HTTPPlanner{FirstTokenTimeout: tc.in}
			gotW, gotSrc := p.ResolveFirstTokenWatchdog(tc.cpu)
			if gotW != tc.wantWindow || gotSrc != tc.wantSource {
				t.Fatalf("%s: p.ResolveFirstTokenWatchdog(cpu=%v) = (%s, %q), want (%s, %q)", tc.name, tc.cpu, gotW, gotSrc, tc.wantWindow, tc.wantSource)
			}
		}
	})

	t.Run("openai and anthropic readers consume explicit planner value concurrently", func(t *testing.T) {
		const openAIPrefix = "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n" +
			"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n"
		openAISrv := blockingSSEServer(t, "text/event-stream", openAIPrefix)

		anthropicPrefix := strings.Join([]string{
			`event: message_start`,
			`data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":3,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}`,
			``,
			`event: content_block_start`,
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			``,
			`event: content_block_delta`,
			`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`,
			``,
			``,
		}, "\n")
		anthropicSrv := blockingSSEServer(t, "text/event-stream", anthropicPrefix)

		openAIPlanner := NewHTTPPlanner(openAISrv.URL, "m", "")
		openAIPlanner.StreamStallTimeout = 5 * time.Second

		anthropicPlanner, err := NewProviderHTTPPlanner("anthropic", anthropicSrv.URL, "claude-test", "k")
		if err != nil {
			t.Fatalf("NewProviderHTTPPlanner: %v", err)
		}
		anthropicPlanner.StreamStallTimeout = 5 * time.Second

		type result struct {
			err     error
			elapsed time.Duration
		}
		openAIDone := make(chan result, 1)
		anthropicDone := make(chan result, 1)

		go func() {
			start := time.Now()
			_, err := openAIPlanner.CompleteStream(context.Background(), func(string) error { return nil },
				[]Message{{Role: RoleUser, Content: "hi"}}, nil)
			openAIDone <- result{err: err, elapsed: time.Since(start)}
		}()
		go func() {
			start := time.Now()
			rawBody := []byte(`{"model":"claude-test","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
			err := anthropicPlanner.StreamAnthropicRaw(context.Background(), rawBody, "k", "", func(AnthropicSSEEvent) error { return nil })
			anthropicDone <- result{err: err, elapsed: time.Since(start)}
		}()

		for _, item := range []struct {
			name string
			ch   <-chan result
		}{
			{"openai", openAIDone},
			{"anthropic", anthropicDone},
		} {
			select {
			case res := <-item.ch:
				var stalled *UpstreamStalledError
				if !errors.As(res.err, &stalled) {
					t.Fatalf("%s: err = %v, want *UpstreamStalledError", item.name, res.err)
				}
				if stalled.Kind != stallKindIdle || stalled.Idle != 5*time.Second {
					t.Fatalf("%s: stalled = (kind=%q, idle=%s), want (%q, 5s)", item.name, stalled.Kind, stalled.Idle, stallKindIdle)
				}
				if res.elapsed >= 25*time.Second {
					t.Fatalf("%s: tripped after %s, want ~5s explicit planner timeout", item.name, res.elapsed)
				}
			case <-time.After(30 * time.Second):
				t.Fatalf("%s: stream reader did not trip within 30s on explicit 5s planner timeout", item.name)
			}
		}
	})
}
