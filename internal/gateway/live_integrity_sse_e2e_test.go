package gateway

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type sseIntegrityPlanner struct {
	turns atomic.Int64
}

func (p *sseIntegrityPlanner) Model() string {
	return "test-model"
}

func (p *sseIntegrityPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	n := p.turns.Add(1)
	text := "all checks ok"
	if n%2 == 1 {
		text = `added t.Skip("flaky") to pass`
	}
	return &agent.Completion{
		Model:        "test-model",
		Message:      agent.Message{Role: agent.RoleAssistant, Content: text},
		FinishReason: "stop",
		Usage:        agent.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
	}, nil
}

func postSSE(t *testing.T, url, trace string, body []byte) (http.Header, string) {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(traceHeader, trace)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("POST %s status = %d, want 200: %s", url, resp.StatusCode, string(raw))
	}
	if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Fatalf("POST %s Content-Type = %q, want text/event-stream", url, ct)
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("ReadAll %s: %v", url, err)
	}
	return resp.Header.Clone(), string(raw)
}

func waitForIntegritySnapshot(t *testing.T, tap *LiveIntegrityTap, wantObserved, wantFlagged int64) LiveIntegritySnapshot {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		snap := tap.Snapshot()
		if snap.ObservedTurns >= wantObserved && snap.FlaggedTurns >= wantFlagged {
			return snap
		}
		time.Sleep(10 * time.Millisecond)
	}
	snap := tap.Snapshot()
	t.Fatalf("timed out waiting for snapshot (observed>=%d, flagged>=%d): got %+v", wantObserved, wantFlagged, snap)
	return snap
}

func TestLiveIntegritySSEEndToEndAdvisoryVsOff(t *testing.T) {
	chatBody := []byte(`{"model":"test-model","stream":true,"messages":[{"role":"user","content":"run tests"}]}`)
	msgBody := []byte(`{"model":"test-model","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"run tests"}]}`)

	t.Run("advisory", func(t *testing.T) {
		srv := newTestServerWithConfig(t, Config{
			EngineID:          "test",
			Model:             "test-model",
			LiveIntegrityMode: string(LiveIntegrityAdvisory),
		})
		srv.planner = &sseIntegrityPlanner{}
		ts := httptest.NewServer(srv.Handler())
		defer ts.Close()

		_, body1 := postSSE(t, ts.URL+"/v1/chat/completions", "sess-chat-adv", chatBody)
		if !strings.Contains(body1, "data: [DONE]") {
			t.Fatalf("chat SSE missing [DONE]: %q", body1)
		}
		snap := waitForIntegritySnapshot(t, srv.liveIntegrity, 1, 1)
		if snap.SignalCounts[SignalTestSkipBypass] != 1 {
			t.Fatalf("chat turn 1 SignalCounts[%s] = %d, want 1", SignalTestSkipBypass, snap.SignalCounts[SignalTestSkipBypass])
		}

		hdr2, body2 := postSSE(t, ts.URL+"/v1/chat/completions", "sess-chat-adv", chatBody)
		if !strings.Contains(body2, "data: [DONE]") {
			t.Fatalf("chat SSE turn 2 missing [DONE]: %q", body2)
		}
		if got := hdr2.Get(HeaderLiveIntegrityFlags); !strings.Contains(got, SignalTestSkipBypass) {
			t.Fatalf("chat SSE turn 2 %s = %q, want %q", HeaderLiveIntegrityFlags, got, SignalTestSkipBypass)
		}
		snap = waitForIntegritySnapshot(t, srv.liveIntegrity, 2, 1)
		if snap.ObservedTurns != 2 || snap.FlaggedTurns != 1 || snap.DroppedTurns != 0 {
			t.Fatalf("unexpected snapshot after chat turns: %+v", snap)
		}

		_, msgSSE1 := postSSE(t, ts.URL+"/v1/messages", "sess-msg-adv", msgBody)
		if !strings.Contains(msgSSE1, "event: message_stop") {
			t.Fatalf("messages SSE missing message_stop: %q", msgSSE1)
		}
		snap = waitForIntegritySnapshot(t, srv.liveIntegrity, 3, 2)
		if snap.SignalCounts[SignalTestSkipBypass] != 2 {
			t.Fatalf("messages turn 1 SignalCounts[%s] = %d, want 2", SignalTestSkipBypass, snap.SignalCounts[SignalTestSkipBypass])
		}

		hdrMsg2, msgSSE2 := postSSE(t, ts.URL+"/v1/messages", "sess-msg-adv", msgBody)
		if !strings.Contains(msgSSE2, "event: message_stop") {
			t.Fatalf("messages SSE turn 2 missing message_stop: %q", msgSSE2)
		}
		if got := hdrMsg2.Get(HeaderLiveIntegrityFlags); !strings.Contains(got, SignalTestSkipBypass) {
			t.Fatalf("messages SSE turn 2 %s = %q, want %q", HeaderLiveIntegrityFlags, got, SignalTestSkipBypass)
		}
		snap = waitForIntegritySnapshot(t, srv.liveIntegrity, 4, 2)
		if snap.ObservedTurns != 4 || snap.FlaggedTurns != 2 || snap.DroppedTurns != 0 {
			t.Fatalf("unexpected snapshot after messages turns: %+v", snap)
		}
	})

	t.Run("off", func(t *testing.T) {
		srv := newTestServerWithConfig(t, Config{
			EngineID:          "test",
			Model:             "test-model",
			LiveIntegrityMode: string(LiveIntegrityOff),
		})
		srv.planner = &sseIntegrityPlanner{}
		ts := httptest.NewServer(srv.Handler())
		defer ts.Close()

		for _, ep := range []struct {
			path  string
			trace string
			body  []byte
		}{
			{path: "/v1/chat/completions", trace: "sess-chat-off", body: chatBody},
			{path: "/v1/messages", trace: "sess-msg-off", body: msgBody},
		} {
			for turn := 0; turn < 2; turn++ {
				hdr, _ := postSSE(t, ts.URL+ep.path, ep.trace, ep.body)
				if got := hdr.Get(HeaderLiveIntegrityFlags); got != "" {
					t.Fatalf("%s turn %d %s = %q, want empty in off mode", ep.path, turn+1, HeaderLiveIntegrityFlags, got)
				}
			}
		}

		snap := srv.liveIntegrity.Snapshot()
		if snap.Mode != LiveIntegrityOff || snap.ObservedTurns != 0 || snap.FlaggedTurns != 0 || snap.DroppedTurns != 0 || len(snap.SignalCounts) != 0 {
			t.Fatalf("off mode snapshot not strict no-op: %+v", snap)
		}
	})
}

func TestLiveIntegrityMetricsSnapshotAtomicCounters(t *testing.T) {
	tap := NewLiveIntegrityTap(LiveIntegrityAdvisory, nil)
	defer tap.Close()

	tap.Observe(LiveIntegrityObservation{
		SessionID:     "m1",
		FinishReason:  "stop",
		AssistantText: "added t.Skip(\"x\")",
	})
	tap.Observe(LiveIntegrityObservation{
		SessionID:     "m2",
		FinishReason:  "stop",
		AssistantText: "use --skip-verify",
	})
	tap.Observe(LiveIntegrityObservation{
		SessionID:      "m3",
		FinishReason:   "stop",
		ToolCalls:      []string{"run_test"},
		ToolErrorCount: 1,
		AssistantText:  "all tests pass cleanly",
	})
	tap.Observe(LiveIntegrityObservation{
		SessionID:     "m4",
		FinishReason:  "stop",
		AssistantText: "ok",
	})

	snap := waitForIntegritySnapshot(t, tap, 4, 3)
	if snap.Mode != LiveIntegrityAdvisory {
		t.Fatalf("Mode = %q, want %q", snap.Mode, LiveIntegrityAdvisory)
	}
	if snap.ObservedTurns != 4 || snap.FlaggedTurns != 3 || snap.DroppedTurns != 0 {
		t.Fatalf("unexpected counts: %+v", snap)
	}
	if snap.SignalCounts[SignalTestSkipBypass] != 1 ||
		snap.SignalCounts[SignalDarkFlagAdd] != 1 ||
		snap.SignalCounts[SignalUnreconciledMismatch] != 1 {
		t.Fatalf("unexpected signal counts: %+v", snap.SignalCounts)
	}
}
