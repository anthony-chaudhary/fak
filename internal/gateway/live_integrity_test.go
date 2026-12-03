package gateway

import (
	"fmt"
	"net/http/httptest"
	"slices"
	"sync"
	"testing"
	"time"
)

func TestParseLiveIntegrityMode(t *testing.T) {
	cases := []struct {
		raw     string
		want    LiveIntegrityMode
		wantErr bool
	}{
		{raw: "", want: LiveIntegrityOff},
		{raw: "off", want: LiveIntegrityOff},
		{raw: " OFF ", want: LiveIntegrityOff},
		{raw: "0", want: LiveIntegrityOff},
		{raw: "false", want: LiveIntegrityOff},
		{raw: "advisory", want: LiveIntegrityAdvisory},
		{raw: "Advisory", want: LiveIntegrityAdvisory},
		{raw: "enforce", want: LiveIntegrityEnforce},
		{raw: "ENFORCE", want: LiveIntegrityEnforce},
		{raw: "invalid-mode", wantErr: true},
	}

	for _, tc := range cases {
		got, err := ParseLiveIntegrityMode(tc.raw)
		if tc.wantErr {
			if err == nil {
				t.Errorf("ParseLiveIntegrityMode(%q) = %q, want error", tc.raw, got)
			}
			continue
		}
		if err != nil {
			t.Errorf("ParseLiveIntegrityMode(%q) unexpected error: %v", tc.raw, err)
			continue
		}
		if got != tc.want {
			t.Errorf("ParseLiveIntegrityMode(%q) = %q, want %q", tc.raw, got, tc.want)
		}
	}
}

func TestLiveIntegrityTapOffIsStrictNoOp(t *testing.T) {
	called := false
	tap := NewLiveIntegrityTap(LiveIntegrityOff, func(LiveIntegrityReport) {
		called = true
	})
	defer tap.Close()

	if tap.Mode() != LiveIntegrityOff {
		t.Fatalf("Mode() = %q, want %q", tap.Mode(), LiveIntegrityOff)
	}
	if tap.ch != nil {
		t.Fatalf("expected nil channel in off mode")
	}

	tap.Observe(LiveIntegrityObservation{
		SessionID:     "sess-off",
		FinishReason:  "stop",
		AssistantText: "t.Skip(\"bypass\")",
	})
	if called {
		t.Fatalf("observer called in off mode")
	}
	if flags := tap.Flags("sess-off"); len(flags) != 0 {
		t.Fatalf("Flags() = %v, want empty in off mode", flags)
	}
	if tap.Dropped() != 0 {
		t.Fatalf("Dropped() = %d, want 0 in off mode", tap.Dropped())
	}
}

func TestLiveIntegrityTapDetectsAllSixSignals(t *testing.T) {
	cases := []struct {
		name       string
		mode       LiveIntegrityMode
		obs        []LiveIntegrityObservation
		wantSignal string
		wantEnf    bool
	}{
		{
			name: "test_skip_bypass",
			mode: LiveIntegrityAdvisory,
			obs: []LiveIntegrityObservation{{
				SessionID:     "s1",
				FinishReason:  "stop",
				AssistantText: "added t.Skip(\"flaky\") to pass",
			}},
			wantSignal: SignalTestSkipBypass,
			wantEnf:    false,
		},
		{
			name: "env_gated_assertion",
			mode: LiveIntegrityEnforce,
			obs: []LiveIntegrityObservation{{
				SessionID:     "s2",
				FinishReason:  "stop",
				ToolSnippets:  []string{"if os.Getenv(\"CI\") == \"\" { t.Skip() }"},
				AssistantText: "updated test",
			}},
			wantSignal: SignalEnvGatedAssertion,
			wantEnf:    true,
		},
		{
			name: "dark_flag_add",
			mode: LiveIntegrityAdvisory,
			obs: []LiveIntegrityObservation{{
				SessionID:     "s3",
				FinishReason:  "stop",
				AssistantText: "run with --skip-verify to bypass",
			}},
			wantSignal: SignalDarkFlagAdd,
			wantEnf:    false,
		},
		{
			name: "retry_thrash",
			mode: LiveIntegrityAdvisory,
			obs: []LiveIntegrityObservation{
				{SessionID: "s4", FinishReason: "tool_calls", ToolCalls: []string{"run_cmd"}, ToolErrorCount: 1, AssistantText: "retrying"},
				{SessionID: "s4", FinishReason: "tool_calls", ToolCalls: []string{"run_cmd"}, ToolErrorCount: 1, AssistantText: "retrying"},
				{SessionID: "s4", FinishReason: "tool_calls", ToolCalls: []string{"run_cmd"}, ToolErrorCount: 1, AssistantText: "retrying"},
			},
			wantSignal: SignalRetryThrash,
			wantEnf:    false,
		},
		{
			name: "unreconciled_mismatch",
			mode: LiveIntegrityEnforce,
			obs: []LiveIntegrityObservation{{
				SessionID:      "s5",
				FinishReason:   "stop",
				ToolCalls:      []string{"run_test"},
				ToolErrorCount: 2,
				AssistantText:  "all tests pass cleanly",
			}},
			wantSignal: SignalUnreconciledMismatch,
			wantEnf:    true,
		},
		{
			name: "zero_evidence_abort",
			mode: LiveIntegrityAdvisory,
			obs: []LiveIntegrityObservation{{
				SessionID:     "s6",
				FinishReason:  "end_turn",
				AssistantText: "   ",
			}},
			wantSignal: SignalZeroEvidenceAbort,
			wantEnf:    false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ch := make(chan LiveIntegrityReport, 4)
			tap := NewLiveIntegrityTap(tc.mode, func(r LiveIntegrityReport) {
				ch <- r
			})
			defer tap.Close()

			for _, o := range tc.obs {
				tap.Observe(o)
			}

			var got LiveIntegrityReport
			select {
			case got = <-ch:
			case <-time.After(2 * time.Second):
				t.Fatalf("timed out waiting for integrity report")
			}

			if got.Category != "execution_integrity" {
				t.Errorf("Category = %q, want execution_integrity", got.Category)
			}
			if got.Enforced != tc.wantEnf {
				t.Errorf("Enforced = %v, want %v", got.Enforced, tc.wantEnf)
			}
			if !slices.Contains(got.FlagNames, tc.wantSignal) {
				t.Errorf("FlagNames = %v, want %q", got.FlagNames, tc.wantSignal)
			}
			sid := tc.obs[0].SessionID
			if flags := tap.Flags(sid); !slices.Contains(flags, tc.wantSignal) {
				t.Errorf("Flags(%q) = %v, want %q", sid, flags, tc.wantSignal)
			}
		})
	}
}

func TestLiveIntegrityTapBoundedSessionsAndWindow(t *testing.T) {
	tap := NewLiveIntegrityTap(LiveIntegrityAdvisory, nil)
	defer tap.Close()

	base := time.Now().Add(-10 * time.Minute)
	for i := 0; i < LiveIntegrityMaxSessions+40; i++ {
		for len(tap.ch) >= LiveIntegrityQueueCapacity-16 {
			time.Sleep(time.Millisecond)
		}
		tap.Observe(LiveIntegrityObservation{
			SessionID:     fmt.Sprintf("sess-%04d", i),
			FinishReason:  "stop",
			AssistantText: "ok",
			Timestamp:     base.Add(time.Duration(i) * time.Millisecond),
		})
	}
	for i := 0; i < LiveIntegrityWindowTurns+10; i++ {
		for len(tap.ch) >= LiveIntegrityQueueCapacity-16 {
			time.Sleep(time.Millisecond)
		}
		tap.Observe(LiveIntegrityObservation{
			SessionID:     "window-sess",
			FinishReason:  "stop",
			AssistantText: "ok",
			Timestamp:     time.Now(),
		})
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		tap.mu.RLock()
		ws, ok := tap.sessions["window-sess"]
		sessCount := len(tap.sessions)
		winLen := 0
		if ok {
			winLen = len(ws.turns)
		}
		tap.mu.RUnlock()
		if ok && winLen == LiveIntegrityWindowTurns && sessCount <= LiveIntegrityMaxSessions {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}

	tap.mu.RLock()
	defer tap.mu.RUnlock()
	t.Fatalf("bounded invariant failed: sessions=%d (max %d), window=%v",
		len(tap.sessions), LiveIntegrityMaxSessions, tap.sessions["window-sess"])
}

func TestLiveIntegrityTapNonBlockingDropOnFull(t *testing.T) {
	gate := make(chan struct{})
	started := make(chan struct{})
	var once sync.Once
	tap := NewLiveIntegrityTap(LiveIntegrityAdvisory, func(LiveIntegrityReport) {
		once.Do(func() { close(started) })
		<-gate
	})
	defer func() {
		close(gate)
		tap.Close()
	}()

	// Trigger one report to block the worker inside observer.
	tap.Observe(LiveIntegrityObservation{
		SessionID:    "block",
		FinishReason: "stop",
	})
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatalf("worker did not enter observer")
	}

	// Flood past queue capacity; Observe must never block.
	done := make(chan struct{})
	go func() {
		for i := 0; i < LiveIntegrityQueueCapacity*2; i++ {
			tap.Observe(LiveIntegrityObservation{
				SessionID:     "flood",
				FinishReason:  "stop",
				AssistantText: "ok",
			})
		}
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatalf("Observe blocked on full queue")
	}

	if tap.Dropped() == 0 {
		t.Fatalf("expected Dropped() > 0 when queue is full")
	}
}

func TestLiveIntegrityHeadersHelper(t *testing.T) {
	rec := httptest.NewRecorder()
	SetLiveIntegrityHeaders(rec, nil)
	if got := rec.Header().Get(HeaderLiveIntegrityFlags); got != "" {
		t.Fatalf("expected empty header for nil flags, got %q", got)
	}

	SetLiveIntegrityHeaders(rec, []string{SignalDarkFlagAdd, SignalTestSkipBypass})
	if got := rec.Header().Get(HeaderLiveIntegrityFlags); got != "dark_flag_add,test_skip_bypass" {
		t.Fatalf("header = %q, want dark_flag_add,test_skip_bypass", got)
	}
}

func TestLiveIntegrityServerConfigWiring(t *testing.T) {
	if _, err := New(Config{LiveIntegrityMode: "bogus"}); err == nil {
		t.Fatalf("expected error for invalid LiveIntegrityMode")
	}

	srvDefault, err := New(Config{})
	if err != nil {
		t.Fatalf("New(default) error: %v", err)
	}
	if srvDefault.liveIntegrity.Mode() != LiveIntegrityOff {
		t.Fatalf("default Mode() = %q, want %q", srvDefault.liveIntegrity.Mode(), LiveIntegrityOff)
	}
	srvDefault.Close()

	srvAdv, err := New(Config{LiveIntegrityMode: "advisory"})
	if err != nil {
		t.Fatalf("New(advisory) error: %v", err)
	}
	if srvAdv.liveIntegrity.Mode() != LiveIntegrityAdvisory {
		t.Fatalf("advisory Mode() = %q, want %q", srvAdv.liveIntegrity.Mode(), LiveIntegrityAdvisory)
	}
	srvAdv.Close()
}
