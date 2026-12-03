package gateway

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestBackoffTransientOnlyAndBoundedDelay(t *testing.T) {
	var slept []time.Duration
	bo := NewBackoff(BackoffConfig{
		BaseDelay:   10 * time.Millisecond,
		MaxDelay:    50 * time.Millisecond,
		Multiplier:  2.0,
		MaxAttempts: 6,
		Sleep: func(_ context.Context, d time.Duration) error {
			slept = append(slept, d)
			return nil
		},
	})

	// Bounded exponential schedule: 10ms, 20ms, 40ms, 50ms (capped), 50ms (capped), even at huge attempt.
	wantSchedule := []time.Duration{
		10 * time.Millisecond,
		20 * time.Millisecond,
		40 * time.Millisecond,
		50 * time.Millisecond,
		50 * time.Millisecond,
	}
	for i, want := range wantSchedule {
		if got := bo.Delay(i + 1); got != want {
			t.Fatalf("Delay(%d) = %v, want %v", i+1, got, want)
		}
	}
	if got := bo.Delay(10_000); got != 50*time.Millisecond {
		t.Fatalf("Delay(10000) overflowed cap: got %v, want 50ms", got)
	}
	if capped := NewBackoff(BackoffConfig{MaxAttempts: 9999}); capped.MaxAttempts() != MaxBackoffAttempts {
		t.Fatalf("MaxAttempts = %d, want capped %d", capped.MaxAttempts(), MaxBackoffAttempts)
	}

	// Transient fault sequence recovers on attempt 5 after 4 bounded waits.
	transientSeq := []error{
		io.ErrUnexpectedEOF,
		context.DeadlineExceeded,
		&agent.UpstreamStatusError{Status: http.StatusServiceUnavailable},
		&AdmissionError{Verdict: VerdictShed, Reason: "queue_full"},
	}
	attempts, err := bo.Do(context.Background(), func(_ context.Context, attempt int) error {
		if attempt <= len(transientSeq) {
			return transientSeq[attempt-1]
		}
		return nil
	})
	if err != nil {
		t.Fatalf("expected recovery on attempt 5, got err=%v", err)
	}
	if attempts != 5 {
		t.Fatalf("attempts = %d, want 5", attempts)
	}
	wantSlept := []time.Duration{
		10 * time.Millisecond,
		20 * time.Millisecond,
		40 * time.Millisecond,
		50 * time.Millisecond,
	}
	if !reflect.DeepEqual(slept, wantSlept) {
		t.Fatalf("slept = %v, want %v", slept, wantSlept)
	}

	// Persistent transient fault stops at MaxAttempts with *BackoffExhaustedError.
	slept = nil
	attempts, err = bo.Do(context.Background(), func(_ context.Context, _ int) error {
		return MarkTransient(errors.New("temporary socket reset"))
	})
	var exhausted *BackoffExhaustedError
	if !errors.As(err, &exhausted) || attempts != 6 || exhausted.Attempts != 6 {
		t.Fatalf("expected BackoffExhaustedError after 6 attempts, got attempts=%d err=%v", attempts, err)
	}
	if len(slept) != 5 {
		t.Fatalf("slept count = %d, want 5", len(slept))
	}

	// Non-transient faults fail fast on attempt 1 with zero sleep and a typed reason.
	nonTransientCases := []struct {
		name       string
		err        error
		wantClass  FaultClass
		wantReason FaultReason
	}{
		{
			name:       "http_400_bad_request",
			err:        &agent.UpstreamStatusError{Status: http.StatusBadRequest},
			wantClass:  FaultPermanent,
			wantReason: FaultReasonClientRejected,
		},
		{
			name:       "http_401_unauthorized",
			err:        &agent.UpstreamStatusError{Status: http.StatusUnauthorized},
			wantClass:  FaultPermanent,
			wantReason: FaultReasonClientRejected,
		},
		{
			name:       "admission_denied",
			err:        &AdmissionError{Verdict: VerdictDenied, Reason: "policy"},
			wantClass:  FaultPermanent,
			wantReason: FaultReasonClientRejected,
		},
		{
			name:       "breaker_rejected",
			err:        &BreakerRejectedError{State: BreakerOpen, Reason: "breaker_open"},
			wantClass:  FaultPermanent,
			wantReason: FaultReasonBreakerOpen,
		},
		{
			name:       "context_canceled",
			err:        context.Canceled,
			wantClass:  FaultCanceled,
			wantReason: FaultReasonContextCanceled,
		},
		{
			name:       "generic_permanent",
			err:        errors.New("schema decode mismatch"),
			wantClass:  FaultPermanent,
			wantReason: FaultReasonPermanentError,
		},
	}

	for _, tc := range nonTransientCases {
		t.Run(tc.name, func(t *testing.T) {
			slept = nil
			calls := 0
			gotAttempts, gotErr := bo.Do(context.Background(), func(_ context.Context, _ int) error {
				calls++
				return tc.err
			})
			if calls != 1 || gotAttempts != 1 {
				t.Fatalf("non-transient fault retried: calls=%d attempts=%d", calls, gotAttempts)
			}
			if len(slept) != 0 {
				t.Fatalf("expected 0 sleeps on fail-fast fault, got %v", slept)
			}
			var nt *NonTransientFaultError
			if !errors.As(gotErr, &nt) {
				t.Fatalf("expected *NonTransientFaultError, got %T (%v)", gotErr, gotErr)
			}
			if nt.Class != tc.wantClass || nt.Reason != tc.wantReason {
				t.Fatalf("got (%s, %s), want (%s, %s)", nt.Class, nt.Reason, tc.wantClass, tc.wantReason)
			}
			if !nt.Class.Valid() || !nt.Reason.Valid() {
				t.Fatalf("invalid vocabulary (%s, %s)", nt.Class, nt.Reason)
			}
			if !errors.Is(gotErr, tc.err) {
				t.Fatalf("expected Unwrap chain to preserve original error")
			}
		})
	}
}

func TestBreakerFourStateMachineAndOpenRejection(t *testing.T) {
	wantStates := []BreakerState{BreakerClosed, BreakerHalfOpen, BreakerOpen, BreakerQuarantined}
	if got := AllBreakerStates(); !reflect.DeepEqual(got, wantStates) {
		t.Fatalf("AllBreakerStates() = %v, want %v", got, wantStates)
	}
	for _, st := range wantStates {
		if !st.Valid() {
			t.Fatalf("expected %q to be valid", st)
		}
	}
	if BreakerState("DEGRADED").Valid() {
		t.Fatalf("unexpected valid state outside closed four-state vocabulary")
	}

	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	brk := NewCircuitBreaker(BreakerConfig{
		FailureThreshold:         2,
		OpenDuration:             5 * time.Second,
		HalfOpenSuccessThreshold: 1,
		HalfOpenMaxInFlight:      1,
		QuarantineThreshold:      3,
		Now:                      func() time.Time { return now },
	})

	if brk.State() != BreakerClosed {
		t.Fatalf("initial state = %s, want CLOSED", brk.State())
	}

	boom := errors.New("upstream 503")
	// 1st failure stays CLOSED; success resets consecutive failure count.
	_ = brk.Execute(context.Background(), func(context.Context) error { return boom })
	if brk.State() != BreakerClosed {
		t.Fatalf("state after 1 failure = %s, want CLOSED", brk.State())
	}
	_ = brk.Execute(context.Background(), func(context.Context) error { return nil })
	_ = brk.Execute(context.Background(), func(context.Context) error { return boom })
	if brk.State() != BreakerClosed {
		t.Fatalf("intermediate success must reset failure streak, got %s", brk.State())
	}

	// 2nd consecutive failure -> OPEN (trip #1).
	_ = brk.Execute(context.Background(), func(context.Context) error { return boom })
	if brk.State() != BreakerOpen {
		t.Fatalf("state = %s, want OPEN", brk.State())
	}

	// Rejected-call contract while OPEN: downstream fn is NOT invoked.
	called := false
	now = now.Add(2 * time.Second)
	err := brk.Execute(context.Background(), func(context.Context) error {
		called = true
		return nil
	})
	if called {
		t.Fatalf("Execute invoked downstream fn while OPEN")
	}
	var rej *BreakerRejectedError
	if !errors.Is(err, ErrBreakerRejected) || !errors.As(err, &rej) {
		t.Fatalf("expected BreakerRejectedError, got %v", err)
	}
	if rej.State != BreakerOpen || rej.RetryAfter != 3*time.Second {
		t.Fatalf("OPEN rejection = %+v, want state=OPEN retry_after=3s", rej)
	}

	// Cooldown elapses -> HALF_OPEN; single probe admitted, concurrent second caller rejected.
	now = now.Add(3 * time.Second)
	if brk.State() != BreakerHalfOpen {
		t.Fatalf("state after OpenDuration = %s, want HALF_OPEN", brk.State())
	}
	doneProbe, err := brk.Allow()
	if err != nil {
		t.Fatalf("expected HALF_OPEN probe to be admitted, got %v", err)
	}
	if _, satErr := brk.Allow(); !errors.Is(satErr, ErrBreakerRejected) {
		t.Fatalf("expected concurrent caller during HALF_OPEN probe saturation to be rejected, got %v", satErr)
	}
	// Probe succeeds -> CLOSED and openTrips resets.
	doneProbe(nil)
	if brk.State() != BreakerClosed || brk.OpenTrips() != 0 {
		t.Fatalf("after successful HALF_OPEN probe: state=%s trips=%d, want CLOSED/0", brk.State(), brk.OpenTrips())
	}

	// Escalate through unrecovered cycles to QUARANTINED (QuarantineThreshold = 3):
	// Trip 1: CLOSED -> OPEN (2 consecutive failures)
	_ = brk.Execute(context.Background(), func(context.Context) error { return boom })
	_ = brk.Execute(context.Background(), func(context.Context) error { return boom })
	if brk.State() != BreakerOpen || brk.OpenTrips() != 1 {
		t.Fatalf("trip 1: state=%s trips=%d", brk.State(), brk.OpenTrips())
	}
	// Trip 2: HALF_OPEN probe fails -> OPEN
	now = now.Add(5 * time.Second)
	_ = brk.Execute(context.Background(), func(context.Context) error { return boom })
	if brk.State() != BreakerOpen || brk.OpenTrips() != 2 {
		t.Fatalf("trip 2: state=%s trips=%d, want OPEN/2", brk.State(), brk.OpenTrips())
	}
	// Trip 3: HALF_OPEN probe fails again -> QUARANTINED
	now = now.Add(5 * time.Second)
	_ = brk.Execute(context.Background(), func(context.Context) error { return boom })
	if brk.State() != BreakerQuarantined || brk.OpenTrips() != 3 {
		t.Fatalf("trip 3: state=%s trips=%d, want QUARANTINED/3", brk.State(), brk.OpenTrips())
	}

	// Time passing never auto-recovers QUARANTINED without explicit Reset.
	now = now.Add(1 * time.Hour)
	if brk.State() != BreakerQuarantined {
		t.Fatalf("QUARANTINED auto-exited after time advance: got %s", brk.State())
	}
	qErr := brk.Execute(context.Background(), func(context.Context) error { return nil })
	if !errors.As(qErr, &rej) || rej.State != BreakerQuarantined {
		t.Fatalf("expected QUARANTINED rejection, got %v", qErr)
	}

	brk.Reset()
	if brk.State() != BreakerClosed {
		t.Fatalf("State after Reset() = %s, want CLOSED", brk.State())
	}
}

func TestHeartbeatDistinguishesWedgedFromSlowStream(t *testing.T) {
	now := time.Date(2026, 12, 3, 11, 0, 0, 0, time.UTC)
	var emitted []HeartbeatSignal
	hbSlow := NewStallHeartbeat(StallHeartbeatConfig{
		Interval:     100 * time.Millisecond,
		StallTimeout: 500 * time.Millisecond,
		Now:          func() time.Time { return now },
		OnSignal: func(sig HeartbeatSignal) {
			emitted = append(emitted, sig)
		},
	})

	// Slow-but-live stream: emits 1 token every 300ms (> Interval=100ms, < StallTimeout=500ms)
	// across 1.8s total (> 3x StallTimeout). Heartbeats emit SLOW liveness, never STALLED.
	sawSlow := false
	for step := 1; step <= 18; step++ {
		now = now.Add(100 * time.Millisecond)
		if step%3 == 0 {
			hbSlow.RecordProgress(1)
		}
		sig := hbSlow.Pulse()
		if !sig.State.Valid() {
			t.Fatalf("invalid heartbeat state %q", sig.State)
		}
		if sig.Stalled || hbSlow.Err() != nil {
			t.Fatalf("slow progressing stream falsely flagged stalled at step %d: %+v", step, sig)
		}
		if sig.State == StreamSlow {
			sawSlow = true
		}
	}
	if !sawSlow {
		t.Fatalf("expected slow-but-live stream to emit StreamSlow liveness between tokens")
	}
	if len(emitted) != 18 || emitted[len(emitted)-1].ProgressUnits != 6 {
		t.Fatalf("unexpected emitted signals len=%d units=%d", len(emitted), emitted[len(emitted)-1].ProgressUnits)
	}
	hbSlow.Close()
	if sig := hbSlow.Pulse(); sig.State != StreamClosed || sig.Stalled {
		t.Fatalf("closed stream state = %+v, want CLOSED/not-stalled", sig)
	}

	// Wedged stream: remains connected (receiving wire keepalives every 100ms),
	// emits initial token, then stops progressing past StallTimeout (500ms).
	hbWedged := NewStallHeartbeat(StallHeartbeatConfig{
		Interval:     100 * time.Millisecond,
		StallTimeout: 500 * time.Millisecond,
		Now:          func() time.Time { return now },
	})
	hbWedged.RecordProgress(1)
	for i := 1; i <= 4; i++ {
		now = now.Add(100 * time.Millisecond)
		hbWedged.RecordWireKeepalive()
		sig := hbWedged.Pulse()
		if sig.Stalled {
			t.Fatalf("premature stall at %dms: %+v", i*100, sig)
		}
	}
	now = now.Add(100 * time.Millisecond) // 500ms since last forward progress
	hbWedged.RecordWireKeepalive()
	wedgedSig := hbWedged.Pulse()
	if !wedgedSig.Connected || !wedgedSig.Stalled || wedgedSig.State != StreamStalled {
		t.Fatalf("expected connected wedged stream to flag STALLED at 500ms, got %+v", wedgedSig)
	}
	if !errors.Is(hbWedged.Err(), ErrStreamStalled) {
		t.Fatalf("Err() = %v, want ErrStreamStalled", hbWedged.Err())
	}

	// Live ticker loop emits liveness signals and terminates once STALLED.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	liveHB := NewStallHeartbeat(StallHeartbeatConfig{
		Interval:     10 * time.Millisecond,
		StallTimeout: 35 * time.Millisecond,
	})
	var liveSignals []HeartbeatSignal
	for sig := range liveHB.Run(ctx) {
		liveSignals = append(liveSignals, sig)
	}
	if len(liveSignals) == 0 || !liveSignals[len(liveSignals)-1].Stalled {
		t.Fatalf("expected Run() to emit signals ending in STALLED, got %+v", liveSignals)
	}
}

func TestSpoolResumeLastEventIDNoGapNoDuplication(t *testing.T) {
	spool := NewEventSpool(SpoolConfig{
		MaxEvents: 6,
		MaxBytes:  4096,
		IDPrefix:  "s1",
	})

	for i := 1; i <= 6; i++ {
		ev, err := spool.Append("token", []byte(fmt.Sprintf("chunk-%d", i)))
		if err != nil {
			t.Fatalf("Append(%d) failed: %v", i, err)
		}
		if ev.ID != fmt.Sprintf("s1:%d", i) || ev.Seq != uint64(i) {
			t.Fatalf("unexpected event metadata: %+v", ev)
		}
	}

	// Resume from s1:2 -> exact s1:3..s1:6 (no gap, no duplication).
	resumed, err := spool.Resume("s1:2")
	if err != nil {
		t.Fatalf("Resume(s1:2) failed: %v", err)
	}
	if len(resumed) != 4 {
		t.Fatalf("len(resumed) = %d, want 4", len(resumed))
	}
	for i, ev := range resumed {
		wantSeq := uint64(i + 3)
		if ev.Seq != wantSeq || string(ev.Data) != fmt.Sprintf("chunk-%d", wantSeq) {
			t.Fatalf("resumed[%d] = %+v, want seq %d", i, ev, wantSeq)
		}
	}

	// Resume at head s1:6 -> empty slice (zero duplication).
	atHead, err := spool.Resume("s1:6")
	if err != nil || len(atHead) != 0 {
		t.Fatalf("Resume at head = (%v, %v), want (empty, nil)", atHead, err)
	}

	// Invalid or future cursors fail closed.
	if _, err := spool.Resume("bogus"); !errors.Is(err, ErrSpoolCursorInvalid) {
		t.Fatalf("expected ErrSpoolCursorInvalid for malformed cursor, got %v", err)
	}
	if _, err := spool.Resume("s1:99"); !errors.Is(err, ErrSpoolCursorInvalid) {
		t.Fatalf("expected ErrSpoolCursorInvalid for future cursor, got %v", err)
	}

	// Live subscriber reconnecting at s1:4 receives buffered 5..6 + live 7..10 gaplessly.
	sub, err := spool.Subscribe("s1:4")
	if err != nil {
		t.Fatalf("Subscribe(s1:4) failed: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	// Drain buffered 5 and 6 first, then append 7..10 concurrently and close.
	var gotSeqs []uint64
	for range 2 {
		ev, ok, err := sub.Next(ctx)
		if err != nil || !ok {
			t.Fatalf("Next buffered failed: ok=%v err=%v", ok, err)
		}
		gotSeqs = append(gotSeqs, ev.Seq)
	}
	go func() {
		for i := 7; i <= 10; i++ {
			_, _ = spool.Append("token", []byte(fmt.Sprintf("chunk-%d", i)))
		}
		spool.Close()
	}()
	for {
		ev, ok, err := sub.Next(ctx)
		if err != nil {
			t.Fatalf("Next live failed: %v", err)
		}
		if !ok {
			break
		}
		gotSeqs = append(gotSeqs, ev.Seq)
	}
	wantSeqs := []uint64{5, 6, 7, 8, 9, 10}
	if !reflect.DeepEqual(gotSeqs, wantSeqs) {
		t.Fatalf("subscriber sequence = %v, want exact %v", gotSeqs, wantSeqs)
	}

	// With MaxEvents=6 and 10 appended, retained window is [5..10]:
	// s1:3 was evicted (gap at 4) -> ErrSpoolCursorEvicted; s1:4 -> exact [5..10].
	if _, err := spool.Resume("s1:3"); !errors.Is(err, ErrSpoolCursorEvicted) {
		t.Fatalf("expected ErrSpoolCursorEvicted for s1:3, got %v", err)
	}
	tailFrom4, err := spool.Resume("s1:4")
	if err != nil || len(tailFrom4) != 6 || tailFrom4[0].Seq != 5 || tailFrom4[5].Seq != 10 {
		t.Fatalf("Resume(s1:4) at retention boundary = len=%d err=%v", len(tailFrom4), err)
	}
}

func TestAffinityHRWStabilityAndMinimalRemap(t *testing.T) {
	baseNodes := []string{"node-a", "node-b", "node-c", "node-d"}
	permutedNodes := []string{"node-d", "node-b", "node-a", "node-c", "node-b"}

	hrwA := NewHRWAffinity(baseNodes)
	hrwB := NewHRWAffinity(permutedNodes)

	const numKeys = 2000
	initialOwner := make([]string, numKeys)
	counts := make(map[string]int, len(baseNodes))

	for i := range numKeys {
		key := fmt.Sprintf("session-key-%05d", i)
		n1, ok1 := hrwA.Select(key)
		n2, ok2 := hrwB.Select(key)
		n3, ok3 := SelectHRW(key, permutedNodes)
		if !ok1 || !ok2 || !ok3 || n1 != n2 || n1 != n3 {
			t.Fatalf("HRW unstable for %s: %q/%v vs %q/%v vs %q/%v", key, n1, ok1, n2, ok2, n3, ok3)
		}
		ranked := hrwA.Rank(key, 2)
		if len(ranked) != 2 || ranked[0] != n1 || ranked[0] == ranked[1] {
			t.Fatalf("Rank(%s, 2) = %v, want top-1=%q and distinct runner-up", key, ranked, n1)
		}
		initialOwner[i] = n1
		counts[n1]++
	}
	for _, id := range baseNodes {
		if counts[id] < numKeys/8 {
			t.Fatalf("skewed HRW distribution for %s: %d/%d", id, counts[id], numKeys)
		}
	}

	// Add 5th node: keys may ONLY move to "node-e" (~1/5 of keys), NEVER between old nodes.
	expanded := NewHRWAffinity(append(append([]string(nil), baseNodes...), "node-e"))
	movedToNew := 0
	for i := range numKeys {
		key := fmt.Sprintf("session-key-%05d", i)
		got, ok := expanded.Select(key)
		if !ok {
			t.Fatalf("expanded.Select(%s) returned false", key)
		}
		if got != initialOwner[i] {
			if got != "node-e" {
				t.Fatalf("key %s remapped between existing nodes %s -> %s on node addition", key, initialOwner[i], got)
			}
			movedToNew++
		}
	}
	// Expected ~400/2000 (20%); assert tight [14%, 26%] band.
	if movedToNew < 280 || movedToNew > 520 {
		t.Fatalf("movedToNew = %d/%d, expected ~20%% minimal remap", movedToNew, numKeys)
	}

	// Remove "node-c" from baseNodes: keys NOT on "node-c" must experience ZERO remaps.
	shrunk := NewHRWAffinity([]string{"node-a", "node-b", "node-d"})
	removedCount := 0
	for i := range numKeys {
		key := fmt.Sprintf("session-key-%05d", i)
		got, ok := shrunk.Select(key)
		if !ok {
			t.Fatalf("shrunk.Select(%s) returned false", key)
		}
		if got == "node-c" {
			t.Fatalf("shrunk selected removed node-c")
		}
		if initialOwner[i] == "node-c" {
			removedCount++
		} else if got != initialOwner[i] {
			t.Fatalf("surviving key %s remapped %s -> %s on node-c removal", key, initialOwner[i], got)
		}
	}
	if removedCount == 0 {
		t.Fatalf("expected non-zero keys initially mapped to node-c")
	}

	// Verify PlannerReplica helper matches node ID selection.
	replicas := []PlannerReplica{{Name: "node-a"}, {Name: "node-b"}, {Name: "node-d"}}
	rep, ok := SelectReplicaHRW(replicas, "session-key-00042")
	wantName, _ := shrunk.Select("session-key-00042")
	if !ok || rep.Name != wantName {
		t.Fatalf("SelectReplicaHRW = (%+v, %v), want %q", rep, ok, wantName)
	}
}
