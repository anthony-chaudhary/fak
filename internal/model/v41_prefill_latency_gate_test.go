package model

import (
	"errors"
	"strings"
	"testing"
)

func TestV41PrefillLatencyGateRefusesOverWatchdog(t *testing.T) {
	const (
		tokens          = 30
		faultedPerToken = int64(56 << 20) // ~56 MiB of routed-expert strides per prompt token
		window          = 60.0            // seconds — the gateway's buffered first-token watchdog
	)

	unbounded := &Model{}
	if _, err := unbounded.v41PrefillLatencyCheck(tokens, faultedPerToken, window); err != nil {
		t.Fatalf("unbounded model refused prefill: %v, want nil (historical path unchanged)", err)
	}

	fast := &Model{}
	fast.v41SetPrefillFaultBandwidth(1 << 30)
	projected, err := fast.v41PrefillLatencyCheck(tokens, faultedPerToken, window)
	if err != nil {
		t.Fatalf("fast model refused a clearable prefill: %v", err)
	}
	if projected <= 0 || projected >= window {
		t.Fatalf("fast projection = %v s, want (0, %v)", projected, window)
	}

	slow := &Model{}
	slow.v41SetPrefillFaultBandwidth(4 << 20) // 4 MiB/s → 30 x 56 MiB / 4 MiB/s = 420s
	_, err = slow.v41PrefillLatencyCheck(tokens, faultedPerToken, window)
	if err == nil {
		t.Fatalf("slow model proceeded on a prefill that cannot clear the %.0fs window", window)
	}
	if !errors.Is(err, ErrV41PrefillLatency) {
		t.Fatalf("slow model error = %v, want errors.Is(err, ErrV41PrefillLatency)", err)
	}
	if !strings.Contains(err.Error(), "first-token") {
		t.Fatalf("refusal %q does not name the first-token window", err.Error())
	}

	var refusal *V41PrefillLatencyError
	if !errors.As(err, &refusal) {
		t.Fatalf("error %v is not a *V41PrefillLatencyError", err)
	}
	if refusal.ProjectedSeconds <= window {
		t.Fatalf("refusal projects %v s, must exceed the %.0fs window it refused on",
			refusal.ProjectedSeconds, window)
	}
	if refusal.WindowSeconds != window {
		t.Fatalf("refusal window = %v, want %v", refusal.WindowSeconds, window)
	}
}

func TestV41PrefillLatencyGateBoundaryIsInclusive(t *testing.T) {
	const (
		tokens          = 30
		faultedPerToken = int64(30 << 20)
		window          = 60.0
	)
	onBoundary := &Model{}
	onBoundary.v41SetPrefillFaultBandwidth(15 << 20) // 900 MiB / 15 MiB/s = 60s exactly
	if _, err := onBoundary.v41PrefillLatencyCheck(tokens, faultedPerToken, window); err != nil {
		t.Fatalf("projection exactly on the window was refused: %v, want nil (boundary inclusive)", err)
	}

	overBoundary := &Model{}
	overBoundary.v41SetPrefillFaultBandwidth((15 << 20) - 1) // one B/s slower → just over
	if _, err := overBoundary.v41PrefillLatencyCheck(tokens, faultedPerToken, window); err == nil {
		t.Fatalf("projection just over the window proceeded, want the typed refusal")
	}
}

func TestV41PrefillFirstTokenAdmittedNeedsMeasurement(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K) // tier-only: every read faults
	m.v41SetPrefillFaultBandwidth(1 << 20)        // 1 MiB/s: pessimistic
	m.v41SetPrefillFirstTokenWindow(60)

	if err := m.v41PrefillFirstTokenAdmitted(30); err != nil {
		t.Fatalf("cold model refused prefill: %v, want nil (no measurement to project from)", err)
	}

	m.v41SetExpertFaultPhase(V41PhasePrefill)
	if _, err := m.forwardV41([]int{1, 3}, nil); err != nil {
		t.Fatalf("fixture prefill error = %v", err)
	}
	m.v41NoteExpertFaultToken(2)
	m.v41SetExpertFaultPhase(V41PhaseUnknown)

	got := m.V41ExpertFaultAttribution()
	if got.Prefill.FaultedBytesPerToken <= 0 {
		t.Fatalf("measured FaultedBytesPerToken = %v, want > 0 after a real prefill",
			got.Prefill.FaultedBytesPerToken)
	}

	err := m.v41PrefillFirstTokenAdmitted(1 << 20)
	if err == nil {
		t.Fatalf("measured model proceeded on a prefill that cannot clear the window")
	}
	if !errors.Is(err, ErrV41PrefillLatency) {
		t.Fatalf("wired gate error = %v, want errors.Is(err, ErrV41PrefillLatency)", err)
	}
}

func TestV41PrefillFirstTokenAdmittedDefaultInert(t *testing.T) {
	m := &Model{}
	if err := m.v41PrefillFirstTokenAdmitted(1 << 20); err != nil {
		t.Fatalf("default model refused prefill: %v, want nil", err)
	}
	m.v41SetPrefillFaultBandwidth(1 << 20)
	if err := m.v41PrefillFirstTokenAdmitted(1 << 20); err != nil {
		t.Fatalf("bandwidth-only model refused prefill: %v, want nil (no window declared)", err)
	}
}

func TestV41PrefillLatencyGateZeroVolumeIsSafe(t *testing.T) {
	m := &Model{}
	m.v41SetPrefillFaultBandwidth(1) // the most pessimistic legal bandwidth
	for _, tokens := range []int{0, 1, 30} {
		if _, err := m.v41PrefillLatencyCheck(tokens, 0, 60); err != nil {
			t.Fatalf("tokens=%d faultedPerToken=0 refused: %v, want nil", tokens, err)
		}
	}
}

func TestV41PrefillEntryPointRefusesOverWatchdog(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("tier-only admission error = %v, want nil", err)
	}
	s := &Session{M: m}

	s.Prefill([]int{1, 3})
	measured := m.V41ExpertFaultAttribution().Prefill.FaultedBytesPerToken
	if measured <= 0 {
		t.Fatalf("warmup prefill measured FaultedBytesPerToken = %v, want > 0 "+
			"(the tier-only fixture faults on every routed-expert read)", measured)
	}

	m.v41SetPrefillFaultBandwidth(1 << 20)
	m.v41SetPrefillFirstTokenWindow(60)

	defer func() {
		r := recover()
		if r == nil {
			t.Fatalf("Session.Prefill proceeded on a prompt that cannot clear the %.0fs window; "+
				"want the typed ErrV41PrefillLatency refusal", 60.0)
		}
		err, ok := r.(error)
		if !ok {
			t.Fatalf("refusal panic value = %#v (%T), want an error", r, r)
		}
		if !errors.Is(err, ErrV41PrefillLatency) {
			t.Fatalf("refusal = %v, want errors.Is(err, ErrV41PrefillLatency)", err)
		}
		if !strings.Contains(err.Error(), "first-token") {
			t.Fatalf("refusal %q does not name the first-token window", err.Error())
		}
	}()
	s.Prefill(make([]int, 1<<20)) // enough tokens to project far past 60 s at 1 MiB/s
}
