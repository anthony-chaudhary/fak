package gateway

import (
	"bytes"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestVolumeAwareHorizon(t *testing.T) {
	base := DefaultAssumedSessionTurns // 50
	thin := headHorizonHeavyResidentFloor - 1
	heavy := headHorizonHeavyResidentFloor        // exactly at the floor counts as heavy (>=)
	inflection := base - headHorizonHeavyHeadroom // served at/below which the floor is still inert

	cases := []struct {
		name     string
		served   int
		heldPeak int64
		want     int
	}{
		{"thin shallow keeps base", 5, thin, base},
		{"thin deep never extends a token-light session", 200, thin, base},
		{"heavy shallow keeps base (floor inert while served<base-headroom)", 5, heavy, base},
		{"heavy at the inflection keeps base", inflection, heavy, base},
		{"heavy just past the inflection extends by one", inflection + 1, heavy, inflection + 1 + headHorizonHeavyHeadroom},
		{"heavy deep extends to served+headroom", 40, heavy, 40 + headHorizonHeavyHeadroom},
		{"heavy very deep extends further", 200, heavy + 1_000_000, 200 + headHorizonHeavyHeadroom},
	}
	for _, tc := range cases {
		if got := volumeAwareHorizon(base, tc.served, tc.heldPeak); got != tc.want {
			t.Errorf("%s: volumeAwareHorizon(%d,%d,%d)=%d, want %d", tc.name, base, tc.served, tc.heldPeak, got, tc.want)
		}
	}
	for served := 0; served < 600; served++ {
		if got := volumeAwareHorizon(base, served, heavy); got < base {
			t.Fatalf("heavy horizon dropped below base at served=%d: got %d (base %d)", served, got, base)
		}
	}
}

func TestHeldResidentPeakTracksPeakNotLast(t *testing.T) {
	now := time.Now()
	m := newGatewayMetrics(now)
	trace := "peak-trace"
	m.observeHarnessCoherence(trace, now, "", false, "", false, false, 90000, 0, 2000) // resident ~92k
	m.observeHarnessCoherence(trace, now, "", false, "", false, false, 1000, 0, 500)   // resident ~1.5k — must NOT demote
	if got := m.heldResidentPeakTokens(trace); got < 90000 {
		t.Fatalf("heldResidentPeak must retain the peak (>=90000), got %d", got)
	}
	if got := m.heldResidentPeakTokens("never-seen"); got != 0 {
		t.Fatalf("unknown trace peak = %d, want 0", got)
	}
	var nilM *gatewayMetrics
	if got := nilM.heldResidentPeakTokens(trace); got != 0 {
		t.Fatalf("nil metrics peak = %d, want 0", got)
	}
}

func TestHeadSessionPriorVolumeAwareHorizon(t *testing.T) {
	now := time.Now()
	newS := func(assume int) *Server { return &Server{assumeSessionTurns: assume, metrics: newGatewayMetrics(now)} }
	prime := func(s *Server, trace string, turns int, cacheRead int64) {
		for i := 0; i < turns; i++ {
			s.metrics.observeHarnessCoherence(trace, now, "", false, "", false, false, cacheRead, 0, 1000)
		}
	}

	sHeavy := newS(DefaultAssumedSessionTurns)
	prime(sHeavy, "heavy", 40, 70000) // resident ~71k >= floor, 40 turns deep
	if total, cur := sHeavy.headSessionPrior(0, "heavy"); total != 40+headHorizonHeavyHeadroom || cur != 41 {
		t.Fatalf("heavy deep prior = (%d,%d), want (%d,41)", total, cur, 40+headHorizonHeavyHeadroom)
	}

	sThin := newS(DefaultAssumedSessionTurns)
	prime(sThin, "thin", 40, 3000) // resident ~4k, below the floor
	if total, _ := sThin.headSessionPrior(0, "thin"); total != DefaultAssumedSessionTurns {
		t.Fatalf("token-light TotalTurns = %d, want base %d", total, DefaultAssumedSessionTurns)
	}

	if total, cur := sHeavy.headSessionPrior(9, "heavy"); total != 10 || cur != 1 {
		t.Fatalf("wired turnsLeft=9 must win: got (%d,%d), want (10,1)", total, cur)
	}

	sOff := newS(0)
	prime(sOff, "heavy", 40, 70000)
	if total, cur := sOff.headSessionPrior(0, "heavy"); total != 0 || cur != 0 {
		t.Fatalf("prior disabled must return (0,0), got (%d,%d)", total, cur)
	}
}

func TestVolumeAwareHorizonChangesFiringDifferential(t *testing.T) {
	now := time.Now()
	body := func() *agent.AnthropicMessagesRequest {
		req, err := agent.DecodeAnthropicMessagesRequest(headOrderedWireBody(t, 300, 2))
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		return req
	}
	drive := func(s *Server, trace string, cacheRead int64) {
		for i := 0; i < 60; i++ { // served depth 60 ⇒ CurrentTurn 61, past the base-50 horizon
			s.metrics.observeHarnessCoherence(trace, now, "", false, "", false, false, cacheRead, 0, 1000)
		}
	}
	newS := func() *Server {
		s := anthropicPassthroughServer(1200)
		s.compactAnchorHead = true
		s.assumeSessionTurns = DefaultAssumedSessionTurns // 50, default-on
		s.metrics = newGatewayMetrics(now)
		return s
	}

	sThin := newS()
	drive(sThin, "thin-deep", 3000) // resident ~4k, below the heavy floor
	reqThin := body()
	orig := append([]byte(nil), reqThin.Raw...)
	if fired, reason := sThin.compactAnthropicRawWithReason(reqThin, 0, "thin-deep"); fired || reason != agent.CompactReasonBurstUnprofitable {
		t.Fatalf("token-light deep trace must refuse burst_unprofitable, got fired=%v reason=%q", fired, reason)
	}
	if !bytes.Equal(reqThin.Raw, orig) {
		t.Fatal("a refusal must leave the body byte-identical")
	}

	sHeavy := newS()
	drive(sHeavy, "heavy-deep", 70000) // resident ~71k, at/above the heavy floor
	reqHeavy := body()
	before := len(reqHeavy.Raw)
	if fired, reason := sHeavy.compactAnthropicRawWithReason(reqHeavy, 0, "heavy-deep"); !fired || reason != "" {
		t.Fatalf("heavy deep trace must FIRE via the volume-aware horizon, got fired=%v reason=%q", fired, reason)
	}
	if len(reqHeavy.Raw) >= before {
		t.Fatalf("a fire must shrink the body, got %d (in %d)", len(reqHeavy.Raw), before)
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(reqHeavy.Raw); err != nil {
		t.Fatalf("volume-aware fired body failed to decode: %v", err)
	}
}
