package model

import (
	"math"
	"testing"
)

type v41TestClock struct {
	ticks   int64
	perTick int64
}

func (c *v41TestClock) now() int64 {
	c.ticks++
	return c.ticks * c.perTick
}

func TestV41ExpertTime(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("tier-only admission error = %v, want nil", err)
	}

	clk := &v41TestClock{perTick: 100}
	m.v41SetExpertTimeClock(clk.now)

	if got := m.V41ExpertFaultAttribution(); got != (V41ExpertFaultAttribution{}) {
		t.Fatalf("snapshot before any phase = %+v, want zero", got)
	}

	m.v41SetExpertFaultPhase(V41PhasePrefill)
	act, err := m.forwardV41([]int{1, 3}, nil)
	m.v41NoteExpertFaultToken(2)
	m.v41SetExpertFaultPhase(V41PhaseUnknown)
	if err != nil {
		t.Fatalf("tier-only prefill error = %v, want nil", err)
	}
	if len(act.Logits) != 2 {
		t.Fatalf("prefill produced %d logit rows, want 2", len(act.Logits))
	}

	p := m.V41ExpertFaultAttribution().Prefill
	if p.Faults <= 0 {
		t.Fatalf("prefill Faults = %d, want > 0", p.Faults)
	}
	if p.FaultDoorNanos != int64(p.Faults)*clk.perTick {
		t.Fatalf("prefill FaultNanos = %d for %d faults, want %d",
			p.FaultDoorNanos, p.Faults, int64(p.Faults)*clk.perTick)
	}
	if p.DequantNanos != int64(p.Faults)*clk.perTick {
		t.Fatalf("prefill DequantNanos = %d for %d dequants, want %d",
			p.DequantNanos, p.Faults, int64(p.Faults)*clk.perTick)
	}
	if want := 2 * V41RouterTopK; p.Contractions != want {
		t.Fatalf("prefill Contractions = %d, want %d (2 tokens x top-%d)",
			p.Contractions, want, V41RouterTopK)
	}
	if p.ContractionNanos != int64(p.Contractions)*clk.perTick {
		t.Fatalf("prefill ContractionNanos = %d for %d contractions, want %d",
			p.ContractionNanos, p.Contractions, int64(p.Contractions)*clk.perTick)
	}
	if p.ContractionBackend != "host" {
		t.Fatalf("prefill ContractionBackend = %q, want host (the fixture runs the scalar host arm)", p.ContractionBackend)
	}
	if p.FaultDoorNanos == p.ContractionNanos {
		t.Fatalf("FaultNanos == ContractionNanos (%d): the boundaries are not separated", p.FaultDoorNanos)
	}
	if want := float64(p.FaultDoorNanos) / float64(p.Tokens); math.Abs(p.FaultNanosPerToken-want) > 0.5 {
		t.Fatalf("prefill FaultNanosPerToken = %v, want %v", p.FaultNanosPerToken, want)
	}
	if want := float64(p.DequantNanos) / float64(p.Tokens); math.Abs(p.DequantNanosPerToken-want) > 0.5 {
		t.Fatalf("prefill DequantNanosPerToken = %v, want %v", p.DequantNanosPerToken, want)
	}
	if want := float64(p.ContractionNanos) / float64(p.Tokens); math.Abs(p.ContractionNanosPerToken-want) > 0.5 {
		t.Fatalf("prefill ContractionNanosPerToken = %v, want %v", p.ContractionNanosPerToken, want)
	}

	m.v41SetExpertFaultPhase(V41PhaseDecode)
	act2, err := m.forwardV41([]int{5}, nil)
	m.v41NoteExpertFaultToken(1)
	m.v41SetExpertFaultPhase(V41PhaseUnknown)
	if err != nil {
		t.Fatalf("tier-only decode error = %v, want nil", err)
	}
	if len(act2.Logits) != 1 {
		t.Fatalf("decode produced %d logit rows, want 1", len(act2.Logits))
	}
	got := m.V41ExpertFaultAttribution()
	d := got.Decode
	if d.Tokens != 1 || d.Faults <= 0 || d.Contractions != V41RouterTopK {
		t.Fatalf("decode ledger Tokens=%d Faults=%d Contractions=%d, want 1 with Faults>0 and Contractions=top-%d",
			d.Tokens, d.Faults, d.Contractions, V41RouterTopK)
	}
	if d.FaultDoorNanos <= 0 || d.DequantNanos <= 0 || d.ContractionNanos <= 0 {
		t.Fatalf("decode durations must all be > 0: %+v", d)
	}
	if got.Prefill != p {
		t.Fatalf("prefill ledger changed by the decode step: %+v, want %+v", got.Prefill, p)
	}
}

func TestV41ExpertTimeBackendIdentity(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	clk := &v41TestClock{perTick: 1}
	m.v41SetExpertTimeClock(clk.now)

	m.v41SetExpertFaultPhase(V41PhaseDecode)
	m.v41NoteExpertContraction()
	m.v41SetExpertFaultPhase(V41PhaseUnknown)
	if got := m.V41ExpertFaultAttribution().Decode.ContractionBackend; got != "host" {
		t.Fatalf("default ContractionBackend = %q, want host", got)
	}

	m.v41SetContractionBackend("vulkan")
	m.v41SetExpertFaultPhase(V41PhaseDecode)
	m.v41NoteExpertContraction()
	m.v41SetExpertFaultPhase(V41PhaseUnknown)
	if got := m.V41ExpertFaultAttribution().Decode.ContractionBackend; got != "vulkan" {
		t.Fatalf("selected ContractionBackend = %q, want vulkan", got)
	}
}

func TestV41ExpertTimeResetSemantics(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	m.v41NoteExpertFaultDoorNanos(11)
	m.v41NoteExpertDequantNanos(13)
	m.v41NoteExpertContraction()
	if got := m.V41ExpertFaultAttribution(); got != (V41ExpertFaultAttribution{}) {
		t.Fatalf("unscoped timed notes = %+v, want zero", got)
	}
	m.v41SetExpertFaultPhase(V41PhasePrefill)
	got := m.V41ExpertFaultAttribution().Prefill
	m.v41SetExpertFaultPhase(V41PhaseUnknown)
	if got.FaultDoorNanos != 0 || got.DequantNanos != 0 || got.ContractionNanos != 0 {
		t.Fatalf("empty live phase durations = %+v, want zero", got)
	}
	if math.IsNaN(got.FaultNanosPerToken) || math.IsNaN(got.ContractionNanosPerToken) {
		t.Fatalf("empty live phase reports NaN rates: %+v, want zero", got)
	}
}
