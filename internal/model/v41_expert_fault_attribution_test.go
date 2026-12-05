package model

import (
	"math"
	"testing"
)

const (
	v41TierFaultPerProjectionFaulted = int64(v41TierWidth * (v41TierWidth / qkK) * q4kBlockBytes)
	v41TierFaultPerProjectionDequant = int64(v41TierWidth * v41TierWidth * 4)
)

func TestV41ExpertFaultAttributionPhaseSplit(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("tier-only admission error = %v, want nil", err)
	}

	if got := m.V41ExpertFaultAttribution(); got != (V41ExpertFaultAttribution{}) {
		t.Fatalf("snapshot before any phase = %+v, want the zero attribution", got)
	}

	m.v41SetExpertFaultPhase(V41PhasePrefill)
	act, err := m.forwardV41([]int{1, 3}, nil)
	m.v41NoteExpertFaultToken(2)
	m.v41SetExpertFaultPhase(V41PhaseUnknown)
	if err != nil {
		t.Fatalf("tier-only routed-expert prefill error = %v, want nil", err)
	}
	if len(act.Logits) != 2 {
		t.Fatalf("prefill produced %d logit rows, want 2", len(act.Logits))
	}
	for r, row := range act.Logits {
		for i, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("logits[%d][%d] = %v, want finite", r, i, v)
			}
		}
	}

	got := m.V41ExpertFaultAttribution()
	p := got.Prefill
	if p.Tokens != 2 {
		t.Fatalf("prefill Tokens = %d, want 2", p.Tokens)
	}
	if p.Faults <= 0 {
		t.Fatalf("prefill Faults = %d, want > 0 (every routed-expert read is a tier fault on this fixture)", p.Faults)
	}
	if p.ResidentHits != 0 {
		t.Fatalf("prefill ResidentHits = %d, want 0: the fixture has NO resident routed experts", p.ResidentHits)
	}
	if f := p.ResidentHitFraction; f != 0 {
		t.Fatalf("prefill ResidentHitFraction = %v, want 0 (all expert reads are tier faults)", f)
	}
	if p.DequantBytes != int64(p.Faults)*v41TierFaultPerProjectionDequant {
		t.Fatalf("prefill DequantBytes = %d for %d faults, want %d (per-fault f32 = %d)",
			p.DequantBytes, p.Faults, int64(p.Faults)*v41TierFaultPerProjectionDequant, v41TierFaultPerProjectionDequant)
	}
	if p.FaultedBytes != int64(p.Faults)*v41TierFaultPerProjectionFaulted {
		t.Fatalf("prefill FaultedBytes = %d for %d faults, want %d (per-fault stride = %d)",
			p.FaultedBytes, p.Faults, int64(p.Faults)*v41TierFaultPerProjectionFaulted, v41TierFaultPerProjectionFaulted)
	}
	if want := float64(p.Faults) / float64(p.Tokens); math.Abs(p.FaultsPerToken-want) > 1e-9 {
		t.Fatalf("prefill FaultsPerToken = %v, want %v", p.FaultsPerToken, want)
	}
	if want := 2 * V41RouterTopK * 3; p.Faults != want {
		t.Fatalf("prefill Faults = %d, want %d (2 tokens x top-%d experts x 3 projections)",
			p.Faults, want, V41RouterTopK)
	}

	if d := got.Decode; d.Tokens != 0 || d.Faults != 0 || d.FaultedBytes != 0 || d.DequantBytes != 0 || d.ResidentHits != 0 {
		t.Fatalf("decode ledger after prefill-only run = %+v, want all zero", d)
	}

	m.v41SetExpertFaultPhase(V41PhaseDecode)
	act2, err := m.forwardV41([]int{5}, nil)
	m.v41NoteExpertFaultToken(1)
	m.v41SetExpertFaultPhase(V41PhaseUnknown)
	if err != nil {
		t.Fatalf("tier-only routed-expert decode error = %v, want nil", err)
	}
	if len(act2.Logits) != 1 {
		t.Fatalf("decode produced %d logit rows, want 1", len(act2.Logits))
	}
	got = m.V41ExpertFaultAttribution()
	d := got.Decode
	if d.Tokens != 1 || d.Faults <= 0 {
		t.Fatalf("decode ledger Tokens=%d Faults=%d, want Tokens=1 with Faults>0: the decode step's faults must land in the decode ledger, not prefill", d.Tokens, d.Faults)
	}
	if d.FaultedBytes != int64(d.Faults)*v41TierFaultPerProjectionFaulted ||
		d.DequantBytes != int64(d.Faults)*v41TierFaultPerProjectionDequant {
		t.Fatalf("decode byte attribution inconsistent: FaultedBytes=%d DequantBytes=%d for %d faults",
			d.FaultedBytes, d.DequantBytes, d.Faults)
	}
	if want := float64(d.Faults); math.Abs(d.FaultsPerToken-want) > 1e-9 {
		t.Fatalf("decode FaultsPerToken = %v, want %v (1 token)", d.FaultsPerToken, want)
	}
	if p2 := got.Prefill; p2 != p {
		t.Fatalf("prefill ledger changed by the decode step: %+v, want %+v", p2, p)
	}
}

func TestV41ExpertFaultAttributionSessionScoping(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("tier-only admission error = %v, want nil", err)
	}
	s := &Session{M: m}
	s.Prefill([]int{1, 3})
	s.Prefill([]int{2, 5, 6})
	s.Step(4)

	got := m.V41ExpertFaultAttribution()
	if got.Decode.Tokens != 1 || got.Decode.Faults <= 0 {
		t.Fatalf("after Session.Step the decode ledger = %+v, want Tokens=1 with Faults>0", got.Decode)
	}
	if got.Prefill.Tokens != 5 {
		t.Fatalf("after Session.Prefill the prefill Tokens = %d, want 5 (2 + 3 ids)", got.Prefill.Tokens)
	}
	if got.Prefill.Faults <= 0 {
		t.Fatalf("after Session.Prefill the prefill Faults = %d, want > 0", got.Prefill.Faults)
	}
}

func TestV41ExpertFaultAttributionResidentHit(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	m.v41SetExpertFaultPhase(V41PhaseDecode)
	m.v41NoteExpertResidentHit()
	m.v41NoteExpertResidentHit()
	m.v41NoteExpertTierFault(7, 16)
	m.v41NoteExpertFaultToken(2)
	m.v41SetExpertFaultPhase(V41PhaseUnknown)

	got := m.V41ExpertFaultAttribution().Decode
	if got.ResidentHits != 2 || got.Faults != 1 {
		t.Fatalf("decode ResidentHits=%d Faults=%d, want 2/1", got.ResidentHits, got.Faults)
	}
	if want := 2.0 / 3.0; math.Abs(got.ResidentHitFraction-want) > 1e-9 {
		t.Fatalf("decode ResidentHitFraction = %v, want %v", got.ResidentHitFraction, want)
	}
	if got.FaultedBytes != 7 || got.DequantBytes != 16 {
		t.Fatalf("decode FaultedBytes=%d DequantBytes=%d, want 7/16", got.FaultedBytes, got.DequantBytes)
	}
}

func TestV41ExpertFaultAttributionInertDefault(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	m.v41NoteExpertTierFault(123, 456)
	m.v41NoteExpertResidentHit()
	m.v41NoteExpertFaultToken(9)
	var nilModel *Model
	nilModel.v41NoteExpertTierFault(1, 1)
	nilModel.v41NoteExpertResidentHit()
	nilModel.v41NoteExpertFaultToken(1)
	nilModel.v41SetExpertFaultPhase(V41PhasePrefill)
	if got := nilModel.V41ExpertFaultAttribution(); got != (V41ExpertFaultAttribution{}) {
		t.Fatalf("nil model snapshot = %+v, want zero", got)
	}
	if got := m.V41ExpertFaultAttribution(); got != (V41ExpertFaultAttribution{}) {
		t.Fatalf("unscoped notes on a phase-less model = %+v, want zero (the notes must not fabricate a denominator)", got)
	}
	m.v41SetExpertFaultPhase(V41PhasePrefill)
	m.v41SetExpertFaultPhase(V41PhaseUnknown)
	m.v41NoteExpertTierFault(123, 456)
	if got := m.V41ExpertFaultAttribution(); got != (V41ExpertFaultAttribution{}) {
		t.Fatalf("notes after a cleared phase = %+v, want zero", got)
	}
	m.v41SetExpertFaultPhase(V41PhaseDecode)
	got := m.V41ExpertFaultAttribution().Decode
	m.v41SetExpertFaultPhase(V41PhaseUnknown)
	if math.IsNaN(got.FaultsPerToken) || math.IsNaN(got.ResidentHitFraction) {
		t.Fatalf("empty live phase reports NaN rates: %+v, want zeros", got)
	}
}

func TestV41ExpertFaultAttributionFaultedRawBytes(t *testing.T) {
	detached := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	detached.expertCheckpoint = nil
	if err := detached.v41ForwardAdmitted(); err == nil {
		t.Fatal("admission admitted a tier-only model after the tier was detached; want a named refusal")
	}
	if got := detached.V41ExpertFaultAttribution(); got != (V41ExpertFaultAttribution{}) {
		t.Fatalf("detached-tier attribution = %+v, want zero", got)
	}
	if b := faultedRawBytes(expertWeight{}); b != 0 {
		t.Fatalf("faultedRawBytes(expertWeight{}) = %d, want 0", b)
	}
	if b := faultedRawBytes(expertWeight{q4: &q4kTensor{raw: []byte("0123")}}); b != 4 {
		t.Fatalf("faultedRawBytes(q4) = %d, want 4", b)
	}
	if b := faultedRawBytes(expertWeight{kq: &kQuantTensor{raw: []byte("01")}}); b != 2 {
		t.Fatalf("faultedRawBytes(kq) = %d, want 2", b)
	}
}
