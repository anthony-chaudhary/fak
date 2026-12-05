package model

import (
	"math"
	"testing"
)

func v41PrefillAttributionModel(t *testing.T) *Model {
	t.Helper()
	m, _ := v41TierOnlyBudgetModel(t, 0)
	return m
}

func TestV41PrefillCacheHitsCountAsResidentHits(t *testing.T) {
	m := v41PrefillAttributionModel(t)
	const tokens = 8

	m.v41SetExpertFaultPhase(V41PhasePrefill)
	ids := make([]int, tokens)
	for i := range ids {
		ids[i] = 1
	}
	if _, err := m.forwardV41(ids, nil); err != nil {
		t.Fatalf("%d-token prefill: %v", tokens, err)
	}
	m.v41SetExpertFaultPhase(V41PhaseUnknown)

	att := m.V41ExpertFaultAttribution().Prefill
	if att.Faults == 0 {
		t.Fatal("fixture faulted no routed projections; the attribution under test would be vacuous")
	}

	if got := m.expertCheckpoint.Stats().Reads; att.Faults != got {
		t.Fatalf("ledger faults %d != tier reads %d: a contracted routed-expert read was not counted",
			att.Faults, got)
	}
	if f := att.ResidentHitFraction; math.IsNaN(f) {
		t.Fatal("resident hit fraction is NaN for a fully faulted prefill")
	}
	if want := float64(att.ResidentHits) / float64(att.ResidentHits+att.Faults); math.Abs(att.ResidentHitFraction-want) > 1e-9 {
		t.Fatalf("resident hit fraction %v != residentHits/(residentHits+faults) = %v", att.ResidentHitFraction, want)
	}
}

func TestV41PrefillCacheMissStillCountsAsFault(t *testing.T) {
	m := v41PrefillAttributionModel(t)

	m.v41SetExpertFaultPhase(V41PhasePrefill)
	if _, err := m.forwardV41([]int{1}, nil); err != nil {
		t.Fatalf("1-token prefill: %v", err)
	}
	m.v41SetExpertFaultPhase(V41PhaseUnknown)

	att := m.V41ExpertFaultAttribution().Prefill
	if att.Faults != V41RouterTopK*3 {
		t.Fatalf("1-token prefill recorded %d faults, want %d (one position's distinct set)",
			att.Faults, V41RouterTopK*3)
	}
	if att.ResidentHits != 0 {
		t.Fatalf("a single-position prefill recorded %d resident hits; a first read cannot be a cache hit",
			att.ResidentHits)
	}
}
