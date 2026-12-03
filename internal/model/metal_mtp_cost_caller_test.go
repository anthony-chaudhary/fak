package model

import (
	"testing"
	"time"
)

// fak-test:runtime fast est=1ms
func TestMetalMTPCoordinatorDraftDepthCostRuleE2E(t *testing.T) {
	t.Parallel()

	costs, err := NewDraftDepthCosts(draftDepthFixture(), 1.25, 1)
	if err != nil {
		t.Fatalf("NewDraftDepthCosts: %v", err)
	}
	rule, err := NewDraftDepthRule(costs, 15, nil, 2.0)
	if err != nil {
		t.Fatalf("NewDraftDepthRule: %v", err)
	}

	cfg := DefaultMetalMTPConfig()
	cfg.Adaptive = true
	cfg.costRule = rule

	coord, err := NewMetalMTPCoordinator(nil, cfg)
	if err != nil {
		t.Fatalf("NewMetalMTPCoordinator: %v", err)
	}
	defer coord.Close()

	if coord.draftDepthCostRule() != rule {
		t.Fatalf("draftDepthCostRule() = %p, want %p", coord.draftDepthCostRule(), rule)
	}
	if !coord.governor.ModeledKeep(1, 0.01) {
		t.Fatal("ModeledKeep(1, 0.01) = false, want true (row 1 always kept)")
	}
	if coord.governor.ModeledKeep(2, 0.10) {
		t.Fatal("ModeledKeep(2, 0.10) = true, want false at low confidence")
	}

	// Drive an observation through the governor and verify the modeled-cost EMA updates.
	obs := Qwen38AdaptiveStepObservation{
		ProposedTokens: 4,
		AcceptedTokens: 3,
		StepLatency:    25 * time.Millisecond,
		TargetLatency:  10 * time.Millisecond,
	}
	if _, _, err := coord.governor.ObserveStep(obs); err != nil {
		t.Fatalf("ObserveStep: %v", err)
	}
	if rule.Rate() <= 0 || rule.Tokens() <= 0 || rule.MS() <= 0 {
		t.Fatalf("rule rate/tokens/ms = (%v, %v, %v), want > 0 after ObserveStep", rule.Rate(), rule.Tokens(), rule.MS())
	}

	// Detach via setDraftDepthCostRule(nil) and verify fail-closed ModeledKeep.
	coord.setDraftDepthCostRule(nil)
	if coord.draftDepthCostRule() != nil {
		t.Fatal("draftDepthCostRule() != nil after setDraftDepthCostRule(nil)")
	}
	if coord.governor.ModeledKeep(1, 1.0) {
		t.Fatal("ModeledKeep(1, 1.0) = true after detaching rule, want fail-closed false")
	}
}
