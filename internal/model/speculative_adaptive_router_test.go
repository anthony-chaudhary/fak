package model

import (
	"context"
	"testing"
	"time"
)

func TestAdaptiveSpecControllerGatesKByConcurrencyAndAcceptance(t *testing.T) {
	cfg := DefaultAdaptiveSpecConfig()
	cfg.MaxK = 8
	cfg.MaxConcurrencyForSpec = 8
	cfg.EWMAAlpha = 0.5
	cfg.InitialSurvival = 0.85
	cfg.BaseVerifyCost = 0.25
	cfg.ConcurrencyCostSlope = 0.08
	cfg.DisableHysteresisRounds = 2
	cfg.ProbeIntervalRounds = 3
	cfg.ProbeK = 2

	ctrl := NewAdaptiveSpecController(cfg)

	kLow := ctrl.RecommendedK(1)
	kMid := ctrl.RecommendedK(4)
	kHigh := ctrl.RecommendedK(8)
	if kLow <= kMid {
		t.Fatalf("expected K(1)=%d > K(4)=%d", kLow, kMid)
	}
	if kHigh != 0 {
		t.Fatalf("expected compute-bound gate K(8)=0, got %d", kHigh)
	}
	if ctrl.RecommendedK(16) != 0 {
		t.Fatalf("expected K(16)=0, got %d", ctrl.RecommendedK(16))
	}

	for i := 0; i < 6; i++ {
		ctrl.RecordOutcome(8, 2)
	}
	kTrunc := ctrl.RecommendedK(1)
	if kTrunc >= kLow || kTrunc < 1 || kTrunc > 3 {
		t.Fatalf("expected survival curve truncation to shrink K from %d into [1,3], got %d (curve=%v)", kLow, kTrunc, ctrl.SurvivalCurve())
	}

	for i := 0; i < 8; i++ {
		ctrl.RecordOutcome(4, 0)
	}
	if !ctrl.InFallback() {
		t.Fatalf("expected controller to enter fallback after sustained 0 acceptance (curve=%v)", ctrl.SurvivalCurve())
	}
	if got := ctrl.RecommendedK(1); got != 0 {
		t.Fatalf("fallback round 1: got K=%d, want 0", got)
	}
	if got := ctrl.RecommendedK(1); got != 0 {
		t.Fatalf("fallback round 2: got K=%d, want 0", got)
	}
	probeK := ctrl.RecommendedK(1)
	if probeK != cfg.ProbeK {
		t.Fatalf("fallback round 3 periodic probe: got K=%d, want %d", probeK, cfg.ProbeK)
	}
	if ctrl.ProbeCount() != 1 {
		t.Fatalf("ProbeCount() = %d, want 1", ctrl.ProbeCount())
	}

	for i := 0; i < 4; i++ {
		ctrl.RecordOutcome(2, 2)
	}
	if ctrl.InFallback() {
		t.Fatalf("expected controller to recover out of fallback after accepted probe rounds (curve=%v)", ctrl.SurvivalCurve())
	}
	if recovered := ctrl.RecommendedK(1); recovered <= 0 {
		t.Fatalf("expected recovered K > 0, got %d", recovered)
	}
}

func TestMultiStrategyDrafterSwitchesBetweenLookupMTPAndNone(t *testing.T) {
	inflight := 1
	suffix := NewOnlineSuffixDrafter(DefaultOnlineSuffixConfig())
	neural := NewMTPProposalGeneratorWithFn(func(_ context.Context, _ []int, maxDraft int) ([]int, error) {
		out := make([]int, maxDraft)
		for i := range out {
			out[i] = 700 + i
		}
		return out, nil
	})

	ctrlCfg := DefaultAdaptiveSpecConfig()
	ctrlCfg.MaxK = 6
	ctrlCfg.MaxConcurrencyForSpec = 8
	ctrl := NewAdaptiveSpecController(ctrlCfg)

	multiCfg := DefaultMultiStrategyConfig()
	multiCfg.SuffixScoreThreshold = 1.2
	multiCfg.SwitchHysteresisMargin = 0.15
	multiCfg.MaxDraft = 6
	multiCfg.InflightFn = func() int { return inflight }

	drafter := NewMultiStrategyDrafter(suffix, neural, ctrl, multiCfg)
	scope := SuffixScope{TenantID: "t1", SessionID: "s1"}
	ctx := WithSuffixScope(context.Background(), scope)

	propMTP, err := drafter.Propose(ctx, []int{10, 11, 12, 13}, 6)
	if err != nil {
		t.Fatalf("MTP round Propose error: %v", err)
	}
	if drafter.ActiveStrategy() != SpecStrategyMTP {
		t.Fatalf("cold suffix should route to mtp, got %q", drafter.ActiveStrategy())
	}
	if propMTP.Metadata["strategy"] != string(SpecStrategyMTP) {
		t.Fatalf("metadata strategy = %v, want mtp", propMTP.Metadata["strategy"])
	}
	if len(propMTP.Tokens) == 0 || propMTP.Tokens[0] != 700 {
		t.Fatalf("unexpected mtp tokens: %v", propMTP.Tokens)
	}

	drafter.Ingest(scope, []int{10, 11, 12, 13, 20, 21, 22, 23, 24, 25})
	propSuffix, err := drafter.Propose(ctx, []int{10, 11, 12, 13}, 6)
	if err != nil {
		t.Fatalf("suffix round Propose error: %v", err)
	}
	if drafter.ActiveStrategy() != SpecStrategySuffix {
		t.Fatalf("high-score suffix match should route to suffix, got %q (meta=%v)", drafter.ActiveStrategy(), propSuffix.Metadata)
	}
	if len(propSuffix.Tokens) == 0 || propSuffix.Tokens[0] != 20 {
		t.Fatalf("unexpected suffix tokens: %v", propSuffix.Tokens)
	}

	drafter.RecordRound(SpecStrategySuffix, 4, 1, 10*time.Millisecond)
	drafter.RecordRound(SpecStrategyMTP, 4, 4, 2*time.Millisecond)
	propFastMTP, err := drafter.Propose(ctx, []int{10, 11, 12, 13}, 6)
	if err != nil {
		t.Fatalf("rate-switched MTP Propose error: %v", err)
	}
	if drafter.ActiveStrategy() != SpecStrategyMTP {
		t.Fatalf("expected switch to mtp when mtp tok/ms exceeds suffix by > margin, got %q", drafter.ActiveStrategy())
	}
	if propFastMTP.Metadata["strategy"] != string(SpecStrategyMTP) {
		t.Fatalf("metadata strategy = %v, want mtp", propFastMTP.Metadata["strategy"])
	}

	inflight = 8
	propNone, err := drafter.Propose(ctx, []int{10, 11, 12, 13}, 6)
	if err != nil {
		t.Fatalf("high-concurrency Propose error: %v", err)
	}
	if drafter.ActiveStrategy() != SpecStrategyNone {
		t.Fatalf("high concurrency should gate to none, got %q", drafter.ActiveStrategy())
	}
	if len(propNone.Tokens) != 0 {
		t.Fatalf("expected 0 tokens under none strategy, got %v", propNone.Tokens)
	}
	if propNone.Metadata["strategy"] != string(SpecStrategyNone) {
		t.Fatalf("metadata strategy = %v, want none", propNone.Metadata["strategy"])
	}

	tel := drafter.Telemetry()
	if tel.RoundsByStrategy[SpecStrategyMTP] < 2 || tel.RoundsByStrategy[SpecStrategySuffix] < 1 || tel.RoundsByStrategy[SpecStrategyNone] < 1 {
		t.Fatalf("telemetry rounds incomplete: %+v", tel)
	}
	if tel.StrategySwitches < 3 {
		t.Fatalf("expected >= 3 strategy switches, got %d", tel.StrategySwitches)
	}
}
