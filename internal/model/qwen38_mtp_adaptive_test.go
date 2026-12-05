package model

import (
	"context"
	"math"
	"reflect"
	"testing"
	"time"
)

// fak-test:runtime fast est=10ms lane=default
func TestQwen38MTP_Adaptive_RejectInvalidFeedbackWithoutMutation(t *testing.T) {
	state := func(g *Qwen38MTPAdaptiveDepthGovernor) []any {
		return []any{g.Receipt(), g.initialized, g.emaAcceptanceRate, g.emaSpeedup, g.emaStepLatency,
			g.highStreak, g.lowStreak, g.stepsInTargetOnly, g.isProbing, g.sumSpeedup, g.sumAcceptanceRate}
	}
	for _, field := range []string{"alpha", "high", "low", "target", "acceptance"} {
		for _, invalid := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
			cfg := DefaultQwen38AdaptiveConfig()
			switch field {
			case "alpha":
				cfg.AlphaEMA = invalid
			case "high":
				cfg.SpeedupThresholdHigh = invalid
			case "low":
				cfg.SpeedupThresholdLow = invalid
			case "target":
				cfg.TargetOnlyThreshold = invalid
			case "acceptance":
				cfg.MinAcceptanceRate = invalid
			}
			if _, err := NewQwen38MTPAdaptiveDepthGovernor(cfg); err == nil {
				t.Errorf("accepted non-finite %s=%v", field, invalid)
			}
		}
	}
	for _, invalid := range []float64{-0.01, 1.01} {
		cfg := DefaultQwen38AdaptiveConfig()
		cfg.MinAcceptanceRate = invalid
		if _, err := NewQwen38MTPAdaptiveDepthGovernor(cfg); err == nil {
			t.Errorf("accepted acceptance threshold %v", invalid)
		}
	}
	for _, endpoint := range []float64{0, 1} {
		cfg := DefaultQwen38AdaptiveConfig()
		cfg.MinAcceptanceRate = endpoint
		if _, err := NewQwen38MTPAdaptiveDepthGovernor(cfg); err != nil {
			t.Fatalf("valid acceptance endpoint %v: %v", endpoint, err)
		}
	}
	for name, invalid := range map[string]Qwen38AdaptiveStepObservation{
		"negative proposed": {ProposedTokens: -1},
		"negative accepted": {ProposedTokens: 1, AcceptedTokens: -1},
		"excess accepted":   {ProposedTokens: 1, AcceptedTokens: 2},
		"negative step":     {StepLatency: -time.Nanosecond},
		"negative target":   {TargetLatency: -time.Nanosecond},
		"negative speedup":  {Speedup: -1},
		"nan speedup":       {Speedup: math.NaN()},
		"infinite speedup":  {Speedup: math.Inf(1)},
		"negative infinity": {Speedup: math.Inf(-1)},
		"overflow rows":     {ProposedTokens: int(^uint(0) >> 1), Speedup: 1},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := DefaultQwen38AdaptiveConfig()
			gov, err := NewQwen38MTPAdaptiveDepthGovernor(cfg)
			if err != nil {
				t.Fatal(err)
			}
			costs, err := NewDraftDepthCosts([]float64{0, 1, 2, 3, 4}, 1, 4)
			if err != nil {
				t.Fatal(err)
			}
			rule, err := NewDraftDepthRule(costs, 3, nil, 2)
			if err != nil {
				t.Fatal(err)
			}
			gov.SetCostRule(rule)
			valid := Qwen38AdaptiveStepObservation{ProposedTokens: 2, AcceptedTokens: 2, Speedup: 1.5}
			if _, _, err := gov.ObserveStep(valid); err != nil {
				t.Fatal(err)
			}
			before := gov.Receipt()
			beforeState, beforeTokens, beforeMS := state(gov), rule.Tokens(), rule.MS()
			next, _, err := gov.ObserveStep(invalid)
			if err == nil {
				t.Fatal("malformed observation was accepted")
			}
			if next != before.FinalDepth || !reflect.DeepEqual(state(gov), beforeState) || rule.Tokens() != beforeTokens || rule.MS() != beforeMS {
				t.Fatal("refused observation changed governor state")
			}
			if _, _, err := gov.ObserveStep(valid); err != nil || gov.highStreak != 2 || gov.CurrentDepth() != cfg.ColdStartDepth {
				t.Fatalf("valid follow-up changed by refusal: %v", err)
			}
		})
	}
	gov, _ := NewQwen38MTPAdaptiveDepthGovernor(DefaultQwen38AdaptiveConfig())
	large := Qwen38AdaptiveStepObservation{Speedup: math.MaxFloat64}
	if _, _, err := gov.ObserveStep(large); err != nil {
		t.Fatal(err)
	}
	before := gov.Receipt()
	if _, _, err := gov.ObserveStep(large); err == nil || !reflect.DeepEqual(before, gov.Receipt()) {
		t.Fatal("finite observation overflowed or changed the cumulative receipt")
	}
	for _, probe := range []bool{false, true} {
		cfg := DefaultQwen38AdaptiveConfig()
		cfg.ProbeInterval = 1
		g, _ := NewQwen38MTPAdaptiveDepthGovernor(cfg)
		_, _, _ = g.ObserveStep(Qwen38AdaptiveStepObservation{Speedup: 0.5})
		if probe {
			_, _, _ = g.ObserveStep(Qwen38AdaptiveStepObservation{Speedup: 1})
		}
		before := state(g)
		if _, _, err := g.ObserveStep(Qwen38AdaptiveStepObservation{Speedup: math.NaN()}); err == nil || !reflect.DeepEqual(before, state(g)) {
			t.Fatalf("invalid feedback advanced target-only/probe state (probe=%v)", probe)
		}
	}
	for _, observation := range []Qwen38AdaptiveStepObservation{
		{}, {StepLatency: time.Second}, {TargetLatency: time.Second},
		{ProposedTokens: 2, AcceptedTokens: 1, StepLatency: 2 * time.Second, TargetLatency: time.Second},
		{ProposedTokens: 5, AcceptedTokens: 5, Speedup: 1.1},
		{StepLatency: time.Second, TargetLatency: time.Hour, Speedup: 1.1},
	} {
		g, _ := NewQwen38MTPAdaptiveDepthGovernor(DefaultQwen38AdaptiveConfig())
		_, record, err := g.ObserveStep(observation)
		if err != nil || record.Speedup != observation.ComputeSpeedup() {
			t.Fatalf("valid zero/analytic/override behavior changed: %+v, %v", observation, err)
		}
	}
}

func TestQwen38MTP_Adaptive_ColdStartConvergence(t *testing.T) {
	cfg := DefaultQwen38AdaptiveConfig()
	cfg.ColdStartDepth = 2
	cfg.MaxDepth = 4

	gov, err := NewQwen38MTPAdaptiveDepthGovernor(cfg)
	if err != nil {
		t.Fatalf("failed to create governor: %v", err)
	}

	if gov.CurrentDepth() != 2 {
		t.Fatalf("initial depth = %d, want cold start depth 2", gov.CurrentDepth())
	}
	if gov.DowngradeReason() != Qwen38MTPEligible {
		t.Fatalf("initial downgrade reason = %q, want eligible", gov.DowngradeReason())
	}

	step1 := Qwen38AdaptiveStepObservation{
		ProposedTokens: 2,
		AcceptedTokens: 1,
		StepLatency:    100 * time.Millisecond,
		TargetLatency:  60 * time.Millisecond,
		Speedup:        1.12, // within deadband
	}

	nextDepth, rec, err := gov.ObserveStep(step1)
	if err != nil {
		t.Fatalf("observe step error: %v", err)
	}

	if nextDepth != 2 {
		t.Fatalf("next depth = %d, want 2 (held in deadband)", nextDepth)
	}
	if rec.EMA_Speedup != 1.12 {
		t.Fatalf("first EMA speedup = %g, want 1.12", rec.EMA_Speedup)
	}
	if rec.EMA_AcceptanceRate != 0.5 {
		t.Fatalf("first EMA acceptance rate = %g, want 0.5", rec.EMA_AcceptanceRate)
	}
	if rec.NetNegative {
		t.Fatalf("rec.NetNegative is true for speedup 1.12")
	}
}

func TestQwen38MTP_Adaptive_HighAcceptanceRampUp(t *testing.T) {
	cfg := DefaultQwen38AdaptiveConfig()
	cfg.ColdStartDepth = 2
	cfg.MaxDepth = 4
	cfg.HysteresisSteps = 3
	cfg.SpeedupThresholdHigh = 1.20

	gov, err := NewQwen38MTPAdaptiveDepthGovernor(cfg)
	if err != nil {
		t.Fatalf("failed to create governor: %v", err)
	}

	highStep := Qwen38AdaptiveStepObservation{
		ProposedTokens: 2,
		AcceptedTokens: 2,
		Speedup:        1.45,
	}

	for s := 1; s <= 2; s++ {
		d, rec, err := gov.ObserveStep(highStep)
		if err != nil {
			t.Fatalf("step %d error: %v", s, err)
		}
		if d != 2 {
			t.Fatalf("step %d depth = %d, want 2 (held by hysteresis)", s, d)
		}
		if rec.Action != "hold" {
			t.Fatalf("step %d action = %q, want hold", s, rec.Action)
		}
	}

	d3, rec3, err := gov.ObserveStep(highStep)
	if err != nil {
		t.Fatalf("step 3 error: %v", err)
	}
	if d3 != 3 {
		t.Fatalf("step 3 depth = %d, want 3 (ramped up)", d3)
	}
	if rec3.Action != "ramp_up" {
		t.Fatalf("step 3 action = %q, want ramp_up", rec3.Action)
	}

	highStep3 := Qwen38AdaptiveStepObservation{
		ProposedTokens: 3,
		AcceptedTokens: 3,
		Speedup:        1.60,
	}
	for s := 4; s <= 5; s++ {
		d, _, err := gov.ObserveStep(highStep3)
		if err != nil {
			t.Fatalf("step %d error: %v", s, err)
		}
		if d != 3 {
			t.Fatalf("step %d depth = %d, want 3", s, d)
		}
	}

	d6, rec6, err := gov.ObserveStep(highStep3)
	if err != nil {
		t.Fatalf("step 6 error: %v", err)
	}
	if d6 != 4 {
		t.Fatalf("step 6 depth = %d, want 4", d6)
	}
	if rec6.Action != "ramp_up" {
		t.Fatalf("step 6 action = %q, want ramp_up", rec6.Action)
	}

	highStep4 := Qwen38AdaptiveStepObservation{
		ProposedTokens: 4,
		AcceptedTokens: 4,
		Speedup:        1.70,
	}
	d7, rec7, err := gov.ObserveStep(highStep4)
	if err != nil {
		t.Fatalf("step 7 error: %v", err)
	}
	if d7 != 4 {
		t.Fatalf("step 7 depth = %d, want 4 (capped at max)", d7)
	}
	if rec7.Reason != "at_max_depth" {
		t.Fatalf("step 7 reason = %q, want at_max_depth", rec7.Reason)
	}
}

func TestQwen38MTP_Adaptive_TargetOnlyEscape_And_Probe(t *testing.T) {
	cfg := DefaultQwen38AdaptiveConfig()
	cfg.ColdStartDepth = 2
	cfg.ProbeInterval = 5
	cfg.TargetOnlyThreshold = 1.00

	gov, err := NewQwen38MTPAdaptiveDepthGovernor(cfg)
	if err != nil {
		t.Fatalf("failed to create governor: %v", err)
	}

	_, _, err = gov.ObserveStep(Qwen38AdaptiveStepObservation{
		ProposedTokens: 2,
		AcceptedTokens: 1,
		Speedup:        1.10,
	})
	if err != nil {
		t.Fatalf("step 1 error: %v", err)
	}

	regressedStep := Qwen38AdaptiveStepObservation{
		ProposedTokens: 2,
		AcceptedTokens: 0,
		StepLatency:    140 * time.Millisecond,
		TargetLatency:  50 * time.Millisecond,
		Speedup:        0.72,
	}

	d2, rec2, err := gov.ObserveStep(regressedStep)
	if err != nil {
		t.Fatalf("step 2 error: %v", err)
	}

	if d2 != 0 {
		t.Fatalf("step 2 depth = %d, want 0 (target-only escape)", d2)
	}
	if rec2.Action != "escape" {
		t.Fatalf("step 2 action = %q, want escape", rec2.Action)
	}
	if !rec2.NetNegative {
		t.Fatalf("rec2.NetNegative = false, want true for speedup 0.72")
	}
	if gov.DowngradeReason() != Qwen38MTPNetLatencyRegressed {
		t.Fatalf("downgrade reason = %q, want %q", gov.DowngradeReason(), Qwen38MTPNetLatencyRegressed)
	}

	targetOnlyStep := Qwen38AdaptiveStepObservation{
		ProposedTokens: 0,
		AcceptedTokens: 0,
		Speedup:        1.0, // target-only baseline
	}

	for s := 3; s <= 6; s++ {
		d, rec, err := gov.ObserveStep(targetOnlyStep)
		if err != nil {
			t.Fatalf("target-only step %d error: %v", s, err)
		}
		if d != 0 {
			t.Fatalf("step %d depth = %d, want 0 (holding in target-only)", s, d)
		}
		if rec.Action != "hold" {
			t.Fatalf("step %d action = %q, want hold", s, rec.Action)
		}
	}

	d7, rec7, err := gov.ObserveStep(targetOnlyStep)
	if err != nil {
		t.Fatalf("step 7 error: %v", err)
	}
	if d7 != 1 {
		t.Fatalf("step 7 depth = %d, want 1 (probe depth 1)", d7)
	}
	if rec7.Action != "probe" {
		t.Fatalf("step 7 action = %q, want probe", rec7.Action)
	}

	probeSuccessStep := Qwen38AdaptiveStepObservation{
		ProposedTokens: 1,
		AcceptedTokens: 1,
		Speedup:        1.25,
	}
	d8, rec8, err := gov.ObserveStep(probeSuccessStep)
	if err != nil {
		t.Fatalf("step 8 error: %v", err)
	}
	if d8 != 1 {
		t.Fatalf("step 8 depth = %d, want 1 (drafting resumed)", d8)
	}
	if rec8.Action != "resume" {
		t.Fatalf("step 8 action = %q, want resume", rec8.Action)
	}
	if gov.DowngradeReason() != Qwen38MTPEligible {
		t.Fatalf("after probe success, downgrade reason = %q, want eligible", gov.DowngradeReason())
	}
}

func TestQwen38MTP_Adaptive_HysteresisStability(t *testing.T) {
	cfg := DefaultQwen38AdaptiveConfig()
	cfg.ColdStartDepth = 2
	cfg.MaxDepth = 4
	cfg.HysteresisSteps = 3
	cfg.SpeedupThresholdHigh = 1.25
	cfg.SpeedupThresholdLow = 1.05

	gov, err := NewQwen38MTPAdaptiveDepthGovernor(cfg)
	if err != nil {
		t.Fatalf("failed to create governor: %v", err)
	}

	alternating := []Qwen38AdaptiveStepObservation{
		{ProposedTokens: 2, AcceptedTokens: 2, Speedup: 1.35}, // high streak = 1
		{ProposedTokens: 2, AcceptedTokens: 1, Speedup: 1.02}, // low streak = 1, high streak reset
		{ProposedTokens: 2, AcceptedTokens: 2, Speedup: 1.30}, // high streak = 1, low streak reset
		{ProposedTokens: 2, AcceptedTokens: 1, Speedup: 1.15}, // deadband: streaks reset
		{ProposedTokens: 2, AcceptedTokens: 2, Speedup: 1.40}, // high streak = 1
		{ProposedTokens: 2, AcceptedTokens: 2, Speedup: 1.35}, // high streak = 2
		{ProposedTokens: 2, AcceptedTokens: 1, Speedup: 1.03}, // low streak = 1, high streak reset
	}

	for i, obs := range alternating {
		d, rec, err := gov.ObserveStep(obs)
		if err != nil {
			t.Fatalf("step %d error: %v", i+1, err)
		}
		if d != 2 {
			t.Fatalf("step %d depth = %d, want 2 (hysteresis prevented premature change)", i+1, d)
		}
		if rec.Action != "hold" {
			t.Fatalf("step %d action = %q, want hold", i+1, rec.Action)
		}
	}
}

func TestQwen38MTP_Adaptive_TraceLogging(t *testing.T) {
	cfg := DefaultQwen38AdaptiveConfig()
	cfg.ColdStartDepth = 2
	cfg.ProbeInterval = 3

	gov, err := NewQwen38MTPAdaptiveDepthGovernor(cfg)
	if err != nil {
		t.Fatalf("failed to create governor: %v", err)
	}

	steps := []Qwen38AdaptiveStepObservation{
		{ProposedTokens: 2, AcceptedTokens: 2, Speedup: 1.40},
		{ProposedTokens: 2, AcceptedTokens: 0, Speedup: 0.85}, // net negative!
		{ProposedTokens: 0, AcceptedTokens: 0, Speedup: 1.00},
		{ProposedTokens: 0, AcceptedTokens: 0, Speedup: 1.00},
		{ProposedTokens: 0, AcceptedTokens: 0, Speedup: 1.00}, // triggers probe
		{ProposedTokens: 1, AcceptedTokens: 1, Speedup: 1.30}, // probe success
	}

	for _, s := range steps {
		if _, _, err := gov.ObserveStep(s); err != nil {
			t.Fatalf("observe step error: %v", err)
		}
	}

	trace := gov.Trace()
	if len(trace) != len(steps) {
		t.Fatalf("trace length = %d, want %d", len(trace), len(steps))
	}

	rec2 := trace[1]
	if !rec2.NetNegative {
		t.Fatalf("trace[1].NetNegative = false, want true for speedup 0.85")
	}
	if rec2.Speedup != 0.85 {
		t.Fatalf("trace[1].Speedup = %g, want 0.85", rec2.Speedup)
	}
	if rec2.DepthAfter != 0 {
		t.Fatalf("trace[1].DepthAfter = %d, want 0", rec2.DepthAfter)
	}

	receipt := gov.Receipt()
	if err := receipt.Validate(); err != nil {
		t.Fatalf("receipt validation failed: %v", err)
	}
	if receipt.Engine != Qwen38EngineMTP {
		t.Fatalf("receipt engine = %q, want %q", receipt.Engine, Qwen38EngineMTP)
	}
	if receipt.NetNegativeSteps != 1 {
		t.Fatalf("receipt.NetNegativeSteps = %d, want 1", receipt.NetNegativeSteps)
	}
	if receipt.TargetOnlyEscapes != 1 {
		t.Fatalf("receipt.TargetOnlyEscapes = %d, want 1", receipt.TargetOnlyEscapes)
	}
	if receipt.ProbesExecuted != 1 {
		t.Fatalf("receipt.ProbesExecuted = %d, want 1", receipt.ProbesExecuted)
	}
	if receipt.TotalSteps != len(steps) {
		t.Fatalf("receipt.TotalSteps = %d, want %d", receipt.TotalSteps, len(steps))
	}
}

func TestMetalMTPAdaptiveDepthChangesWithPressure(t *testing.T) {
	ctx := context.Background()
	m := qwen38HybridMTPEnabledSyntheticModel(t)
	prompt := []int{0, 1, 2}

	refSes := m.NewSession()
	t.Cleanup(refSes.Close)
	const maxSeq = 64
	wantTokens := refSes.Generate(prompt, maxSeq)
	if len(wantTokens) < 32 {
		t.Fatalf("expected >= 32 reference tokens, got %d", len(wantTokens))
	}

	adCfg := DefaultQwen38AdaptiveConfig()
	adCfg.ColdStartDepth = 2
	adCfg.MaxDepth = 4
	adCfg.HysteresisSteps = 3
	adCfg.ProbeInterval = 4
	adCfg.SpeedupThresholdHigh = 1.20
	adCfg.SpeedupThresholdLow = 1.05
	adCfg.TargetOnlyThreshold = 1.00

	specSes := m.NewSession()
	t.Cleanup(specSes.Close)

	coord, err := specSes.NewMetalMTPCoordinator(MetalMTPConfig{
		DraftDepth:            4,
		Adaptive:              true,
		AdaptiveConfig:        &adCfg,
		EnforceGreedyTripwire: true,
	})
	if err != nil {
		t.Fatalf("NewMetalMTPCoordinator failed: %v", err)
	}
	t.Cleanup(func() { _ = coord.Close() })

	if coord.CurrentDraftDepth() != 2 {
		t.Fatalf("initial draft depth = %d, want cold start depth 2", coord.CurrentDraftDepth())
	}
	if coord.DowngradeReason() != Qwen38MTPEligible {
		t.Fatalf("initial downgrade reason = %q, want eligible", coord.DowngradeReason())
	}
	if coord.Engine() != Qwen38EngineMTP {
		t.Fatalf("initial engine = %q, want fak-native MTP", coord.Engine())
	}

	agreeingDrafter := NewMTPProposalGeneratorWithFn(func(ctx context.Context, committed []int, maxDraft int) ([]int, error) {
		numGen := len(committed) - len(prompt)
		if numGen < 0 || numGen+maxDraft > len(wantTokens) {
			return nil, nil
		}
		toks := make([]int, maxDraft)
		copy(toks, wantTokens[numGen:numGen+maxDraft])
		return toks, nil
	})
	coord.SetDrafter(agreeingDrafter)

	boundary := specSes.Prefill(prompt)
	committed := append([]int(nil), prompt...)

	for round := 1; round <= 2; round++ {
		acc, bonus, nextLogits, rErr := coord.StepRound(ctx, committed, boundary)
		if rErr != nil {
			t.Fatalf("round %d failed: %v", round, rErr)
		}
		if len(acc) != 2 {
			t.Fatalf("round %d accepted = %d, want 2", round, len(acc))
		}
		committed = append(committed, acc...)
		committed = append(committed, bonus)
		boundary = nextLogits

		if coord.CurrentDraftDepth() != 2 {
			t.Fatalf("round %d depth = %d, want 2 (held by hysteresis streak %d/3)", round, coord.CurrentDraftDepth(), round)
		}
	}

	acc, bonus, nextLogits, rErr := coord.StepRound(ctx, committed, boundary)
	if rErr != nil {
		t.Fatalf("round 3 failed: %v", rErr)
	}
	if len(acc) != 2 {
		t.Fatalf("round 3 accepted = %d, want 2", len(acc))
	}
	committed = append(committed, acc...)
	committed = append(committed, bonus)
	boundary = nextLogits

	if coord.CurrentDraftDepth() != 3 {
		t.Fatalf("round 3 depth = %d, want 3 (ramped after 3 high streak steps)", coord.CurrentDraftDepth())
	}

	for round := 4; round <= 5; round++ {
		acc, bonus, nextLogits, rErr := coord.StepRound(ctx, committed, boundary)
		if rErr != nil {
			t.Fatalf("round %d failed: %v", round, rErr)
		}
		if len(acc) != 3 {
			t.Fatalf("round %d accepted = %d, want 3", round, len(acc))
		}
		committed = append(committed, acc...)
		committed = append(committed, bonus)
		boundary = nextLogits

		if coord.CurrentDraftDepth() != 3 {
			t.Fatalf("round %d depth = %d, want 3 (held by hysteresis)", round, coord.CurrentDraftDepth())
		}
	}

	acc, bonus, nextLogits, rErr = coord.StepRound(ctx, committed, boundary)
	if rErr != nil {
		t.Fatalf("round 6 failed: %v", rErr)
	}
	if len(acc) != 3 {
		t.Fatalf("round 6 accepted = %d, want 3", len(acc))
	}
	committed = append(committed, acc...)
	committed = append(committed, bonus)
	boundary = nextLogits

	if coord.CurrentDraftDepth() != 4 {
		t.Fatalf("round 6 depth = %d, want 4 (ramped to MaxDepth)", coord.CurrentDraftDepth())
	}

	acc, bonus, nextLogits, rErr = coord.StepRound(ctx, committed, boundary)
	if rErr != nil {
		t.Fatalf("round 7 failed: %v", rErr)
	}
	if len(acc) != 4 {
		t.Fatalf("round 7 accepted = %d, want 4", len(acc))
	}
	committed = append(committed, acc...)
	committed = append(committed, bonus)
	boundary = nextLogits

	if coord.CurrentDraftDepth() != 4 {
		t.Fatalf("round 7 depth = %d, want 4 (bounded at MaxDepth)", coord.CurrentDraftDepth())
	}

	adversarialDrafter := NewMTPProposalGeneratorWithFn(func(ctx context.Context, committed []int, maxDraft int) ([]int, error) {
		toks := make([]int, maxDraft)
		for i := range toks {
			toks[i] = 99990 + i
		}
		return toks, nil
	})
	coord.SetDrafter(adversarialDrafter)

	acc, bonus, nextLogits, rErr = coord.StepRound(ctx, committed, boundary)
	if rErr != nil {
		t.Fatalf("pressure round 8 failed: %v", rErr)
	}
	if len(acc) != 0 {
		t.Fatalf("pressure round 8 accepted = %d, want 0 (complete rollback)", len(acc))
	}
	committed = append(committed, bonus)
	boundary = nextLogits

	if coord.CurrentDraftDepth() != 0 {
		t.Fatalf("after net-negative drafting, depth = %d, want 0 (target-only escape)", coord.CurrentDraftDepth())
	}
	if coord.DowngradeReason() != Qwen38MTPNetLatencyRegressed {
		t.Fatalf("downgrade reason = %q, want %q", coord.DowngradeReason(), Qwen38MTPNetLatencyRegressed)
	}
	if coord.Engine() != Qwen38EngineTargetDecode {
		t.Fatalf("engine = %q, want %q", coord.Engine(), Qwen38EngineTargetDecode)
	}
	if !coord.InFallback() {
		t.Fatalf("InFallback = false, want true in target-only escape")
	}

	for step := 1; step <= 3; step++ {
		acc, bonus, nextLogits, rErr = coord.StepRound(ctx, committed, boundary)
		if rErr != nil {
			t.Fatalf("target-only step %d failed: %v", step, rErr)
		}
		if len(acc) != 1 || bonus != -1 {
			t.Fatalf("target-only step %d produced acc=%v, bonus=%d, want 1 serial token", step, acc, bonus)
		}
		committed = append(committed, acc...)
		boundary = nextLogits

		if coord.CurrentDraftDepth() != 0 {
			t.Fatalf("target-only step %d depth = %d, want 0", step, coord.CurrentDraftDepth())
		}
	}

	acc, bonus, nextLogits, rErr = coord.StepRound(ctx, committed, boundary)
	if rErr != nil {
		t.Fatalf("target-only step 4 failed: %v", rErr)
	}
	committed = append(committed, acc...)
	boundary = nextLogits

	if coord.CurrentDraftDepth() != 1 {
		t.Fatalf("after probe interval elapsed, depth = %d, want 1 (probing)", coord.CurrentDraftDepth())
	}
	if !coord.AdaptiveGovernor().IsProbing() {
		t.Fatalf("expected governor to be probing")
	}

	coord.SetDrafter(agreeingDrafter)
	acc, bonus, nextLogits, rErr = coord.StepRound(ctx, committed, boundary)
	if rErr != nil {
		t.Fatalf("probe execution round failed: %v", rErr)
	}
	if len(acc) != 1 {
		t.Fatalf("probe round accepted = %d, want 1", len(acc))
	}
	committed = append(committed, acc...)
	committed = append(committed, bonus)
	boundary = nextLogits

	if coord.CurrentDraftDepth() != 1 {
		t.Fatalf("after probe success, depth = %d, want 1 (drafting resumed)", coord.CurrentDraftDepth())
	}
	if coord.DowngradeReason() != Qwen38MTPEligible {
		t.Fatalf("after probe success, downgrade reason = %q, want eligible", coord.DowngradeReason())
	}
	if coord.Engine() != Qwen38EngineMTP {
		t.Fatalf("after probe success, engine = %q, want fak-native MTP", coord.Engine())
	}
	if coord.InFallback() {
		t.Fatalf("after probe success, InFallback = true, want false")
	}

	coord.SetStepCostFn(func(proposed, accepted int, base Qwen38AdaptiveStepObservation) Qwen38AdaptiveStepObservation {
		base.StepLatency = 200 * time.Millisecond
		base.TargetLatency = 50 * time.Millisecond
		return base
	})

	acc, bonus, nextLogits, rErr = coord.StepRound(ctx, committed, boundary)
	if rErr != nil {
		t.Fatalf("latency pressure round failed: %v", rErr)
	}
	committed = append(committed, acc...)
	committed = append(committed, bonus)
	boundary = nextLogits

	if coord.CurrentDraftDepth() != 0 {
		t.Fatalf("latency pressure should trigger target-only escape, got depth %d", coord.CurrentDraftDepth())
	}
	if coord.DowngradeReason() != Qwen38MTPNetLatencyRegressed {
		t.Fatalf("latency pressure downgrade reason = %q, want regressed", coord.DowngradeReason())
	}

	receipt := coord.AdaptiveGovernor().Receipt()
	if err := receipt.Validate(); err != nil {
		t.Fatalf("adaptive receipt validation failed: %v", err)
	}
	if receipt.Engine != Qwen38EngineMTP {
		t.Fatalf("receipt engine = %q, want %q", receipt.Engine, Qwen38EngineMTP)
	}
	if receipt.TargetOnlyEscapes < 2 {
		t.Fatalf("receipt target-only escapes = %d, want >= 2", receipt.TargetOnlyEscapes)
	}
	if receipt.ProbesExecuted < 1 {
		t.Fatalf("receipt probes executed = %d, want >= 1", receipt.ProbesExecuted)
	}
	if receipt.NetNegativeSteps < 2 {
		t.Fatalf("receipt net negative steps = %d, want >= 2", receipt.NetNegativeSteps)
	}

	genTokens := committed[len(prompt):]
	for i, tok := range genTokens {
		if tok != wantTokens[i] {
			t.Fatalf("token %d mismatch: got %d, want %d", i, tok, wantTokens[i])
		}
	}
}

func TestQwen38MTP_Adaptive_ModeledCostPricing(t *testing.T) {
	cfg := DefaultQwen38AdaptiveConfig()
	gov, err := NewQwen38MTPAdaptiveDepthGovernor(cfg)
	if err != nil {
		t.Fatalf("failed to create governor: %v", err)
	}

	if gov.CostRule() != nil {
		t.Fatalf("CostRule = non-nil before SetCostRule")
	}
	if gov.ModeledKeep(1, 0.0) || gov.ModeledMore(0, 1.0) {
		t.Fatalf("modeled pricing answered without a cost rule")
	}

	c, err := NewDraftDepthCosts(draftDepthFixture(), 0.6132, 16)
	if err != nil {
		t.Fatalf("NewDraftDepthCosts: %v", err)
	}
	rule, err := NewDraftDepthRule(c, 15, nil, 2.0)
	if err != nil {
		t.Fatalf("NewDraftDepthRule: %v", err)
	}
	gov.SetCostRule(rule)
	if gov.CostRule() != rule {
		t.Fatalf("CostRule did not return the attached rule")
	}

	if !gov.ModeledKeep(1, 0.0) {
		t.Fatalf("ModeledKeep(1, 0.0) = false, want row 1 always kept")
	}
	if !gov.ModeledKeep(2, 0.99) {
		t.Fatalf("ModeledKeep(2, 0.99) = false, want high confidence to accept row 2")
	}
	if gov.ModeledKeep(2, 0.1) {
		t.Fatalf("ModeledKeep(2, 0.1) = true, want low confidence to reject row 2")
	}
	if !gov.ModeledMore(1, 0.67) || gov.ModeledMore(1, 0.66) {
		t.Fatalf("ModeledMore(1, .67/.66) = %v/%v, want accept/reject at the row+level price",
			gov.ModeledMore(1, 0.67), gov.ModeledMore(1, 0.66))
	}

	depth, rec, err := gov.ObserveStep(Qwen38AdaptiveStepObservation{
		ProposedTokens: 3,
		AcceptedTokens: 2,
		Speedup:        1.10,
	})
	if err != nil {
		t.Fatalf("observe step error: %v", err)
	}
	if depth != 2 || rec.Action != "hold" {
		t.Fatalf("step 1 depth/action = %d/%q, want 2/hold (adjudication unchanged)", depth, rec.Action)
	}
	if rule.Tokens() != 2.125 { // 2 + 0.125*((2+1)-2)
		t.Fatalf("Tokens = %v, want 2.125", rule.Tokens())
	}
	draftDepthApproxEq(t, "MS after drafting step", rule.MS(), 13.6132)

	depth, rec, err = gov.ObserveStep(Qwen38AdaptiveStepObservation{
		ProposedTokens: 0,
		AcceptedTokens: 0,
		Speedup:        1.0,
	})
	if err != nil {
		t.Fatalf("observe target-only step error: %v", err)
	}
	if depth != 2 || rec.Action != "hold" {
		t.Fatalf("step 2 depth/action = %d/%q, want 2/hold", depth, rec.Action)
	}
	if rule.Tokens() != 1.984375 {
		t.Fatalf("Tokens = %v, want 1.984375", rule.Tokens())
	}
	draftDepthApproxEq(t, "MS after target-only step", rule.MS(), 13.21945)
}
