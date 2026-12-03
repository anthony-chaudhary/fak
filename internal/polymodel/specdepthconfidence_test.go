package polymodel

import (
	"math"
	"testing"
)

func TestSpecDepthConfidenceGateSelectsCalibratedPrefix(t *testing.T) {
	gate := SpecDepthConfidenceGate{Enabled: true, MinCumulativeAcceptance: 0.60}
	predicted := []float64{0.96, 0.92, 0.86, 0.50, 0.40}
	profile := acceptanceProfileForTest(100, 95, 90, 84, 48, 39)

	decision := gate.DraftDepth(predicted, profile, 0.021, 5, 5)
	if decision.DraftDepth != 3 || !decision.UsedConfidence {
		t.Fatalf("decision = %+v, want calibrated depth 3", decision)
	}
}

func TestSpecDepthConfidenceGateMiscalibrationFallsBack(t *testing.T) {
	gate := SpecDepthConfidenceGate{Enabled: true, MinCumulativeAcceptance: 0.70}
	predicted := []float64{0.98, 0.95, 0.90, 0.85}
	profile := acceptanceProfileForTest(100, 97, 93, 40, 35)

	decision := gate.DraftDepth(predicted, profile, 0.03, 4, 4)
	if decision.DraftDepth != 4 || decision.UsedConfidence {
		t.Fatalf("decision = %+v, want scalar-governor fallback depth 4", decision)
	}
}

func TestSpecDepthConfidenceGateRejectsZeroAndNaNConfidence(t *testing.T) {
	gate := SpecDepthConfidenceGate{Enabled: true, MinCumulativeAcceptance: 0.50}
	profile := acceptanceProfileForTest(10, 9, 8)

	for name, predicted := range map[string][]float64{
		"zero": {0.9, 0},
		"NaN":  {0.9, math.NaN()},
	} {
		t.Run(name, func(t *testing.T) {
			decision := gate.DraftDepth(predicted, profile, 0.20, 2, 2)
			if decision.DraftDepth != 2 || decision.UsedConfidence {
				t.Fatalf("decision = %+v, want fallback depth 2", decision)
			}
		})
	}
}

func TestSpecDepthConfidenceGateDefaultOffAndVerifyBudget(t *testing.T) {
	predicted := []float64{0.99, 0.99, 0.99}
	profile := acceptanceProfileForTest(100, 99, 99, 99)

	if decision := (SpecDepthConfidenceGate{}).DraftDepth(predicted, profile, 0, 3, 2); decision.DraftDepth != 2 || decision.UsedConfidence {
		t.Fatalf("zero-value decision = %+v, want unchanged fallback", decision)
	}

	gate := SpecDepthConfidenceGate{Enabled: true, MinCumulativeAcceptance: 0.90}
	if decision := gate.DraftDepth(predicted, profile, 0, 2, 3); decision.DraftDepth != 2 || !decision.UsedConfidence {
		t.Fatalf("budgeted decision = %+v, want confidence depth capped at 2", decision)
	}
}

func TestSpecDepthConfidenceGateNeverExpandsScalarDepth(t *testing.T) {
	gate := SpecDepthConfidenceGate{Enabled: true, MinCumulativeAcceptance: 0.50}
	predicted := []float64{0.99, 0.99, 0.99}
	profile := acceptanceProfileForTest(100, 99, 99, 99)

	for _, fallback := range []int{0, 2} {
		decision := gate.DraftDepth(predicted, profile, 0, 3, fallback)
		if decision.DraftDepth != fallback {
			t.Fatalf("fallback %d: decision = %+v, confidence must only shorten scalar depth", fallback, decision)
		}
	}
}

func TestSpecDepthConfidenceGateConsumesAcceptancePositionCounters(t *testing.T) {
	rate := 0.8
	profile := []AcceptancePosition{{Position: 0, Proposed: 10, Accepted: 8, Rate: &rate}}
	decision := (SpecDepthConfidenceGate{Enabled: true, MinCumulativeAcceptance: 0.75}).DraftDepth(
		[]float64{0.8}, profile, 0, 1, 1,
	)
	if decision.DraftDepth != 1 || !decision.UsedConfidence {
		t.Fatalf("decision = %+v, want #8258 counter-compatible depth 1", decision)
	}
}

func acceptanceProfileForTest(proposed int, accepted ...int) []AcceptancePosition {
	profile := make([]AcceptancePosition, len(accepted))
	for position, count := range accepted {
		rate := float64(count) / float64(proposed)
		profile[position] = AcceptancePosition{
			Position: position,
			Proposed: proposed,
			Accepted: count,
			Rate:     &rate,
		}
	}
	return profile
}

func TestSpecDepthRuntimeCurveColdStartAndNonpositiveGuards(t *testing.T) {
	curve := NewSpecDepthRuntimeCurve([]DecodePerfPoint{
		{GraphSize: 0, BaselineMS: 1.0},
		{GraphSize: 2, BaselineMS: -5.0},
		{GraphSize: 4, BaselineMS: 10.0},
		{GraphSize: 8, BaselineMS: 16.0},
	})

	// Cold start: fewer than minSamples observations keeps slope at 0 and sampler at 0.
	for i := 0; i < 4; i++ {
		curve.ObserveRuntime(1, 4, 14.0, 2.0)
	}
	est, ok := curve.EstimateStepTimeMS(1, 4)
	if !ok || math.Abs(est-10.0) > 1e-9 {
		t.Fatalf("cold-start EstimateStepTimeMS(1, 4) = (%v, %v), want (10.0, true)", est, ok)
	}

	// Nonpositive / NaN / Inf observations are ignored.
	curve.ObserveRuntime(1, 0, 12.0, 1.0)
	curve.ObserveRuntime(0, 4, 12.0, 1.0)
	curve.ObserveRuntime(1, 4, math.NaN(), math.Inf(1))
	curve.ObserveRuntime(1, 4, -1.0, -2.0)

	// Negative forward residual must be clamped to 0 slope (never extrapolate negative slope).
	for i := 0; i < 12; i++ {
		curve.ObserveRuntime(1, 4, 4.0, 1.5)
	}
	est, ok = curve.EstimateStepTimeMS(1, 8)
	if !ok || math.Abs(est-(16.0+1.5)) > 1e-9 {
		t.Fatalf("negative-residual EstimateStepTimeMS(1, 8) = (%v, %v), want (17.5, true)", est, ok)
	}

	// Uncovered batch size fails closed.
	if _, ok := curve.EstimateStepTimeMS(1, 16); ok {
		t.Fatal("expected uncovered batch size 16 to return ok=false")
	}
}

func TestSpecDepthRuntimeCurveOutlierResistanceAndMedianOfMedians(t *testing.T) {
	curve := NewSpecDepthRuntimeCurve([]DecodePerfPoint{
		{GraphSize: 2, BaselineMS: 5.0},
		{GraphSize: 4, BaselineMS: 10.0},
		{GraphSize: 8, BaselineMS: 14.0},
	})

	// Feed 10 observations on graph 4 with residual 0.5 ms/tok (forward=12.0) plus 2 huge outliers.
	for i := 0; i < 10; i++ {
		curve.ObserveRuntime(1, 4, 12.0, 1.0)
	}
	curve.ObserveRuntime(1, 4, 500.0, 200.0)
	curve.ObserveRuntime(1, 4, 600.0, 300.0)

	// Feed 10 observations on graph 8 with residual 1.5 ms/tok (forward=26.0).
	for i := 0; i < 10; i++ {
		curve.ObserveRuntime(1, 8, 26.0, 1.0)
	}

	// Median of per-graph medians (0.5 and 1.5) = 1.0 ms/tok; sampler median = 1.0 ms.
	est, ok := curve.EstimateStepTimeMS(1, 8)
	want := 14.0 + 1.0*8.0 + 1.0
	if !ok || math.Abs(est-want) > 1e-9 {
		t.Fatalf("outlier-resistant EstimateStepTimeMS(1, 8) = (%v, %v), want (%v, true)", est, ok, want)
	}
}

func TestSpecDepthRuntimeCurveSelectDraftDepth(t *testing.T) {
	curve := NewSpecDepthRuntimeCurve([]DecodePerfPoint{
		{GraphSize: 1, BaselineMS: 10.0},
		{GraphSize: 2, BaselineMS: 11.0},
		{GraphSize: 4, BaselineMS: 30.0},
	})
	// Depth 1: 2 tokens / 11 ms = 0.1818 tok/ms (best)
	// Depth 0: 1 token / 10 ms = 0.1000 tok/ms
	// Depth 2/3: 3 or 4 tokens / 30 ms <= 0.1333 tok/ms
	got := curve.SelectDraftDepth(1, 3, []float64{0.95, 0.95, 0.95})
	if got != 1 {
		t.Fatalf("SelectDraftDepth = %d, want 1", got)
	}
}
