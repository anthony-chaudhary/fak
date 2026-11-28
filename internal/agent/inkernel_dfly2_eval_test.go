// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"math"
	"slices"
	"testing"
)

func TestDFly2DPACEPositionWeights_MonotonicAndNormalized(t *testing.T) {
	weights, err := DFly2DPACEPositionWeights(4, 0.8)
	if err != nil {
		t.Fatalf("DFly2DPACEPositionWeights: %v", err)
	}
	if len(weights) != 4 {
		t.Fatalf("len(weights) = %d, want 4", len(weights))
	}
	for i := 1; i < len(weights); i++ {
		if weights[i] > weights[i-1] {
			t.Fatalf("weights not monotonically non-increasing: %v", weights)
		}
	}
	// Last weight = 0.8^4 = 0.4096.
	if math.Abs(weights[3]-0.4096) > 1e-9 {
		t.Fatalf("weights[3] = %v, want 0.4096", weights[3])
	}

	if got := DFly2DPACEWeightedAcceptance(0, 4, 0.8); got != 0 {
		t.Fatalf("accepted=0 weighted = %v, want 0", got)
	}
	if got := DFly2DPACEWeightedAcceptance(4, 4, 0.8); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("accepted=4 weighted = %v, want 1.0", got)
	}
	w1 := DFly2DPACEWeightedAcceptance(1, 4, 0.8)
	w2 := DFly2DPACEWeightedAcceptance(2, 4, 0.8)
	if !(0 < w1 && w1 < w2 && w2 < 1.0) {
		t.Fatalf("expected 0 < w1 < w2 < 1, got w1=%v w2=%v", w1, w2)
	}
}

func TestDFly2DPACEPositionWeightsFromConfidences(t *testing.T) {
	weights, err := DFly2DPACEPositionWeightsFromConfidences([]float64{0.5, 0.5}, 0.2)
	if err != nil {
		t.Fatalf("DFly2DPACEPositionWeightsFromConfidences: %v", err)
	}
	// smoothed = 0.8*0.5 + 0.2 = 0.6; prefix = [0.6, 0.36]; weights = [0.96, 0.36]
	if math.Abs(weights[0]-0.96) > 1e-9 || math.Abs(weights[1]-0.36) > 1e-9 {
		t.Fatalf("weights = %v, want [0.96, 0.36]", weights)
	}
}

func TestDFly2OPDExpectedAcceptLength(t *testing.T) {
	tau, surv, err := DFly2OPDExpectedAcceptLength([]float64{0.9, 0.8, 0.5})
	if err != nil {
		t.Fatalf("DFly2OPDExpectedAcceptLength: %v", err)
	}
	wantSurv := []float64{0.9, 0.72, 0.36}
	wantTau := 1.0 + 0.9 + 0.72 + 0.36
	for i := range wantSurv {
		if math.Abs(surv[i]-wantSurv[i]) > 1e-9 {
			t.Fatalf("surv[%d] = %v, want %v", i, surv[i], wantSurv[i])
		}
	}
	if math.Abs(tau-wantTau) > 1e-9 {
		t.Fatalf("tau = %v, want %v", tau, wantTau)
	}

	// Zero probability zeroes out tail survival cleanly.
	tauZero, survZero, err := DFly2OPDExpectedAcceptLength([]float64{0.9, 0.0, 0.8})
	if err != nil {
		t.Fatalf("DFly2OPDExpectedAcceptLength zero: %v", err)
	}
	if math.Abs(survZero[0]-0.9) > 1e-9 || survZero[1] != 0 || survZero[2] != 0 {
		t.Fatalf("survZero = %v, want [0.9, 0, 0]", survZero)
	}
	if math.Abs(tauZero-1.9) > 1e-9 {
		t.Fatalf("tauZero = %v, want 1.9", tauZero)
	}
}

func TestDFly2RuntimeEvalStatsWiring(t *testing.T) {
	cfg, ref := newTestDFly2Fixture(t)
	rt, err := NewDFly2DrafterRuntime(cfg, ref, true)
	if err != nil {
		t.Fatalf("NewDFly2DrafterRuntime: %v", err)
	}
	cap := newTestDFly2Capture()

	_, err = rt.Step(context.Background(), false, 1, 3, cap, func(_ context.Context, draft []int) ([]int, error) {
		target := slices.Clone(draft)
		target[1] = (target[1] + 1) % cfg.VocabSize // accept 1 of 3
		return target, nil
	})
	if err != nil {
		t.Fatalf("Step: %v", err)
	}

	stats, err := rt.EvalStats()
	if err != nil {
		t.Fatalf("EvalStats: %v", err)
	}
	wantDPACE := DFly2DPACEWeightedAcceptance(1, cfg.EffectiveBlockSize(), defaultDFly2DPACEGamma)
	if math.Abs(stats.MeanDPACEWeighted-wantDPACE) > 1e-9 {
		t.Fatalf("MeanDPACEWeighted = %v, want %v", stats.MeanDPACEWeighted, wantDPACE)
	}
	if stats.MeanExpectedTau < 1.0 {
		t.Fatalf("expected MeanExpectedTau >= 1.0, got %v", stats.MeanExpectedTau)
	}
}
