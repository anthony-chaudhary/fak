package model

import (
	"math"
	"testing"
)

func TestModelOptimizer27FusedMoEPlanAndExecute(t *testing.T) {
	cfg := FusedMoEConfig{
		NumTokens:       3,
		HiddenDim:       2,
		IntermediateDim: 2,
		NumExperts:      3,
		TopK:            2,
		BlockSizeM:      2,
		Activation:      MoEActSiLU,
	}
	topkIDs := [][]int{
		{0, 2},
		{2, 1},
		{0, 1},
	}
	plan, err := BuildFusedMoEPlan(topkIDs, cfg)
	if err != nil {
		t.Fatalf("BuildFusedMoEPlan: %v", err)
	}
	// Each expert gets 2 slots -> 1 block of BlockSizeM=2 each -> 6 total padded slots.
	if plan.NumTokensPostPadded != 6 || len(plan.ExpertIDs) != 3 {
		t.Fatalf("unexpected plan padding: padded=%d blocks=%d", plan.NumTokensPostPadded, len(plan.ExpertIDs))
	}
	for e := 0; e < 3; e++ {
		if plan.ExpertCounts[e] != 2 {
			t.Fatalf("ExpertCounts[%d] = %d, want 2", e, plan.ExpertCounts[e])
		}
	}

	hidden := []float32{
		1, 0,
		0, 1,
		1, 1,
	}
	topkWeights := [][]float32{
		{0.7, 0.3},
		{0.6, 0.4},
		{0.5, 0.5},
	}

	// Identity-like w13 and w2 per expert scaled by (expert + 1).
	w13 := make([]float32, cfg.NumExperts*2*cfg.IntermediateDim*cfg.HiddenDim)
	w2 := make([]float32, cfg.NumExperts*cfg.HiddenDim*cfg.IntermediateDim)
	for e := 0; e < cfg.NumExperts; e++ {
		scale := float32(e + 1)
		w13Base := e * 2 * cfg.IntermediateDim * cfg.HiddenDim
		// gate = I * scale, up = I
		w13[w13Base+0] = scale
		w13[w13Base+3] = scale
		w13[w13Base+4] = 1
		w13[w13Base+7] = 1

		w2Base := e * cfg.HiddenDim * cfg.IntermediateDim
		w2[w2Base+0] = 1
		w2[w2Base+3] = 1
	}

	out, err := ExecuteFusedMoEPlan(plan, hidden, topkWeights, w13, w2)
	if err != nil {
		t.Fatalf("ExecuteFusedMoEPlan: %v", err)
	}
	if len(out) != 6 {
		t.Fatalf("out len=%d, want 6", len(out))
	}
	// Token 0 is [1, 0], routed to expert 0 (weight 0.7, gate=1) and expert 2 (weight 0.3, gate=3).
	silu := func(x float64) float64 { return x / (1 + math.Exp(-x)) }
	wantTok0Dim0 := float32(0.7*silu(1)*1 + 0.3*silu(3)*1)
	if math.Abs(float64(out[0]-wantTok0Dim0)) > 1e-5 {
		t.Fatalf("out[0] = %v, want %v", out[0], wantTok0Dim0)
	}
	if out[1] != 0 {
		t.Fatalf("out[1] = %v, want 0", out[1])
	}
}
