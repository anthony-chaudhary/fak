package rsiloop

import "testing"

func TestDreamRSIGridPlanAndBetaStep(t *testing.T) {
	boot := PlanGrid(nil, GridCaps{MaxWidth: 6, MaxDepth: 5})
	if boot.Width != 2 || boot.Depth != 2 || boot.Reason != "conservative_bootstrap_thin_history" {
		t.Fatalf("unexpected bootstrap grid: %+v", boot)
	}

	planned := PlanGrid([]EpisodeManifest{
		{WidthUsed: 3, DepthUsed: 2, BestScore: 0.6},
		{WidthUsed: 8, DepthUsed: 4, BestScore: 0.9},
	}, GridCaps{MaxWidth: 5, MaxDepth: 4})
	if planned.Width != 5 || planned.Depth != 4 {
		t.Fatalf("expected clamped 5x4, got %+v", planned)
	}

	// Disagreeing live vs offline -> unchanged.
	if b := StepBeta(0.5, 0.1, -0.1); b != 0.5 {
		t.Fatalf("expected unchanged beta 0.5 on disagreement, got %v", b)
	}
	// Agreeing -> clamped step.
	if b := StepBeta(0.5, 0.2, 0.1); b != 0.65 {
		t.Fatalf("expected 0.65, got %v", b)
	}
}
