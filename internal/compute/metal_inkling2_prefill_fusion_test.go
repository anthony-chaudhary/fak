package compute

import "testing"

// fak-test:runtime fast est=1ms
func TestMetalInkling2PrefillEpilogueFusionPlan(t *testing.T) {
	plan, err := PlanMetalInkling2PrefillEpilogue(32, false, 0.45)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !plan.FuseAttentionNormProj || !plan.WithinW6Budget {
		t.Fatalf("expected fused epilogue within W6<=0.15ms/tok budget, got %+v", plan)
	}
	if plan.EstimatedSubmitMS > MetalInkling2SubmitBudgetMSPerTok {
		t.Fatalf("estimated submit overhead %.4f ms/tok exceeded %.4f", plan.EstimatedSubmitMS, MetalInkling2SubmitBudgetMSPerTok)
	}

	unfused, err := PlanMetalInkling2PrefillEpilogue(8, true, 0.45)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if unfused.FuseAttentionNormProj || unfused.WithinW6Budget {
		t.Fatalf("expected profile-flushed path to disable fusion and exceed W6 budget, got %+v", unfused)
	}

	if _, err := PlanMetalInkling2PrefillEpilogue(0, false, 0.1); err == nil {
		t.Fatal("expected error for non-positive tokens")
	}
}
