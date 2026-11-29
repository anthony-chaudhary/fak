package radixkv

import "testing"

func TestSlotstreamExtraScanResistantSweep(t *testing.T) {
	plan := PlanScanResistantGather(SweepGatherRequest{
		ExpertIDs: []int{42, 7, 19, 7, 3, 42},
		IsSweep:   true,
	})
	if !plan.SuppressPromotion {
		t.Fatal("expected SuppressPromotion=true for sweep")
	}
	want := []int{3, 7, 19, 42}
	if len(plan.SortedIndices) != len(want) {
		t.Fatalf("SortedIndices=%v, want %v", plan.SortedIndices, want)
	}
	for i := range want {
		if plan.SortedIndices[i] != want[i] {
			t.Fatalf("SortedIndices[%d]=%d, want %d", i, plan.SortedIndices[i], want[i])
		}
	}

	decodePlan := PlanScanResistantGather(SweepGatherRequest{
		ExpertIDs: []int{9, 1},
		IsSweep:   false,
	})
	if decodePlan.SuppressPromotion {
		t.Fatal("expected SuppressPromotion=false for decode")
	}
}
