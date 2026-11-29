package radixkv

import "testing"

func TestSlotstreamUnifiedPlannerCeiling(t *testing.T) {
	// 36 GiB unified host: RAM-5% = 34.2 GiB, workingSet-2 GiB = 26 GiB -> hard = 26 GiB, 70% share = 25.2 GiB.
	res36 := ComputeUnifiedPlannerCeiling(UnifiedCeilingInput{
		TotalRAMBytes:         36 << 30,
		RecommendedWorkingSet: 28 << 30,
	})
	if res36.HardCeilingBytes != 26<<30 {
		t.Fatalf("36 GiB hard=%d, want %d", res36.HardCeilingBytes, uint64(26<<30))
	}
	want36 := (uint64(36<<30) * 70) / 100
	if res36.AdmittedBytes != want36 || res36.CappedByKnee {
		t.Fatalf("36 GiB admitted=%d capped=%v, want %d false", res36.AdmittedBytes, res36.CappedByKnee, want36)
	}

	// 96 GiB host hits the 33 GiB useful-ceiling knee.
	res96 := ComputeUnifiedPlannerCeiling(UnifiedCeilingInput{
		TotalRAMBytes:          96 << 30,
		RecommendedWorkingSet:  72 << 30,
		AvailabilitySlackBytes: 1 << 30,
	})
	if res96.AdmittedBytes != 33<<30 || !res96.CappedByKnee {
		t.Fatalf("96 GiB admitted=%d capped=%v, want 33 GiB true", res96.AdmittedBytes, res96.CappedByKnee)
	}
}
