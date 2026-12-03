package perfledger

import "testing"

const samplePPDPMFclk = `0: 400Mhz
1: 800Mhz *
2: 1200Mhz
3: 1600Mhz
`

func TestParsePPDPMFclk(t *testing.T) {
	levels, err := ParsePPDPMFclk(samplePPDPMFclk)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(levels) != 4 {
		t.Fatalf("got %d levels, want 4", len(levels))
	}
	if levels[1].Index != 1 || levels[1].MHz != 800 || !levels[1].Active {
		t.Fatalf("unexpected level[1]: %+v", levels[1])
	}
	if levels[3].Index != 3 || levels[3].MHz != 1600 || levels[3].Active {
		t.Fatalf("unexpected level[3]: %+v", levels[3])
	}

	if _, err := ParsePPDPMFclk(""); err == nil {
		t.Fatalf("expected error on empty input")
	}
	if _, err := ParsePPDPMFclk("0: badfreq"); err == nil {
		t.Fatalf("expected error on malformed line")
	}
}

func TestBuildFabricClockSysfsPlan(t *testing.T) {
	// Target 1000 MHz -> selects index 2 (1200 MHz) with manual performance level.
	plan, err := BuildFabricClockSysfsPlan(samplePPDPMFclk, 1000)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if plan.PerformanceLevel != DPMPerformanceLevelManual || plan.FclkIndex != 2 || plan.TargetMHz != 1200 {
		t.Fatalf("unexpected plan: %+v", plan)
	}

	// Target <= 0 -> selects peak (index 3, 1600 MHz).
	peakPlan, err := BuildFabricClockSysfsPlan(samplePPDPMFclk, 0)
	if err != nil {
		t.Fatalf("unexpected error for peak: %v", err)
	}
	if peakPlan.FclkIndex != 3 || peakPlan.TargetMHz != 1600 {
		t.Fatalf("unexpected peak plan: %+v", peakPlan)
	}

	// Target above max -> error.
	if _, err := BuildFabricClockSysfsPlan(samplePPDPMFclk, 2000); err == nil {
		t.Fatalf("expected error when target exceeds max level")
	}
}
