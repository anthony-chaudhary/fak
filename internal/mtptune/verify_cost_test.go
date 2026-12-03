package mtptune

import (
	"errors"
	"testing"
)

func TestB2MeasuredVerifyCostDrivesDepth(t *testing.T) {
	kernel := KernelIdentity{
		Backend:      "vulkan",
		KernelPath:   "q4k_matmul_coopmat",
		KernelDigest: "sha256:aaa111",
	}
	// Simulate a hardware breakpoint where verify cost is flat up to M=8
	// and jumps sharply at M=9 (K=8).
	table, err := NewVerifyCostTable(kernel, []VerifyCostPoint{
		{M: 2, CostMs: 4.0},
		{M: 4, CostMs: 4.1},
		{M: 8, CostMs: 4.2},
		{M: 9, CostMs: 9.5},
	})
	if err != nil {
		t.Fatalf("NewVerifyCostTable: %v", err)
	}

	acceptProbs := []float64{0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9}
	depth, err := SelectOptimalDepth(table, kernel, acceptProbs, 8)
	if err != nil {
		t.Fatalf("SelectOptimalDepth: %v", err)
	}
	// K=7 (M=8) has flat cost 4.2ms; K=8 (M=9) hits the 9.5ms cliff.
	if depth != 7 {
		t.Fatalf("SelectOptimalDepth = %d, want 7 (right before M=9 cliff)", depth)
	}

	// Verify piecewise-linear interpolation at M=6 (halfway between M=4 and M=8).
	cost6, ok := table.LookupCostMs(6)
	if !ok {
		t.Fatal("LookupCostMs(6) = false, want true")
	}
	if cost6 < 4.14 || cost6 > 4.16 {
		t.Fatalf("LookupCostMs(6) = %v, want ~4.15", cost6)
	}
}

func TestB2KernelChangeInvalidatesDepth(t *testing.T) {
	oldKernel := KernelIdentity{
		Backend:      "metal",
		KernelPath:   "q2_0_verify_v1",
		KernelDigest: "sha256:old",
	}
	newKernel := KernelIdentity{
		Backend:      "metal",
		KernelPath:   "q2_0_verify_v2",
		KernelDigest: "sha256:new",
	}
	table, err := NewVerifyCostTable(oldKernel, []VerifyCostPoint{
		{M: 2, CostMs: 3.0},
		{M: 5, CostMs: 3.2},
	})
	if err != nil {
		t.Fatalf("NewVerifyCostTable: %v", err)
	}

	_, err = SelectOptimalDepth(table, newKernel, []float64{0.8, 0.8, 0.8, 0.8}, 4)
	if !errors.Is(err, ErrVerifyCostStale) {
		t.Fatalf("SelectOptimalDepth on changed kernel = %v, want ErrVerifyCostStale", err)
	}
}
