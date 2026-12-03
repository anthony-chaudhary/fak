package quantmatrix

import (
	"math"
	"testing"
)

func TestLocalHessianAccumulatorAndScaleSearch(t *testing.T) {
	t.Parallel()

	for _, blockSize := range []int{16, 32} {
		numCols := blockSize * 2
		acc, err := NewLocalHessianAccumulator(numCols, blockSize)
		if err != nil {
			t.Fatalf("NewLocalHessianAccumulator(%d, %d): %v", numCols, blockSize, err)
		}

		// Column 0 has high activation energy; column 1 has near-zero energy and an outlier weight.
		acts := make([]float64, 2*numCols)
		for r := 0; r < 2; r++ {
			acts[r*numCols+0] = 10.0 * float64(r+1)
			acts[r*numCols+1] = 0.01
			acts[r*numCols+blockSize] = 2.0
		}
		if err := acc.Observe(acts[:numCols]); err != nil {
			t.Fatalf("Observe batch 1: %v", err)
		}
		if err := acc.Observe(acts[numCols:]); err != nil {
			t.Fatalf("Observe batch 2: %v", err)
		}
		if acc.NumSamples() != 2 {
			t.Fatalf("NumSamples = %d, want 2", acc.NumSamples())
		}

		h0, err := acc.BlockHessian(0)
		if err != nil {
			t.Fatalf("BlockHessian(0): %v", err)
		}
		// H[0,0] = 10^2 + 20^2 = 500
		if math.Abs(h0[0]-500.0) > 1e-9 {
			t.Fatalf("H0[0,0] = %v, want 500", h0[0])
		}

		weights := make([]float64, numCols)
		weights[0] = 0.37 // important column
		weights[1] = 8.0  // outlier weight on unimportant column
		weights[blockSize] = 1.5

		results, qWeights, err := acc.SearchBlockScales(weights, 1, DefaultLocalHessianScaleConfig())
		if err != nil {
			t.Fatalf("SearchBlockScales: %v", err)
		}
		if len(results) != 2 || len(qWeights) != numCols {
			t.Fatalf("unexpected result lengths: results=%d qWeights=%d", len(results), len(qWeights))
		}
		if results[0].HessianLoss >= results[0].PlainAmaxLoss {
			t.Fatalf("expected HessianLoss (%v) < PlainAmaxLoss (%v) on block 0", results[0].HessianLoss, results[0].PlainAmaxLoss)
		}
		if results[0].BestAmax >= 8.0 {
			t.Fatalf("expected refined BestAmax < 8.0 on block 0, got %v", results[0].BestAmax)
		}
	}
}

func TestLocalHessianValidation(t *testing.T) {
	t.Parallel()

	if _, err := NewLocalHessianAccumulator(30, 16); err == nil {
		t.Fatal("expected error for non-divisible numCols/blockSize")
	}
	acc, err := NewLocalHessianAccumulator(16, 16)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if err := acc.Observe([]float64{1, 2, 3}); err == nil {
		t.Fatal("expected error for mismatched activation length")
	}
	if _, err := acc.BlockHessian(1); err == nil {
		t.Fatal("expected error for out-of-range block index")
	}
	if _, _, err := acc.SearchBlockScales(make([]float64, 16), 1, LocalHessianScaleConfig{NumBits: 1}); err == nil {
		t.Fatal("expected error for invalid NumBits")
	}
}
