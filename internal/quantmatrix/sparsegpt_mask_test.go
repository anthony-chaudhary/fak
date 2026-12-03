package quantmatrix

import (
	"math"
	"testing"
)

func TestSparseGPTPruneNMAndDeadColumn(t *testing.T) {
	t.Parallel()

	// 1x4 weight row with correlated Hessian so error folding reduces Hessian loss
	// compared to naive magnitude 2:4 pruning.
	weights := []float64{1.0, 0.9, 0.8, 0.7}
	// Correlated positive-definite Hessian: X = [1 1 0 0; 0 1 1 0; 0 0 1 1; 2 0 0 1]
	x := [][]float64{
		{1, 1, 0, 0},
		{0, 1, 1, 0},
		{0, 0, 1, 1},
		{2, 0, 0, 1},
	}
	hessian := make([]float64, 16)
	for _, row := range x {
		for i := 0; i < 4; i++ {
			for j := 0; j < 4; j++ {
				hessian[i*4+j] += row[i] * row[j]
			}
		}
	}

	res, err := SparseGPTPruneNM(weights, 1, 4, hessian, SparseGPTConfig{
		N:           2,
		M:           4,
		BlockSize:   4,
		DampPercent: 0.01,
	})
	if err != nil {
		t.Fatalf("SparseGPTPruneNM: %v", err)
	}
	kept := 0
	for _, k := range res.KeepMask {
		if k {
			kept++
		}
	}
	if kept != 2 {
		t.Fatalf("kept %d weights, want 2 for 2:4", kept)
	}

	// Compare against naive magnitude 2:4 pruning on the same Hessian.
	naive, _, err := SearchNMMagnitudeMask(weights, 2, 4)
	if err != nil {
		t.Fatalf("SearchNMMagnitudeMask: %v", err)
	}
	var naiveLoss float64
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			naiveLoss += (weights[i] - naive[i]) * hessian[i*4+j] * (weights[j] - naive[j])
		}
	}
	if res.HessianLoss >= naiveLoss {
		t.Fatalf("expected SparseGPT HessianLoss (%v) < naive magnitude loss (%v)", res.HessianLoss, naiveLoss)
	}

	// Dead column (col 2 has zero Hessian diagonal).
	deadH := make([]float64, 16)
	deadH[0*4+0] = 4.0
	deadH[1*4+1] = 3.0
	deadH[3*4+3] = 2.0
	deadRes, err := SparseGPTPruneNM(weights, 1, 4, deadH, SparseGPTConfig{N: 2, M: 4})
	if err != nil {
		t.Fatalf("SparseGPTPruneNM with dead column: %v", err)
	}
	if len(deadRes.DeadColumns) != 1 || deadRes.DeadColumns[0] != 2 {
		t.Fatalf("DeadColumns = %v, want [2]", deadRes.DeadColumns)
	}
	if deadRes.PrunedWeights[2] != 0 || math.IsNaN(deadRes.HessianLoss) {
		t.Fatalf("dead column weight=%v loss=%v", deadRes.PrunedWeights[2], deadRes.HessianLoss)
	}

	if _, err := SparseGPTPruneNM(weights, 1, 4, hessian, SparseGPTConfig{N: 5, M: 4}); err == nil {
		t.Fatal("expected error for N > M")
	}
}
