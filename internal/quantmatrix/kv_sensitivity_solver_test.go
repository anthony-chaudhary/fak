package quantmatrix

import (
	"math"
	"testing"
)

func TestKVSensitivityKnapsackSolver(t *testing.T) {
	t.Parallel()

	layers := []KVLayerSpec{
		{
			LayerName: "layer0_sensitive",
			Candidates: []KVCandidate{
				{Name: "int4", Sensitivity: 0.90, Cost: 4.0},
				{Name: "dominated_fp8", Sensitivity: 0.25, Cost: 10.0},
				{Name: "fp8", Sensitivity: 0.05, Cost: 8.0},
			},
		},
		{
			LayerName: "layer1_insensitive",
			Candidates: []KVCandidate{
				{Name: "int4", Sensitivity: 0.12, Cost: 4.0},
				{Name: "fp8", Sensitivity: 0.02, Cost: 8.0},
			},
		},
		{
			LayerName: "layer2_medium",
			Candidates: []KVCandidate{
				{Name: "int4", Sensitivity: 0.30, Cost: 4.0},
				{Name: "fp8", Sensitivity: 0.10, Cost: 8.0},
			},
		},
	}

	// Budget 16 allows only one layer to be upgraded from cost 4 to cost 8.
	// Layer 0 has the largest sensitivity drop (0.90 -> 0.05 = 0.85).
	sol, err := SolveKVSensitivityKnapsack(layers, 16.0)
	if err != nil {
		t.Fatalf("SolveKVSensitivityKnapsack: %v", err)
	}
	if !sol.Exact {
		t.Fatal("expected exact solution for 3-layer problem")
	}
	if sol.Choices[0] != 2 || sol.Choices[1] != 0 || sol.Choices[2] != 0 {
		t.Fatalf("Choices = %v, want [2 0 0]", sol.Choices)
	}
	if math.Abs(sol.TotalCost-16.0) > 1e-9 {
		t.Fatalf("TotalCost = %v, want 16.0", sol.TotalCost)
	}
	if math.Abs(sol.TotalSensitivity-0.47) > 1e-9 {
		t.Fatalf("TotalSensitivity = %v, want 0.47", sol.TotalSensitivity)
	}

	// Infeasible budget below sum of minimum costs (12.0).
	if _, err := SolveKVSensitivityKnapsack(layers, 11.5); err == nil {
		t.Fatal("expected error for infeasible budget")
	}
	if _, err := SolveKVSensitivityKnapsack(nil, 10.0); err == nil {
		t.Fatal("expected error for empty layers")
	}
}
