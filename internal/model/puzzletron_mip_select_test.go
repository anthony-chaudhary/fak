package model

import (
	"errors"
	"math"
	"testing"
)

func TestSelectPuzzletronSubblocks_OptimalParetoChoice(t *testing.T) {
	layers := [][]PuzzletronSubblockCandidate{
		{
			{SubblockID: "L0_full", Params: 100, QualityLoss: 0.00},
			{SubblockID: "L0_prune50", Params: 50, QualityLoss: 0.05},
			{SubblockID: "L0_dominated", Params: 60, QualityLoss: 0.06},
		},
		{
			{SubblockID: "L1_full", Params: 100, QualityLoss: 0.00},
			{SubblockID: "L1_prune50", Params: 50, QualityLoss: 0.02},
			{SubblockID: "L1_skip", Params: 10, QualityLoss: 0.25},
		},
		{
			{SubblockID: "L2_full", Params: 100, QualityLoss: 0.00},
			{SubblockID: "L2_prune50", Params: 50, QualityLoss: 0.08},
		},
	}

	// Budget = 200 params (must shed at least 100 params from baseline 300).
	// Optimal: L0_prune50 (0.05) + L1_prune50 (0.02) + L2_full (0.00) = 200 params, loss 0.07.
	plan, err := SelectPuzzletronSubblocks(layers, PuzzletronConstraints{
		MaxParams:             200,
		MaxQualityLoss:        0.10,
		EnforceMaxQualityLoss: true,
	})
	if err != nil {
		t.Fatalf("SelectPuzzletronSubblocks: %v", err)
	}
	if plan.TotalParams != 200 || plan.SavedParams != 100 {
		t.Fatalf("params = %d (saved %d), want 200 (saved 100)", plan.TotalParams, plan.SavedParams)
	}
	if math.Abs(plan.TotalQualityLoss-0.07) > 1e-9 {
		t.Fatalf("TotalQualityLoss = %v, want 0.07", plan.TotalQualityLoss)
	}
	wantIDs := []string{"L0_prune50", "L1_prune50", "L2_full"}
	for i, w := range wantIDs {
		if plan.Choices[i].SubblockID != w {
			t.Fatalf("layer %d choice = %q, want %q", i, plan.Choices[i].SubblockID, w)
		}
	}
}

func TestSelectPuzzletronSubblocks_InfeasibleConstraints(t *testing.T) {
	layers := [][]PuzzletronSubblockCandidate{
		{
			{SubblockID: "L0_full", Params: 100, QualityLoss: 0.0},
			{SubblockID: "L0_half", Params: 50, QualityLoss: 0.2},
		},
		{
			{SubblockID: "L1_full", Params: 100, QualityLoss: 0.0},
			{SubblockID: "L1_half", Params: 50, QualityLoss: 0.2},
		},
	}

	// Param budget forces both halves (loss 0.4), exceeding MaxQualityLoss 0.25.
	_, err := SelectPuzzletronSubblocks(layers, PuzzletronConstraints{
		MaxParams:             100,
		MaxQualityLoss:        0.25,
		EnforceMaxQualityLoss: true,
	})
	if !errors.Is(err, ErrPuzzletronInfeasible) {
		t.Fatalf("expected ErrPuzzletronInfeasible, got %v", err)
	}

	// Param budget below minimum possible params (100).
	_, err = SelectPuzzletronSubblocks(layers, PuzzletronConstraints{MaxParams: 90})
	if !errors.Is(err, ErrPuzzletronInfeasible) {
		t.Fatalf("expected ErrPuzzletronInfeasible for tight MaxParams, got %v", err)
	}
}

func TestSelectPuzzletronSubblocks_ValidationErrors(t *testing.T) {
	if _, err := SelectPuzzletronSubblocks(nil, PuzzletronConstraints{MaxParams: 100}); !errors.Is(err, ErrPuzzletronInvalidInput) {
		t.Fatalf("expected ErrPuzzletronInvalidInput for empty layers, got %v", err)
	}
	if _, err := SelectPuzzletronSubblocks([][]PuzzletronSubblockCandidate{{}}, PuzzletronConstraints{MaxParams: 100}); !errors.Is(err, ErrPuzzletronInvalidInput) {
		t.Fatalf("expected ErrPuzzletronInvalidInput for empty layer candidates, got %v", err)
	}
}
