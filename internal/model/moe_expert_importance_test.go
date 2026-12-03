package model

import (
	"errors"
	"testing"
)

func TestMoEExpertImportanceTracker_RanksDeadAndLowEnergyExpertsFirst(t *testing.T) {
	tracker, err := NewMoEExpertImportanceTracker(4, 2, DefaultMoEExpertImportanceConfig())
	if err != nil {
		t.Fatalf("NewMoEExpertImportanceTracker: %v", err)
	}

	// Token 1: experts 0 and 2 routed, strong activation on 0, weak on 2.
	if err := tracker.ObserveToken(
		[]float64{3.0, -2.0, 2.0, -4.0},
		map[int][]float64{
			0: {3.0, 4.0}, // L2 = 5.0
			2: {0.3, 0.4}, // L2 = 0.5
		},
	); err != nil {
		t.Fatalf("ObserveToken 1: %v", err)
	}

	// Token 2: experts 0 and 1 routed, strong activation on 0 and 1.
	if err := tracker.ObserveToken(
		[]float64{2.5, 2.2, -1.5, -5.0},
		map[int][]float64{
			0: {3.0, 4.0}, // L2 = 5.0
			1: {2.4, 3.2}, // L2 = 4.0
		},
	); err != nil {
		t.Fatalf("ObserveToken 2: %v", err)
	}

	// Expert 3 was never routed and has negligible softmax mass.
	// Expert 2 was routed once with small activation.
	// Expect removal order for 2 experts: [3, 2].
	remove, err := tracker.RankForRemoval(2)
	if err != nil {
		t.Fatalf("RankForRemoval: %v", err)
	}
	if len(remove) != 2 || remove[0] != 3 || remove[1] != 2 {
		t.Fatalf("RankForRemoval(2) = %v, want [3 2]", remove)
	}

	mask, err := tracker.PruneMask(2)
	if err != nil {
		t.Fatalf("PruneMask: %v", err)
	}
	wantMask := []bool{true, true, false, false}
	for i := range wantMask {
		if mask[i] != wantMask[i] {
			t.Fatalf("PruneMask(2) = %v, want %v", mask, wantMask)
		}
	}
}

func TestMoEExpertImportanceTracker_ActivationBlendBreaksSoftmaxTie(t *testing.T) {
	// Pure activation blend (SoftmaxWeight=0) should rank by routed activation L2.
	tracker, err := NewMoEExpertImportanceTracker(2, 1, MoEExpertImportanceConfig{SoftmaxWeight: 0.0})
	if err != nil {
		t.Fatalf("NewMoEExpertImportanceTracker: %v", err)
	}
	if err := tracker.ObserveToken([]float64{1.0, 0.0}, map[int][]float64{0: {0.1, 0.0}}); err != nil {
		t.Fatalf("ObserveToken 1: %v", err)
	}
	if err := tracker.ObserveToken([]float64{0.0, 1.0}, map[int][]float64{1: {5.0, 0.0}}); err != nil {
		t.Fatalf("ObserveToken 2: %v", err)
	}

	remove, err := tracker.RankForRemoval(1)
	if err != nil {
		t.Fatalf("RankForRemoval: %v", err)
	}
	if len(remove) != 1 || remove[0] != 0 {
		t.Fatalf("RankForRemoval(1) = %v, want [0]", remove)
	}
}

func TestMoEExpertImportanceTracker_ValidationErrors(t *testing.T) {
	if _, err := NewMoEExpertImportanceTracker(0, 1, DefaultMoEExpertImportanceConfig()); !errors.Is(err, ErrMoEImportanceInvalidConfig) {
		t.Fatalf("expected ErrMoEImportanceInvalidConfig for numExperts=0, got %v", err)
	}
	if _, err := NewMoEExpertImportanceTracker(2, 3, DefaultMoEExpertImportanceConfig()); !errors.Is(err, ErrMoEImportanceInvalidConfig) {
		t.Fatalf("expected ErrMoEImportanceInvalidConfig for topK>numExperts, got %v", err)
	}
	if _, err := NewMoEExpertImportanceTracker(2, 1, MoEExpertImportanceConfig{SoftmaxWeight: 1.5}); !errors.Is(err, ErrMoEImportanceInvalidConfig) {
		t.Fatalf("expected ErrMoEImportanceInvalidConfig for SoftmaxWeight=1.5, got %v", err)
	}

	tracker, _ := NewMoEExpertImportanceTracker(2, 1, DefaultMoEExpertImportanceConfig())
	if _, err := tracker.ObserveRouterLogits([]float64{1.0}); !errors.Is(err, ErrMoEImportanceShapeMismatch) {
		t.Fatalf("expected ErrMoEImportanceShapeMismatch, got %v", err)
	}
	if err := tracker.ObserveRoutedActivation(2, []float64{1.0}); !errors.Is(err, ErrMoEImportanceShapeMismatch) {
		t.Fatalf("expected ErrMoEImportanceShapeMismatch for out-of-range expert, got %v", err)
	}
	if _, err := tracker.RankForRemoval(3); !errors.Is(err, ErrMoEImportancePruneCount) {
		t.Fatalf("expected ErrMoEImportancePruneCount, got %v", err)
	}
}
