package agent

import (
	"math"
	"testing"
)

func TestA9CausalAndSlidingWindowMasks(t *testing.T) {
	if A9CausalMask(3, 0) != 1 || A9CausalMask(3, 3) != 1 {
		t.Fatal("expected causal mask=1 for kPos <= qPos")
	}
	if A9CausalMask(3, 4) != 0 || A9CausalMask(-1, 0) != 0 || A9CausalMask(3, -1) != 0 {
		t.Fatal("expected causal mask=0 for future or negative positions")
	}

	if A9SlidingWindowMask(5, 2, 4) != 1 || A9SlidingWindowMask(5, 5, 4) != 1 {
		t.Fatal("expected sliding window mask=1 inside window")
	}
	if A9SlidingWindowMask(5, 1, 4) != 0 || A9SlidingWindowMask(5, 6, 4) != 0 || A9SlidingWindowMask(5, 5, 0) != 0 {
		t.Fatal("expected sliding window mask=0 outside window or window<=0")
	}
}

func TestA9ApplyAttentionPredication(t *testing.T) {
	negInf := float32(math.Inf(-1))

	// Causal only (window == 0), qPos == 2 over 5 keys.
	causalScores := []float32{1, 2, 3, 4, 5}
	if err := ApplyA9AttentionPredication(causalScores, 2, 0, negInf); err != nil {
		t.Fatalf("ApplyA9AttentionPredication causal: %v", err)
	}
	if causalScores[0] != 1 || causalScores[2] != 3 {
		t.Fatalf("unexpected kept causal scores: %v", causalScores)
	}
	if !math.IsInf(float64(causalScores[3]), -1) || !math.IsInf(float64(causalScores[4]), -1) {
		t.Fatalf("expected -Inf for masked future keys, got %v", causalScores[3:])
	}

	// Sliding window (window == 2), qPos == 3 over 5 keys -> keeps indices 2, 3.
	winScores := []float32{1, 2, 3, 4, 5}
	if err := ApplyA9AttentionPredication(winScores, 3, 2, negInf); err != nil {
		t.Fatalf("ApplyA9AttentionPredication window: %v", err)
	}
	if !math.IsInf(float64(winScores[0]), -1) || !math.IsInf(float64(winScores[1]), -1) {
		t.Fatalf("expected -Inf before window, got %v", winScores[:2])
	}
	if winScores[2] != 3 || winScores[3] != 4 || !math.IsInf(float64(winScores[4]), -1) {
		t.Fatalf("unexpected window scores: %v", winScores)
	}
}

func TestA9RouteExpertsBranchless(t *testing.T) {
	got, err := RouteA9ExpertsBranchless(
		[]float32{0.25, 0.5, 0.75, 0.125},
		[]int{3, 7, 3, 12},
		3,
	)
	if err != nil {
		t.Fatalf("RouteA9ExpertsBranchless: %v", err)
	}
	if math.Abs(float64(got-1.0)) > 1e-6 {
		t.Fatalf("got %v, want 1.0", got)
	}
	if _, err := RouteA9ExpertsBranchless([]float32{1}, []int{1, 2}, 1); err == nil {
		t.Fatal("expected error for mismatched slices")
	}
	if err := ApplyA9AttentionPredication([]float32{1}, -1, 0, -1e9); err == nil {
		t.Fatal("expected error for negative qPos")
	}
}
