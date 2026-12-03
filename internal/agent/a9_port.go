package agent

import (
	"fmt"
	"math"
)

// A9MaskFloat32 selects onTrue when (mask & 1) == 1 and onFalse when 0 using
// bitwise predication, avoiding branches and preserving -Inf/NaN bit patterns.
func A9MaskFloat32(mask uint32, onTrue, onFalse float32) float32 {
	m := -uint32(mask & 1)
	tb := math.Float32bits(onTrue)
	fb := math.Float32bits(onFalse)
	return math.Float32frombits((tb & m) | (fb & ^m))
}

// A9CausalMask returns 1 when 0 <= kPos <= qPos, and 0 otherwise, without branches.
func A9CausalMask(qPos, kPos int) uint32 {
	nonNegQ := ^(uint64(qPos) >> 63) & 1
	nonNegK := ^(uint64(kPos) >> 63) & 1
	le := ^(uint64(qPos-kPos) >> 63) & 1
	return uint32(nonNegQ & nonNegK & le)
}

// A9SlidingWindowMask returns 1 when 0 <= kPos <= qPos, window > 0, and
// qPos-kPos < window, and 0 otherwise, without branches.
func A9SlidingWindowMask(qPos, kPos, window int) uint32 {
	causal := uint64(A9CausalMask(qPos, kPos))
	posWin := ((uint64(window) >> 63) ^ 1) & (uint64(-window) >> 63)
	inWin := (uint64((qPos-kPos)-window) >> 63) & 1
	return uint32(causal & posWin & inWin)
}

// ApplyA9AttentionPredication applies branch-free causal (and optional
// sliding-window when window > 0) predication to scores in place.
func ApplyA9AttentionPredication(scores []float32, qPos, window int, negInf float32) error {
	if qPos < 0 {
		return fmt.Errorf("a9 predication: qPos must be >= 0, got %d", qPos)
	}
	if window < 0 {
		return fmt.Errorf("a9 predication: window must be >= 0, got %d", window)
	}
	useWindow := uint32((uint64(-window) >> 63) & 1)
	for kPos := range scores {
		causal := A9CausalMask(qPos, kPos)
		win := A9SlidingWindowMask(qPos, kPos, window)
		keep := (win & useWindow) | (causal & (useWindow ^ 1))
		scores[kPos] = A9MaskFloat32(keep, scores[kPos], negInf)
	}
	return nil
}

// RouteA9ExpertsBranchless sums routing weights matching targetExpert using
// arithmetic/bitwise equality predication without control-flow branches.
func RouteA9ExpertsBranchless(weights []float32, expertIDs []int, targetExpert int) (float32, error) {
	if len(weights) != len(expertIDs) {
		return 0, fmt.Errorf("a9 routing: weights len %d != expertIDs len %d", len(weights), len(expertIDs))
	}
	var acc float32
	for i, id := range expertIDs {
		diff := uint64(id ^ targetExpert)
		// eq is 1 iff diff == 0, else 0 (since (diff | -diff) has MSB 1 iff diff != 0).
		eq := uint32((^(diff | -diff) >> 63) & 1)
		acc += A9MaskFloat32(eq, weights[i], 0)
	}
	return acc, nil
}
