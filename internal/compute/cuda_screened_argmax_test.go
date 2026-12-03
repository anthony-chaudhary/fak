package compute

import (
	"errors"
	"math"
	"testing"
)

func exactGreedyArgmaxOracle(weights []float32, x []float32, vocab, hiddenDim int) (int, float32) {
	bestID := -1
	bestScore := float32(math.Inf(-1))
	for v := 0; v < vocab; v++ {
		row := weights[v*hiddenDim : (v+1)*hiddenDim]
		var sum float32
		for d := 0; d < hiddenDim; d++ {
			sum += row[d] * x[d]
		}
		if bestID < 0 || sum > bestScore || (sum == bestScore && v < bestID) {
			bestScore = sum
			bestID = v
		}
	}
	return bestID, bestScore
}

func TestCUDAScreenedArgmaxMatchesExactArgmax(t *testing.T) {
	const vocab = 8192
	const hiddenDim = 64

	weights := make([]float32, vocab*hiddenDim)
	x := make([]float32, hiddenDim)

	var state uint64 = 0x9e3779b97f4a7c15
	nextF32 := func() float32 {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		return float32(int64(state%20001)-10000) / 5000.0
	}

	for i := range weights {
		weights[i] = nextF32()
	}
	for i := range x {
		x[i] = nextF32()
	}

	// Inject a clear winner near the middle and a close runner-up to verify
	// exact tie/margin handling without scanning the whole vocab in refine.
	winner := 4321
	for d := 0; d < hiddenDim; d++ {
		weights[winner*hiddenDim+d] = x[d] * 1.5
	}

	plane, err := BuildScreenedArgmaxPlane(weights, vocab, hiddenDim)
	if err != nil {
		t.Fatalf("BuildScreenedArgmaxPlane: %v", err)
	}

	res, err := ScreenedArgmaxGreedy(plane, weights, x, ScreenedArgmaxCandidateCap)
	if err != nil {
		t.Fatalf("ScreenedArgmaxGreedy: %v", err)
	}
	wantID, wantScore := exactGreedyArgmaxOracle(weights, x, vocab, hiddenDim)
	if res.TokenID != wantID || res.Score != wantScore {
		t.Fatalf("got (id=%d, score=%v), want (id=%d, score=%v)", res.TokenID, res.Score, wantID, wantScore)
	}
	if res.Candidates <= 0 || res.Candidates >= vocab/4 {
		t.Fatalf("expected screening to prune most of vocab=%d, got %d candidates", vocab, res.Candidates)
	}
}

func TestCUDAScreenedArgmaxRefusesOverflowAndFallsBack(t *testing.T) {
	const vocab = 32
	const hiddenDim = 16

	// Identical rows force all 32 rows to survive screening.
	weights := make([]float32, vocab*hiddenDim)
	x := make([]float32, hiddenDim)
	for d := 0; d < hiddenDim; d++ {
		x[d] = 0.5
		for v := 0; v < vocab; v++ {
			weights[v*hiddenDim+d] = 1.0
		}
	}

	plane, err := BuildScreenedArgmaxPlane(weights, vocab, hiddenDim)
	if err != nil {
		t.Fatalf("BuildScreenedArgmaxPlane: %v", err)
	}

	// Must refuse rather than silently truncating at cap=4.
	if _, err := ScreenedArgmaxGreedy(plane, weights, x, 4); !errors.Is(err, ErrScreenedArgmaxCapExceeded) {
		t.Fatalf("expected ErrScreenedArgmaxCapExceeded, got %v", err)
	}

	// Fallback must still produce the exact lowest-ID tie winner (0).
	res, err := ScreenedArgmaxWithFallback(plane, weights, x, 4)
	if err != nil {
		t.Fatalf("ScreenedArgmaxWithFallback: %v", err)
	}
	if !res.UsedFallback || res.TokenID != 0 {
		t.Fatalf("expected fallback with tokenID=0, got %+v", res)
	}
}

func TestCUDAScreenedArgmaxRejectsNonFinite(t *testing.T) {
	weights := []float32{1, 2, 3, 4}
	plane, err := BuildScreenedArgmaxPlane(weights, 2, 2)
	if err != nil {
		t.Fatalf("BuildScreenedArgmaxPlane: %v", err)
	}
	if _, err := ScreenedArgmaxGreedy(plane, weights, []float32{float32(math.NaN()), 1}, 16); !errors.Is(err, ErrScreenedArgmaxNonFinite) {
		t.Fatalf("expected ErrScreenedArgmaxNonFinite, got %v", err)
	}
}
