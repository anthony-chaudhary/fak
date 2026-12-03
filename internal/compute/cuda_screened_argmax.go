package compute

import (
	"errors"
	"fmt"
	"math"
)

// ScreenedArgmaxCandidateCap is the default maximum number of surviving
// candidate rows before ScreenedArgmaxGreedy refuses with
// ErrScreenedArgmaxCapExceeded rather than silently truncating.
const ScreenedArgmaxCandidateCap = 4096

var (
	// ErrScreenedArgmaxInvalidShape reports mismatched dimensions or non-positive sizes.
	ErrScreenedArgmaxInvalidShape = errors.New("compute: screened argmax: invalid shape")
	// ErrScreenedArgmaxNonFinite reports NaN or Inf inputs, weights, or scales.
	ErrScreenedArgmaxNonFinite = errors.New("compute: screened argmax: non-finite input")
	// ErrScreenedArgmaxCapExceeded reports that more rows survived screening than
	// the configured candidate cap; callers must fall back to exact argmax.
	ErrScreenedArgmaxCapExceeded = errors.New("compute: screened argmax: candidate cap exceeded")
)

// ScreenedArgmaxPlane holds the INT8 quantized unembedding plane and per-row
// residual L2 error norms used to certify exact greedy argmax without reading
// full-precision rows for eliminated vocabulary entries.
type ScreenedArgmaxPlane struct {
	Vocab       int
	HiddenDim   int
	Int8Weights []int8    // [Vocab * HiddenDim]
	RowScales   []float32 // [Vocab]
	RowErrNorms []float32 // [Vocab] ||w_exact[v] - w_approx[v]||_2
}

// ScreenedArgmaxResult summarizes one screened greedy argmax invocation.
type ScreenedArgmaxResult struct {
	TokenID      int
	Score        float32
	Candidates   int
	UsedFallback bool
}

// BuildScreenedArgmaxPlane quantizes an exact [vocab, hiddenDim] FP32
// unembedding matrix into a symmetric per-row INT8 plane and computes the
// exact per-row L2 residual error norm ||w_exact[v] - w_approx[v]||_2.
func BuildScreenedArgmaxPlane(exactWeights []float32, vocab, hiddenDim int) (*ScreenedArgmaxPlane, error) {
	if vocab <= 0 || hiddenDim <= 0 || len(exactWeights) != vocab*hiddenDim {
		return nil, fmt.Errorf("%w: vocab=%d hiddenDim=%d len=%d", ErrScreenedArgmaxInvalidShape, vocab, hiddenDim, len(exactWeights))
	}
	int8W := make([]int8, len(exactWeights))
	scales := make([]float32, vocab)
	errNorms := make([]float32, vocab)

	for v := 0; v < vocab; v++ {
		row := exactWeights[v*hiddenDim : (v+1)*hiddenDim]
		var maxAbs float64
		for _, w := range row {
			if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
				return nil, fmt.Errorf("%w: weight at row %d", ErrScreenedArgmaxNonFinite, v)
			}
			aw := math.Abs(float64(w))
			if aw > maxAbs {
				maxAbs = aw
			}
		}
		scale := float32(0)
		if maxAbs > 0 {
			scale = float32(maxAbs / 127.0)
		}
		scales[v] = scale

		var errSq float64
		base := v * hiddenDim
		if scale == 0 {
			for d := 0; d < hiddenDim; d++ {
				diff := float64(row[d])
				errSq += diff * diff
			}
		} else {
			invScale := 1.0 / float64(scale)
			for d := 0; d < hiddenDim; d++ {
				q := math.Round(float64(row[d]) * invScale)
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				int8W[base+d] = int8(q)
				approx := float32(q) * scale
				diff := float64(row[d]) - float64(approx)
				errSq += diff * diff
			}
		}
		// Round up slightly to ensure float32 errNorms[v] never underestimates ||w_exact - w_approx||_2.
		errNorm := math.Sqrt(errSq)
		errNorms[v] = float32(math.Nextafter(errNorm, math.Inf(1)))
	}

	return &ScreenedArgmaxPlane{
		Vocab:       vocab,
		HiddenDim:   hiddenDim,
		Int8Weights: int8W,
		RowScales:   scales,
		RowErrNorms: errNorms,
	}, nil
}

// ScreenedArgmaxGreedy runs two-stage screened greedy argmax:
//  1. Compute approximate INT8 dot products and Cauchy-Schwarz residual bounds
//     for every vocabulary row, and find the maximum lower bound M_low.
//  2. Collect all rows whose upper bound >= M_low. If the count exceeds
//     candidateCap (default ScreenedArgmaxCandidateCap), return
//     ErrScreenedArgmaxCapExceeded rather than silently truncating.
//  3. Compute exact dot products only for surviving candidates, breaking ties
//     by lowest token ID.
func ScreenedArgmaxGreedy(
	plane *ScreenedArgmaxPlane,
	exactWeights []float32,
	x []float32,
	candidateCap int,
) (ScreenedArgmaxResult, error) {
	if plane == nil || plane.Vocab <= 0 || plane.HiddenDim <= 0 {
		return ScreenedArgmaxResult{}, ErrScreenedArgmaxInvalidShape
	}
	vocab := plane.Vocab
	hiddenDim := plane.HiddenDim
	if len(x) != hiddenDim ||
		len(exactWeights) != vocab*hiddenDim ||
		len(plane.Int8Weights) != vocab*hiddenDim ||
		len(plane.RowScales) != vocab ||
		len(plane.RowErrNorms) != vocab {
		return ScreenedArgmaxResult{}, ErrScreenedArgmaxInvalidShape
	}
	if candidateCap <= 0 {
		candidateCap = ScreenedArgmaxCandidateCap
	}

	var xSq float64
	for _, v := range x {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return ScreenedArgmaxResult{}, ErrScreenedArgmaxNonFinite
		}
		fv := float64(v)
		xSq += fv * fv
	}
	xNorm2 := math.Sqrt(xSq)

	upper := make([]float64, vocab)
	mLow := math.Inf(-1)

	for v := 0; v < vocab; v++ {
		scale := plane.RowScales[v]
		errNorm := plane.RowErrNorms[v]
		if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) ||
			math.IsNaN(float64(errNorm)) || math.IsInf(float64(errNorm), 0) || errNorm < 0 {
			return ScreenedArgmaxResult{}, ErrScreenedArgmaxNonFinite
		}
		row := plane.Int8Weights[v*hiddenDim : (v+1)*hiddenDim]
		var dot float64
		for d := 0; d < hiddenDim; d++ {
			dot += float64(row[d]) * float64(x[d])
		}
		approx := dot * float64(scale)
		errBound := float64(errNorm) * xNorm2
		// ULP slack covers float32 rounding in exact dot product.
		slack := math.Abs(approx)*1e-5 + 1e-6
		up := approx + errBound + slack
		lo := approx - errBound - slack
		upper[v] = up
		if lo > mLow {
			mLow = lo
		}
	}

	candidates := make([]int, 0, 64)
	for v := 0; v < vocab; v++ {
		if upper[v] >= mLow {
			candidates = append(candidates, v)
			if len(candidates) > candidateCap {
				return ScreenedArgmaxResult{Candidates: len(candidates)}, fmt.Errorf(
					"%w: %d > %d", ErrScreenedArgmaxCapExceeded, len(candidates), candidateCap,
				)
			}
		}
	}

	bestID := -1
	bestScore := float32(math.Inf(-1))
	for _, v := range candidates {
		row := exactWeights[v*hiddenDim : (v+1)*hiddenDim]
		var sum float32
		for d := 0; d < hiddenDim; d++ {
			sum += row[d] * x[d]
		}
		if math.IsNaN(float64(sum)) || math.IsInf(float64(sum), 0) {
			return ScreenedArgmaxResult{}, ErrScreenedArgmaxNonFinite
		}
		if bestID < 0 || sum > bestScore || (sum == bestScore && v < bestID) {
			bestScore = sum
			bestID = v
		}
	}

	return ScreenedArgmaxResult{
		TokenID:    bestID,
		Score:      bestScore,
		Candidates: len(candidates),
	}, nil
}

// ScreenedArgmaxWithFallback runs ScreenedArgmaxGreedy and falls back to exact
// full-vocabulary greedy argmax if the candidate cap is exceeded.
func ScreenedArgmaxWithFallback(
	plane *ScreenedArgmaxPlane,
	exactWeights []float32,
	x []float32,
	candidateCap int,
) (ScreenedArgmaxResult, error) {
	res, err := ScreenedArgmaxGreedy(plane, exactWeights, x, candidateCap)
	if err == nil {
		return res, nil
	}
	if !errors.Is(err, ErrScreenedArgmaxCapExceeded) {
		return ScreenedArgmaxResult{}, err
	}

	vocab := plane.Vocab
	hiddenDim := plane.HiddenDim
	bestID := -1
	bestScore := float32(math.Inf(-1))
	for v := 0; v < vocab; v++ {
		row := exactWeights[v*hiddenDim : (v+1)*hiddenDim]
		var sum float32
		for d := 0; d < hiddenDim; d++ {
			sum += row[d] * x[d]
		}
		if math.IsNaN(float64(sum)) || math.IsInf(float64(sum), 0) {
			return ScreenedArgmaxResult{}, ErrScreenedArgmaxNonFinite
		}
		if bestID < 0 || sum > bestScore || (sum == bestScore && v < bestID) {
			bestScore = sum
			bestID = v
		}
	}
	return ScreenedArgmaxResult{
		TokenID:      bestID,
		Score:        bestScore,
		Candidates:   vocab,
		UsedFallback: true,
	}, nil
}
