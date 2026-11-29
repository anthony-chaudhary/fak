package quantmatrix

import (
	"fmt"
	"math"
)

// IMatrixAccumulator collects per-column second moments E[x^2] across calibration batches.
type IMatrixAccumulator struct {
	sumSq []float64
	count int64
}

// NewIMatrixAccumulator allocates an accumulator for numCols input features.
func NewIMatrixAccumulator(numCols int) (*IMatrixAccumulator, error) {
	if numCols < 1 {
		return nil, fmt.Errorf("quantmatrix: numCols must be >= 1, got %d", numCols)
	}
	return &IMatrixAccumulator{sumSq: make([]float64, numCols)}, nil
}

// Observe adds a flattened [batch, numCols] activation slice to the second-moment stats.
func (a *IMatrixAccumulator) Observe(acts []float64) error {
	cols := len(a.sumSq)
	if len(acts) == 0 || len(acts)%cols != 0 {
		return fmt.Errorf("quantmatrix: acts len %d not divisible by %d", len(acts), cols)
	}
	rows := len(acts) / cols
	for r := 0; r < rows; r++ {
		off := r * cols
		for c := 0; c < cols; c++ {
			v := acts[off+c]
			a.sumSq[c] += v * v
		}
	}
	a.count += int64(rows)
	return nil
}

// SecondMoment returns the per-column E[x^2] importance vector.
func (a *IMatrixAccumulator) SecondMoment() []float64 {
	out := make([]float64, len(a.sumSq))
	if a.count == 0 {
		return out
	}
	inv := 1.0 / float64(a.count)
	for i, s := range a.sumSq {
		out[i] = s * inv
	}
	return out
}

// QuantizeWithIMatrix selects the symmetric uniform scale minimizing importance-weighted
// squared error sum_j imp[j]*(w[j]-q_j*scale)^2 and returns (dequantized, scale).
func QuantizeWithIMatrix(weights, importance []float64, numBits, steps int) ([]float64, float64, error) {
	if len(weights) == 0 || len(weights) != len(importance) {
		return nil, 0, fmt.Errorf("quantmatrix: weights/importance length mismatch")
	}
	if numBits < 2 || numBits > 8 {
		return nil, 0, fmt.Errorf("quantmatrix: numBits must be in [2,8], got %d", numBits)
	}
	if steps < 1 {
		steps = 20
	}
	maxAbs := 0.0
	for _, w := range weights {
		if a := math.Abs(w); a > maxAbs {
			maxAbs = a
		}
	}
	if maxAbs == 0 {
		return make([]float64, len(weights)), 0, nil
	}
	qmax := float64((int(1) << (numBits - 1)) - 1)
	bestScale := maxAbs / qmax
	bestLoss := math.Inf(1)
	for s := 1; s <= steps; s++ {
		cand := (maxAbs * float64(s) / float64(steps)) / qmax
		if cand == 0 {
			continue
		}
		var loss float64
		for i, w := range weights {
			q := math.Max(-qmax, math.Min(qmax, math.Round(w/cand)))
			d := w - q*cand
			loss += importance[i] * d * d
		}
		if loss < bestLoss {
			bestLoss = loss
			bestScale = cand
		}
	}
	dequant := make([]float64, len(weights))
	for i, w := range weights {
		q := math.Max(-qmax, math.Min(qmax, math.Round(w/bestScale)))
		dequant[i] = q * bestScale
	}
	return dequant, bestScale, nil
}
