package quantmatrix

import (
	"fmt"
	"math"
)

// AWQClipGridSearch finds the clip ratio in [0.5, 1.0] (step 0.05) for a weight
// row that minimizes activation-weighted output reconstruction error ||(w - Q(clip(w))) * x||_2^2.
// acts is laid out as [numTokens, len(weights)].
func AWQClipGridSearch(weights, acts []float64, numBits int) (float64, error) {
	cols := len(weights)
	if cols == 0 || len(acts) == 0 || len(acts)%cols != 0 {
		return 0, fmt.Errorf("quantmatrix: invalid weights/acts dimensions")
	}
	if numBits < 2 || numBits > 8 {
		return 0, fmt.Errorf("quantmatrix: numBits must be in [2,8], got %d", numBits)
	}
	rows := len(acts) / cols
	colEnergy := make([]float64, cols)
	for r := 0; r < rows; r++ {
		off := r * cols
		for c := 0; c < cols; c++ {
			x := acts[off+c]
			colEnergy[c] += x * x
		}
	}
	maxAbs := 0.0
	for _, w := range weights {
		if a := math.Abs(w); a > maxAbs {
			maxAbs = a
		}
	}
	if maxAbs == 0 {
		return 1.0, nil
	}
	qmax := float64((int(1) << (numBits - 1)) - 1)
	bestRatio := 1.0
	bestLoss := math.Inf(1)
	for step := 10; step <= 20; step++ {
		ratio := float64(step) * 0.05
		clipVal := maxAbs * ratio
		scale := clipVal / qmax
		if scale == 0 {
			continue
		}
		var loss float64
		for c, w := range weights {
			clamped := math.Max(-clipVal, math.Min(clipVal, w))
			q := math.Round(clamped / scale)
			d := w - q*scale
			loss += d * d * colEnergy[c]
		}
		if loss < bestLoss {
			bestLoss = loss
			bestRatio = ratio
		}
	}
	return bestRatio, nil
}
