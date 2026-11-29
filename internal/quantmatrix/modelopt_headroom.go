package quantmatrix

import (
	"fmt"
	"math"
	"sort"
)

// ComputeActHeadroomGlobalScale computes an outlier-guarded global scale:
// max(rho * anchor, upper), where anchor is the 1st-percentile block amax and
// upper is the 99.99th-percentile absolute activation value.
func ComputeActHeadroomGlobalScale(activations []float64, blockSize int, rho float64) (float64, error) {
	if len(activations) == 0 {
		return 0, fmt.Errorf("quantmatrix: empty activations")
	}
	if blockSize < 1 {
		return 0, fmt.Errorf("quantmatrix: blockSize must be >= 1, got %d", blockSize)
	}
	if rho <= 0 {
		return 0, fmt.Errorf("quantmatrix: rho must be positive, got %v", rho)
	}

	absVals := make([]float64, len(activations))
	for i, v := range activations {
		absVals[i] = math.Abs(v)
	}

	var blockAmaxes []float64
	for start := 0; start < len(absVals); start += blockSize {
		end := start + blockSize
		if end > len(absVals) {
			end = len(absVals)
		}
		mx := 0.0
		for _, v := range absVals[start:end] {
			if v > mx {
				mx = v
			}
		}
		blockAmaxes = append(blockAmaxes, mx)
	}

	anchor := percentileSorted(blockAmaxes, 0.01)
	upper := percentileSorted(absVals, 0.9999)
	return math.Max(rho*anchor, upper), nil
}

func percentileSorted(vals []float64, q float64) float64 {
	cp := make([]float64, len(vals))
	copy(cp, vals)
	sort.Float64s(cp)
	if len(cp) == 1 {
		return cp[0]
	}
	pos := q * float64(len(cp)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return cp[lo]
	}
	frac := pos - float64(lo)
	return cp[lo]*(1-frac) + cp[hi]*frac
}
