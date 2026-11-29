package quantmatrix

import "fmt"

// SearchNMMagnitudeMask finds the per-group N:M structured sparsity mask (keeping
// the N largest-magnitude weights in each contiguous group of M elements) and
// returns the masked weights along with the boolean keep mask.
func SearchNMMagnitudeMask(weights []float64, n, m int) ([]float64, []bool, error) {
	if n <= 0 || m <= 0 || n > m {
		return nil, nil, fmt.Errorf("quantmatrix: invalid N:M sparsity %d:%d", n, m)
	}
	if len(weights) == 0 || len(weights)%m != 0 {
		return nil, nil, fmt.Errorf("quantmatrix: weights len %d must be non-empty and divisible by M=%d", len(weights), m)
	}
	masked := make([]float64, len(weights))
	keep := make([]bool, len(weights))
	for start := 0; start < len(weights); start += m {
		// Select top-n indices by |weight| within the M-element group.
		chosen := make([]bool, m)
		for pick := 0; pick < n; pick++ {
			bestIdx := -1
			bestMag := -1.0
			for j := 0; j < m; j++ {
				if chosen[j] {
					continue
				}
				mag := weights[start+j]
				if mag < 0 {
					mag = -mag
				}
				if mag > bestMag {
					bestMag = mag
					bestIdx = j
				}
			}
			if bestIdx >= 0 {
				chosen[bestIdx] = true
			}
		}
		for j := 0; j < m; j++ {
			if chosen[j] {
				keep[start+j] = true
				masked[start+j] = weights[start+j]
			}
		}
	}
	return masked, keep, nil
}
