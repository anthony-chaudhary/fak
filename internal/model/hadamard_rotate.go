package model

import (
	"fmt"
	"math"
)

type ErrNotPowerOfTwo struct {
	N int
}

func (e ErrNotPowerOfTwo) Error() string {
	return fmt.Sprintf("model: hadamard transform needs a power-of-two length, got %d", e.N)
}

// isPowerOfTwo reports whether n is a positive power of two (1, 2, 4, 8, ...).
func isPowerOfTwo(n int) bool {
	return n > 0 && n&(n-1) == 0
}

func walshHadamardForward(v []float32) {
	n := len(v)
	for span := 1; span < n; span *= 2 {
		for base := 0; base < n; base += span * 2 {
			for j := base; j < base+span; j++ {
				a := v[j]
				b := v[j+span]
				v[j] = a + b
				v[j+span] = a - b
			}
		}
	}
}

func HadamardTransform(vec []float32) error {
	n := len(vec)
	if !isPowerOfTwo(n) {
		return ErrNotPowerOfTwo{N: n}
	}
	if n == 1 {
		// Normalized H_1 is [1]: an identity, nothing to spread.
		return nil
	}
	walshHadamardForward(vec)
	scale := float32(1.0 / math.Sqrt(float64(n)))
	for i := range vec {
		vec[i] *= scale
	}
	return nil
}

func HadamardRotate(vec []float32) error { return HadamardTransform(vec) }

func HadamardInverse(vec []float32) error { return HadamardTransform(vec) }

func MaxAbs(vec []float32) float32 {
	var peak float32
	for _, x := range vec {
		if a := float32(math.Abs(float64(x))); a > peak {
			peak = a
		}
	}
	return peak
}

func OutlierRatio(vec []float32) float64 {
	if len(vec) == 0 {
		return 0
	}
	var peak, sum float64
	for _, x := range vec {
		a := math.Abs(float64(x))
		sum += a
		if a > peak {
			peak = a
		}
	}
	mean := sum / float64(len(vec))
	if mean == 0 {
		return 0
	}
	return peak / mean
}
