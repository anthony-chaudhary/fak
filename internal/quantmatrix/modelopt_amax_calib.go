package quantmatrix

import (
	"fmt"
	"math"
)

// CalibrateAmaxMSE sweeps candidate amax values in [minFrac*maxAbs, maxAbs] and
// returns the threshold that minimizes MSE under symmetric uniform quantization.
func CalibrateAmaxMSE(values []float64, numBits, steps int) (float64, error) {
	if len(values) == 0 {
		return 0, fmt.Errorf("quantmatrix: empty values")
	}
	if numBits < 2 || numBits > 16 {
		return 0, fmt.Errorf("quantmatrix: numBits must be in [2,16], got %d", numBits)
	}
	if steps < 1 {
		steps = 20
	}
	maxAbs := 0.0
	for _, v := range values {
		if a := math.Abs(v); a > maxAbs {
			maxAbs = a
		}
	}
	if maxAbs == 0 {
		return 0, nil
	}
	qmax := float64((int(1) << (numBits - 1)) - 1)
	bestAmax := maxAbs
	bestErr := math.Inf(1)
	for s := 1; s <= steps; s++ {
		cand := maxAbs * float64(s) / float64(steps)
		scale := cand / qmax
		if scale == 0 {
			continue
		}
		var mse float64
		for _, v := range values {
			clamped := math.Max(-cand, math.Min(cand, v))
			q := math.Round(clamped / scale)
			diff := v - q*scale
			mse += diff * diff
		}
		if mse < bestErr {
			bestErr = mse
			bestAmax = cand
		}
	}
	return bestAmax, nil
}

// CalibrateAmaxEntropy selects the histogram cutoff amax minimizing KL divergence
// between the original positive-magnitude distribution and its quantized bins.
func CalibrateAmaxEntropy(hist []float64, binWidth float64, targetBins int) (float64, error) {
	if len(hist) < targetBins || targetBins < 2 || binWidth <= 0 {
		return 0, fmt.Errorf("quantmatrix: invalid histogram calibration args")
	}
	total := 0.0
	for _, c := range hist {
		if c < 0 {
			return 0, fmt.Errorf("quantmatrix: negative histogram count")
		}
		total += c
	}
	if total == 0 {
		return 0, nil
	}
	bestIdx := len(hist)
	bestKL := math.Inf(1)
	for i := targetBins; i <= len(hist); i++ {
		kl := klForCutoff(hist, i, targetBins)
		if kl < bestKL {
			bestKL = kl
			bestIdx = i
		}
	}
	return float64(bestIdx) * binWidth, nil
}

func klForCutoff(hist []float64, cutoff, targetBins int) float64 {
	var tailSum float64
	for j := cutoff; j < len(hist); j++ {
		tailSum += hist[j]
	}
	p := make([]float64, cutoff)
	copy(p, hist[:cutoff])
	if cutoff > 0 {
		p[cutoff-1] += tailSum
	}
	step := float64(cutoff) / float64(targetBins)
	q := make([]float64, cutoff)
	for b := 0; b < targetBins; b++ {
		lo := int(math.Floor(float64(b) * step))
		hi := int(math.Floor(float64(b+1) * step))
		if hi <= lo {
			hi = lo + 1
		}
		if hi > cutoff {
			hi = cutoff
		}
		var sum float64
		var nonZero int
		for j := lo; j < hi; j++ {
			sum += p[j]
			if p[j] > 0 {
				nonZero++
			}
		}
		if nonZero == 0 {
			continue
		}
		avg := sum / float64(nonZero)
		for j := lo; j < hi; j++ {
			if p[j] > 0 {
				q[j] = avg
			}
		}
	}
	var kl float64
	for j := 0; j < cutoff; j++ {
		if p[j] > 0 && q[j] > 0 {
			kl += p[j] * math.Log(p[j]/q[j])
		}
	}
	return kl
}
