package quantmatrix

import (
	"fmt"
	"math"
)

// AWQLiteResult holds the per-input-channel activation-aware scales and quantized weights.
type AWQLiteResult struct {
	OutChannels int
	InChannels  int
	BestAlpha   float64
	Scales      []float64
	Dequantized []float64
	OutputLoss  float64
}

// AWQLiteSearch searches alpha in [0, 1] (nGrid steps, default 20) to form per-input-channel
// scales s_j = actMean_j^alpha (normalized by sqrt(min*max)) that minimize output reconstruction
// error ||(W - Q(W * diag(s)) * diag(s)^-1) * X^T||_F^2.
//
// weights is row-major [outCh, inCh]; acts is row-major [numTokens, inCh].
func AWQLiteSearch(
	weights []float64,
	acts []float64,
	outCh, inCh, groupSize, numBits, nGrid int,
	symmetric bool,
) (*AWQLiteResult, error) {
	if outCh < 1 || inCh < 1 || len(weights) != outCh*inCh {
		return nil, fmt.Errorf("quantmatrix: invalid weights shape outCh=%d inCh=%d len=%d", outCh, inCh, len(weights))
	}
	if len(acts) == 0 || len(acts)%inCh != 0 {
		return nil, fmt.Errorf("quantmatrix: acts length %d not divisible by inCh %d", len(acts), inCh)
	}
	if groupSize <= 0 {
		groupSize = inCh
	}
	if inCh%groupSize != 0 {
		return nil, fmt.Errorf("quantmatrix: inCh %d not divisible by groupSize %d", inCh, groupSize)
	}
	if numBits < 2 || numBits > 8 {
		return nil, fmt.Errorf("quantmatrix: numBits must be in [2,8], got %d", numBits)
	}
	if nGrid < 1 {
		nGrid = 20
	}

	numTokens := len(acts) / inCh
	actMean := make([]float64, inCh)
	for t := 0; t < numTokens; t++ {
		off := t * inCh
		for c := 0; c < inCh; c++ {
			actMean[c] += math.Abs(acts[off+c])
		}
	}
	for c := 0; c < inCh; c++ {
		actMean[c] /= float64(numTokens)
		if actMean[c] < 1e-6 {
			actMean[c] = 1e-6
		}
	}

	// Reference output [numTokens, outCh].
	refOut := make([]float64, numTokens*outCh)
	for t := 0; t < numTokens; t++ {
		xRow := acts[t*inCh : (t+1)*inCh]
		for r := 0; r < outCh; r++ {
			wRow := weights[r*inCh : (r+1)*inCh]
			var dot float64
			for c := 0; c < inCh; c++ {
				dot += wRow[c] * xRow[c]
			}
			refOut[t*outCh+r] = dot
		}
	}

	bestAlpha := 0.0
	bestLoss := math.Inf(1)
	bestScales := make([]float64, inCh)
	bestDQ := make([]float64, len(weights))

	scaledW := make([]float64, len(weights))
	candDQ := make([]float64, len(weights))

	for step := 0; step <= nGrid; step++ {
		alpha := float64(step) / float64(nGrid)
		scales := computeNormalizedScales(actMean, alpha)

		// Scale W by s_j, quantize per (row, group), and unscale by s_j.
		for r := 0; r < outCh; r++ {
			for c := 0; c < inCh; c++ {
				scaledW[r*inCh+c] = weights[r*inCh+c] * scales[c]
			}
			for g := 0; g < inCh; g += groupSize {
				quantizeGroupInPlace(
					scaledW[r*inCh+g:r*inCh+g+groupSize],
					candDQ[r*inCh+g:r*inCh+g+groupSize],
					numBits,
					symmetric,
				)
			}
			for c := 0; c < inCh; c++ {
				candDQ[r*inCh+c] /= scales[c]
			}
		}

		var loss float64
		for t := 0; t < numTokens; t++ {
			xRow := acts[t*inCh : (t+1)*inCh]
			for r := 0; r < outCh; r++ {
				dqRow := candDQ[r*inCh : (r+1)*inCh]
				var dot float64
				for c := 0; c < inCh; c++ {
					dot += dqRow[c] * xRow[c]
				}
				d := refOut[t*outCh+r] - dot
				loss += d * d
			}
		}

		if loss < bestLoss {
			bestLoss = loss
			bestAlpha = alpha
			copy(bestScales, scales)
			copy(bestDQ, candDQ)
		}
	}

	return &AWQLiteResult{
		OutChannels: outCh,
		InChannels:  inCh,
		BestAlpha:   bestAlpha,
		Scales:      bestScales,
		Dequantized: bestDQ,
		OutputLoss:  bestLoss,
	}, nil
}

func computeNormalizedScales(actMean []float64, alpha float64) []float64 {
	scales := make([]float64, len(actMean))
	minS := math.Inf(1)
	maxS := 0.0
	for i, m := range actMean {
		s := math.Pow(m, alpha)
		if s < 1e-6 {
			s = 1e-6
		}
		scales[i] = s
		if s < minS {
			minS = s
		}
		if s > maxS {
			maxS = s
		}
	}
	norm := math.Sqrt(minS * maxS)
	if norm > 0 {
		for i := range scales {
			scales[i] /= norm
		}
	}
	return scales
}

func quantizeGroupInPlace(src, dst []float64, numBits int, symmetric bool) {
	if symmetric {
		maxAbs := 0.0
		for _, v := range src {
			if a := math.Abs(v); a > maxAbs {
				maxAbs = a
			}
		}
		if maxAbs == 0 {
			for i := range dst {
				dst[i] = 0
			}
			return
		}
		qmax := float64((int(1) << (numBits - 1)) - 1)
		scale := maxAbs / qmax
		for i, v := range src {
			q := math.Max(-qmax, math.Min(qmax, math.Round(v/scale)))
			dst[i] = q * scale
		}
		return
	}

	minV, maxV := src[0], src[0]
	for _, v := range src[1:] {
		if v < minV {
			minV = v
		}
		if v > maxV {
			maxV = v
		}
	}
	if maxV == minV {
		for i := range dst {
			dst[i] = minV
		}
		return
	}
	qmax := float64((int(1) << numBits) - 1)
	scale := (maxV - minV) / qmax
	for i, v := range src {
		q := math.Max(0, math.Min(qmax, math.Round((v-minV)/scale)))
		dst[i] = minV + q*scale
	}
}
