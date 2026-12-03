package quantmatrix

import (
	"fmt"
	"math"
)

// AWQClipResult holds per-(row, block) optimal clip ratios and reconstructed weights.
type AWQClipResult struct {
	Rows        int
	Cols        int
	GroupSize   int
	ClipRatios  []float64
	Scales      []float64
	Zeros       []float64
	Dequantized []float64
	OutputLoss  float64
}

// AWQClipBlockSearch searches per-(channel, block) weight-amax clip ratios in [0.5, 1.0]
// with step 0.05 to minimize token output reconstruction error ||(w_block - Q(clip(w_block))) * x_block^T||_2^2.
//
// weights is row-major [rows, cols]; acts is row-major [numTokens, cols].
// If groupSize <= 0, the full row (cols) is treated as a single block.
func AWQClipBlockSearch(
	weights []float64,
	acts []float64,
	rows, cols, groupSize, numBits int,
	symmetric bool,
) (*AWQClipResult, error) {
	if rows < 1 || cols < 1 || len(weights) != rows*cols {
		return nil, fmt.Errorf("quantmatrix: invalid weights dimensions rows=%d cols=%d len=%d", rows, cols, len(weights))
	}
	if len(acts) == 0 || len(acts)%cols != 0 {
		return nil, fmt.Errorf("quantmatrix: acts length %d not divisible by cols %d", len(acts), cols)
	}
	if groupSize <= 0 {
		groupSize = cols
	}
	if cols%groupSize != 0 {
		return nil, fmt.Errorf("quantmatrix: cols %d not divisible by groupSize %d", cols, groupSize)
	}
	if numBits < 2 || numBits > 8 {
		return nil, fmt.Errorf("quantmatrix: numBits must be in [2,8], got %d", numBits)
	}

	numTokens := len(acts) / cols
	blocksPerRow := cols / groupSize
	totalBlocks := rows * blocksPerRow

	ratios := make([]float64, totalBlocks)
	scales := make([]float64, totalBlocks)
	zeros := make([]float64, totalBlocks)
	dequant := make([]float64, len(weights))

	var totalLoss float64
	for b := 0; b < blocksPerRow; b++ {
		colOff := b * groupSize
		for r := 0; r < rows; r++ {
			wBlock := weights[r*cols+colOff : r*cols+colOff+groupSize]
			// Compute reference block outputs over calibration tokens.
			refOut := make([]float64, numTokens)
			for t := 0; t < numTokens; t++ {
				xRow := acts[t*cols+colOff : t*cols+colOff+groupSize]
				var dot float64
				for j := 0; j < groupSize; j++ {
					dot += wBlock[j] * xRow[j]
				}
				refOut[t] = dot
			}

			bestRatio, bestScale, bestZero, bestDQ, bestLoss := searchBlockClipRatio(
				wBlock, acts, cols, colOff, numTokens, refOut, numBits, symmetric,
			)
			bIdx := r*blocksPerRow + b
			ratios[bIdx] = bestRatio
			scales[bIdx] = bestScale
			zeros[bIdx] = bestZero
			copy(dequant[r*cols+colOff:r*cols+colOff+groupSize], bestDQ)
			totalLoss += bestLoss
		}
	}

	return &AWQClipResult{
		Rows:        rows,
		Cols:        cols,
		GroupSize:   groupSize,
		ClipRatios:  ratios,
		Scales:      scales,
		Zeros:       zeros,
		Dequantized: dequant,
		OutputLoss:  totalLoss,
	}, nil
}

func searchBlockClipRatio(
	wBlock []float64,
	acts []float64,
	cols, colOff, numTokens int,
	refOut []float64,
	numBits int,
	symmetric bool,
) (bestRatio, bestScale, bestZero float64, bestDQ []float64, bestLoss float64) {
	groupSize := len(wBlock)
	maxAbs := 0.0
	for _, w := range wBlock {
		if a := math.Abs(w); a > maxAbs {
			maxAbs = a
		}
	}
	if maxAbs == 0 {
		return 1.0, 0, 0, make([]float64, groupSize), 0
	}

	bestRatio = 1.0
	bestLoss = math.Inf(1)
	bestDQ = make([]float64, groupSize)
	candDQ := make([]float64, groupSize)

	for step := 10; step <= 20; step++ {
		ratio := float64(step) * 0.05
		var scale, zero float64
		if symmetric {
			clipVal := maxAbs * ratio
			qmax := float64((int(1) << (numBits - 1)) - 1)
			scale = clipVal / qmax
			if scale == 0 {
				continue
			}
			for j, w := range wBlock {
				clamped := math.Max(-clipVal, math.Min(clipVal, w))
				q := math.Max(-qmax, math.Min(qmax, math.Round(clamped/scale)))
				candDQ[j] = q * scale
			}
		} else {
			minW, maxW := wBlock[0], wBlock[0]
			for _, w := range wBlock[1:] {
				if w < minW {
					minW = w
				}
				if w > maxW {
					maxW = w
				}
			}
			mid := 0.5 * (maxW + minW)
			halfSpan := 0.5 * (maxW - minW) * ratio
			lo := mid - halfSpan
			hi := mid + halfSpan
			qmax := float64((int(1) << numBits) - 1)
			scale = (hi - lo) / qmax
			zero = lo
			if scale == 0 {
				for j := range candDQ {
					candDQ[j] = lo
				}
			} else {
				for j, w := range wBlock {
					clamped := math.Max(lo, math.Min(hi, w))
					q := math.Max(0, math.Min(qmax, math.Round((clamped-lo)/scale)))
					candDQ[j] = lo + q*scale
				}
			}
		}

		var loss float64
		for t := 0; t < numTokens; t++ {
			xRow := acts[t*cols+colOff : t*cols+colOff+groupSize]
			var dot float64
			for j := 0; j < groupSize; j++ {
				dot += candDQ[j] * xRow[j]
			}
			d := refOut[t] - dot
			loss += d * d
		}
		if loss < bestLoss {
			bestLoss = loss
			bestRatio = ratio
			bestScale = scale
			bestZero = zero
			copy(bestDQ, candDQ)
		}
	}
	return bestRatio, bestScale, bestZero, bestDQ, bestLoss
}
