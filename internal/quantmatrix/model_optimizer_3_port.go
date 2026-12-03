package quantmatrix

import (
	"fmt"
	"math"
)

// SecondMomentEncoder collects per-column E[x^2] across calibration batches
// and performs blockwise importance-weighted weight encoding.
type SecondMomentEncoder struct {
	numCols int
	sumSq   []float64
	samples int64
}

// IMatrixEncodedMatrix stores the result of importance-weighted blockwise encoding.
type IMatrixEncodedMatrix struct {
	Rows        int
	Cols        int
	BlockSize   int
	Dequantized []float64
	Scales      []float64
	Zeros       []float64
	WeightedMSE float64
}

// NewSecondMomentEncoder creates an encoder for numCols input channels.
func NewSecondMomentEncoder(numCols int) (*SecondMomentEncoder, error) {
	if numCols < 1 {
		return nil, fmt.Errorf("quantmatrix: numCols must be >= 1, got %d", numCols)
	}
	return &SecondMomentEncoder{
		numCols: numCols,
		sumSq:   make([]float64, numCols),
	}, nil
}

// AccumulateBatch records a flattened [batch, numCols] activation tensor into E[x^2].
func (e *SecondMomentEncoder) AccumulateBatch(acts []float64) error {
	if len(acts) == 0 || len(acts)%e.numCols != 0 {
		return fmt.Errorf("quantmatrix: acts length %d not divisible by numCols %d", len(acts), e.numCols)
	}
	rows := len(acts) / e.numCols
	for r := 0; r < rows; r++ {
		off := r * e.numCols
		for c := 0; c < e.numCols; c++ {
			v := acts[off+c]
			e.sumSq[c] += v * v
		}
	}
	e.samples += int64(rows)
	return nil
}

// Importance returns the per-column E[x^2] importance vector.
func (e *SecondMomentEncoder) Importance() []float64 {
	out := make([]float64, e.numCols)
	if e.samples == 0 {
		return out
	}
	inv := 1.0 / float64(e.samples)
	for i, s := range e.sumSq {
		out[i] = s * inv
	}
	return out
}

// EncodeMatrix quantizes a row-major [rows, cols] weight matrix in blocks of blockSize
// columns, selecting per-block scales (and zero points when symmetric == false) that
// minimize importance-weighted squared error sum_j imp[j]*(w[j]-dequant[j])^2.
func (e *SecondMomentEncoder) EncodeMatrix(
	weights []float64,
	rows, cols, blockSize, numBits int,
	symmetric bool,
) (*IMatrixEncodedMatrix, error) {
	if rows < 1 || cols != e.numCols || len(weights) != rows*cols {
		return nil, fmt.Errorf("quantmatrix: invalid matrix dimensions rows=%d cols=%d len=%d", rows, cols, len(weights))
	}
	if blockSize < 1 || cols%blockSize != 0 {
		return nil, fmt.Errorf("quantmatrix: cols %d not divisible by blockSize %d", cols, blockSize)
	}
	if numBits < 2 || numBits > 8 {
		return nil, fmt.Errorf("quantmatrix: numBits must be in [2,8], got %d", numBits)
	}

	imp := e.Importance()
	blocksPerRow := cols / blockSize
	totalBlocks := rows * blocksPerRow
	dequant := make([]float64, len(weights))
	scales := make([]float64, totalBlocks)
	zeros := make([]float64, totalBlocks)

	var totalWeightedErr, totalImp float64
	for r := 0; r < rows; r++ {
		for b := 0; b < blocksPerRow; b++ {
			off := r*cols + b*blockSize
			wBlock := weights[off : off+blockSize]
			iBlock := imp[b*blockSize : (b+1)*blockSize]

			var scale, zero float64
			var dqBlock []float64
			if symmetric {
				dqBlock, scale = encodeBlockSymmetricIMatrix(wBlock, iBlock, numBits)
			} else {
				dqBlock, scale, zero = encodeBlockAsymmetricIMatrix(wBlock, iBlock, numBits)
			}
			copy(dequant[off:off+blockSize], dqBlock)
			bIdx := r*blocksPerRow + b
			scales[bIdx] = scale
			zeros[bIdx] = zero

			for j := 0; j < blockSize; j++ {
				d := wBlock[j] - dqBlock[j]
				totalWeightedErr += iBlock[j] * d * d
				totalImp += iBlock[j]
			}
		}
	}

	wmse := 0.0
	if totalImp > 0 {
		wmse = totalWeightedErr / totalImp
	}

	return &IMatrixEncodedMatrix{
		Rows:        rows,
		Cols:        cols,
		BlockSize:   blockSize,
		Dequantized: dequant,
		Scales:      scales,
		Zeros:       zeros,
		WeightedMSE: wmse,
	}, nil
}

func encodeBlockSymmetricIMatrix(wBlock, iBlock []float64, numBits int) ([]float64, float64) {
	maxAbs := 0.0
	for _, w := range wBlock {
		if a := math.Abs(w); a > maxAbs {
			maxAbs = a
		}
	}
	if maxAbs == 0 {
		return make([]float64, len(wBlock)), 0
	}
	qmax := float64((int(1) << (numBits - 1)) - 1)
	bestScale := maxAbs / qmax
	bestLoss := math.Inf(1)

	const steps = 24
	for s := 1; s <= steps; s++ {
		cand := (maxAbs * float64(s) / float64(steps)) / qmax
		if cand == 0 {
			continue
		}
		var loss float64
		for j, w := range wBlock {
			q := math.Max(-qmax, math.Min(qmax, math.Round(w/cand)))
			d := w - q*cand
			loss += iBlock[j] * d * d
		}
		if loss < bestLoss {
			bestLoss = loss
			bestScale = cand
		}
	}

	dq := make([]float64, len(wBlock))
	for j, w := range wBlock {
		q := math.Max(-qmax, math.Min(qmax, math.Round(w/bestScale)))
		dq[j] = q * bestScale
	}
	return dq, bestScale
}

func encodeBlockAsymmetricIMatrix(wBlock, iBlock []float64, numBits int) ([]float64, float64, float64) {
	minW, maxW := wBlock[0], wBlock[0]
	for _, w := range wBlock[1:] {
		if w < minW {
			minW = w
		}
		if w > maxW {
			maxW = w
		}
	}
	if maxW == minW {
		dq := make([]float64, len(wBlock))
		for i := range dq {
			dq[i] = minW
		}
		return dq, 0, minW
	}
	qmax := float64((int(1) << numBits) - 1)
	bestScale := (maxW - minW) / qmax
	bestZero := minW
	bestLoss := math.Inf(1)

	const steps = 20
	span := maxW - minW
	mid := 0.5 * (maxW + minW)
	for s := 1; s <= steps; s++ {
		halfSpan := 0.5 * span * float64(s) / float64(steps)
		lo := mid - halfSpan
		scale := (2.0 * halfSpan) / qmax
		if scale <= 0 {
			continue
		}
		var loss float64
		for j, w := range wBlock {
			q := math.Max(0, math.Min(qmax, math.Round((w-lo)/scale)))
			d := w - (lo + q*scale)
			loss += iBlock[j] * d * d
		}
		if loss < bestLoss {
			bestLoss = loss
			bestScale = scale
			bestZero = lo
		}
	}

	dq := make([]float64, len(wBlock))
	for j, w := range wBlock {
		q := math.Max(0, math.Min(qmax, math.Round((w-bestZero)/bestScale)))
		dq[j] = bestZero + q*bestScale
	}
	return dq, bestScale, bestZero
}
