package quantmatrix

import (
	"fmt"
	"math"
)

// LocalHessianAccumulator accumulates per-column-block Hessian matrices
// H_b = sum(X_b^T * X_b) over calibration activation batches.
type LocalHessianAccumulator struct {
	numCols    int
	blockSize  int
	numBlocks  int
	numSamples int
	blocks     [][]float64
}

// NewLocalHessianAccumulator constructs a blockwise Hessian accumulator for
// numCols input features partitioned into contiguous blocks of blockSize (e.g. 16 or 32).
func NewLocalHessianAccumulator(numCols, blockSize int) (*LocalHessianAccumulator, error) {
	if numCols <= 0 || blockSize <= 0 || numCols%blockSize != 0 {
		return nil, fmt.Errorf("quantmatrix: numCols (%d) must be positive and divisible by blockSize (%d)", numCols, blockSize)
	}
	numBlocks := numCols / blockSize
	blocks := make([][]float64, numBlocks)
	for b := 0; b < numBlocks; b++ {
		blocks[b] = make([]float64, blockSize*blockSize)
	}
	return &LocalHessianAccumulator{
		numCols:   numCols,
		blockSize: blockSize,
		numBlocks: numBlocks,
		blocks:    blocks,
	}, nil
}

// NumCols returns the total number of columns tracked by the accumulator.
func (a *LocalHessianAccumulator) NumCols() int { return a.numCols }

// BlockSize returns the number of columns per Hessian block.
func (a *LocalHessianAccumulator) BlockSize() int { return a.blockSize }

// NumBlocks returns the number of column blocks.
func (a *LocalHessianAccumulator) NumBlocks() int { return a.numBlocks }

// NumSamples returns the total number of activation rows observed.
func (a *LocalHessianAccumulator) NumSamples() int { return a.numSamples }

// Observe accumulates H_b += X_b^T * X_b from a row-major [rows x numCols] activation slice.
func (a *LocalHessianAccumulator) Observe(acts []float64) error {
	if len(acts) == 0 || len(acts)%a.numCols != 0 {
		return fmt.Errorf("quantmatrix: activations len %d must be non-empty and divisible by numCols=%d", len(acts), a.numCols)
	}
	rows := len(acts) / a.numCols
	bs := a.blockSize
	for r := 0; r < rows; r++ {
		rowBase := r * a.numCols
		for b := 0; b < a.numBlocks; b++ {
			colBase := rowBase + b*bs
			h := a.blocks[b]
			for i := 0; i < bs; i++ {
				xi := acts[colBase+i]
				if xi == 0 {
					continue
				}
				h[i*bs+i] += xi * xi
				for j := i + 1; j < bs; j++ {
					prod := xi * acts[colBase+j]
					h[i*bs+j] += prod
					h[j*bs+i] += prod
				}
			}
		}
	}
	a.numSamples += rows
	return nil
}

// BlockHessian returns a copy of the [blockSize x blockSize] Hessian for blockIdx.
func (a *LocalHessianAccumulator) BlockHessian(blockIdx int) ([]float64, error) {
	if blockIdx < 0 || blockIdx >= a.numBlocks {
		return nil, fmt.Errorf("quantmatrix: block index %d out of range [0,%d)", blockIdx, a.numBlocks)
	}
	out := make([]float64, len(a.blocks[blockIdx]))
	copy(out, a.blocks[blockIdx])
	return out, nil
}

// LocalHessianScaleConfig configures per-block Hessian-weighted scale search.
type LocalHessianScaleConfig struct {
	NumBits  int
	Steps    int
	MinRatio float64
}

// DefaultLocalHessianScaleConfig returns default 4-bit, 20-step search parameters.
func DefaultLocalHessianScaleConfig() LocalHessianScaleConfig {
	return LocalHessianScaleConfig{
		NumBits:  4,
		Steps:    20,
		MinRatio: 0.25,
	}
}

// LocalHessianBlockResult holds the selected amax/scale and Hessian loss for one column block.
type LocalHessianBlockResult struct {
	BlockIndex    int
	BestAmax      float64
	Scale         float64
	HessianLoss   float64
	PlainAmaxLoss float64
}

// SearchBlockScales searches per-block symmetric quantization scales minimizing
// sum_r dw_r^T * H_b * dw_r for a [rows x numCols] row-major weight matrix.
func (a *LocalHessianAccumulator) SearchBlockScales(weights []float64, rows int, cfg LocalHessianScaleConfig) ([]LocalHessianBlockResult, []float64, error) {
	if rows <= 0 || len(weights) != rows*a.numCols {
		return nil, nil, fmt.Errorf("quantmatrix: weights len %d must equal rows(%d)*numCols(%d)", len(weights), rows, a.numCols)
	}
	if cfg.NumBits < 2 || cfg.NumBits > 16 {
		return nil, nil, fmt.Errorf("quantmatrix: NumBits must be in [2,16], got %d", cfg.NumBits)
	}
	steps := cfg.Steps
	if steps < 1 {
		steps = 20
	}
	minRatio := cfg.MinRatio
	if minRatio <= 0 || minRatio > 1 {
		minRatio = 0.25
	}

	qmax := float64((int(1) << (cfg.NumBits - 1)) - 1)
	bs := a.blockSize
	quantized := make([]float64, len(weights))
	results := make([]LocalHessianBlockResult, a.numBlocks)

	dw := make([]float64, bs)
	for b := 0; b < a.numBlocks; b++ {
		h := a.blocks[b]
		colStart := b * bs
		maxAbs := 0.0
		for r := 0; r < rows; r++ {
			rowOff := r*a.numCols + colStart
			for j := 0; j < bs; j++ {
				if v := math.Abs(weights[rowOff+j]); v > maxAbs {
					maxAbs = v
				}
			}
		}
		if maxAbs == 0 {
			results[b] = LocalHessianBlockResult{BlockIndex: b}
			continue
		}

		plainScale := maxAbs / qmax
		plainLoss := evalBlockHessianLoss(weights, rows, a.numCols, colStart, bs, h, maxAbs, plainScale, qmax, dw)
		bestAmax := maxAbs
		bestScale := plainScale
		bestLoss := plainLoss

		for s := 0; s < steps; s++ {
			ratio := minRatio + (1.0-minRatio)*float64(s)/float64(steps)
			candAmax := maxAbs * ratio
			candScale := candAmax / qmax
			if candScale <= 0 {
				continue
			}
			loss := evalBlockHessianLoss(weights, rows, a.numCols, colStart, bs, h, candAmax, candScale, qmax, dw)
			if loss < bestLoss {
				bestLoss = loss
				bestAmax = candAmax
				bestScale = candScale
			}
		}

		results[b] = LocalHessianBlockResult{
			BlockIndex:    b,
			BestAmax:      bestAmax,
			Scale:         bestScale,
			HessianLoss:   bestLoss,
			PlainAmaxLoss: plainLoss,
		}

		for r := 0; r < rows; r++ {
			rowOff := r*a.numCols + colStart
			for j := 0; j < bs; j++ {
				v := weights[rowOff+j]
				clamped := math.Max(-bestAmax, math.Min(bestAmax, v))
				q := math.Round(clamped / bestScale)
				quantized[rowOff+j] = q * bestScale
			}
		}
	}
	return results, quantized, nil
}

func evalBlockHessianLoss(weights []float64, rows, numCols, colStart, bs int, h []float64, amax, scale, qmax float64, dw []float64) float64 {
	var total float64
	for r := 0; r < rows; r++ {
		rowOff := r*numCols + colStart
		for j := 0; j < bs; j++ {
			v := weights[rowOff+j]
			clamped := math.Max(-amax, math.Min(amax, v))
			q := math.Round(clamped / scale)
			if q > qmax {
				q = qmax
			} else if q < -qmax {
				q = -qmax
			}
			dw[j] = v - q*scale
		}
		for i := 0; i < bs; i++ {
			dwi := dw[i]
			if dwi == 0 {
				continue
			}
			var rowDot float64
			for j := 0; j < bs; j++ {
				rowDot += h[i*bs+j] * dw[j]
			}
			total += dwi * rowDot
		}
	}
	return total
}
