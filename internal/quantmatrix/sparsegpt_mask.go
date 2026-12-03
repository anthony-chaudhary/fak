package quantmatrix

import (
	"fmt"
	"math"
	"sort"
)

// SparseGPTConfig configures one-shot layerwise N:M pruning from a calibration Hessian.
type SparseGPTConfig struct {
	N           int
	M           int
	BlockSize   int
	DampPercent float64
}

// SparseGPTResult holds the pruned weights, N:M keep mask, dead columns, and Hessian error.
type SparseGPTResult struct {
	PrunedWeights []float64
	KeepMask      []bool
	DeadColumns   []int
	HessianLoss   float64
}

// SparseGPTPruneNM performs one-shot layerwise N:M structured pruning on a row-major
// [rows x cols] weight matrix using the calibration-input Hessian H [cols x cols],
// with diagonal damping, dead-column zeroing, and inverse-Hessian error folding.
func SparseGPTPruneNM(weights []float64, rows, cols int, hessian []float64, cfg SparseGPTConfig) (*SparseGPTResult, error) {
	if rows <= 0 || cols <= 0 || len(weights) != rows*cols {
		return nil, fmt.Errorf("quantmatrix: weights len %d must equal rows(%d)*cols(%d)", len(weights), rows, cols)
	}
	if len(hessian) != cols*cols {
		return nil, fmt.Errorf("quantmatrix: hessian len %d must equal cols^2 (%d)", len(hessian), cols*cols)
	}
	if cfg.N <= 0 || cfg.M <= 0 || cfg.N > cfg.M || cols%cfg.M != 0 {
		return nil, fmt.Errorf("quantmatrix: invalid N:M (%d:%d) for cols=%d", cfg.N, cfg.M, cols)
	}
	blockSize := cfg.BlockSize
	if blockSize <= 0 || blockSize > cols {
		blockSize = cols
	}
	if blockSize%cfg.M != 0 {
		blockSize = ((blockSize + cfg.M - 1) / cfg.M) * cfg.M
		if blockSize > cols {
			blockSize = cols
		}
	}
	dampPercent := cfg.DampPercent
	if dampPercent <= 0 {
		dampPercent = 0.01
	}

	wWork := make([]float64, len(weights))
	copy(wWork, weights)
	hWork := make([]float64, len(hessian))
	copy(hWork, hessian)

	var deadCols []int
	for j := 0; j < cols; j++ {
		if hWork[j*cols+j] <= 1e-12 {
			deadCols = append(deadCols, j)
			hWork[j*cols+j] = 1.0
			for r := 0; r < rows; r++ {
				wWork[r*cols+j] = 0
			}
		}
	}

	hInv, err := dampedCholeskyInvUpper(hWork, cols, dampPercent)
	if err != nil {
		return nil, err
	}

	keepMask := make([]bool, len(weights))
	errBlock := make([]float64, rows*blockSize)

	for i1 := 0; i1 < cols; i1 += blockSize {
		i2 := i1 + blockSize
		if i2 > cols {
			i2 = cols
		}
		count := i2 - i1

		// Compute N:M saliency mask per M-column group within [i1, i2) using W^2 / Hinv_diag^2.
		for g := i1; g < i2; g += cfg.M {
			for r := 0; r < rows; r++ {
				type colScore struct {
					col   int
					score float64
				}
				scores := make([]colScore, cfg.M)
				for j := 0; j < cfg.M; j++ {
					c := g + j
					w := wWork[r*cols+c]
					d := hInv[c*cols+c]
					s := (w * w) / (d * d)
					scores[j] = colScore{col: c, score: s}
				}
				sort.Slice(scores, func(a, b int) bool {
					if scores[a].score != scores[b].score {
						return scores[a].score > scores[b].score
					}
					return scores[a].col < scores[b].col
				})
				for k := 0; k < cfg.N; k++ {
					keepMask[r*cols+scores[k].col] = true
				}
			}
		}

		for j := i1; j < i2; j++ {
			d := hInv[j*cols+j]
			jLocal := j - i1
			for r := 0; r < rows; r++ {
				w := wWork[r*cols+j]
				q := 0.0
				if keepMask[r*cols+j] {
					q = w
				}
				e := (w - q) / d
				errBlock[r*count+jLocal] = e
				wWork[r*cols+j] = q
				for k := j + 1; k < i2; k++ {
					wWork[r*cols+k] -= e * hInv[j*cols+k]
				}
			}
		}

		// Fold block error into remaining columns [i2, cols).
		for r := 0; r < rows; r++ {
			for k := i2; k < cols; k++ {
				var delta float64
				for j := i1; j < i2; j++ {
					delta += errBlock[r*count+(j-i1)] * hInv[j*cols+k]
				}
				wWork[r*cols+k] -= delta
			}
		}
	}

	var hLoss float64
	dw := make([]float64, cols)
	for r := 0; r < rows; r++ {
		for j := 0; j < cols; j++ {
			dw[j] = weights[r*cols+j] - wWork[r*cols+j]
		}
		for i := 0; i < cols; i++ {
			var rowDot float64
			for j := 0; j < cols; j++ {
				rowDot += hessian[i*cols+j] * dw[j]
			}
			hLoss += dw[i] * rowDot
		}
	}

	return &SparseGPTResult{
		PrunedWeights: wWork,
		KeepMask:      keepMask,
		DeadColumns:   deadCols,
		HessianLoss:   math.Max(0, hLoss),
	}, nil
}
