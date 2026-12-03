package engine

import (
	"fmt"
	"math"
)

// BitPlaneReadoutConfig configures a bit-plane certified LM head argmax readout.
// TopBits controls how many most-significant magnitude bits are read in the coarse pass.
type BitPlaneReadoutConfig struct {
	TopBits         int
	MarginTolerance float32
}

// DefaultBitPlaneReadoutConfig returns the default 5-bit coarse certification config.
func DefaultBitPlaneReadoutConfig() BitPlaneReadoutConfig {
	return BitPlaneReadoutConfig{
		TopBits:         5,
		MarginTolerance: 0,
	}
}

// BitPlaneReadoutResult reports the certified argmax and pruning statistics.
type BitPlaneReadoutResult struct {
	Argmax            int
	Score             float32
	RefinedRows       int
	TotalRows         int
	CertifiedEarly    bool
	ContentionIndices []int
}

// CertifiedBitPlaneArgmax computes the LM head argmax by reading only the top
// bit planes first, bounding each row's residual dot-product error, and refining
// only rows whose upper bound can still beat the best certified lower bound.
func CertifiedBitPlaneArgmax(weights [][]float32, hidden []float32, cfg BitPlaneReadoutConfig) (BitPlaneReadoutResult, error) {
	if len(weights) == 0 {
		return BitPlaneReadoutResult{}, fmt.Errorf("bit-plane readout: weights must be non-empty")
	}
	if len(hidden) == 0 {
		return BitPlaneReadoutResult{}, fmt.Errorf("bit-plane readout: hidden must be non-empty")
	}
	if cfg.TopBits < 1 || cfg.TopBits > 16 {
		return BitPlaneReadoutResult{}, fmt.Errorf("bit-plane readout: TopBits must be in [1,16], got %d", cfg.TopBits)
	}
	if cfg.MarginTolerance < 0 || math.IsNaN(float64(cfg.MarginTolerance)) {
		return BitPlaneReadoutResult{}, fmt.Errorf("bit-plane readout: invalid MarginTolerance %v", cfg.MarginTolerance)
	}

	dim := len(hidden)
	for i, row := range weights {
		if len(row) != dim {
			return BitPlaneReadoutResult{}, fmt.Errorf("bit-plane readout: row %d len %d != hidden len %d", i, len(row), dim)
		}
	}

	var hiddenL1 float64
	for _, x := range hidden {
		hiddenL1 += math.Abs(float64(x))
	}

	levels := float64(int(1) << (cfg.TopBits - 1))
	nRows := len(weights)
	lower := make([]float64, nRows)
	upper := make([]float64, nRows)

	bestLower := math.Inf(-1)
	bestLowerIdx := 0

	for r, row := range weights {
		var maxAbs float64
		for _, w := range row {
			aw := math.Abs(float64(w))
			if aw > maxAbs {
				maxAbs = aw
			}
		}

		if maxAbs == 0 {
			lower[r] = 0
			upper[r] = 0
			if 0 > bestLower {
				bestLower = 0
				bestLowerIdx = r
			}
			continue
		}

		step := maxAbs / levels
		var coarseDot float64
		for d, w := range row {
			q := math.Round(float64(w)/step) * step
			coarseDot += q * float64(hidden[d])
		}
		// Each quantized element differs from w by at most step/2.
		errBound := (0.5 * step * hiddenL1) + float64(cfg.MarginTolerance)
		lower[r] = coarseDot - errBound
		upper[r] = coarseDot + errBound
		if lower[r] > bestLower {
			bestLower = lower[r]
			bestLowerIdx = r
		}
	}

	contention := make([]int, 0, 8)
	for r := 0; r < nRows; r++ {
		if upper[r] >= bestLower {
			contention = append(contention, r)
		}
	}

	// If only one row is in contention, its argmax is already certified without refinement.
	if len(contention) == 1 {
		idx := contention[0]
		var exact float64
		for d, w := range weights[idx] {
			exact += float64(w) * float64(hidden[d])
		}
		return BitPlaneReadoutResult{
			Argmax:            idx,
			Score:             float32(exact),
			RefinedRows:       0,
			TotalRows:         nRows,
			CertifiedEarly:    true,
			ContentionIndices: contention,
		}, nil
	}

	bestIdx := bestLowerIdx
	bestScore := math.Inf(-1)
	for _, r := range contention {
		var exact float64
		for d, w := range weights[r] {
			exact += float64(w) * float64(hidden[d])
		}
		if exact > bestScore {
			bestScore = exact
			bestIdx = r
		}
	}

	return BitPlaneReadoutResult{
		Argmax:            bestIdx,
		Score:             float32(bestScore),
		RefinedRows:       len(contention),
		TotalRows:         nRows,
		CertifiedEarly:    len(contention) < nRows,
		ContentionIndices: contention,
	}, nil
}
