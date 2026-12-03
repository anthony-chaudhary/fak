package quantmatrix

import (
	"fmt"
	"math"
	"sort"
)

// NVFP4ActHeadroomConfig configures outlier-guarded global scale anchoring for NVFP4 activations.
type NVFP4ActHeadroomConfig struct {
	BlockSize        int
	Rho              float64
	AnchorPercentile float64
	UpperPercentile  float64
	BlockScaleMax    float64
}

// DefaultNVFP4ActHeadroomConfig returns the standard NVFP4 activation headroom parameters.
func DefaultNVFP4ActHeadroomConfig() NVFP4ActHeadroomConfig {
	return NVFP4ActHeadroomConfig{
		BlockSize:        16,
		Rho:              2.0,
		AnchorPercentile: 0.01,
		UpperPercentile:  0.9999,
		BlockScaleMax:    448.0,
	}
}

// NVFP4ActHeadroomResult holds the anchored global scale, diagnostic percentiles, and per-block scales.
type NVFP4ActHeadroomResult struct {
	GlobalScale    float64
	AnchorAmax     float64
	UpperAmax      float64
	BlockCount     int
	OutlierGuarded bool
	BlockScales    []float64
}

// AnchorNVFP4ActHeadroom computes an outlier-guarded global activation scale:
// globalScale = max(rho * anchor, upper), where anchor is the AnchorPercentile
// of per-block amaxes and upper is the UpperPercentile of |activations|.
func AnchorNVFP4ActHeadroom(activations []float64, cfg NVFP4ActHeadroomConfig) (*NVFP4ActHeadroomResult, error) {
	if len(activations) == 0 {
		return nil, fmt.Errorf("quantmatrix: empty activations")
	}
	if cfg.BlockSize < 1 {
		return nil, fmt.Errorf("quantmatrix: blockSize must be >= 1, got %d", cfg.BlockSize)
	}
	if cfg.Rho <= 0 || math.IsNaN(cfg.Rho) || math.IsInf(cfg.Rho, 0) {
		return nil, fmt.Errorf("quantmatrix: rho must be finite and positive, got %v", cfg.Rho)
	}
	if cfg.AnchorPercentile <= 0 || cfg.AnchorPercentile > 1 {
		return nil, fmt.Errorf("quantmatrix: anchor percentile must be in (0, 1], got %v", cfg.AnchorPercentile)
	}
	if cfg.UpperPercentile <= 0 || cfg.UpperPercentile > 1 {
		return nil, fmt.Errorf("quantmatrix: upper percentile must be in (0, 1], got %v", cfg.UpperPercentile)
	}
	if cfg.BlockScaleMax <= 0 {
		cfg.BlockScaleMax = 448.0
	}

	absVals := make([]float64, len(activations))
	for i, v := range activations {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("quantmatrix: non-finite activation at index %d", i)
		}
		absVals[i] = math.Abs(v)
	}

	blockCount := (len(absVals) + cfg.BlockSize - 1) / cfg.BlockSize
	blockAmaxes := make([]float64, 0, blockCount)
	for start := 0; start < len(absVals); start += cfg.BlockSize {
		end := start + cfg.BlockSize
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

	anchor := linearPercentile(blockAmaxes, cfg.AnchorPercentile)
	upper := linearPercentile(absVals, cfg.UpperPercentile)
	anchored := cfg.Rho * anchor
	globalScale := math.Max(anchored, upper)

	blockScales := make([]float64, len(blockAmaxes))
	if globalScale > 0 {
		denom := globalScale / cfg.BlockScaleMax
		for i, bMax := range blockAmaxes {
			s := bMax / denom
			if s > cfg.BlockScaleMax {
				s = cfg.BlockScaleMax
			}
			blockScales[i] = s
		}
	}

	return &NVFP4ActHeadroomResult{
		GlobalScale:    globalScale,
		AnchorAmax:     anchor,
		UpperAmax:      upper,
		BlockCount:     len(blockAmaxes),
		OutlierGuarded: anchored >= upper,
		BlockScales:    blockScales,
	}, nil
}

func linearPercentile(vals []float64, q float64) float64 {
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
