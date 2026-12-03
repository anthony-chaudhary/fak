package quantmatrix

import (
	"fmt"
	"math"
)

// AmaxRefinementMethod selects how activation/weight amax is refined.
type AmaxRefinementMethod string

const (
	AmaxMethodMax     AmaxRefinementMethod = "max"
	AmaxMethodMSE     AmaxRefinementMethod = "mse"
	AmaxMethodEntropy AmaxRefinementMethod = "entropy"

	defaultHistogramBins = 2048
	defaultMSESteps      = 20
)

// AmaxRefinementConfig configures histogram-entropy or MSE amax refinement.
type AmaxRefinementConfig struct {
	Method  AmaxRefinementMethod
	NumBits int
	NumBins int
	Steps   int
}

// DefaultAmaxRefinementConfig returns a 2048-bin entropy refinement config for INT8.
func DefaultAmaxRefinementConfig() AmaxRefinementConfig {
	return AmaxRefinementConfig{
		Method:  AmaxMethodEntropy,
		NumBits: 8,
		NumBins: defaultHistogramBins,
		Steps:   defaultMSESteps,
	}
}

// AmaxRefinementResult holds the refined amax, raw max, and quantization MSE.
type AmaxRefinementResult struct {
	Amax          float64
	RawMax        float64
	Method        AmaxRefinementMethod
	HistogramBins int
	QuantMSE      float64
}

// BuildAbsHistogram bins |values| into numBins uniform buckets over [0, rawMax].
func BuildAbsHistogram(values []float64, numBins int) (hist []float64, binWidth, rawMax float64, err error) {
	if len(values) == 0 {
		return nil, 0, 0, fmt.Errorf("quantmatrix: empty values")
	}
	if numBins < 2 {
		numBins = defaultHistogramBins
	}
	for i, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, 0, 0, fmt.Errorf("quantmatrix: non-finite value at index %d", i)
		}
		if a := math.Abs(v); a > rawMax {
			rawMax = a
		}
	}
	hist = make([]float64, numBins)
	if rawMax == 0 {
		return hist, 0, 0, nil
	}
	binWidth = rawMax / float64(numBins)
	for _, v := range values {
		idx := int(math.Floor(math.Abs(v) / binWidth))
		if idx >= numBins {
			idx = numBins - 1
		}
		hist[idx]++
	}
	return hist, binWidth, rawMax, nil
}

// RefineAmaxEntropy builds a 2048-bin (or numBins) magnitude histogram and finds
// the KL-minimizing cutoff amax for symmetric numBits quantization.
func RefineAmaxEntropy(values []float64, numBits, numBins int) (*AmaxRefinementResult, error) {
	if numBits < 2 || numBits > 16 {
		return nil, fmt.Errorf("quantmatrix: numBits must be in [2,16], got %d", numBits)
	}
	if numBins < 2 {
		numBins = defaultHistogramBins
	}
	targetBins := 1 << (numBits - 1)
	if numBins < targetBins {
		numBins = targetBins
	}
	hist, binWidth, rawMax, err := BuildAbsHistogram(values, numBins)
	if err != nil {
		return nil, err
	}
	if rawMax == 0 {
		return &AmaxRefinementResult{
			Amax:          0,
			RawMax:        0,
			Method:        AmaxMethodEntropy,
			HistogramBins: numBins,
		}, nil
	}
	amax, err := CalibrateAmaxEntropy(hist, binWidth, targetBins)
	if err != nil {
		return nil, err
	}
	return &AmaxRefinementResult{
		Amax:          amax,
		RawMax:        rawMax,
		Method:        AmaxMethodEntropy,
		HistogramBins: numBins,
		QuantMSE:      symmetricQuantMSE(values, amax, numBits),
	}, nil
}

// RefineAmaxMSE sweeps candidate amaxes and selects the threshold minimizing MSE.
func RefineAmaxMSE(values []float64, numBits, steps int) (*AmaxRefinementResult, error) {
	if steps < 1 {
		steps = defaultMSESteps
	}
	var rawMax float64
	for i, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("quantmatrix: non-finite value at index %d", i)
		}
		if a := math.Abs(v); a > rawMax {
			rawMax = a
		}
	}
	amax, err := CalibrateAmaxMSE(values, numBits, steps)
	if err != nil {
		return nil, err
	}
	return &AmaxRefinementResult{
		Amax:     amax,
		RawMax:   rawMax,
		Method:   AmaxMethodMSE,
		QuantMSE: symmetricQuantMSE(values, amax, numBits),
	}, nil
}

// RefineAmax dispatches amax refinement according to cfg.Method.
func RefineAmax(values []float64, cfg AmaxRefinementConfig) (*AmaxRefinementResult, error) {
	switch cfg.Method {
	case "", AmaxMethodEntropy:
		return RefineAmaxEntropy(values, cfg.NumBits, cfg.NumBins)
	case AmaxMethodMSE:
		return RefineAmaxMSE(values, cfg.NumBits, cfg.Steps)
	case AmaxMethodMax:
		if len(values) == 0 {
			return nil, fmt.Errorf("quantmatrix: empty values")
		}
		if cfg.NumBits < 2 || cfg.NumBits > 16 {
			return nil, fmt.Errorf("quantmatrix: numBits must be in [2,16], got %d", cfg.NumBits)
		}
		var rawMax float64
		for i, v := range values {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, fmt.Errorf("quantmatrix: non-finite value at index %d", i)
			}
			if a := math.Abs(v); a > rawMax {
				rawMax = a
			}
		}
		return &AmaxRefinementResult{
			Amax:     rawMax,
			RawMax:   rawMax,
			Method:   AmaxMethodMax,
			QuantMSE: symmetricQuantMSE(values, rawMax, cfg.NumBits),
		}, nil
	default:
		return nil, fmt.Errorf("quantmatrix: unsupported amax refinement method %q", cfg.Method)
	}
}

func symmetricQuantMSE(values []float64, amax float64, numBits int) float64 {
	if len(values) == 0 || amax == 0 {
		return 0
	}
	qmax := float64((int(1) << (numBits - 1)) - 1)
	scale := amax / qmax
	var mse float64
	for _, v := range values {
		clamped := math.Max(-amax, math.Min(amax, v))
		q := math.Round(clamped / scale)
		diff := v - q*scale
		mse += diff * diff
	}
	return mse / float64(len(values))
}
