package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptimizer10EntropyAndMSERefineOutliers(t *testing.T) {
	// Dense body in [-1, 1] with a 5x outlier at 5.0.
	vals := make([]float64, 1000)
	for i := 0; i < 999; i++ {
		vals[i] = float64((i%200)-100) / 100.0
	}
	vals[999] = 5.0

	maxRes, err := RefineAmax(vals, AmaxRefinementConfig{Method: AmaxMethodMax, NumBits: 4})
	if err != nil {
		t.Fatalf("RefineAmax(max) failed: %v", err)
	}
	mseRes, err := RefineAmax(vals, AmaxRefinementConfig{Method: AmaxMethodMSE, NumBits: 4, Steps: 50})
	if err != nil {
		t.Fatalf("RefineAmax(mse) failed: %v", err)
	}
	entRes, err := RefineAmax(vals, AmaxRefinementConfig{Method: AmaxMethodEntropy, NumBits: 4, NumBins: 2048})
	if err != nil {
		t.Fatalf("RefineAmax(entropy) failed: %v", err)
	}

	if mseRes.Amax >= maxRes.RawMax {
		t.Fatalf("expected MSE amax (%v) < rawMax (%v)", mseRes.Amax, maxRes.RawMax)
	}
	if mseRes.QuantMSE >= maxRes.QuantMSE {
		t.Fatalf("expected MSE refinement (%v) to beat raw max MSE (%v)", mseRes.QuantMSE, maxRes.QuantMSE)
	}
	if entRes.HistogramBins != 2048 {
		t.Fatalf("expected 2048 histogram bins, got %d", entRes.HistogramBins)
	}
	if entRes.Amax >= maxRes.RawMax {
		t.Fatalf("expected Entropy amax (%v) < rawMax (%v)", entRes.Amax, maxRes.RawMax)
	}
}

func TestModelOptimizer10AllZerosAndErrors(t *testing.T) {
	zeros := make([]float64, 32)
	res, err := RefineAmaxEntropy(zeros, 8, 2048)
	if err != nil {
		t.Fatalf("unexpected error on zeros: %v", err)
	}
	if res.Amax != 0 || res.RawMax != 0 {
		t.Fatalf("expected 0 amax for all-zero input, got %+v", res)
	}

	if _, err := RefineAmax(nil, DefaultAmaxRefinementConfig()); err == nil {
		t.Fatal("expected error for empty values")
	}
	if _, err := RefineAmax([]float64{math.Inf(1)}, DefaultAmaxRefinementConfig()); err == nil {
		t.Fatal("expected error for Inf value")
	}
	if _, err := RefineAmax([]float64{1.0}, AmaxRefinementConfig{Method: "unknown", NumBits: 8}); err == nil {
		t.Fatal("expected error for unknown method")
	}
}
