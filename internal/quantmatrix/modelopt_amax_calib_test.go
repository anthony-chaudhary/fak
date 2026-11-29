package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptAmaxCalib(t *testing.T) {
	t.Parallel()

	// Moderate outlier at 3.0 among 1000 values in [0, 1) should cause MSE calibration to clip below maxAbs.
	vals := make([]float64, 1000)
	for i := 0; i < 999; i++ {
		vals[i] = float64(i%10) * 0.1
	}
	vals[999] = 3.0

	amax, err := CalibrateAmaxMSE(vals, 4, 100)
	if err != nil {
		t.Fatalf("CalibrateAmaxMSE error: %v", err)
	}
	if !(amax < 3.0) {
		t.Fatalf("expected MSE calibration to clip outlier below 3.0, got %v", amax)
	}

	// Histogram concentrated in low bins with a tiny far tail should pick cutoff < full width.
	hist := make([]float64, 64)
	for i := 0; i < 16; i++ {
		hist[i] = 100.0
	}
	hist[63] = 0.01
	entAmax, err := CalibrateAmaxEntropy(hist, 0.5, 8)
	if err != nil {
		t.Fatalf("CalibrateAmaxEntropy error: %v", err)
	}
	if math.IsNaN(entAmax) || entAmax <= 0 || entAmax >= 32.0 {
		t.Fatalf("expected entropy amax in (0, 32), got %v", entAmax)
	}
}
