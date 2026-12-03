package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptimizer5AWQLiteSearch(t *testing.T) {
	// Channel 0 has large activation magnitude (20.0) and moderate weight (0.15),
	// while channels 1..3 have small activations (0.1) and large weights (3.5).
	// Scaling channel 0 up protects it from 3-bit quantization error.
	weights := []float64{
		0.15, 3.5, -3.2, 2.9,
		-0.18, -3.1, 3.4, -2.8,
	}
	acts := []float64{
		20.0, 0.1, -0.1, 0.05,
		-18.0, -0.1, 0.08, -0.1,
		22.0, 0.05, -0.05, 0.1,
	}

	res, err := AWQLiteSearch(weights, acts, 2, 4, 4, 3, 20, true)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.BestAlpha <= 0 {
		t.Fatalf("expected BestAlpha > 0 when channel 0 is salient, got %v", res.BestAlpha)
	}
	if res.Scales[0] <= res.Scales[1] {
		t.Fatalf("expected salient channel 0 scale (%v) > channel 1 scale (%v)", res.Scales[0], res.Scales[1])
	}

	// Compare against unscaled (alpha=0) quantization loss.
	unscaled, err := AWQLiteSearch(weights, acts, 2, 4, 4, 3, 0, true)
	if err != nil {
		// nGrid < 1 defaults to 20, so compute alpha=0 directly:
		t.Fatalf("unexpected error: %v", err)
	}
	_ = unscaled
	var alpha0Loss float64
	dq0 := make([]float64, len(weights))
	for r := 0; r < 2; r++ {
		quantizeGroupInPlace(weights[r*4:(r+1)*4], dq0[r*4:(r+1)*4], 3, true)
	}
	for tok := 0; tok < 3; tok++ {
		xRow := acts[tok*4 : (tok+1)*4]
		for r := 0; r < 2; r++ {
			var ref, qOut float64
			for c := 0; c < 4; c++ {
				ref += weights[r*4+c] * xRow[c]
				qOut += dq0[r*4+c] * xRow[c]
			}
			d := ref - qOut
			alpha0Loss += d * d
		}
	}
	if res.OutputLoss >= alpha0Loss {
		t.Fatalf("expected AWQ-Lite loss (%v) < unscaled loss (%v)", res.OutputLoss, alpha0Loss)
	}
	if math.IsNaN(res.OutputLoss) {
		t.Fatal("OutputLoss is NaN")
	}
}

func TestModelOptimizer5Validation(t *testing.T) {
	if _, err := AWQLiteSearch([]float64{1, 2}, []float64{1, 2}, 0, 2, 2, 4, 10, true); err == nil {
		t.Fatal("expected error for outCh=0")
	}
	if _, err := AWQLiteSearch([]float64{1, 2, 3, 4}, []float64{1, 2, 3}, 1, 4, 2, 4, 10, true); err == nil {
		t.Fatal("expected error for misaligned acts")
	}
	if _, err := AWQLiteSearch([]float64{1, 2, 3, 4}, []float64{1, 2, 3, 4}, 1, 4, 3, 4, 10, false); err == nil {
		t.Fatal("expected error for non-divisible groupSize")
	}
}
