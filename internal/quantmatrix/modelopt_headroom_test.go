package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptActHeadroomAnchoring(t *testing.T) {
	t.Parallel()

	// 100 blocks of 16 elements: typical block amax ~ 2.0, one outlier at 500.0.
	acts := make([]float64, 1600)
	for i := range acts {
		acts[i] = 2.0 * float64((i%16)+1) / 16.0
	}
	acts[1599] = 500.0

	scaleWithRho, err := ComputeActHeadroomGlobalScale(acts, 16, 20.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// 99.99th percentile pulls below the single 500.0 spike; rho*anchor (20*2=40) sets a floor.
	if scaleWithRho < 40.0 || scaleWithRho >= 500.0 {
		t.Fatalf("scaleWithRho = %v, expected in [40, 500)", scaleWithRho)
	}

	// Small rho lets upper (99.99th percentile) dominate.
	scaleUpper, err := ComputeActHeadroomGlobalScale(acts, 16, 1.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if math.Abs(scaleUpper-420.32) > 1.0 {
		t.Fatalf("scaleUpper = %v, expected ~420.32", scaleUpper)
	}
}
