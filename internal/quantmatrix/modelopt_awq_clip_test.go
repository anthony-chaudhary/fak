package quantmatrix

import "testing"

func TestModelOptAWQClipGridSearch(t *testing.T) {
	t.Parallel()

	// Weight outlier at col 3 has near-zero activation; active cols 0..2 benefit from clipping.
	weights := []float64{0.4, -0.35, 0.5, 12.0}
	acts := []float64{
		5.0, 5.0, 5.0, 0.001,
		4.0, 6.0, 4.5, 0.001,
	}
	ratio, err := AWQClipGridSearch(weights, acts, 4)
	if err != nil {
		t.Fatalf("AWQClipGridSearch error: %v", err)
	}
	if ratio >= 1.0 || ratio < 0.5 {
		t.Fatalf("expected clip ratio in [0.5, 1.0), got %v", ratio)
	}
}
