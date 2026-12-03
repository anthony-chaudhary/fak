package engine

import (
	"math/rand"
	"testing"
)

func bruteForceArgmax(weights [][]float32, hidden []float32) int {
	bestIdx := 0
	best := float64(-1e30)
	for r, row := range weights {
		var s float64
		for d, w := range row {
			s += float64(w) * float64(hidden[d])
		}
		if s > best {
			best = s
			bestIdx = r
		}
	}
	return bestIdx
}

func TestMagnitude2CertifiedBitPlaneArgmaxMatchesExactAndPrunes(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	vocab := 64
	dim := 32

	hidden := make([]float32, dim)
	for d := range hidden {
		hidden[d] = rng.Float32()*2 - 1
	}

	weights := make([][]float32, vocab)
	for r := range weights {
		row := make([]float32, dim)
		for d := range row {
			row[d] = (rng.Float32()*2 - 1) * 0.25
		}
		weights[r] = row
	}
	// Make row 19 a clear winner aligned with hidden so top bit-planes prune most rows.
	for d := range hidden {
		weights[19][d] = hidden[d] * 0.9
	}

	want := bruteForceArgmax(weights, hidden)
	for _, topBits := range []int{4, 5, 8} {
		res, err := CertifiedBitPlaneArgmax(weights, hidden, BitPlaneReadoutConfig{TopBits: topBits})
		if err != nil {
			t.Fatalf("TopBits=%d failed: %v", topBits, err)
		}
		if res.Argmax != want {
			t.Fatalf("TopBits=%d Argmax=%d, want %d", topBits, res.Argmax, want)
		}
		if !res.CertifiedEarly {
			t.Fatalf("TopBits=%d expected CertifiedEarly=true, refined=%d/%d", topBits, res.RefinedRows, res.TotalRows)
		}
	}
}

func TestMagnitude2BitPlaneArgmaxCloseContentionAndErrors(t *testing.T) {
	hidden := []float32{1, 1, 1, 1}
	weights := [][]float32{
		{0.50, 0.50, 0.50, 0.50},
		{0.51, 0.50, 0.50, 0.50},
		{-0.5, -0.5, -0.5, -0.5},
	}
	res, err := CertifiedBitPlaneArgmax(weights, hidden, BitPlaneReadoutConfig{TopBits: 4})
	if err != nil {
		t.Fatalf("CertifiedBitPlaneArgmax failed: %v", err)
	}
	if res.Argmax != 1 {
		t.Fatalf("Argmax = %d, want 1", res.Argmax)
	}

	if _, err := CertifiedBitPlaneArgmax(nil, hidden, DefaultBitPlaneReadoutConfig()); err == nil {
		t.Fatalf("expected error for empty weights")
	}
	if _, err := CertifiedBitPlaneArgmax(weights, []float32{1}, DefaultBitPlaneReadoutConfig()); err == nil {
		t.Fatalf("expected error for dimension mismatch")
	}
	if _, err := CertifiedBitPlaneArgmax(weights, hidden, BitPlaneReadoutConfig{TopBits: 0}); err == nil {
		t.Fatalf("expected error for invalid TopBits")
	}
}
