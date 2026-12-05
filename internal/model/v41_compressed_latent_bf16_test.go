package model

import (
	"math"
	"testing"
)

// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1ms lane=default
func TestV41CompressedLatentRoPEBF16Copyback(t *testing.T) {
	t.Parallel()
	m := &Model{Cfg: Config{HeadDim: 4, IndexHeadDim: 4, QKRopeHeadDim: 2, RopeTheta: 10000}}
	prefix := math.Float32frombits(0x3fa01234)
	latent := []float32{prefix, -2.5, 1, 1}
	key := append([]float32(nil), latent...)
	if err := m.v41CompressedPublicationRoPE(0, 1, latent, key); err != nil {
		t.Fatal(err)
	}
	want := []float32{prefix, -2.5, -0.30078125, 1.3828125}
	for i := range latent {
		if math.Float32bits(latent[i]) != math.Float32bits(want[i]) {
			t.Fatalf("latent[%d] = %g, want BF16 copyback %g", i, latent[i], want[i])
		}
		if math.Float32bits(key[i]) != math.Float32bits(want[i]) {
			t.Fatalf("index key[%d] = %g, want BF16 copyback %g", i, key[i], want[i])
		}
	}
}
