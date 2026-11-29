package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptCompressionEstimator(t *testing.T) {
	t.Parallel()

	layers := []QuantLayerSpec{
		{Name: "proj_q", NumParams: 1024, WeightBits: 4, GroupSize: 32, ScaleBits: 16, ZeroPointBits: 0},
		{Name: "proj_k", NumParams: 1024, WeightBits: 4, GroupSize: 16, ScaleBits: 8, ZeroPointBits: 0},
	}
	est, err := EstimateQuantCompression(layers, 16)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// proj_q: 4 + 16/32 = 4.5 bpw; proj_k: 4 + 8/16 = 4.5 bpw.
	if math.Abs(est.EffectiveBPW-4.5) > 1e-9 {
		t.Fatalf("EffectiveBPW = %v, want 4.5", est.EffectiveBPW)
	}
	if est.TotalBytes != 1152 {
		t.Fatalf("TotalBytes = %d, want 1152", est.TotalBytes)
	}
	if math.Abs(est.CompressionRatio-(16.0/4.5)) > 1e-9 {
		t.Fatalf("CompressionRatio = %v, want %v", est.CompressionRatio, 16.0/4.5)
	}

	if _, err := EstimateQuantCompression(layers, 0); err == nil {
		t.Fatal("expected error for zero baselineFPBits")
	}
	if _, err := EstimateQuantCompression([]QuantLayerSpec{{Name: "bad", NumParams: -1, WeightBits: 4}}, 16); err == nil {
		t.Fatal("expected error for negative NumParams")
	}
}
