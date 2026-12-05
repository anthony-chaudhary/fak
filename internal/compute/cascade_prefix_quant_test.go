package compute

import (
	"math"
	"math/rand"
	"testing"
)

// fak-test:runtime fast est=2s
func TestCascadePrefixQuantRoundTripAndP64KFit(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewSource(14609))
	const hd = 128
	src := make([]float32, hd)
	for i := range src {
		src[i] = float32(rng.NormFloat64() * 0.5)
	}

	f16 := make([]uint16, hd)
	QuantizePrefixF16Row(src, f16)
	gotF16 := make([]float32, hd)
	DequantizePrefixF16Row(f16, gotF16)

	fp8 := make([]uint8, hd)
	sc := QuantizePrefixFP8E4M3Row(src, fp8)
	gotFP8 := make([]float32, hd)
	DequantizePrefixFP8E4M3Row(fp8, sc, gotFP8)

	nvPacked := make([]uint8, hd/2)
	nvScales := make([]float32, hd/CascadeNVFP4BlockLen)
	if err := QuantizePrefixNVFP4Row(src, nvPacked, nvScales); err != nil {
		t.Fatalf("QuantizePrefixNVFP4Row: %v", err)
	}
	gotNV := make([]float32, hd)
	if err := DequantizePrefixNVFP4Row(nvPacked, nvScales, gotNV); err != nil {
		t.Fatalf("DequantizePrefixNVFP4Row: %v", err)
	}

	cos := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		return dot / (math.Sqrt(na) * math.Sqrt(nb))
	}
	if c := cos(src, gotF16); c < 0.9999 {
		t.Fatalf("f16 cosine %.6f < 0.9999", c)
	}
	if c := cos(src, gotFP8); c < 0.995 {
		t.Fatalf("fp8 cosine %.6f < 0.995", c)
	}
	if c := cos(src, gotNV); c < 0.96 {
		t.Fatalf("nvfp4 cosine %.6f < 0.96", c)
	}

	const budget16GB = int64(16) << 30
	for _, fmtKind := range []CascadePrefixFormat{CascadePrefixFP8E4M3, CascadePrefixNVFP4} {
		plan := EstimateCascadePrefixVRAM(64, 65536, 256, 8, 128, 24, fmtKind, CascadeSuffixFP8E4M3)
		if plan.TotalVRAMBytes >= budget16GB {
			t.Fatalf("%s P=65536 C=64 totalVRAM=%d >= 16GiB", fmtKind, plan.TotalVRAMBytes)
		}
		if plan.PrefixBandwidthGain < 2.0 {
			t.Fatalf("%s bwGain=%.2f < 2.0", fmtKind, plan.PrefixBandwidthGain)
		}
	}
}
