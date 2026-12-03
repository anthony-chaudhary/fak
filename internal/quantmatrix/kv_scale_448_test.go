package quantmatrix

import (
	"math"
	"testing"
)

func TestKVScale448Convention(t *testing.T) {
	t.Parallel()

	scale, err := ComputeKVScale448(448.0)
	if err != nil || math.Abs(scale-1.0) > 1e-12 {
		t.Fatalf("ComputeKVScale448(448) = (%v, %v), want (1.0, nil)", scale, err)
	}
	scale, err = ComputeKVScale448(224.0)
	if err != nil || math.Abs(scale-0.5) > 1e-12 {
		t.Fatalf("ComputeKVScale448(224) = (%v, %v), want (0.5, nil)", scale, err)
	}

	vals := []float64{-112.0, 22.4, 448.0, 0.0}
	qFP8, sFP8, err := QuantizeKVWithScale448(vals, KVScaleFormatFP8)
	if err != nil {
		t.Fatalf("QuantizeKVWithScale448 FP8: %v", err)
	}
	qNVFP4, sNVFP4, err := QuantizeKVWithScale448(vals, KVScaleFormatNVFP4)
	if err != nil {
		t.Fatalf("QuantizeKVWithScale448 NVFP4: %v", err)
	}
	if sFP8 != 1.0 || sNVFP4 != 1.0 {
		t.Fatalf("expected shared scale 1.0, got FP8=%v NVFP4=%v", sFP8, sNVFP4)
	}
	for i := range vals {
		if math.Abs(qFP8[i]-qNVFP4[i]) > 1e-12 {
			t.Fatalf("format divergence at %d: fp8=%v nvfp4=%v", i, qFP8[i], qNVFP4[i])
		}
	}

	zeros, sZero, err := QuantizeKVWithScale448([]float64{0, 0}, KVScaleFormatFP8)
	if err != nil || sZero != 0 || zeros[0] != 0 || zeros[1] != 0 {
		t.Fatalf("zero tensor failed: (%v, %v, %v)", zeros, sZero, err)
	}

	if _, err := ComputeKVScale448(-1); err == nil {
		t.Fatal("expected error for negative amax")
	}
	if _, _, err := QuantizeKVWithScale448(vals, KVScaleFormat("int8")); err == nil {
		t.Fatal("expected error for unsupported format")
	}
}
