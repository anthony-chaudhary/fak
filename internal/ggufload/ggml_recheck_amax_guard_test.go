package ggufload

import "testing"

func TestGGMLRecheckComputeAmaxPow2Rescale(t *testing.T) {
	// Default precision pays zero overhead and returns 1.0 even for large values.
	large := []float32{1.0, -70000.0, 128000.0}
	if s := ComputeAmaxPow2Rescale(large, MMAPrecisionDefault); s != 1.0 {
		t.Fatalf("default mode scale=%v, want 1.0", s)
	}

	// Below threshold (<= 32768) returns 1.0 in F32 mode.
	ok := []float32{-32768.0, 100.0, 32768.0}
	if s := ComputeAmaxPow2Rescale(ok, MMAPrecisionF32); s != 1.0 {
		t.Fatalf("below-threshold scale=%v, want 1.0", s)
	}

	// Above 65504 rescales by a power of two so max*scale <= 65504.
	s := ComputeAmaxPow2Rescale(large, MMAPrecisionF32)
	if s != 0.5 {
		t.Fatalf("128000 rescale=%v, want 0.5", s)
	}
	if 128000.0*s > 65504.0 {
		t.Fatalf("rescaled max %v exceeds f16 finite limit", 128000.0*s)
	}
}
