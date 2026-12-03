package agent

import (
	"math"
	"testing"
)

func TestA3FusedSwiGLUIntoMatchesReferenceAndZeroAllocs(t *testing.T) {
	gate := []float32{-10, -1, 0, 0.5, 2.5, 12}
	up := []float32{1.5, -2, 3, 4, -0.5, 0.25}
	dst := make([]float32, len(gate))

	if err := FusedSwiGLUInto(dst, gate, up); err != nil {
		t.Fatalf("FusedSwiGLUInto: %v", err)
	}
	for i := range gate {
		want := float32(float64(gate[i])/(1.0+math.Exp(-float64(gate[i])))) * up[i]
		if math.Abs(float64(dst[i]-want)) > 1e-5 {
			t.Fatalf("idx %d: got %v, want %v", i, dst[i], want)
		}
	}

	// Verify in-place aliasing (dst == gate) produces identical result with 0 allocs.
	aliased := append([]float32(nil), gate...)
	allocs := testing.AllocsPerRun(20, func() {
		copy(aliased, gate)
		if err := FusedSwiGLUInto(aliased, aliased, up); err != nil {
			t.Fatalf("aliased FusedSwiGLUInto: %v", err)
		}
	})
	if allocs != 0 {
		t.Fatalf("expected 0 allocs, got %v", allocs)
	}
	for i := range dst {
		if aliased[i] != dst[i] {
			t.Fatalf("aliased[%d] = %v, want %v", i, aliased[i], dst[i])
		}
	}
}

func TestA3FusedSwiGLUMatVecMatchesTwoPassAndZeroAllocs(t *testing.T) {
	inDim, outDim := 4, 3
	input := []float32{1, -2, 0.5, 3}
	gateW := []float32{
		0.1, 0.2, -0.3, 0.4,
		-0.5, 0.6, 0.7, -0.8,
		1.0, 0.0, -1.0, 0.5,
	}
	upW := []float32{
		0.5, -0.25, 1.0, 0.1,
		0.2, 0.3, -0.4, 0.5,
		-0.1, 0.8, 0.2, -0.3,
	}

	// Reference two-pass computation.
	gateRef := make([]float32, outDim)
	upRef := make([]float32, outDim)
	want := make([]float32, outDim)
	for r := 0; r < outDim; r++ {
		for c := 0; c < inDim; c++ {
			gateRef[r] += gateW[r*inDim+c] * input[c]
			upRef[r] += upW[r*inDim+c] * input[c]
		}
		want[r] = SiLU32(gateRef[r]) * upRef[r]
	}

	dst := make([]float32, outDim)
	allocs := testing.AllocsPerRun(20, func() {
		if err := FusedSwiGLUMatVec(dst, input, gateW, upW, outDim, inDim); err != nil {
			t.Fatalf("FusedSwiGLUMatVec: %v", err)
		}
	})
	if allocs != 0 {
		t.Fatalf("expected 0 allocs, got %v", allocs)
	}
	for r := 0; r < outDim; r++ {
		if math.Abs(float64(dst[r]-want[r])) > 1e-5 {
			t.Fatalf("row %d: got %v, want %v", r, dst[r], want[r])
		}
	}
}

func TestA3RejectsMismatchedLengths(t *testing.T) {
	if err := FusedSwiGLUInto(make([]float32, 2), make([]float32, 3), make([]float32, 3)); err == nil {
		t.Fatal("expected error for dst len mismatch")
	}
	if err := FusedSwiGLUMatVec(make([]float32, 2), make([]float32, 4), make([]float32, 8), make([]float32, 7), 2, 4); err == nil {
		t.Fatal("expected error for weight len mismatch")
	}
}
