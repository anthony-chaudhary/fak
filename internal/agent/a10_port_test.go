package agent

import (
	"math"
	"testing"
)

func TestA10PlanAndPrepareWeights(t *testing.T) {
	// Original [K=3, N=2] matrix; transpose=true turns it into [N=2, K=3]
	// padded to 32 float32s (128 bytes) per reduction row.
	src := []float32{
		1, 10,
		2, 20,
		3, 30,
	}
	prepared, layout, err := PrepareA10WeightsFloat32(src, 3, 2, true)
	if err != nil {
		t.Fatalf("PrepareA10WeightsFloat32: %v", err)
	}
	if layout.Rows != 2 || layout.Cols != 3 || layout.PaddedCols != 32 || layout.StrideBytes != 128 {
		t.Fatalf("unexpected layout: %+v", layout)
	}
	if len(prepared) != 64 || layout.TotalBytes != 256 {
		t.Fatalf("unexpected prepared size: len=%d bytes=%d", len(prepared), layout.TotalBytes)
	}

	x := []float32{4, 5, 6}
	// Row 0: 1*4 + 2*5 + 3*6 = 32
	d0, err := DotA10PreparedRow(prepared, layout, 0, x)
	if err != nil {
		t.Fatalf("DotA10PreparedRow 0: %v", err)
	}
	// Row 1: 10*4 + 20*5 + 30*6 = 320
	d1, err := DotA10PreparedRow(prepared, layout, 1, x)
	if err != nil {
		t.Fatalf("DotA10PreparedRow 1: %v", err)
	}
	if math.Abs(float64(d0-32)) > 1e-6 || math.Abs(float64(d1-320)) > 1e-6 {
		t.Fatalf("got (%v, %v), want (32, 320)", d0, d1)
	}
}

func TestA10PrepareNoTransposeAndErrors(t *testing.T) {
	prepared, layout, err := PrepareA10WeightsFloat32([]float32{1, 2, 3, 4}, 2, 2, false)
	if err != nil {
		t.Fatalf("PrepareA10WeightsFloat32 no-transpose: %v", err)
	}
	if layout.Transposed || layout.StrideBytes%A10LineBytes != 0 {
		t.Fatalf("expected 128-byte stride, got %+v", layout)
	}
	d1, err := DotA10PreparedRow(prepared, layout, 1, []float32{10, 20})
	if err != nil {
		t.Fatalf("DotA10PreparedRow: %v", err)
	}
	if math.Abs(float64(d1-110)) > 1e-6 {
		t.Fatalf("got %v, want 110", d1)
	}

	if _, err := PlanA10WeightLayout(0, 4, 4, false); err == nil {
		t.Fatal("expected error for rows <= 0")
	}
	if _, err := PlanA10WeightLayout(4, 4, 3, false); err == nil {
		t.Fatal("expected error for non-divisor elemBytes")
	}
	if _, _, err := PrepareA10WeightsFloat32([]float32{1}, 2, 2, false); err == nil {
		t.Fatal("expected error for src length mismatch")
	}
	if _, err := DotA10PreparedRow(prepared, layout, 2, []float32{1, 2}); err == nil {
		t.Fatal("expected error for out-of-range row")
	}
}
