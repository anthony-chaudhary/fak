package compute

import (
	"math"
	"testing"
)

// CPU-only checks for the grouped routed-expert panels. They prove geometry, scalar
// refusal and the SwiGLU/BF16 op sequence in pure Go. They do not prove device bits:
// that is the G4 witness (cuda_v41_routed_panel_g4_test.go, GPU, run later).

func v41PanelF32(rows, width int) Tensor {
	return Tensor{Dtype: F32, Layout: RowMajor, Shape: []int{rows, width}}
}

func TestV41RoutedPanelPlanRejectsBadGeometry(t *testing.T) {
	if _, err := PlanV41RoutedSwiGLUPanelChunk(8, 16, 0, 3); err == nil {
		t.Fatal("chunk rows=3 accepted; the down schedule admits 2/4/8 only")
	}
	if _, err := PlanV41RoutedSwiGLUPanelChunk(8, 16, 7, 2); err == nil {
		t.Fatal("chunk first=7 rows=2 on 8 panel rows accepted; first must be <= panelRows-rows")
	}
	if _, err := PlanV41RoutedSwiGLUPanelChunk(8, 16, 6, 2); err != nil {
		t.Fatalf("chunk first=6 rows=2 on 8 panel rows refused: %v", err)
	}
	if _, err := PlanV41RoutedSwiGLUPanelRow(8, 16, 8); err == nil {
		t.Fatal("row=8 on 8 rows accepted")
	}
	if _, err := PlanV41RoutedDownPanelChunk(8, 16, 0, 3); err == nil {
		t.Fatal("down chunk rows=3 accepted")
	}
	if _, err := PlanV41RoutedDownPanelChunk(8, 16, 7, 2); err == nil {
		t.Fatal("down chunk first past the panel accepted")
	}
}

func TestV41RoutedPanelValidationRejectsNonFiniteScalars(t *testing.T) {
	gate, up := v41PanelF32(8, 16), v41PanelF32(8, 16)
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	weights := []float32{1, 1}
	if _, err := validateV41RoutedSwiGLUPanelChunk(gate, up, 0, 2, nan, weights); err == nil {
		t.Fatal("NaN limit accepted by chunk validation")
	}
	if _, err := validateV41RoutedSwiGLUPanelChunk(gate, up, 0, 2, 0, []float32{1, inf}); err == nil {
		t.Fatal("Inf weight accepted by chunk validation")
	}
	if _, err := validateV41RoutedSwiGLUPanelRow(gate, up, 0, 0, nan); err == nil {
		t.Fatal("NaN weight accepted by row validation")
	}
	if _, err := validateV41RoutedSwiGLUPanelRow(gate, up, 0, inf, 1); err == nil {
		t.Fatal("Inf limit accepted by row validation")
	}
	quant := gate
	quant.Dtype = Q4_K
	if _, err := validateV41RoutedSwiGLUPanelRow(quant, up, 0, 0, 1); err == nil {
		t.Fatal("quantized operand accepted")
	}
}

// v41PanelBF16 is the rounding of k_v41_bf16_publish: add 0x7fff plus the lsb of the kept
// half, then clear the low half. The fault test matches the kernel's nonfinite check.
func v41PanelBF16(u uint32) (uint32, bool) {
	rounded := (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
	fault := (u&0x7f800000) == 0x7f800000 || (rounded&0x7f800000) == 0x7f800000
	return rounded, fault
}

// v41PanelSwiGLURef mirrors routed_swiglu_lane's sequence: bf16 both operands, clamp, silu,
// weight, bf16, with each stage's fault recorded. math.Exp stands in for device expf, so
// this checks the order of steps, not device bits.
func v41PanelSwiGLURef(gate, up, limit, weight float32) (uint32, int) {
	gb, ub := math.Float32bits(gate), math.Float32bits(up)
	gr, gf := v41PanelBF16(gb)
	ur, uf := v41PanelBF16(ub)
	if gf || uf {
		return 0x7fc00000, 1
	}
	g := float64(math.Float32frombits(gr))
	u := float64(math.Float32frombits(ur))
	if limit > 0 {
		g = math.Min(g, float64(limit))
		u = math.Max(-float64(limit), math.Min(u, float64(limit)))
	}
	t := 1 + math.Exp(-g)
	f := float32((g / t) * u)
	if (math.Float32bits(f) & 0x7f800000) == 0x7f800000 {
		return 0x7fc00000, 1
	}
	w := math.Float32bits(f * weight)
	wr, wf := v41PanelBF16(w)
	if wf {
		return 0x7fc00000, 2
	}
	return wr, 0
}

func TestV41RoutedPanelSwiGLUReferenceOrder(t *testing.T) {
	// Lanes that must fault at activation: nonfinite gate, nonfinite up.
	if _, stage := v41PanelSwiGLURef(float32(math.Inf(1)), 1, 0, 1); stage != 1 {
		t.Fatalf("Inf gate stage=%d, want 1", stage)
	}
	if _, stage := v41PanelSwiGLURef(1, float32(math.NaN()), 0, 1); stage != 1 {
		t.Fatalf("NaN up stage=%d, want 1", stage)
	}
	// A finite lane publishes a BF16-representable value (low 16 bits clear).
	bits, stage := v41PanelSwiGLURef(0.75, -1.25, 0, -0.5)
	if stage != 0 || bits&0xffff != 0 {
		t.Fatalf("finite lane bits=%#x stage=%d, want BF16-rounded success", bits, stage)
	}
	// The clamp is applied before silu: a limit of 0 disables it, a positive limit clips up.
	clipped, _ := v41PanelSwiGLURef(100, 100, 2, 1)
	unclipped, _ := v41PanelSwiGLURef(100, 100, 0, 1)
	if clipped == unclipped {
		t.Fatal("limit had no effect on a large lane")
	}
}

func TestV41RoutedPanelBF16PublishReference(t *testing.T) {
	if _, fault := v41PanelBF16(0x7f800000); !fault {
		t.Fatal("+Inf not flagged")
	}
	if _, fault := v41PanelBF16(0x3f800000); fault {
		t.Fatal("1.0 flagged")
	}
	// Round-to-nearest-even on the kept half: 0x3f808000 ties to even (lsb 0 stays 0x3f80).
	if got, _ := v41PanelBF16(0x3f808000); got != 0x3f800000 {
		t.Fatalf("tie rounding gave %#x, want 0x3f800000", got)
	}
	if got, _ := v41PanelBF16(0x3f818000); got != 0x3f820000 {
		t.Fatalf("tie rounding gave %#x, want 0x3f820000", got)
	}
}
