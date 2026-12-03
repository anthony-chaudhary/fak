package compute

import (
	"fmt"
	"math"
	"os"
	"testing"
)

// cuda_v41_prefill_panel_test.go -- device parity and throughput ladder for the
// CUDA V4.1 batched routed-expert prefill panel (cuda_v41_prefill_panel.go).
//
// The reference is the CPU oracle (Default()) applied one activation row at a
// time, so the panel must match the per-row stream within F32 accumulation
// tolerance. Without -tags cuda or a reachable device the parity test skips;
// FAK_CUDA_REQUIRE_DEVICE=1 turns a missing device into a failure.

// v41PanelTestCases are the DS4.1 routed-expert shapes from the measured census.
// Gate/up is 2304x5120 and down is 5120x2304.
var v41PanelTestCases = []struct {
	dt      Dtype
	out, in int
}{
	{IQ1_M, 2304, 5120},
	{IQ2_XXS, 2304, 5120},
	{IQ2_XS, 2304, 5120},
	{IQ1_M, 5120, 2304},
	{IQ2_XXS, 5120, 2304},
	{IQ2_XS, 5120, 2304},
}

// v41PanelTolerance is the allowed absolute error for an element whose oracle
// magnitude is m: an F32 accumulation-order bound scaled by the magnitude.
func v41PanelTolerance(m float32) float64 {
	return 1e-3 * math.Max(1, math.Abs(float64(m)))
}

// v41PanelCheckedRows lists the activation rows the CPU oracle re-derives: every
// row for panels up to 64 rows, otherwise the first, second, middle and last.
func v41PanelCheckedRows(rows int) []int {
	if rows <= 64 {
		all := make([]int, rows)
		for i := range all {
			all[i] = i
		}
		return all
	}
	return []int{0, 1, rows / 2, rows - 1}
}

// fak-test:runtime fast est=30s lane=default
func TestV41PrefillExpertPanelCUDADeviceParity(t *testing.T) {
	be, ok := Lookup("cuda")
	if !ok {
		if os.Getenv("FAK_CUDA_REQUIRE_DEVICE") == "1" {
			t.Fatal("FAK_CUDA_REQUIRE_DEVICE=1 but the cuda backend is not registered")
		}
		t.Skip("cuda backend not registered (build without -tags cuda or no device)")
	}
	panel, ok := be.(V41PrefillExpertPanelBackend)
	if !ok {
		t.Fatal("cuda backend does not implement V41PrefillExpertPanelBackend")
	}
	ref := Default()
	for _, tc := range v41PanelTestCases {
		raw := iqGEMVTestRawFor(tc.dt, tc.out, tc.in, uint64(0x41a0+tc.out+tc.in))
		devW := be.Upload(NewRawIQ(be, tc.dt, []int{tc.out, tc.in}, raw), tc.dt)
		refW := NewRawIQ(ref, tc.dt, []int{tc.out, tc.in}, raw)
		for _, rows := range []int{2, 3, 64, 512, 2048} {
			t.Run(fmt.Sprintf("%s/%dx%d/rows%d", tc.dt, tc.out, tc.in, rows), func(t *testing.T) {
				if !panel.SupportsV41PrefillExpertPanel(devW, rows) {
					t.Fatalf("cuda panel must admit %s %dx%d at %d rows", tc.dt, tc.out, tc.in, rows)
				}
				x := make([]float32, 0, rows*tc.in)
				for tok := 0; tok < rows; tok++ {
					x = append(x, iqGEMVTestX(tc.in, tok)...)
				}
				devX := be.Upload(NewF32(be, []int{rows * tc.in}, x), F32)
				devY, err := panel.V41PrefillExpertPanel(devW, devX, rows)
				if err != nil {
					t.Fatalf("V41PrefillExpertPanel: %v", err)
				}
				got := be.Read(devY)
				be.Free(devY)
				be.Free(devX)
				if len(got) != rows*tc.out {
					t.Fatalf("panel output len %d, want %d", len(got), rows*tc.out)
				}
				// The CPU oracle is exhaustive for small panels and sampled for large
				// ones (first, second, middle, last row) to keep the CPU cost bounded.
				for _, tok := range v41PanelCheckedRows(rows) {
					refX := NewF32(ref, []int{tc.in}, x[tok*tc.in:(tok+1)*tc.in])
					want := ref.Read(ref.MatMul(refW, refX))
					for o := 0; o < tc.out; o++ {
						g, w := got[tok*tc.out+o], want[o]
						if d := math.Abs(float64(g - w)); d > v41PanelTolerance(w) {
							t.Fatalf("row %d out %d: got %v want %v (|d|=%g)", tok, o, g, w, d)
						}
					}
				}
			})
		}
		be.Free(devW)
	}
}

// BenchmarkV41PrefillPanelCUDA measures the per-layer panel throughput ladder
// (rows/s) for the census gate shape. Run with -tags cuda on a device:
// go test -tags cuda -run x -bench V41PrefillPanel ./internal/compute/
func BenchmarkV41PrefillPanelCUDA(b *testing.B) {
	be, ok := Lookup("cuda")
	if !ok {
		b.Skip("cuda backend not registered (build without -tags cuda or no device)")
	}
	panel, ok := be.(V41PrefillExpertPanelBackend)
	if !ok {
		b.Fatal("cuda backend does not implement V41PrefillExpertPanelBackend")
	}
	const out, in = 2304, 5120
	raw := iqGEMVTestRawFor(IQ2_XXS, out, in, 0x41b0)
	devW := be.Upload(NewRawIQ(be, IQ2_XXS, []int{out, in}, raw), IQ2_XXS)
	defer be.Free(devW)
	for _, rows := range []int{2, 4, 7, 16, 24, 32, 512, 1024, 2048} {
		b.Run(fmt.Sprintf("rows%d", rows), func(b *testing.B) {
			x := make([]float32, 0, rows*in)
			for tok := 0; tok < rows; tok++ {
				x = append(x, iqGEMVTestX(in, tok)...)
			}
			devX := be.Upload(NewF32(be, []int{rows * in}, x), F32)
			defer be.Free(devX)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				devY, err := panel.V41PrefillExpertPanel(devW, devX, rows)
				if err != nil {
					b.Fatal(err)
				}
				// The following host activation consumes these rows. Include the
				// readback so the timer observes completion of the GPU work.
				be.Read(devY)
				be.Free(devY)
			}
			b.ReportMetric(float64(rows)*float64(b.N)/b.Elapsed().Seconds(), "rows/s")
		})
	}
}

// fak-test:runtime slow est=5s lane=gpu
func TestV41PrefillIQPanelExactRows(t *testing.T) {
	be, ok := Lookup("cuda")
	if !ok {
		if os.Getenv("FAK_CUDA_REQUIRE_DEVICE") == "1" {
			t.Fatal("CUDA device required")
		}
		t.Skip("CUDA unavailable")
	}
	t.Setenv("FAK_V41_PREFILL_EXPERT_PANEL", "1")
	t.Setenv("FAK_V41_PREFILL_GEMM_MIN_ROWS", "16")
	panel := be.(V41PrefillExpertPanelBackend)
	const in, out = 512, 79
	for _, dt := range []Dtype{IQ1_M, IQ2_XS, IQ2_XXS} {
		t.Run(dt.String(), func(t *testing.T) {
			raw := iqGEMVTestRawFor(dt, out, in, 90241)
			w := be.Upload(NewRawIQ(be, dt, []int{out, in}, raw), dt)
			defer be.Free(w)
			for _, rows := range []int{2, 7, 9, 15} {
				var inputs, want []float32
				for r := 0; r < rows; r++ {
					x := iqGEMVTestX(in, r)
					v := be.Upload(NewF32(be, []int{in}, x), F32)
					y := be.MatMul(w, v)
					want = append(want, be.Read(y)...)
					be.Free(y)
					be.Free(v)
					inputs = append(inputs, x...)
				}
				x := be.Upload(NewF32(be, []int{len(inputs)}, inputs), F32)
				y, err := panel.V41PrefillExpertPanel(w, x, rows)
				if err != nil {
					t.Fatal(err)
				}
				got := be.Read(y)
				be.Free(y)
				be.Free(x)
				if len(got) != len(want) {
					t.Fatalf("%d rows: got %d values, want %d", rows, len(got), len(want))
				}
				for i, value := range want {
					if math.Float32bits(got[i]) != math.Float32bits(value) {
						t.Fatalf("%d rows, element %d: got %v, want %v", rows, i, got[i], value)
					}
				}
			}
		})
	}
}
