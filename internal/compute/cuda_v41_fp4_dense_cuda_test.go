//go:build cuda && cgo

package compute

import (
	"math"
	"math/rand"
	"testing"
)

// TestCUDAV41FP4DenseGEMMParity runs the DS4.1 FP4 dense GEMM on a native
// sm_120a/sm_120f image and compares it with the host oracle on the same
// quantized operands. The activation quantizer runs on the device, so the oracle
// quantizes X on the host with the same per-row rule. It also checks that the
// device launch counter advances by exactly the number of GEMM calls.
// fak-test:runtime slow est=10s lane=cuda
func TestCUDAV41FP4DenseGEMMParity(t *testing.T) {
	cb := cudaOrSkip(t)
	if !cb.V41FP4Available() {
		t.Skip("native sm_120a/sm_120f block-scaled FP4 MMA is not available on this image")
	}
	const m, n, k = 33, 96, 208 // k is a multiple of 16 but not 64: exercises K padding
	rng := rand.New(rand.NewSource(0x41f4))
	w := make([]float32, n*k)
	x := make([]float32, m*k)
	for i := range w {
		w[i] = float32(rng.NormFloat64())
	}
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	packed, scales, ts := QuantizeNVFP4Rows(w, n, k)
	wt, err := cb.V41FP4UploadWeight(packed, scales, ts, n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer wt.Free()
	if err := cb.V41FP4ResetLaunchCount(); err != nil {
		t.Fatal(err)
	}
	before, err := cb.V41FP4LaunchCount()
	if err != nil {
		t.Fatal(err)
	}
	xt := cb.Upload(NewF32(cb, []int{m, k}, x), F32)
	const calls = 2
	var y Tensor
	for i := 0; i < calls; i++ {
		y, err = cb.V41FP4GEMM(wt, xt, m)
		if err != nil {
			t.Fatal(err)
		}
	}
	got := cb.Read(y)
	after, err := cb.V41FP4LaunchCount()
	if err != nil {
		t.Fatal(err)
	}
	if after-before != calls {
		t.Fatalf("launch counter delta %d, want %d", after-before, calls)
	}
	ref, err := ReferenceV41FP4GEMM(packed, scales, ts, n, k, x, m)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != m*n || len(ref) != m*n {
		t.Fatalf("output lengths device=%d reference=%d, want %d each", len(got), len(ref), m*n)
	}
	var maxRef, maxErr float64
	for i := range ref {
		gotV, refV := float64(got[i]), float64(ref[i])
		if math.IsNaN(gotV) || math.IsInf(gotV, 0) || math.IsNaN(refV) || math.IsInf(refV, 0) {
			t.Fatalf("non-finite V41 FP4 dense GEMM output at index %d: device=%v reference=%v", i, got[i], ref[i])
		}
		maxRef = math.Max(maxRef, math.Abs(refV))
		maxErr = math.Max(maxErr, math.Abs(gotV-refV))
	}
	if maxErr > 1e-2*maxRef {
		t.Fatalf("max abs error %.5g exceeds 1e-2 * max|ref| (%.5g)", maxErr, maxRef)
	}
	t.Logf("V41 FP4 dense GEMM launches before=%d after=%d delta=%d; max abs error %.3g (max|ref| %.3g)", before, after, after-before, maxErr, maxRef)
}
