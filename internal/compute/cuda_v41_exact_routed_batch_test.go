//go:build cuda && cgo

// SPDX-License-Identifier: Apache-2.0
package compute

import (
	"math"
	"math/rand"
	"testing"
)

// v41ExactCUDABackend acquires the registered exact CUDA backend, or skips.
// A skip is not acceptance; the device witness runs on a GPU box.
func v41ExactCUDABackend(t *testing.T) *cudaBackend {
	t.Helper()
	be, ok := Lookup("cuda")
	if !ok || be == nil || be.Name() != "cuda" {
		t.Skip("exact cuda backend not registered")
	}
	c, ok := be.(*cudaBackend)
	if !ok || c == nil {
		t.Fatalf("registered cuda backend has unexpected concrete type %T", be)
	}
	if !c.V41ExactRoutedBatchAvailable() {
		t.Skip("cuda device not admitted for the v41 exact routed batch seam")
	}
	return c
}

// v41ExactCUDAUpload uploads an F32 vector as a resident activation and frees
// it when the test ends.
func v41ExactCUDAUpload(t *testing.T, c *cudaBackend, x []float32) Tensor {
	t.Helper()
	d := c.UploadClass(NewF32(Default(), []int{len(x)}, x), F32, MemoryActivation, "v41-exact-routed-batch-test")
	t.Cleanup(func() { c.Free(d) })
	return d
}

// v41ExactCUDAKeep registers a device tensor for release at test end.
func v41ExactCUDAKeep(t *testing.T, c *cudaBackend, x Tensor) Tensor {
	t.Helper()
	t.Cleanup(func() { c.Free(x) })
	return x
}

// v41ExactCUDAFiniteBits returns the bits of a random finite binary32 value.
func v41ExactCUDAFiniteBits(rng *rand.Rand) uint32 {
	b := rng.Uint32()
	if b&0x7f800000 == 0x7f800000 {
		b &^= 0x00800000
	}
	return b
}

// v41ExactCUDASweep builds one pick's gate/up lanes from a seeded sweep that
// covers subnormals, values beyond +/-limit (when limit > 0), exact BF16 ties
// (low 16 bits 0x8000), signed zeros and ordinary normals.
func v41ExactCUDASweep(rng *rand.Rand, n int, limit float32) (gate, up []float32) {
	gate, up = make([]float32, n), make([]float32, n)
	scales := []float64{1e-3, 0.05, 1, 4, 12, 40}
	for i := 0; i < n; i++ {
		s := scales[i%len(scales)]
		switch i % 8 {
		case 0:
			gate[i], up[i] = float32(rng.NormFloat64()*s), float32(rng.NormFloat64()*s)
		case 1:
			// Subnormal gate (zero exponent, random sign and mantissa).
			gate[i] = math.Float32frombits(rng.Uint32() & 0x807fffff)
			up[i] = float32(rng.NormFloat64() * s)
		case 2:
			if limit > 0 && i%16 == 2 {
				gate[i], up[i] = limit, -limit
			} else if limit > 0 {
				gate[i] = limit * float32(1+3*rng.Float64())
				up[i] = -limit * float32(1+3*rng.Float64())
			} else {
				gate[i], up[i] = float32(rng.NormFloat64()*s), float32(rng.NormFloat64()*s)
			}
		case 3:
			if limit > 0 {
				gate[i] = -limit * float32(1+3*rng.Float64())
				up[i] = limit * float32(1+3*rng.Float64())
			} else {
				gate[i], up[i] = float32(rng.NormFloat64()*s), float32(rng.NormFloat64()*s)
			}
		case 4:
			// Exact BF16 ties: the discarded half of the low word is exactly 0x8000.
			gate[i] = math.Float32frombits(math.Float32bits(float32(rng.NormFloat64()*s))&^0xffff | 0x8000)
			up[i] = math.Float32frombits(math.Float32bits(float32(rng.NormFloat64()*s))&^0xffff | 0x8000)
		case 5:
			gate[i] = float32(rng.NormFloat64() * s)
			up[i] = math.Float32frombits(math.Float32bits(float32(rng.NormFloat64()*s))&^0xffff | 0x8000)
		case 6:
			// Signed zero gate and a subnormal up.
			if i%16 == 6 {
				gate[i] = math.Float32frombits(0x80000000)
			} else {
				gate[i] = 0
			}
			up[i] = math.Float32frombits(rng.Uint32() & 0x807fffff)
		default:
			gate[i] = float32(rng.NormFloat64() * 40)
			up[i] = float32(rng.NormFloat64() * 40)
		}
	}
	return gate, up
}

// v41ExactCUDACheck runs one batch on the device and compares every lane and
// the status word bitwise against the scalar oracle. It returns the device
// fault word.
func v41ExactCUDACheck(t *testing.T, c *cudaBackend, gates, ups [][]float32, weights []float32, limit float32) uint32 {
	t.Helper()
	k := len(gates)
	n := len(gates[0])
	lut := V41ExactSiLULUT(limit)
	gd := make([]Tensor, k)
	ud := make([]Tensor, k)
	for p := 0; p < k; p++ {
		gd[p] = v41ExactCUDAUpload(t, c, gates[p])
		ud[p] = v41ExactCUDAUpload(t, c, ups[p])
	}
	acts, status, err := c.V41ExactRoutedSwiGLUBatch(gd, ud, weights, limit)
	if err != nil {
		t.Fatalf("V41ExactRoutedSwiGLUBatch(limit=%g): %v", limit, err)
	}
	if len(acts) != k {
		t.Fatalf("V41ExactRoutedSwiGLUBatch returned %d acts, want %d", len(acts), k)
	}
	for p := range acts {
		v41ExactCUDAKeep(t, c, acts[p])
	}
	v41ExactCUDAKeep(t, c, status)
	out, err := c.V41ExactRoutedGather(acts, n, status)
	if err != nil {
		t.Fatalf("V41ExactRoutedGather(limit=%g): %v", limit, err)
	}
	v41ExactCUDAKeep(t, c, out)
	got := c.Read(out)
	if len(got) != k*n+V41ExactRoutedStatusWords {
		t.Fatalf("gather returned %d values, want %d", len(got), k*n+V41ExactRoutedStatusWords)
	}
	var wantFault uint32
	for p := 0; p < k; p++ {
		for i := 0; i < n; i++ {
			gb, ub := math.Float32bits(gates[p][i]), math.Float32bits(ups[p][i])
			bits, fault := V41ExactRoutedLane(gb, ub, limit, weights[p], lut)
			wantFault |= fault
			if g := math.Float32bits(got[p*n+i]); g != bits {
				t.Fatalf("limit=%g pick %d lane %d: got %08x want %08x (gate %08x up %08x weight %08x oracle fault %#x)",
					limit, p, i, g, bits, gb, ub, math.Float32bits(weights[p]), fault)
			}
		}
	}
	fault, err := V41ExactRoutedStatus(got[k*n:])
	if err != nil {
		t.Fatalf("status record: %v", err)
	}
	if fault != wantFault {
		t.Fatalf("limit=%g status fault %#x, want OR of oracle faults %#x", limit, fault, wantFault)
	}
	return fault
}

// fak-test:runtime integration est=5s lane=optin
// Device witness: the batched routed SwiGLU must equal the scalar oracle
// bit-for-bit across a seeded sweep, and re-uploads the SiLU LUT when the
// clamp limit changes.
func TestV41RoutedExactCUDABatchMatchesOracle(t *testing.T) {
	c := v41ExactCUDABackend(t)
	const k, n = 6, 2304
	rng := rand.New(rand.NewSource(0x41e5))
	weights := []float32{0.5, -1.25, 0, 1e-3, 3, -0.75}
	// Two limits in sequence exercise the LUT re-upload; the return to 4
	// exercises a second re-upload, and 0 disables the clamp.
	for _, limit := range []float32{4, 11.5, 0, 4} {
		gates := make([][]float32, k)
		ups := make([][]float32, k)
		for p := 0; p < k; p++ {
			gates[p], ups[p] = v41ExactCUDASweep(rng, n, limit)
		}
		v41ExactCUDACheck(t, c, gates, ups, weights, limit)
	}
}

// fak-test:runtime integration est=5s lane=optin
// Each fault bit must be raised by the device exactly when the oracle raises
// it, and faulted lanes publish zero.
func TestV41RoutedExactCUDABatchFaultLanes(t *testing.T) {
	c := v41ExactCUDABackend(t)
	const k, n = 6, 2304
	rng := rand.New(rand.NewSource(0x41f4))
	// Limit 0 disables the clamp so the overflow cases are reachable.
	weights := []float32{0.5, 0.5, 0.5, 1e10, 3.39668e38, 0.5}
	gates := make([][]float32, k)
	ups := make([][]float32, k)
	for p := 0; p < k; p++ {
		gates[p], ups[p] = v41ExactCUDASweep(rng, n, 0)
	}
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	ninf := float32(math.Inf(-1))
	special := []struct {
		p, i int
		g, u float32
	}{
		// Projection: NaN gate, and +Inf up.
		{0, 0, nan, 1},
		{0, 1, 1, inf},
		// Published: MaxFloat32 gate rounds to +Inf in BF16.
		{1, 0, math.MaxFloat32, 1},
		// Activation: silu(1e38)*1e38 overflows binary32.
		{2, 0, 1e38, 1e38},
		// Weighted: 100*1e30 is finite, *1e10 overflows.
		{3, 0, 100, 1e30},
		// DownOperand: silu(100)*bf16(0.01) ~= 1.001, *3.39668e38 is finite
		// but rounds to +Inf in BF16.
		{4, 0, 100, 0.01},
		// Projection: -Inf gate.
		{5, 0, ninf, 1},
	}
	for _, s := range special {
		gates[s.p][s.i] = s.g
		ups[s.p][s.i] = s.u
	}
	fault := v41ExactCUDACheck(t, c, gates, ups, weights, 0)
	for _, bit := range []uint32{
		V41ExactFaultProjection, V41ExactFaultPublished, V41ExactFaultActivation,
		V41ExactFaultWeighted, V41ExactFaultDownOperand,
	} {
		if fault&bit == 0 {
			t.Fatalf("device status %#x did not raise fault bit %#x", fault, bit)
		}
	}
}

// fak-test:runtime fast est=5s lane=optin
// The gather returns the K rows in order, then the status record, with no
// reordering or padding between them.
func TestV41RoutedExactCUDAGatherLayout(t *testing.T) {
	c := v41ExactCUDABackend(t)
	const h = 5120
	status := []float32{math.Float32frombits(0x2), 0, 0, 0}
	for _, k := range []int{1, 6, 8} {
		rows := make([]Tensor, k)
		want := make([]float32, 0, k*h+V41ExactRoutedStatusWords)
		for p := 0; p < k; p++ {
			row := make([]float32, h)
			for i := range row {
				row[i] = float32(p*h+i) * 0.5
			}
			rows[p] = v41ExactCUDAUpload(t, c, row)
			want = append(want, row...)
		}
		want = append(want, status...)
		st := v41ExactCUDAUpload(t, c, status)
		out, err := c.V41ExactRoutedGather(rows, h, st)
		if err != nil {
			t.Fatalf("k=%d V41ExactRoutedGather: %v", k, err)
		}
		v41ExactCUDAKeep(t, c, out)
		got := c.Read(out)
		if len(got) != k*h+V41ExactRoutedStatusWords {
			t.Fatalf("k=%d gather returned %d values, want %d", k, len(got), k*h+V41ExactRoutedStatusWords)
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("k=%d value %d: got %08x want %08x", k, i, math.Float32bits(got[i]), math.Float32bits(want[i]))
			}
		}
	}
}
