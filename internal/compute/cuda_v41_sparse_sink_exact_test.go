//go:build cuda && cgo && !fak_cuda_v41_shared_attention

package compute

import (
	"errors"
	"math"
	"math/rand"
	"testing"
)

func v41SparseSinkExactCUDABackend(t *testing.T) *cudaBackend {
	t.Helper()
	be, ok := Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered (no reachable CUDA device); a skip is not a pass")
	}
	c, ok := be.(*cudaBackend)
	if !ok {
		t.Fatalf("cuda backend is %T", be)
	}
	return c
}

func v41SparseSinkExactUpload(t *testing.T, c *cudaBackend, shape []int, values []float32) Tensor {
	t.Helper()
	d := c.UploadClass(NewF32(Default(), shape, values), F32, MemoryActivation, "v41-sparse-sink-exact-test")
	t.Cleanup(func() { c.Free(d) })
	return d
}

func v41SparseSinkExactRun(t *testing.T, c *cudaBackend, q, kv, sink []float32, heads, dim int, scale float32, mode V41SharedAttentionMode) ([]float32, error) {
	t.Helper()
	rows := len(kv) / dim
	sinkValues := sink
	if sinkValues == nil {
		sinkValues = []float32{0}
	}
	qt := v41SparseSinkExactUpload(t, c, []int{heads, dim}, q)
	kt := v41SparseSinkExactUpload(t, c, []int{rows, dim}, kv)
	st := v41SparseSinkExactUpload(t, c, []int{len(sinkValues)}, sinkValues)
	out, err := c.V41SharedAttention(qt, kt, st, rows, heads, dim, scale, mode, sink != nil)
	if err != nil {
		return nil, err
	}
	defer c.Free(out)
	return append([]float32(nil), c.Read(out)...), nil
}

// Guard: the default CUDA build offers the exact sink only behind the flag.
// fak-test:runtime fast est=50ms lane=default
func TestV41SparseSinkExactCUDAFlagGate(t *testing.T) {
	c := v41SparseSinkExactCUDABackend(t)
	t.Setenv(V41DeviceSparseAttentionEnv, "0")
	if c.SupportsV41SharedAttention() {
		t.Fatal("exact device sparse attention admitted without FAK_V41_DEVICE_SPARSE_ATTN=1")
	}
	t.Setenv(V41DeviceSparseAttentionEnv, "1")
	if !c.SupportsV41SharedAttention() {
		t.Fatal("exact device sparse attention refused with FAK_V41_DEVICE_SPARSE_ATTN=1 on a live device")
	}
}

// GPU witness: the CUDA kernel equals its Go mirror (which equals the host
// sink contraction bit for bit). The only admitted difference is the double
// exp's sub-ulp rounding surviving the F32 cast, reported as bit mismatches.
// fak-test:runtime fast est=2s lane=default
func TestV41SparseSinkExactCUDAMatchesReference(t *testing.T) {
	c := v41SparseSinkExactCUDABackend(t)
	t.Setenv(V41DeviceSparseAttentionEnv, "1")
	rng := rand.New(rand.NewSource(20261201))
	fill := func(n int, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
		}
		return out
	}
	type geometry struct{ heads, dim, rows int }
	cases := []geometry{{1, 1, 1}, {3, 5, 7}, {17, 33, 65}, {64, 512, 640}, {64, 512, 1}, {64, 512, 2049}}
	for i := 0; i < 12; i++ {
		cases = append(cases, geometry{1 + rng.Intn(40), 1 + rng.Intn(300), 1 + rng.Intn(400)})
	}
	before := V41SparseSinkExactDispatches()
	dispatched, bitMismatches, total := uint64(0), 0, 0
	for ci, g := range cases {
		for variant := 0; variant < 4; variant++ {
			mode := V41SharedAttentionMode(variant & 1)
			q, kv := fill(g.heads*g.dim, 1), fill(g.rows*g.dim, 2)
			var sink []float32
			if variant&2 == 2 {
				sink = fill(g.heads, 2)
			}
			scale := float32(1 / math.Sqrt(float64(g.dim)))
			want, words := V41SparseSinkExactReference(q, kv, sink, g.heads, g.dim, scale, mode)
			if err := decodeV41SharedAttentionStatus(words, g.heads, g.rows, g.dim); err != nil {
				t.Fatalf("case %d/%d mirror fault %v", ci, variant, err)
			}
			got, err := v41SparseSinkExactRun(t, c, q, kv, sink, g.heads, g.dim, scale, mode)
			if err != nil {
				t.Fatalf("case %d/%d (%+v): %v", ci, variant, g, err)
			}
			dispatched++
			for i := range want {
				total++
				if math.Float32bits(got[i]) == math.Float32bits(want[i]) {
					continue
				}
				bitMismatches++
				if d := math.Abs(float64(got[i] - want[i])); d > 2e-6*math.Max(math.Abs(float64(want[i])), 1e-3) {
					t.Fatalf("case %d/%d (%+v): out[%d]=%g want %g", ci, variant, g, i, got[i], want[i])
				}
			}
		}
	}
	if after := V41SparseSinkExactDispatches(); after-before != dispatched {
		t.Fatalf("dispatch witness advanced %d, want %d", after-before, dispatched)
	}
	t.Logf("exact CUDA sink: %d outputs, %d bit mismatches", total, bitMismatches)
	// Only the double exp's sub-ulp edge may survive the F32 cast; it is rare
	// per term. Any order change in a sequential reduction moves most outputs.
	if bitMismatches*1000 > total {
		t.Fatalf("exact CUDA sink: %d of %d outputs differ in bits; the kernel left the sequential order", bitMismatches, total)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestV41SparseSinkExactCUDAFaultAttribution(t *testing.T) {
	c := v41SparseSinkExactCUDABackend(t)
	t.Setenv(V41DeviceSparseAttentionEnv, "1")
	check := func(name string, q, kv []float32, heads, dim int, stage V41SharedAttentionStage) {
		t.Helper()
		_, words := V41SparseSinkExactReference(q, kv, nil, heads, dim, 1, V41SharedAttentionPlain)
		wantErr := decodeV41SharedAttentionStatus(words, heads, len(kv)/dim, dim)
		var want *V41SharedAttentionArithmeticError
		if !errors.As(wantErr, &want) || want.Stage != stage {
			t.Fatalf("%s: mirror fault %v, want stage %v", name, wantErr, stage)
		}
		_, err := v41SparseSinkExactRun(t, c, q, kv, nil, heads, dim, 1, V41SharedAttentionPlain)
		var got *V41SharedAttentionArithmeticError
		if !errors.As(err, &got) || *got != *want {
			t.Fatalf("%s: device fault %v, want %v", name, err, want)
		}
	}
	check("score", []float32{1e20, 1, 1e20, 1}, []float32{1, 1, 1e20, 1, 1e20, 1}, 2, 2, V41SharedAttentionStageScore)
	maxF := float32(math.MaxFloat32)
	for rows := 3; rows <= 16; rows++ {
		kv := make([]float32, rows*2)
		for r := 0; r < rows; r++ {
			kv[r*2], kv[r*2+1] = 1, maxF
		}
		_, words := V41SparseSinkExactReference([]float32{0, 0, 0, 0}, kv, nil, 2, 2, 1, V41SharedAttentionPlain)
		if words[0] == uint32(V41SharedAttentionStageValue) {
			check("value", []float32{0, 0, 0, 0}, kv, 2, 2, V41SharedAttentionStageValue)
			return
		}
	}
	t.Fatal("no value-overflow case in the fault corpus")
}
