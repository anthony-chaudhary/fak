package model

import (
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41SparseSinkGather mirrors the session payload gather: valid slots in slot
// order, -1 and slots past the top-k length dropped, duplicates kept.
func v41SparseSinkGather(kv []float32, idx []int32, length, dim int) ([]float32, int) {
	var out []float32
	rows := 0
	for _, row := range idx[:length] {
		if row < 0 {
			continue
		}
		out = append(out, kv[int(row)*dim:(int(row)+1)*dim]...)
		rows++
	}
	return out, rows
}

// CPU oracle in the style of TestV41RoutedExact*: the model host sink
// contraction and the CUDA kernel's Go mirror must agree bit for bit on the
// gathered payload the session binding hands the device, including the pooled
// host arm (large heads*topk*dim) and the DS4.1 Flash head geometry.
// fak-test:runtime fast est=400ms lane=default
func TestV41SparseSinkExactMatchesHostSink(t *testing.T) {
	workerBudgetMu.Lock()
	oldWorkers, oldSource := numWorkers, workerBudgetSource
	workerBudgetMu.Unlock()
	t.Cleanup(func() {
		workerBudgetMu.Lock()
		numWorkers, workerBudgetSource = oldWorkers, oldSource
		workerBudgetMu.Unlock()
	})
	for _, workers := range []int{1, 4} {
		if err := SetWorkers(workers); err != nil {
			t.Fatal(err)
		}
		v41SparseSinkExactHostCases(t, workers)
	}
}

func v41SparseSinkExactHostCases(t *testing.T, workers int) {
	t.Helper()
	rng := rand.New(rand.NewSource(41))
	fill := func(n int, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
		}
		return out
	}
	type geometry struct{ heads, dim, n, topk int }
	cases := []geometry{{1, 1, 1, 1}, {2, 3, 5, 7}, {4, 16, 40, 24}, {8, 64, 300, 128}, {64, 512, 160, 96}}
	for c := 0; c < 24; c++ {
		cases = append(cases, geometry{1 + rng.Intn(12), 1 + rng.Intn(48), 1 + rng.Intn(64), 1 + rng.Intn(64)})
	}
	pooled := 0
	for ci, g := range cases {
		if workers > 1 && g.heads*g.dim*g.topk >= parThreshold {
			pooled++ // v41SparseAttentionSinkChecked takes the pooled arm
		}
		for variant := 0; variant < 4; variant++ {
			q, kv := fill(g.heads*g.dim, 1), fill(g.n*g.dim, 2)
			idx := make([]int32, g.topk)
			for i := range idx {
				idx[i] = int32(rng.Intn(g.n+1)) - 1 // -1 marks an empty slot; duplicates occur
			}
			var sink []float32
			if variant&1 == 1 {
				sink = fill(g.heads, 2)
			}
			opt := V41SparseAttentionSinkOptions{B: 1, M: 1, Heads: g.heads, HeadDim: g.dim, N: g.n, TopK: g.topk,
				Softmax: float32(1 / math.Sqrt(float64(g.dim)))}
			length := g.topk
			if variant&2 == 2 {
				length = rng.Intn(g.topk + 1)
				opt.TopKLength = []int32{int32(length)}
			}
			host, err := V41SparseAttentionSink(q, kv, sink, idx, opt)
			if err != nil {
				t.Fatalf("case %d/%d host: %v", ci, variant, err)
			}
			gathered, rows := v41SparseSinkGather(kv, idx, length, g.dim)
			if rows == 0 {
				for i, v := range host {
					if v != 0 {
						t.Fatalf("case %d/%d: empty selection host out[%d]=%g", ci, variant, i, v)
					}
				}
				continue
			}
			mirror, words := compute.V41SparseSinkExactReference(q, gathered, sink, g.heads, g.dim, opt.Softmax, compute.V41SharedAttentionPlain)
			for h := 0; h < g.heads; h++ {
				if words[h*4] != 0 {
					t.Fatalf("case %d/%d: mirror fault record %v at head %d", ci, variant, words[h*4:h*4+4], h)
				}
			}
			for i := range host {
				if math.Float32bits(host[i]) != math.Float32bits(mirror[i]) {
					t.Fatalf("case %d/%d (%+v): out[%d] host=%g mirror=%g", ci, variant, g, i, host[i], mirror[i])
				}
			}
		}
	}
	if workers > 1 && pooled < 2 {
		t.Fatalf("workers=%d: only %d geometries reach the pooled host arm", workers, pooled)
	}
}

// Guard (default build): a backend whose capability follows the flag, as the
// CUDA backend's does, binds the device contraction and dispatches the sparse
// sink call there; with the flag off nothing binds and the host serves it. The
// flag-to-real-CUDA capability wiring itself is witnessed on a GPU by
// TestV41SparseSinkExactCUDAFlagGate and TestV41DeviceSparseAttentionCUDASessionUsesDevice.
// fak-test:runtime fast est=20ms lane=default
func TestV41DeviceSparseAttentionFlagSelectsDevice(t *testing.T) {
	q := []float32{0.5, -1, 2, 0.25}
	kv := []float32{2, -4, 6, 8, -1, 3}
	idx := []int32{2, -1, 0, 2}
	opt := V41SparseAttentionSinkOptions{B: 1, M: 1, Heads: 2, HeadDim: 2, N: 3, TopK: 4, Softmax: 0.7}
	sink := []float32{0.1, -0.3}
	host, err := V41SparseAttentionSink(q, kv, sink, idx, opt)
	if err != nil {
		t.Fatal(err)
	}
	for _, on := range []bool{false, true} {
		value := "0"
		if on {
			value = "1"
		}
		t.Setenv(compute.V41DeviceSparseAttentionEnv, value)
		// Capability follows the flag exactly as the CUDA backend's does.
		b := newV41SharedAttentionTestBackend()
		b.supported = compute.V41DeviceSparseAttentionEnabled()
		s := &Session{M: &Model{}, Backend: b}
		attend := s.v41SharedAttentionFunc()
		if (attend != nil) != on {
			t.Fatalf("flag=%s: bound=%v", value, attend != nil)
		}
		out, err := v41SparseAttentionSinkWithDevice(3, q, kv, sink, idx, opt, attend)
		if err != nil {
			t.Fatalf("flag=%s: %v", value, err)
		}
		want := 0
		if on {
			want = 1
		}
		if len(b.calls) != want {
			t.Fatalf("flag=%s: device dispatches=%d want %d", value, len(b.calls), want)
		}
		for i := range host {
			if math.Abs(float64(out[i]-host[i])) > 1e-6*math.Max(1, math.Abs(float64(host[i]))) {
				t.Fatalf("flag=%s: out[%d]=%g host=%g", value, i, out[i], host[i])
			}
		}
		s.Close()
	}
}
