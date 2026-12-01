//go:build cuda && cgo && !fak_cuda_v41_shared_attention

package model

import (
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// Guard on real hardware: FAK_V41_DEVICE_SPARSE_ATTN=1 binds the exact CUDA
// sink through the session, the call dispatches the device kernel (witnessed
// by its dispatch counter), and the result matches the host contraction. With
// the flag off nothing binds. A skip (no reachable GPU) is not a pass.
// fak-test:runtime fast est=1s lane=default
func TestV41DeviceSparseAttentionCUDASessionUsesDevice(t *testing.T) {
	be, ok := compute.Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered (no reachable CUDA device)")
	}
	t.Setenv(compute.V41DeviceSparseAttentionEnv, "0")
	if (&Session{M: &Model{}, Backend: be}).v41SharedAttentionFunc() != nil {
		t.Fatal("device sparse attention bound with the flag off")
	}
	t.Setenv(compute.V41DeviceSparseAttentionEnv, "1")
	s := &Session{M: &Model{}, Backend: be}
	attend := s.v41SharedAttentionFunc()
	if attend == nil {
		t.Fatal("FAK_V41_DEVICE_SPARSE_ATTN=1 did not bind the CUDA sparse sink")
	}
	rng := rand.New(rand.NewSource(64))
	const heads, dim, n, topk = 64, 512, 700, 640
	q, kv, sink := make([]float32, heads*dim), make([]float32, n*dim), make([]float32, heads)
	for _, xs := range [][]float32{q, kv, sink} {
		for i := range xs {
			xs[i] = float32(rng.NormFloat64())
		}
	}
	idx := make([]int32, topk)
	for i := range idx {
		idx[i] = int32(rng.Intn(n+1)) - 1
	}
	opt := V41SparseAttentionSinkOptions{B: 1, M: 1, Heads: heads, HeadDim: dim, N: n, TopK: topk, Softmax: float32(1 / math.Sqrt(dim))}
	host, err := V41SparseAttentionSink(q, kv, sink, idx, opt)
	if err != nil {
		t.Fatal(err)
	}
	before := compute.V41SparseSinkExactDispatches()
	out, err := v41SparseAttentionSinkWithDevice(5, q, kv, sink, idx, opt, attend)
	if err != nil {
		t.Fatal(err)
	}
	if got := compute.V41SparseSinkExactDispatches() - before; got != 1 {
		t.Fatalf("device dispatches=%d want 1", got)
	}
	mismatches := 0
	for i := range host {
		if math.Float32bits(out[i]) == math.Float32bits(host[i]) {
			continue
		}
		mismatches++
		if d := math.Abs(float64(out[i] - host[i])); d > 2e-6*math.Max(math.Abs(float64(host[i])), 1e-3) {
			t.Fatalf("out[%d]=%g host=%g", i, out[i], host[i])
		}
	}
	t.Logf("device vs host: %d/%d bit mismatches", mismatches, len(host))
	if mismatches*1000 > len(host) {
		t.Fatalf("device vs host: %d of %d outputs differ in bits; only the rare double-exp edge is admitted", mismatches, len(host))
	}
}
