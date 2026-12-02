//go:build cuda && cgo && !fak_cuda_v41_shared_attention

package model

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41SparseSinkMicrobenchEnv opts into the per-layer sparse sink attention
// microbench. CI never sets it; when set, it reports timings and fails only
// if more than 0.1% of outputs differ in bits from the host.
const v41SparseSinkMicrobenchEnv = "FAK_V41_SPARSE_ATTN_MICROBENCH"

type v41SparseSinkBenchRow struct {
	Phase        string  `json:"phase"`
	Context      int     `json:"context_tokens"`
	Shape        string  `json:"shape"`
	Rows         int     `json:"rows_per_query"`
	Positions    int     `json:"positions"`
	HostMs       float64 `json:"host_ms_median"`
	DeviceMs     float64 `json:"device_ms_median"`
	Speedup      float64 `json:"speedup_host_over_device"`
	Outputs      int     `json:"outputs"`
	BitMismatch  int     `json:"bit_mismatches"`
	MaxRelErr    float64 `json:"max_rel_err"`
	DeviceDetail string  `json:"device_detail"`
}

func v41BenchMedian(xs []time.Duration) float64 {
	sort.Slice(xs, func(i, j int) bool { return xs[i] < xs[j] })
	return float64(xs[len(xs)/2].Microseconds()) / 1000
}

func v41BenchCompare(host, dev []float32) (mismatch int, maxRel float64) {
	for i := range host {
		if math.Float32bits(host[i]) == math.Float32bits(dev[i]) {
			continue
		}
		mismatch++
		rel := math.Abs(float64(host[i]-dev[i])) / math.Max(math.Abs(float64(host[i])), 1e-3)
		maxRel = math.Max(maxRel, rel)
	}
	return mismatch, maxRel
}

// TestV41SparseSinkAttentionMicrobenchCUDA times one DS4.1 layer's sparse sink
// attention on the host contraction against the exact CUDA kernel
// (FAK_V41_DEVICE_SPARSE_ATTN=1) at 1024 and 2048 context tokens, and counts
// output bit mismatches between them. Geometry is DS4.1 Flash's: 64 heads of
// 512 dims, a 128-token window, CSA layers adding min(T/4, 512) compressed
// rows and HCA layers T/128 (a dense T-row decode arm is a stress case).
// The host arm is the pooled multi-worker contraction. Decode times one query
// per call (device: Q upload, dispatch, readback; KV uploaded once outside the
// timer, standing in for the session's resident mirror, which this bench does
// not drive). Prefill times a T-position cold chunk: host runs the
// per-position contraction over pre-resident inputs (each call rescans the
// whole bank for finiteness); the device runs one batched call including the
// query/bank/sink upload and the output readback, so the prefill ratio is
// biased against the device. No warm-up rep; medians absorb one cold rep.
// Opt-in: FAK_V41_SPARSE_ATTN_MICROBENCH=1; results go to the log as JSON.
func TestV41SparseSinkAttentionMicrobenchCUDA(t *testing.T) {
	if os.Getenv(v41SparseSinkMicrobenchEnv) != "1" {
		t.Skip("set FAK_V41_SPARSE_ATTN_MICROBENCH=1 to run the sparse sink microbench")
	}
	be, ok := compute.Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered (no reachable CUDA device)")
	}
	t.Setenv(compute.V41DeviceSparseAttentionEnv, "1")
	shared, ok := be.(compute.V41SharedAttentionBackend)
	if !ok || !shared.SupportsV41SharedAttention() {
		t.Fatal("cuda backend does not offer exact sparse sink attention with the flag on")
	}
	batch, ok := be.(compute.V41SharedAttentionBatchBackend)
	if !ok || !batch.SupportsV41SharedAttentionBatch() {
		t.Fatal("cuda backend does not offer the batched sparse sink with the flag on")
	}
	const heads, dim, window, topk = 64, 512, 128, 512
	scale := float32(1 / math.Sqrt(dim))
	reps := 9
	rng := rand.New(rand.NewSource(20261202))
	fill := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64())
		}
		return out
	}
	upload := func(shape []int, v []float32) compute.Tensor {
		return uploadHostF32Class(be, shape, v, compute.MemoryActivation, "v41-sparse-sink-microbench")
	}
	var rows []v41SparseSinkBenchRow
	emit := func(r v41SparseSinkBenchRow) {
		b, _ := json.Marshal(r)
		t.Logf("V41_SPARSE_ATTN_MICROBENCH %s", b)
		rows = append(rows, r)
	}
	for _, T := range []int{1024, 2048} {
		for _, shape := range []struct {
			name string
			n    int
		}{{"csa", window + min(T/4, topk)}, {"hca", window + T/128}, {"dense", T}} {
			// Decode: one query against n selected rows.
			n := shape.n
			q, kv, sink := fill(heads*dim), fill(n*dim), fill(heads)
			idx := make([]int32, n)
			for i := range idx {
				idx[i] = int32(i)
			}
			opt := V41SparseAttentionSinkOptions{B: 1, M: 1, Heads: heads, HeadDim: dim, N: n, TopK: n, Softmax: scale}
			var host []float32
			hostT := make([]time.Duration, reps)
			for r := range reps {
				start := time.Now()
				out, err := V41SparseAttentionSink(q, kv, sink, idx, opt)
				hostT[r] = time.Since(start)
				if err != nil {
					t.Fatal(err)
				}
				host = out
			}
			kt, st := upload([]int{n, dim}, kv), upload([]int{heads}, sink)
			var dev []float32
			devT := make([]time.Duration, reps)
			for r := range reps {
				start := time.Now()
				qt := upload([]int{heads, dim}, q)
				out, err := shared.V41SharedAttention(qt, kt, st, n, heads, dim, scale, compute.V41SharedAttentionPlain, true)
				if err != nil {
					t.Fatal(err)
				}
				dev = append(dev[:0], be.Read(out)...)
				devT[r] = time.Since(start)
				be.Free(out)
				be.Free(qt)
			}
			be.Free(kt)
			mm, rel := v41BenchCompare(host, dev)
			hm, dm := v41BenchMedian(hostT), v41BenchMedian(devT)
			emit(v41SparseSinkBenchRow{Phase: "decode", Context: T, Shape: shape.name, Rows: n, Positions: 1,
				HostMs: hm, DeviceMs: dm, Speedup: hm / dm, Outputs: len(host), BitMismatch: mm, MaxRelErr: rel,
				DeviceDetail: "q upload + dispatch + readback, kv resident"})
			be.Free(st)

			// Prefill: a T-position cold chunk. Position p sees the last
			// min(p+1, window) tokens plus up to shape-many compressed rows.
			if shape.name == "dense" {
				continue
			}
			bankRows := T + T/4
			maxRows := n
			pq := fill(T * heads * dim)
			bank, psink := fill(bankRows*dim), fill(heads)
			sel := make([]int32, T*maxRows)
			counts := make([]int32, T)
			for p := range T {
				c := 0
				for w := max(0, p+1-window); w <= p; w++ {
					sel[p*maxRows+c] = int32(w)
					c++
				}
				visible := (p + 1) / 4
				if shape.name == "hca" {
					visible = (p + 1) / 128
				}
				comp := min(visible, maxRows-window)
				for i := range comp {
					sel[p*maxRows+c] = int32(T + i*visible/max(comp, 1))
					c++
				}
				counts[p] = int32(c)
			}
			prefReps := 3
			hostP := make([]time.Duration, prefReps)
			hostOut := make([]float32, T*heads*dim)
			for r := range prefReps {
				start := time.Now()
				for p := range T {
					c := int(counts[p])
					pidx := sel[p*maxRows : p*maxRows+c]
					popt := V41SparseAttentionSinkOptions{B: 1, M: 1, Heads: heads, HeadDim: dim, N: bankRows, TopK: c, Softmax: scale}
					out, err := V41SparseAttentionSink(pq[p*heads*dim:(p+1)*heads*dim], bank, psink, pidx, popt)
					if err != nil {
						t.Fatal(err)
					}
					copy(hostOut[p*heads*dim:], out)
				}
				hostP[r] = time.Since(start)
			}
			devP := make([]time.Duration, prefReps)
			var devOut []float32
			for r := range prefReps {
				start := time.Now()
				qt := upload([]int{T, heads, dim}, pq)
				bt := upload([]int{bankRows, dim}, bank)
				pst := upload([]int{heads}, psink)
				out, err := batch.V41SharedAttentionBatch(qt, bt, pst, sel, counts, T, maxRows, heads, dim, scale, compute.V41SharedAttentionPlain, true)
				if err != nil {
					t.Fatal(err)
				}
				devOut = append(devOut[:0], be.Read(out)...)
				devP[r] = time.Since(start)
				for _, x := range []compute.Tensor{out, qt, bt, pst} {
					be.Free(x)
				}
			}
			mm, rel = v41BenchCompare(hostOut, devOut)
			hm, dm = v41BenchMedian(hostP), v41BenchMedian(devP)
			emit(v41SparseSinkBenchRow{Phase: "prefill", Context: T, Shape: shape.name, Rows: maxRows, Positions: T,
				HostMs: hm, DeviceMs: dm, Speedup: hm / dm, Outputs: len(hostOut), BitMismatch: mm, MaxRelErr: rel,
				DeviceDetail: "one batched call incl. q/bank/sink upload + readback"})
		}
	}
	for _, r := range rows {
		if r.BitMismatch*1000 > r.Outputs {
			t.Errorf("%s T=%d %s: %d of %d outputs differ in bits", r.Phase, r.Context, r.Shape, r.BitMismatch, r.Outputs)
		}
	}
	t.Logf("V41_SPARSE_ATTN_MICROBENCH_HOST cpus=%d gomaxprocs=%d", runtime.NumCPU(), runtime.GOMAXPROCS(0))
}
