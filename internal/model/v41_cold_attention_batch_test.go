package model

import (
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41ColdBatchTestBackend adds the position-batched contraction to the CPU
// recorder. The batch arithmetic is the CUDA kernel's Go mirror, which is
// bit-identical to the host sink per position, so any difference from the
// per-position path is a selection, mask, bank or layout defect.
type v41ColdBatchTestBackend struct {
	*v41SharedAttentionTestBackend
	batches   int
	positions int
	fail      error
}

func (b *v41ColdBatchTestBackend) SupportsV41SharedAttentionBatch() bool { return true }

func (b *v41ColdBatchTestBackend) V41SharedAttentionBatch(q, bank, sink compute.Tensor, rows, counts []int32, positions, maxRows, heads, dim int, scale float32, mode compute.V41SharedAttentionMode, hasSink bool) (compute.Tensor, error) {
	inner := b.v41SharedAttentionTestBackend
	for _, x := range []compute.Tensor{q, bank, sink} {
		if x.Backend() != inner || !inner.allocations[x.Buf()] || x.Dtype != compute.F32 {
			return compute.Tensor{}, errors.New("batch operand is not a live device upload")
		}
	}
	if len(q.Shape) != 3 || q.Shape[0] != positions || q.Shape[1] != heads || q.Shape[2] != dim ||
		len(bank.Shape) != 2 || bank.Shape[1] != dim || len(counts) != positions || len(rows) != positions*maxRows {
		return compute.Tensor{}, errors.New("batch geometry mismatch")
	}
	b.batches++
	b.positions += positions
	if b.fail != nil {
		return compute.Tensor{}, b.fail
	}
	var sinkValues []float32
	if hasSink {
		sinkValues = append([]float32(nil), inner.Backend.Read(sink)...)
	}
	values, words := compute.V41SparseSinkExactBatchReference(inner.Backend.Read(q), inner.Backend.Read(bank), sinkValues, rows, counts, maxRows, heads, dim, scale, mode)
	if err := compute.DecodeV41SharedAttentionBatchStatus(words, counts, heads, dim); err != nil {
		return compute.Tensor{}, err
	}
	out := compute.NewF32(inner, []int{positions, heads, dim}, values)
	inner.allocations[out.Buf()] = true
	return out, nil
}

type v41ColdBatchCase struct {
	name      string
	window    int
	ratio     int
	groups    int
	topK      int // 0: every group is a candidate (nil index list)
	sink      bool
	seq       int
	fullWidth bool
}

func v41ColdBatchFixture(t *testing.T, c v41ColdBatchCase, rng *rand.Rand) (*Model, v41LayerSources, v41LayerQKV, []int32, []float32) {
	t.Helper()
	cfg := v41FullGeometryConfig(t)
	cfg.Window = []int{c.window}
	m := &Model{Cfg: cfg}
	width := cfg.NumHeads * cfg.HeadDim
	fill := func(n int, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
		}
		return out
	}
	qkv := v41LayerQKV{qHeads: make([][]float32, c.seq), kvRows: make([][]float32, c.seq)}
	panel := fill(c.seq*width, 0.5)
	for row := 0; row < c.seq; row++ {
		qkv.qHeads[row] = panel[row*width : (row+1)*width : (row+1)*width]
		qkv.kvRows[row] = fill(cfg.HeadDim, 1)
	}
	src := v41LayerSources{}
	var indexList []int32
	if c.ratio > 0 {
		src.plan.Ratio = c.ratio
		for g := 0; g < c.groups; g++ {
			src.sharedKV = append(src.sharedKV, fill(cfg.HeadDim, 1))
		}
		if c.topK > 0 {
			src.plan.TopKWidth = c.topK
			indexList = make([]int32, c.seq*c.topK)
			for i := range indexList {
				indexList[i] = int32(rng.Intn(c.groups+1)) - 1 // -1 padding and repeats occur
			}
		}
	}
	var sink []float32
	if c.sink {
		sink = fill(cfg.NumHeads, 1)
	}
	return m, src, qkv, indexList, sink
}

// CPU oracle: the batched cold layer (one device call per layer) equals the
// per-position host loop bit for bit across the plain and combined branches,
// causal compressed masks, explicit and implicit index lists, -1/duplicate
// IDs, windows and sinks; and it dispatches exactly one batch per layer.
// fak-test:runtime fast est=1500ms lane=default
func TestV41ColdAttentionBatchMatchesPerPosition(t *testing.T) {
	rng := rand.New(rand.NewSource(20261201))
	cases := []v41ColdBatchCase{
		{name: "plain-window2", window: 2, seq: 5},
		{name: "plain-full-causal-sink", window: -1, seq: 6, sink: true},
		{name: "combined-all-groups", window: 2, ratio: 2, groups: 3, seq: 7},
		{name: "combined-index-sink", window: 3, ratio: 2, groups: 4, topK: 3, seq: 9, sink: true},
		{name: "combined-ratio4-index", window: 4, ratio: 4, groups: 2, topK: 2, seq: 9},
		{name: "combined-hidden-groups", window: 1, ratio: 4, groups: 5, seq: 3, sink: true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m, src, qkv, indexList, sink := v41ColdBatchFixture(t, c, rng)
			cfg := m.Cfg
			want, err := m.v41LayerAttentionContract(0, c.seq, cfg.NumHeads, cfg.HeadDim, src, qkv, indexList, sink, &v41ForwardState{}, &v41ProjScratch{})
			if err != nil {
				t.Fatalf("per-position host: %v", err)
			}
			backend := &v41ColdBatchTestBackend{v41SharedAttentionTestBackend: newV41SharedAttentionTestBackend()}
			s := &Session{M: m, Backend: backend}
			t.Cleanup(s.Close)
			binding := s.v41BindSharedAttention()
			if binding == nil {
				t.Fatal("canonical attention did not bind")
			}
			scratch := &v41ProjScratch{sharedAttentionBinding: binding}
			got, err := m.v41LayerAttentionContract(0, c.seq, cfg.NumHeads, cfg.HeadDim, src, qkv, indexList, sink, &v41ForwardState{}, scratch)
			if err != nil {
				t.Fatalf("batched: %v", err)
			}
			if backend.batches != 1 || backend.positions != c.seq || len(backend.calls) != 0 {
				t.Fatalf("dispatch: batches=%d positions=%d per-position calls=%d, want 1/%d/0", backend.batches, backend.positions, len(backend.calls), c.seq)
			}
			if len(got) != len(want) {
				t.Fatalf("rows=%d want %d", len(got), len(want))
			}
			for row := range want {
				for i := range want[row] {
					if math.Float32bits(got[row][i]) != math.Float32bits(want[row][i]) {
						t.Fatalf("position %d out[%d]=%g per-position=%g", row, i, got[row][i], want[row][i])
					}
				}
			}
		})
	}
}

// A single position, or a binding without the batch capability, keeps the
// per-position path; a selected batch failure retires the session with no host
// replay, exactly like a per-position selected failure.
// fak-test:runtime fast est=300ms lane=default
func TestV41ColdAttentionBatchSelection(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	c := v41ColdBatchCase{window: 2, ratio: 2, groups: 2, seq: 4}
	m, src, qkv, indexList, sink := v41ColdBatchFixture(t, c, rng)
	cfg := m.Cfg
	t.Run("single-position-stays-per-position", func(t *testing.T) {
		backend := &v41ColdBatchTestBackend{v41SharedAttentionTestBackend: newV41SharedAttentionTestBackend()}
		s := &Session{M: m, Backend: backend}
		t.Cleanup(s.Close)
		scratch := &v41ProjScratch{sharedAttentionBinding: s.v41BindSharedAttention()}
		one := v41LayerQKV{qHeads: qkv.qHeads[:1], kvRows: qkv.kvRows[:1]}
		if s, op := v41ColdBatchedAttentionOp(1, scratch); s != nil || op != nil {
			t.Fatal("a one-position layer selected the batch")
		}
		if _, err := m.v41LayerAttentionContract(0, 1, cfg.NumHeads, cfg.HeadDim, src, one, nil, sink, &v41ForwardState{}, scratch); err == nil && backend.batches != 0 {
			t.Fatalf("batches=%d for one position", backend.batches)
		}
	})
	t.Run("no-capability-stays-per-position", func(t *testing.T) {
		backend := newV41SharedAttentionTestBackend()
		s := &Session{M: m, Backend: backend}
		t.Cleanup(s.Close)
		scratch := &v41ProjScratch{sharedAttentionBinding: s.v41BindSharedAttention()}
		if _, op := v41ColdBatchedAttentionOp(c.seq, scratch); op != nil {
			t.Fatal("a backend without the batch capability selected the batch")
		}
		if _, err := m.v41LayerAttentionContract(0, c.seq, cfg.NumHeads, cfg.HeadDim, src, qkv, indexList, sink, &v41ForwardState{}, scratch); err != nil {
			t.Fatal(err)
		}
		if len(backend.calls) != c.seq {
			t.Fatalf("per-position calls=%d want %d", len(backend.calls), c.seq)
		}
	})
	t.Run("selected-failure-retires-session", func(t *testing.T) {
		stop := errors.New("batched dispatch failed")
		backend := &v41ColdBatchTestBackend{v41SharedAttentionTestBackend: newV41SharedAttentionTestBackend(), fail: stop}
		s := &Session{M: m, Backend: backend}
		t.Cleanup(s.Close)
		scratch := &v41ProjScratch{sharedAttentionBinding: s.v41BindSharedAttention()}
		got, err := m.v41LayerAttentionContract(0, c.seq, cfg.NumHeads, cfg.HeadDim, src, qkv, indexList, sink, &v41ForwardState{}, scratch)
		var operation *V41SharedAttentionOperationError
		if got != nil || !errors.Is(err, stop) || !errors.As(err, &operation) {
			t.Fatalf("out=%v err=%v, want the selected batch failure", got != nil, err)
		}
		if s.halFailure == nil || len(backend.calls) != 0 {
			t.Fatalf("session not retired (halFailure=%v) or host/per-position replay ran (%d calls)", s.halFailure, len(backend.calls))
		}
	})
}
