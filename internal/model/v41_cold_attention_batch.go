package model

import (
	"errors"
	"fmt"
	"math"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41ColdAttentionBatch is one cold layer's position-batched selection: every
// position contracts rows of one bank (the layer's seq window rows, then the
// shared compressed rows) in exactly the slot order its per-position request
// would gather them.
type v41ColdAttentionBatch struct {
	bank    [][]float32
	rows    []int32 // [seq, maxRows] bank indices, padded with -1
	counts  []int32 // [seq]
	maxRows int
}

// v41ColdAttentionBatchPlan mirrors the per-position cold loop's selection:
// the combined branch's window keys, canonical IDs and causal mask
// (v41CombinedAttentionValidated) and the plain branch's window keys
// (v41PlainWindowIndexList). It validates every bank row, query, sink and ID
// once per layer before any device effect; refusal messages follow the
// per-position composer, though one batch may name a different first offender.
func (m *Model) v41ColdAttentionBatchPlan(l, seq, nH, hd int, src v41LayerSources, qkv v41LayerQKV, indexList []int32, sink []float32) (*v41ColdAttentionBatch, error) {
	cfg, plan := m.Cfg, src.plan
	combined := plan.Ratio > 0 || plan.Role == V41AttentionRoleReader
	fail := func(message string) error {
		return v41StageErr(v41StageAttention, l, fmt.Errorf("%w: combined attention %s", ErrV41ForwardStage, message))
	}
	qCount, qOK := checkedMulInt(nH, hd)
	if l < 0 || seq <= 1 || nH <= 0 || hd <= 0 || !qOK || len(qkv.qHeads) != seq || len(qkv.kvRows) != seq ||
		(sink != nil && len(sink) != nH) {
		return nil, fail("input shape or byte count is invalid")
	}
	if scale := cfg.attnScale(); !finite32(scale) || scale == 0 {
		return nil, fail("scale must be finite and nonzero")
	}
	for _, q := range qkv.qHeads {
		if len(q) != qCount {
			return nil, fail("input shape or byte count is invalid")
		}
		if err := finiteRow32(q, "combined attention input"); err != nil {
			return nil, v41StageErr(v41StageAttention, l, err)
		}
	}
	if err := finiteRow32(sink, "combined attention input"); err != nil {
		return nil, v41StageErr(v41StageAttention, l, err)
	}
	b := &v41ColdAttentionBatch{bank: qkv.kvRows}
	var shared [][]float32
	if combined {
		shared = src.sharedKV
		b.bank = append(append(make([][]float32, 0, seq+len(shared)), qkv.kvRows...), shared...)
	}
	if len(b.bank) > math.MaxInt32 {
		return nil, fail("row or index count overflows")
	}
	for _, row := range b.bank {
		if len(row) != hd {
			return nil, fail("row width differs from head width")
		}
		if err := finiteRow32(row, "combined attention row"); err != nil {
			return nil, v41StageErr(v41StageAttention, l, err)
		}
	}
	window := cfg.windowForLayer(l)
	sourceRatio := plan.kvGroupSize(cfg)
	var width int
	if combined && indexList != nil {
		width = plan.topKWidth()
		if width <= 0 || len(indexList) != seq*width {
			return nil, v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: compressed selection does not cover every query", ErrV41ForwardStage))
		}
		for _, id := range indexList {
			if id < -1 || int(id) >= len(shared) {
				return nil, fail("canonical compressed row ID is out of range")
			}
		}
	}
	selections := make([][]int32, seq)
	for t := 0; t < seq; t++ {
		keys := v41PlainWindowKeys(t, window)
		sel := make([]int32, 0, len(keys)+len(shared))
		sel = append(sel, keys...) // window slot i is bank row keys[i]
		if combined {
			visible := func(id int32) bool {
				// Avoid (pos+1)/ratio and (id+1)*ratio overflow at extreme positions.
				return id >= 0 && t >= sourceRatio-1 && int(id) <= (t-(sourceRatio-1))/sourceRatio
			}
			if indexList != nil {
				for _, id := range indexList[t*width : (t+1)*width] {
					if visible(id) {
						sel = append(sel, int32(seq)+id)
					}
				}
			} else {
				for group := range shared {
					if visible(int32(group)) {
						sel = append(sel, int32(seq+group))
					}
				}
			}
		}
		selections[t] = sel
		b.maxRows = max(b.maxRows, len(sel))
	}
	if _, ok := checkedMulInt(seq, b.maxRows); !ok || seq*b.maxRows > math.MaxInt32 {
		return nil, fail("row or index count overflows")
	}
	b.rows = make([]int32, seq*b.maxRows)
	b.counts = make([]int32, seq)
	for t, sel := range selections {
		copy(b.rows[t*b.maxRows:], sel)
		for i := t*b.maxRows + len(sel); i < (t+1)*b.maxRows; i++ {
			b.rows[i] = -1
		}
		b.counts[t] = int32(len(sel))
	}
	return b, nil
}

// v41ColdBatchedAttentionOp returns the session's batch-capable device
// operation for a canonical binding, or nil to keep the per-position loop.
func v41ColdBatchedAttentionOp(seq int, scratch *v41ProjScratch) (*Session, compute.V41SharedAttentionBatchBackend) {
	if seq <= 1 || scratch == nil {
		return nil, nil
	}
	binding := scratch.sharedAttentionBinding
	if binding == nil || binding.native.core == nil || binding.attentionFunc() == nil {
		return nil, nil
	}
	s := binding.native.owner
	if s == nil || s.Backend == nil || s.Backend != binding.native.backend || s.halClosed || s.halFailure != nil {
		return nil, nil
	}
	op, ok := s.Backend.(compute.V41SharedAttentionBatchBackend)
	if !ok || !op.SupportsV41SharedAttentionBatch() {
		return nil, nil
	}
	return s, op
}

// v41ColdBatchedAttention contracts every cold position of one layer in one
// device call (ds41-g4-device-sparse-attn-prefill-batch-20261201): one query
// panel, one bank and one sink upload, one launch, one readback. Each
// position's output is bit-identical to its per-position device call. The
// caller selects it with v41ColdBatchedAttentionOp. A selected failure retires
// the session exactly like the per-position binding: there is no host replay.
func (m *Model) v41ColdBatchedAttention(s *Session, op compute.V41SharedAttentionBatchBackend, l, seq, nH, hd int, src v41LayerSources, qkv v41LayerQKV, indexList []int32, sink []float32) (out [][]float32, err error) {
	plan, err := m.v41ColdAttentionBatchPlan(l, seq, nH, hd, src, qkv, indexList, sink)
	if err != nil {
		return nil, err
	}
	if plan.maxRows == 0 {
		out = make([][]float32, seq)
		for t := range out {
			out[t] = make([]float32, nH*hd)
		}
		return out, nil
	}
	values, err := s.v41SharedAttentionBatchRun(l, op, plan, qkv.qHeads, sink, nH, hd, m.Cfg.attnScale())
	if err != nil {
		return nil, &V41SharedAttentionOperationError{Layer: l, Cause: v41StageErr(v41StageAttention, l, err)}
	}
	width := nH * hd
	out = make([][]float32, seq)
	for t := range out {
		out[t] = values[t*width : (t+1)*width : (t+1)*width]
		if finiteErr := finiteRow32(out[t], "combined attention output"); finiteErr != nil {
			return nil, &V41SharedAttentionOperationError{Layer: l, Cause: v41StageErr(v41StageAttention, l, finiteErr)}
		}
	}
	return out, nil
}

// v41SharedAttentionBatchRun is the batched device dispatch. Like the
// per-position core it owns every tensor it allocates, retires the session on
// any selected failure, and returns a fresh host copy of checked readback.
func (s *Session) v41SharedAttentionBatchRun(layer int, op compute.V41SharedAttentionBatchBackend, plan *v41ColdAttentionBatch, queries [][]float32, sink []float32, nH, hd int, scale float32) (result []float32, cause error) {
	s.ensureOpenBackendSession()
	stage := "payload"
	closeFailure := func(err error) error {
		closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-shared-attention-batch", Layer: layer, Stage: stage, Cause: err}
		s.halFailure = closed
		s.closeBackendOwned()
		return closed
	}
	var owned []compute.Tensor
	defer func() {
		for i := len(owned) - 1; i >= 0; i-- {
			func() {
				defer func() { _ = recover() }() // a failed release never replaces the selected outcome
				s.Backend.Free(owned[i])
			}()
		}
	}()
	defer func() {
		if r := recover(); r != nil {
			err, ok := r.(error)
			var closed *BackendForwardOperationError
			if ok && errors.As(err, &closed) {
				panic(r)
			}
			var backendErr *compute.BackendError
			if ok && errors.As(err, &backendErr) {
				result, cause = nil, closeFailure(err)
				return
			}
			if converted, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
				if original, isErr := r.(error); isErr {
					converted = original
				}
				result, cause = nil, closeFailure(converted)
				return
			}
			if !ok {
				err = fmt.Errorf("unclassified backend panic: %v", r)
			}
			closeFailure(err)
			panic(r)
		}
	}()
	seq, width := len(queries), nH*hd
	flatQ := make([]float32, 0, seq*width)
	for _, q := range queries {
		flatQ = append(flatQ, q...)
	}
	flatBank := make([]float32, 0, len(plan.bank)*hd)
	for _, row := range plan.bank {
		flatBank = append(flatBank, row...)
	}
	upload := func(name string, shape []int, values []float32) compute.Tensor {
		stage = name + " upload"
		x := s.uploadHostF32(shape, values, compute.MemoryActivation, "V4.1 shared attention batch "+name)
		owned = append(owned, x)
		return x
	}
	qt := upload("query", []int{seq, nH, hd}, flatQ)
	bt := upload("bank", []int{len(plan.bank), hd}, flatBank)
	sinkValues := sink
	if sinkValues == nil {
		sinkValues = []float32{0}
	}
	st := upload("sink", []int{len(sinkValues)}, sinkValues)
	stage = "shared attention batch"
	out, err := op.V41SharedAttentionBatch(qt, bt, st, plan.rows, plan.counts, seq, plan.maxRows, nH, hd, scale, compute.V41SharedAttentionPlain, sink != nil)
	if out.Buf() != nil {
		owned = append(owned, out)
	}
	if err != nil {
		var batch *compute.V41SharedAttentionBatchError
		if errors.As(err, &batch) {
			err = fmt.Errorf("position %d: %w", batch.Position, err)
			var arithmetic *compute.V41SharedAttentionArithmeticError
			if errors.As(err, &arithmetic) {
				err = errors.Join(ErrV41SparseSinkNonFinite, err)
			}
		}
		return nil, closeFailure(err)
	}
	stage = "readback"
	values := s.Backend.Read(out)
	if len(values) != seq*width {
		return nil, closeFailure(errV41SharedAttentionResult)
	}
	return append([]float32(nil), values...), nil
}
