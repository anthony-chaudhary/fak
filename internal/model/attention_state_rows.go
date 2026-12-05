package model

import (
	"fmt"
	"math"
)

type attentionRowSpec struct {
	KVHeads, HeadDim, Window int
}

type attentionLayerRows struct {
	spec             attentionRowSpec
	stride, capacity int
	k, v             []float32
}

type attentionStateRows struct {
	layers       []attentionLayerRows
	history      []int
	maxTokens    int
	payloadBytes int64
}

func attentionStateRowBytes(specs []attentionRowSpec, maxTokens int, budget int64) (int64, error) {
	if len(specs) == 0 || maxTokens <= 0 || budget <= 0 || int64(maxTokens) > math.MaxInt64/hostPositionBytes {
		return 0, fmt.Errorf("model: invalid attention row reservation")
	}
	bytes := int64(maxTokens) * hostPositionBytes
	for l, spec := range specs {
		stride, ok := checkedMulInt(spec.KVHeads, spec.HeadDim)
		if !ok || spec.KVHeads <= 0 || spec.HeadDim <= 0 || spec.Window == 0 {
			return 0, fmt.Errorf("model: invalid attention row geometry at layer %d", l)
		}
		capacity := maxTokens
		if spec.Window > 0 && spec.Window < capacity {
			capacity = spec.Window
		}
		cells, ok := checkedMulInt(capacity, stride)
		if !ok || int64(cells) > math.MaxInt64/8 || bytes > math.MaxInt64-int64(cells)*8 {
			return 0, fmt.Errorf("model: attention row reservation overflows at layer %d", l)
		}
		bytes += int64(cells) * 8 // independent F32 K and V planes
	}
	if bytes > int64(int(^uint(0)>>1)) {
		return 0, fmt.Errorf("model: attention row reservation exceeds addressable payload")
	}
	if bytes > budget {
		return 0, fmt.Errorf("model: attention row reservation needs %d bytes, budget %d", bytes, budget)
	}
	return bytes, nil
}

func newAttentionStateRows(specs []attentionRowSpec, maxTokens int, budget int64) (*attentionStateRows, error) {
	bytes, err := attentionStateRowBytes(specs, maxTokens, budget)
	if err != nil {
		return nil, err
	}
	out := &attentionStateRows{layers: make([]attentionLayerRows, len(specs)),
		history: make([]int, 0, maxTokens), maxTokens: maxTokens, payloadBytes: bytes}
	for l, spec := range specs {
		capacity := maxTokens
		if spec.Window > 0 && spec.Window < capacity {
			capacity = spec.Window
		}
		stride := spec.KVHeads * spec.HeadDim // checked above, before any allocation
		out.layers[l] = attentionLayerRows{spec: spec, stride: stride, capacity: capacity,
			k: make([]float32, capacity*stride), v: make([]float32, capacity*stride)}
	}
	return out, nil
}

func (s *attentionStateRows) row(layer, position int) ([]float32, []float32) {
	r := &s.layers[layer]
	start := len(s.history) - r.capacity
	if start < 0 {
		start = 0
	}
	if position < start || position >= len(s.history) {
		panic("model: attention row position is not retained")
	}
	offset := (position % r.capacity) * r.stride
	return r.k[offset : offset+r.stride], r.v[offset : offset+r.stride]
}

type attentionPendingRow struct{ k, v []float32 }

func (s *attentionStateRows) publish(id int, pending []attentionPendingRow) {
	if len(s.history) >= s.maxTokens || len(pending) != len(s.layers) {
		panic("model: attention row publication exceeds reservation")
	}
	for l, row := range pending {
		if len(row.k) != s.layers[l].stride || len(row.v) != s.layers[l].stride {
			panic("model: attention row publication geometry mismatch")
		}
	}
	position := len(s.history)
	for l, row := range pending {
		r := &s.layers[l]
		offset := (position % r.capacity) * r.stride
		copy(r.k[offset:offset+r.stride], row.k)
		copy(r.v[offset:offset+r.stride], row.v)
	}
	s.history = append(s.history, id) // exact reserved capacity; never grows
}

func (s *attentionStateRows) clone() *attentionStateRows {
	if s == nil {
		return nil
	}
	out := &attentionStateRows{layers: make([]attentionLayerRows, len(s.layers)),
		history: make([]int, len(s.history), s.maxTokens), maxTokens: s.maxTokens, payloadBytes: s.payloadBytes}
	copy(out.history, s.history)
	for l, r := range s.layers {
		out.layers[l] = r
		out.layers[l].k = make([]float32, len(r.k))
		out.layers[l].v = make([]float32, len(r.v))
		copy(out.layers[l].k, r.k)
		copy(out.layers[l].v, r.v)
	}
	return out
}

func (s *attentionStateRows) close() {
	if s != nil {
		s.layers, s.history = nil, nil
		s.payloadBytes = 0
	}
}
