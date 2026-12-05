package model

import (
	"math"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func v41ColdPlainAttentionInput(q, sink []float32, kvRows [][]float32, keys, idx []int32, opt V41SparseAttentionSinkOptions, owner *V41AttentionState, attend v41SharedAttentionFunc) (flat []float32, window [][]float32) {
	if attend != nil && owner != nil && !v41ResidentKVDisabled &&
		v41ColdPlainAttentionCanBorrow(q, sink, kvRows, keys, idx, opt) {
		first, end := int(keys[0]), int(keys[len(keys)-1])+1
		return nil, kvRows[first:end:end]
	}
	flat = make([]float32, 0, len(keys)*opt.HeadDim)
	for _, key := range keys {
		flat = append(flat, kvRows[key]...)
	}
	return flat, nil
}

func v41ColdPlainAttentionCanBorrow(q, sink []float32, kvRows [][]float32, keys, idx []int32, opt V41SparseAttentionSinkOptions) bool {
	if opt.B != 1 || opt.M != 1 || opt.TopK < 0 || opt.TopK > math.MaxInt32 || opt.Inverse != nil ||
		len(keys) == 0 || len(keys) != opt.N || len(idx) != opt.TopK ||
		!finite32(opt.Softmax) || opt.Softmax == 0 {
		return false
	}
	if opt.TopKLength != nil && (len(opt.TopKLength) != 1 || opt.TopKLength[0] < 0 || int(opt.TopKLength[0]) > opt.TopK) {
		return false
	}
	qSize, _, err := v41SharedAttentionGeometry(opt.Heads, opt.HeadDim, opt.N)
	if err != nil || len(q) != qSize || (sink != nil && len(sink) != opt.Heads) {
		return false
	}
	for _, values := range [][]float32{q, sink} {
		for _, value := range values {
			if !finite32(value) {
				return false
			}
		}
	}
	for i, key := range keys {
		if key < 0 || int(key) >= len(kvRows) || (i > 0 && int64(key) != int64(keys[i-1])+1) {
			return false
		}
		row := kvRows[key]
		if len(row) != opt.HeadDim {
			return false
		}
		for _, value := range row {
			if !finite32(value) {
				return false
			}
		}
	}
	for _, row := range idx {
		if row < -1 || int(row) >= opt.N {
			return false
		}
	}
	return true
}

func v41ColdPlainAttentionSink(layer int, q, flat, sink []float32, window [][]float32, idx []int32, opt V41SparseAttentionSinkOptions, resident *v41ResidentKVView, attend v41SharedAttentionFunc) ([]float32, error) {
	if window != nil && (attend == nil || v41ResidentKVDisabled) {
		flat = make([]float32, 0, len(window)*opt.HeadDim)
		for _, row := range window {
			flat = append(flat, row...)
		}
		window = nil
	}
	if window == nil {
		return v41SparseAttentionSinkResident(layer, q, flat, sink, idx, opt, resident, attend)
	}
	return v41SelectedSharedAttention(layer, v41SharedAttentionRequest{
		mode: compute.V41SharedAttentionPlain, q: q, sink: sink, idx: idx, plain: opt,
		rowKV: &v41SharedAttentionRows{window: window}, resident: resident, sinkKey: resident.sinkKey,
	}, attend)
}

func (m *Model) v41ColdPlainHostAttention(q, sink []float32, kvRows [][]float32, keys, idx []int32, opt V41SparseAttentionSinkOptions) (out []float32, opened int64, handled bool, err error) {
	ledger := v41ExpertFaultLedgerOf(m, false)
	if ledger == nil {
		return
	}
	var window [][]float32
	func() {
		ledger.mu.Lock()
		defer ledger.mu.Unlock()
		if ledger.nowNanos != nil {
			return
		}
		started := ledger.nowLocked()
		if !v41ColdPlainAttentionCanBorrow(q, sink, kvRows, keys, idx, opt) {
			return
		}
		first, end := int(keys[0]), int(keys[len(keys)-1])+1
		window = kvRows[first:end:end]
		opened = started
	}()
	if window == nil {
		return
	}
	handled = true
	out, err = v41SparseAttentionSinkChecked(q, sink, idx, opt, v41SparseSinkRows{window: window})
	return
}
