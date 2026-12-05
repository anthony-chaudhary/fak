package model

import (
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

var (
	hostBatchedExpertLayers int64
	hostBatchedExpertCount  int64
	hostBatchWitnessOn      bool
)

func enableHostBatchWitness() {
	hostBatchWitnessOn = true
}

func hostBatchedExpertDispatch() (int64, int64) {
	return atomic.LoadInt64(&hostBatchedExpertLayers), atomic.LoadInt64(&hostBatchedExpertCount)
}

func resetHostBatchedExpertDispatch() {
	enableHostBatchWitness()
	atomic.StoreInt64(&hostBatchedExpertLayers, 0)
	atomic.StoreInt64(&hostBatchedExpertCount, 0)
}

func recordHostBatchedExpertDispatch(k int) {
	if !hostBatchWitnessOn || k <= 0 {
		return
	}
	atomic.AddInt64(&hostBatchedExpertLayers, 1)
	atomic.AddInt64(&hostBatchedExpertCount, int64(k))
}

func batchExpertRows(K, rowsPer, inDim int, fn func(e, rlo, rhi int)) {
	if K == 0 || rowsPer == 0 {
		return
	}
	total := K * rowsPer
	body := func(lo, hi int) {
		for g := lo; g < hi; {
			e := g / rowsPer
			rlo := g - e*rowsPer
			rhi := rowsPer
			if e*rowsPer+rhi > hi {
				rhi = hi - e*rowsPer
			}
			fn(e, rlo, rhi)
			g = e*rowsPer + rhi
		}
	}
	parForRange(total, total*inDim, body)
}

func q4kBatchRows(ts []*q4kTensor, xn []float32, rowsPer int, y [][]float32) {
	K := len(ts)
	if K == 0 || rowsPer == 0 {
		return
	}
	useInt8 := q4kSDOTEnabled()
	var qv q8Vec
	if useInt8 {
		qv = quantizeVecQ8(xn)
	}
	batchExpertRows(K, rowsPer, ts[0].in, func(e, rlo, rhi int) {
		if useInt8 {
			q4kMatRowsRangeInt8(ts[e], qv, y[e], rlo, rhi)
		} else {
			q4kMatRowsRange(ts[e], xn, y[e], rlo, rhi)
		}
	})
}

func kQuantBatchRows(ts []*kQuantTensor, acts [][]float32, rowsPer int, y [][]float32) {
	K := len(ts)
	if K == 0 || rowsPer == 0 {
		return
	}
	useInt8 := make([]bool, K)
	qvs := make([]q8Vec, K)
	for e := range ts {
		useInt8[e] = kQuantSDOTEnabled(ts[e].kind)
		if useInt8[e] {
			qvs[e] = quantizeVecQ8(acts[e])
		}
	}
	batchExpertRows(K, rowsPer, ts[0].in, func(e, rlo, rhi int) {
		if useInt8[e] {
			var ranger func(*kQuantTensor, q8Vec, []float32, int, int)
			switch ts[e].kind {
			case kindQ6K:
				ranger = q6kMatRowsRangeInt8
			case kindQ2K:
				ranger = q2kMatRowsRangeInt8
			case kindQ8_0, kindQ4_0:
				ranger = ciqMatRowsRangeInt8
			default: // kindQ5K
				ranger = q5kMatRowsRangeInt8
			}
			ranger(ts[e], qvs[e], y[e], rlo, rhi)
		} else {
			kQuantMatRowsRange(ts[e], acts[e], y[e], rlo, rhi)
		}
	})
}

func batchedExpertDelta(cfg Config, picks []routePick, gate, up []*q4kTensor, down []*kQuantTensor, xn, delta []float32) {
	K := len(picks)
	H := cfg.HiddenSize
	MI := cfg.expertIntermediate()
	gOut := make([][]float32, K)
	uOut := make([][]float32, K)
	dOut := make([][]float32, K)
	for i := 0; i < K; i++ {
		gOut[i] = make([]float32, MI)
		uOut[i] = make([]float32, MI)
		dOut[i] = make([]float32, H)
	}
	q4kBatchRows(gate, xn, MI, gOut)
	q4kBatchRows(up, xn, MI, uOut)
	swig := make([][]float32, K)
	activate := func(v float32) float32 { return act(v, cfg) }
	for i := 0; i < K; i++ {
		g, u := gOut[i], uOut[i]
		if err := ffn.ApplyInPlace(g, u, activate); err != nil {
			panic(err)
		}
		swig[i] = g
	}
	kQuantBatchRows(down, swig, H, dOut)
	for i, pk := range picks {
		w := pk.weight
		d := dOut[i]
		for j := 0; j < H; j++ {
			delta[j] += w * d[j]
		}
	}
}

func (m *Model) hostBatchedGLMExperts(layer int, xn, delta []float32, picks []routePick) bool {
	if m.lora != nil {
		return false
	}
	K := len(picks)
	if K == 0 {
		return true
	}
	gate := make([]*q4kTensor, K)
	up := make([]*q4kTensor, K)
	down := make([]*kQuantTensor, K)
	for i, pk := range picks {
		g := m.q4kw[expertName(layer, pk.expert, "gate_proj.weight")]
		u := m.q4kw[expertName(layer, pk.expert, "up_proj.weight")]
		d := m.kqw[expertName(layer, pk.expert, "down_proj.weight")]
		if g == nil || u == nil || d == nil {
			return false
		}
		if m.has(expertName(layer, pk.expert, "gate_proj.bias")) ||
			m.has(expertName(layer, pk.expert, "up_proj.bias")) ||
			m.has(expertName(layer, pk.expert, "down_proj.bias")) {
			return false
		}
		gate[i], up[i], down[i] = g, u, d
	}
	recordHostBatchedExpertDispatch(K)
	batchedExpertDelta(m.Cfg, picks, gate, up, down, xn, delta)
	return true
}

func (m *Model) batchedMetalExperts(s *Session, layer int, xn, delta []float32, picks []routePick) bool {
	if m.lora != nil {
		return false
	}
	K := len(picks)
	if K == 0 {
		return true
	}
	gate := make([]string, K)
	up := make([]string, K)
	down := make([]string, K)
	q6Down := 0
	for i, pk := range picks {
		if m.has(expertName(layer, pk.expert, "gate_proj.bias")) ||
			m.has(expertName(layer, pk.expert, "up_proj.bias")) ||
			m.has(expertName(layer, pk.expert, "down_proj.bias")) {
			return false
		}
		gate[i] = expertName(layer, pk.expert, "gate_proj.weight")
		up[i] = expertName(layer, pk.expert, "up_proj.weight")
		down[i] = expertName(layer, pk.expert, "down_proj.weight")
		if dq := m.kqw[down[i]]; dq != nil && dq.kind == kindQ6K {
			q6Down++
		}
	}
	outs := s.q4kFusedMLPBatch(gate, up, down, xn)
	if outs == nil {
		return false
	}
	s.recordMetalFusedQ6KDownExperts(q6Down, true)
	H := m.Cfg.HiddenSize
	for i, pk := range picks {
		o := outs[i]
		if len(o) < H {
			return false // defensive: a short row means the batch geometry disagreed
		}
		for j := 0; j < H; j++ {
			delta[j] += pk.weight * o[j]
		}
	}
	return true
}
