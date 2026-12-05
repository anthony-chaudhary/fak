package model

import (
	"fmt"
	"math"
)

func ForwardKimiK31DSAStep(st *KimiK31DSALayerState, p *KimiK31DSAParams, x []float32) []float32 {
	if st == nil || p == nil {
		panic("model: kimik31 dsa step: nil state or params")
	}
	if len(x) != p.Hidden {
		panic(fmt.Sprintf("model: kimik31 dsa step: input length %d != Hidden %d", len(x), p.Hidden))
	}
	if st.LatentDim != p.KVLoRA+p.QkRope || st.IdxDim != p.IdxDim {
		panic(fmt.Sprintf("model: kimik31 dsa step: state dims (%d,%d) != params ((kvlora+rope)%d, idxdim %d)",
			st.LatentDim, st.IdxDim, p.KVLoRA+p.QkRope, p.IdxDim))
	}

	// 1. The q latent; the indexer queries read the SAME normalized latent.
	qr := kdaMatVecMul(p.WQa, x, p.QLoRA, p.Hidden)
	rmsnormInto(qr, qr, p.WQaNorm, p.RMSEps)
	qFull := kdaMatVecMul(p.WQb, qr, p.NumHeads*(p.QkNope+p.QkRope), p.QLoRA)

	latent, ik := kimiK31DSACacheRow(p, x)
	st.Append(latent, ik)

	// 4-5. Lightning-indexer scores over ALL cached cells, then top-k.
	iq := kdaMatVecMul(p.WIdxQ, qr, p.IdxHeads*p.IdxDim, p.QLoRA)
	iw := kdaMatVecMul(p.WIdxProj, x, p.IdxHeads, p.Hidden)
	preScale := float32(1.0 / math.Sqrt(float64(p.IdxHeads*p.IdxDim)))
	for i := range iw {
		iw[i] *= preScale
	}
	scores := kimiK31DSAIndexerScores(st, p, iq, iw)
	sel := SelectKimiK31DSATopK(scores, p.TopK)

	// 6-7. Sparse absorbed MLA over the selected cells, gate, o_proj.
	return kimiK31DSAAttendAndOut(st, p, qFull, sel, x)
}

func ForwardKimiK31DSAStepWithSelection(st *KimiK31DSALayerState, p *KimiK31DSAParams, x []float32, sel []int) []float32 {
	if st == nil || p == nil {
		panic("model: kimik31 dsa step-with-selection: nil state or params")
	}
	if len(x) != p.Hidden {
		panic(fmt.Sprintf("model: kimik31 dsa step-with-selection: input length %d != Hidden %d", len(x), p.Hidden))
	}
	if st.LatentDim != p.KVLoRA+p.QkRope || st.IdxDim != p.IdxDim {
		panic(fmt.Sprintf("model: kimik31 dsa step-with-selection: state dims (%d,%d) != params ((kvlora+rope)%d, idxdim %d)",
			st.LatentDim, st.IdxDim, p.KVLoRA+p.QkRope, p.IdxDim))
	}
	if len(sel) == 0 {
		panic("model: kimik31 dsa step-with-selection: empty selection")
	}

	// Cache row first: the selection may reference the current cell.
	latent, ik := kimiK31DSACacheRow(p, x)
	st.Append(latent, ik)

	n := st.Len()
	prev := -1
	for _, t := range sel {
		if t < prev || t >= n {
			panic(fmt.Sprintf("model: kimik31 dsa step-with-selection: sel entry %d out of ordered range [0,%d)", t, n))
		}
		prev = t
	}

	// Shared layers skip the indexer but still need Qcur for the MLA.
	qr := kdaMatVecMul(p.WQa, x, p.QLoRA, p.Hidden)
	rmsnormInto(qr, qr, p.WQaNorm, p.RMSEps)
	qFull := kdaMatVecMul(p.WQb, qr, p.NumHeads*(p.QkNope+p.QkRope), p.QLoRA)
	out := make([]float32, p.NumHeads*p.VDim)
	kimiK31DSASparseMLA(st, p, qFull, sel, out)
	return kimiK31DSAGateAndOut(p, out, x)
}

func kimiK31DSACacheRow(p *KimiK31DSAParams, x []float32) (latent, ik []float32) {
	latRaw := kdaMatVecMul(p.WKvA, x, p.KVLoRA+p.QkRope, p.Hidden)
	kvCmprN := make([]float32, p.KVLoRA)
	rmsnormInto(kvCmprN, latRaw[:p.KVLoRA], p.WKvANorm, p.RMSEps)
	latent = make([]float32, p.KVLoRA+p.QkRope)
	copy(latent, kvCmprN)
	copy(latent[p.KVLoRA:], latRaw[p.KVLoRA:])
	ik = layernorm(kdaMatVecMul(p.WIdxK, x, p.IdxDim, p.Hidden),
		p.IdxKNormW, p.IdxKNormB, p.IdxEps)
	return latent, ik
}

func ForwardKimiK31DSAPrefillSeq(st *KimiK31DSALayerState, p *KimiK31DSAParams, xSeq []float32, T int) []float32 {
	if len(xSeq) != T*p.Hidden {
		panic(fmt.Sprintf("model: kimik31 dsa prefill: xSeq length %d != T*Hidden %d", len(xSeq), T*p.Hidden))
	}
	hid := p.Hidden
	out := make([]float32, T*hid)
	for t := 0; t < T; t++ {
		o := ForwardKimiK31DSAStep(st, p, xSeq[t*hid:(t+1)*hid])
		copy(out[t*hid:(t+1)*hid], o)
	}
	return out
}

func kimiK31DSAIndexerScores(st *KimiK31DSALayerState, p *KimiK31DSAParams, iq, iw []float32) []float32 {
	n := st.Len()
	scores := make([]float32, n)
	for tau := 0; tau < n; tau++ {
		ikRow := st.IndexK[tau*p.IdxDim : (tau+1)*p.IdxDim]
		var s float32
		for h := 0; h < p.IdxHeads; h++ {
			iqRow := iq[h*p.IdxDim : (h+1)*p.IdxDim]
			var d float32
			for j := 0; j < p.IdxDim; j++ {
				d += iqRow[j] * ikRow[j]
			}
			if d > 0 {
				s += iw[h] * d
			}
		}
		scores[tau] = s
	}
	return scores
}

func kimiK31DSAAttendAndOut(st *KimiK31DSALayerState, p *KimiK31DSAParams, qFull []float32, sel []int, x []float32) []float32 {
	out := make([]float32, p.NumHeads*p.VDim)
	kimiK31DSASparseMLA(st, p, qFull, sel, out)
	return kimiK31DSAGateAndOut(p, out, x)
}

func kimiK31DSASparseMLA(st *KimiK31DSALayerState, p *KimiK31DSAParams, qFull []float32, sel []int, out []float32) {
	headK := p.QkNope + p.QkRope
	kqScale := float32(1.0 / math.Sqrt(float64(headK)))
	vbHeadRows := p.VDim * p.KVLoRA
	for h := 0; h < p.NumHeads; h++ {
		qBase := h * headK
		qNope := qFull[qBase : qBase+p.QkNope]
		qPe := qFull[qBase+p.QkNope : qBase+headK]

		qAbs := make([]float32, p.KVLoRA)
		for j := 0; j < p.KVLoRA; j++ {
			var s float32
			for i := 0; i < p.QkNope; i++ {
				s += p.WKb[(h*p.QkNope+i)*p.KVLoRA+j] * qNope[i]
			}
			qAbs[j] = s
		}

		nSel := len(sel)
		wts := make([]float32, nSel)
		for i, tau := range sel {
			row := tau * st.LatentDim
			s := dot(qAbs, st.Latent[row:row+p.KVLoRA]) +
				dot(qPe, st.Latent[row+p.KVLoRA:row+st.LatentDim])
			wts[i] = s * kqScale
		}
		kimiK31DSASoftmax(wts)

		wbOff := h * vbHeadRows
		for v := 0; v < p.VDim; v++ {
			var acc float32
			for i, tau := range sel {
				wi := wts[i]
				if wi == 0 {
					continue
				}
				row := tau * st.LatentDim
				wRow := wbOff + v*p.KVLoRA
				var vp float32
				for kv := 0; kv < p.KVLoRA; kv++ {
					vp += p.WVb[wRow+kv] * st.Latent[row+kv]
				}
				acc += wi * vp
			}
			out[h*p.VDim+v] = acc
		}
	}
}

func kimiK31DSASoftmax(s []float32) {
	if len(s) == 0 {
		return
	}
	m := s[0]
	for _, v := range s[1:] {
		if v > m {
			m = v
		}
	}
	var sum float32
	for i, v := range s {
		s[i] = float32(math.Exp(float64(v - m)))
		sum += s[i]
	}
	inv := float32(1.0 / float64(sum))
	for i := range s {
		s[i] *= inv
	}
}

func kimiK31DSAGateAndOut(p *KimiK31DSAParams, out, x []float32) []float32 {
	if p.WGate != nil {
		g := kdaMatVecMul(p.WGate, x, p.NumHeads*p.VDim, p.Hidden)
		for i := range out {
			out[i] *= sigmoidf(g[i])
		}
	}
	return kdaMatVecMul(p.WO, out, p.Hidden, p.NumHeads*p.VDim)
}
