package model

import (
	"fmt"
	"math"
)

type kimiKDAChunkScratch struct {
	d, nh, dInner          int
	qScale                 float32
	alpha, cum, uIn, pIn   []float32
	delta, kn, qn, vv      []float32
	qcAll, kcAll, vcAll    []float32
	kdot, kqdot            []float32
	betaRaw, fRawAll       []float32
	gateRawAll, outRows    []float32
	acc, oo, run, trail, w []float32
	dtilde                 []float32
}

func newKimiKDAChunkScratch(chunkSize, nh, d int) *kimiKDAChunkScratch {
	c := chunkSize
	dInner := nh * d
	return &kimiKDAChunkScratch{
		d: d, nh: nh, dInner: dInner,
		qScale:     float32(1.0 / math.Sqrt(float64(d))),
		alpha:      make([]float32, c*d),
		cum:        make([]float32, c*d),
		uIn:        make([]float32, c*d),
		pIn:        make([]float32, c*d),
		delta:      make([]float32, c*d),
		kn:         make([]float32, c*d),
		qn:         make([]float32, c*d),
		vv:         make([]float32, c*d),
		qcAll:      make([]float32, c*dInner),
		kcAll:      make([]float32, c*dInner),
		vcAll:      make([]float32, c*dInner),
		kdot:       make([]float32, c*c),
		kqdot:      make([]float32, c*c),
		betaRaw:    make([]float32, c*nh),
		fRawAll:    make([]float32, c*dInner),
		gateRawAll: make([]float32, c*dInner),
		outRows:    make([]float32, c*dInner),
		acc:        make([]float32, d),
		oo:         make([]float32, d),
		run:        make([]float32, d),
		trail:      make([]float32, d),
		w:          make([]float32, d),
		dtilde:     make([]float32, d),
	}
}

func (k *kimiKDAChunkScratch) projectAndConvChunk(st *GLM5NextKDALayerState, p *KimiK31KDAParams, xSeq []float32, start, cl int) {
	hid := p.HiddenSize
	for r := 0; r < cl; r++ {
		x := xSeq[(start+r)*hid : (start+r+1)*hid]
		qRaw := kdaMatVecMul(p.Wq, x, k.dInner, hid)
		kRaw := kdaMatVecMul(p.Wk, x, k.dInner, hid)
		vRaw := kdaMatVecMul(p.Wv, x, k.dInner, hid)
		fa := kdaMatVecMul(p.WFA, x, k.d, hid)
		fRaw := kdaMatVecMul(p.WFB, fa, k.dInner, k.d)
		for i := range fRaw {
			fRaw[i] += p.DTBias[i]
		}
		copy(k.fRawAll[r*k.dInner:(r+1)*k.dInner], fRaw)
		copy(k.betaRaw[r*k.nh:(r+1)*k.nh], kdaMatVecMul(p.WBeta, x, k.nh, hid))
		copy(k.gateRawAll[r*k.dInner:(r+1)*k.dInner], kdaMatVecMul(p.WGate, x, k.dInner, hid))
		copy(k.qcAll[r*k.dInner:(r+1)*k.dInner], p.ConvQ.Step(qRaw, st.ConvQ))
		copy(k.kcAll[r*k.dInner:(r+1)*k.dInner], p.ConvK.Step(kRaw, st.ConvK))
		copy(k.vcAll[r*k.dInner:(r+1)*k.dInner], p.ConvV.Step(vRaw, st.ConvV))
	}
}

func (k *kimiKDAChunkScratch) solveHeadChunk(st *GLM5NextKDALayerState, p *KimiK31KDAParams, h, cl int) {
	d, dInner := k.d, k.dInner
	base := h * d
	for r := 0; r < cl; r++ {
		l2normInto(k.qn[r*d:(r+1)*d], k.qcAll[r*dInner+base:r*dInner+base+d], p.RMSEps)
		l2normInto(k.kn[r*d:(r+1)*d], k.kcAll[r*dInner+base:r*dInner+base+d], p.RMSEps)
		for i := 0; i < d; i++ {
			k.qn[r*d+i] *= k.qScale
		}
		copy(k.vv[r*d:(r+1)*d], k.vcAll[r*dInner+base:r*dInner+base+d])
	}
	for r := 0; r < cl; r++ {
		fRow := k.fRawAll[r*dInner+base : r*dInner+base+d]
		aRow := k.alpha[r*d : (r+1)*d]
		if p.GateLowerBound != 0 {
			lb := p.GateLowerBound
			expAlog := -p.AFolded[h]
			for cc := 0; cc < d; cc++ {
				aRow[cc] = float32(math.Exp(float64(lb * sigmoidf(expAlog*fRow[cc]))))
			}
		} else {
			aFold := p.AFolded[h]
			for cc := 0; cc < d; cc++ {
				aRow[cc] = float32(math.Exp(float64(aFold * softplus(fRow[cc]))))
			}
		}
	}
	copy(k.cum[0:d], k.alpha[0:d])
	for r := 1; r < cl; r++ {
		aRow := k.alpha[r*d : (r+1)*d]
		cPrev := k.cum[(r-1)*d : r*d]
		cRow := k.cum[r*d : (r+1)*d]
		for cc := 0; cc < d; cc++ {
			cRow[cc] = cPrev[cc] * aRow[cc]
		}
	}
	S := st.HeadMatrix(h)
	for r := 0; r < cl; r++ {
		kRow := k.kn[r*d : (r+1)*d]
		qRow := k.qn[r*d : (r+1)*d]
		uRow := k.uIn[r*d : (r+1)*d]
		pRow := k.pIn[r*d : (r+1)*d]
		for cc := 0; cc < d; cc++ {
			uRow[cc] = 0
			pRow[cc] = 0
		}
		for i := 0; i < d; i++ {
			ki := kRow[i]
			qi := qRow[i]
			if ki == 0 && qi == 0 {
				continue
			}
			row := i * d
			if ki != 0 {
				for cc := 0; cc < d; cc++ {
					uRow[cc] += S[row+cc] * ki
				}
			}
			if qi != 0 {
				for cc := 0; cc < d; cc++ {
					pRow[cc] += S[row+cc] * qi
				}
			}
		}
	}
	for s := 0; s < cl; s++ {
		kS := k.kn[s*d : (s+1)*d]
		for r := s; r < cl; r++ {
			kR := k.kn[r*d : (r+1)*d]
			qR := k.qn[r*d : (r+1)*d]
			var kd, kq float32
			for i := 0; i < d; i++ {
				kd += kS[i] * kR[i]
				kq += kS[i] * qR[i]
			}
			k.kdot[s*cl+r] = kd
			k.kqdot[s*cl+r] = kq
		}
	}
	for r := 0; r < cl; r++ {
		cRow := k.cum[r*d : (r+1)*d]
		uRow := k.uIn[r*d : (r+1)*d]
		pRow := k.pIn[r*d : (r+1)*d]
		for cc := 0; cc < d; cc++ {
			k.acc[cc] = cRow[cc] * uRow[cc]
			k.oo[cc] = cRow[cc] * pRow[cc]
			k.run[cc] = 1
		}
		for s := r - 1; s >= 0; s-- {
			aRow := k.alpha[(s+1)*d : (s+2)*d]
			kd := k.kdot[s*cl+r]
			kq := k.kqdot[s*cl+r]
			for cc := 0; cc < d; cc++ {
				k.run[cc] *= aRow[cc]
				dec := k.run[cc] * k.delta[s*d+cc]
				k.acc[cc] += dec * kd
				k.oo[cc] += dec * kq
			}
		}
		b := sigmoidf(k.betaRaw[r*k.nh+h])
		vRow := k.vv[r*d : (r+1)*d]
		dRow := k.delta[r*d : (r+1)*d]
		for cc := 0; cc < d; cc++ {
			dRow[cc] = b * (vRow[cc] - k.acc[cc])
		}
		kqr := k.kqdot[r*cl+r]
		oRow := k.outRows[r*dInner+base : r*dInner+base+d]
		for cc := 0; cc < d; cc++ {
			oRow[cc] = k.oo[cc] + dRow[cc]*kqr
		}
	}
	copy(k.w, k.cum[(cl-1)*d:cl*d])
	for i := 0; i < d; i++ {
		row := i * d
		for cc := 0; cc < d; cc++ {
			S[row+cc] *= k.w[cc]
		}
	}
	for cc := 0; cc < d; cc++ {
		k.trail[cc] = 1
	}
	for r := cl - 1; r >= 0; r-- {
		dRow := k.delta[r*d : (r+1)*d]
		for cc := 0; cc < d; cc++ {
			k.dtilde[cc] = dRow[cc] * k.trail[cc]
		}
		kRow := k.kn[r*d : (r+1)*d]
		for i := 0; i < d; i++ {
			ki := kRow[i]
			if ki == 0 {
				continue
			}
			row := i * d
			for cc := 0; cc < d; cc++ {
				S[row+cc] += ki * k.dtilde[cc]
			}
		}
		aRow := k.alpha[r*d : (r+1)*d]
		for cc := 0; cc < d; cc++ {
			k.trail[cc] *= aRow[cc]
		}
	}
}

func (k *kimiKDAChunkScratch) readoutChunk(p *KimiK31KDAParams, out []float32, start, cl int) {
	hid, d, nh, dInner := p.HiddenSize, k.d, k.nh, k.dInner
	for r := 0; r < cl; r++ {
		oRow := k.outRows[r*dInner : (r+1)*dInner]
		gRow := k.gateRawAll[r*dInner : (r+1)*dInner]
		for h := 0; h < nh; h++ {
			base := h * d
			oHead := oRow[base : base+d]
			var ss float32
			for _, v := range oHead {
				ss += v * v
			}
			inv := float32(1.0 / math.Sqrt(float64(ss)/float64(d)+float64(p.RMSEps)))
			for cc := 0; cc < d; cc++ {
				oHead[cc] = oHead[cc] * inv * p.ONorm[cc] * sigmoidf(gRow[base+cc])
			}
		}
		copy(out[(start+r)*hid:(start+r+1)*hid], kdaMatVecMul(p.WO, oRow, hid, dInner))
	}
}

func validateKimiK31KDAChunkedPrefill(st *GLM5NextKDALayerState, p *KimiK31KDAParams, xSeq []float32, T, chunkSize int) {
	if st == nil || p == nil {
		panic("model: kimik31 kda chunked prefill: nil state or params")
	}
	if chunkSize < 1 {
		panic(fmt.Sprintf("model: kimik31 kda chunked prefill: chunkSize %d must be >= 1", chunkSize))
	}
	if len(xSeq) != T*p.HiddenSize {
		panic(fmt.Sprintf("model: kimik31 kda chunked prefill: xSeq length %d != T*HiddenSize %d", len(xSeq), T*p.HiddenSize))
	}
	if st.NumHeads != p.NumHeads || st.HeadDim != p.HeadDim || st.ConvWindow != p.ConvKernel {
		panic(fmt.Sprintf("model: kimik31 kda chunked prefill: state geometry (%d,%d,%d) != params (%d,%d,%d)",
			st.NumHeads, st.HeadDim, st.ConvWindow, p.NumHeads, p.HeadDim, p.ConvKernel))
	}
}

func runKimiK31KDAChunkedPrefill(st *GLM5NextKDALayerState, p *KimiK31KDAParams, xSeq []float32, T, chunkSize int, out []float32) {
	k := newKimiKDAChunkScratch(chunkSize, p.NumHeads, p.HeadDim)
	for start := 0; start < T; start += chunkSize {
		cl := chunkSize
		if start+cl > T {
			cl = T - start
		}
		k.projectAndConvChunk(st, p, xSeq, start, cl)
		for h := 0; h < k.nh; h++ {
			k.solveHeadChunk(st, p, h, cl)
		}
		k.readoutChunk(p, out, start, cl)
	}
}

func ForwardKimiK31KDAChunkedPrefill(st *GLM5NextKDALayerState, p *KimiK31KDAParams, xSeq []float32, T int, chunkSize int) []float32 {
	validateKimiK31KDAChunkedPrefill(st, p, xSeq, T, chunkSize)

	hid := p.HiddenSize
	out := make([]float32, T*hid)
	if T == 0 {
		return out
	}
	if chunkSize == 1 {
		for t := 0; t < T; t++ {
			copy(out[t*hid:(t+1)*hid], ForwardKimiK31KDAStep(st, p, xSeq[t*hid:(t+1)*hid]))
		}
		return out
	}

	runKimiK31KDAChunkedPrefill(st, p, xSeq, T, chunkSize, out)
	return out
}
