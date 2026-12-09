package ggufload

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func inkling2SeqRow(r ink2Ref, stride, i int) ink2Ref {
	if r.T.Buf() == nil || stride == 0 || i == 0 {
		return r
	}
	return at(r, i*stride)
}

func (b *inkling2Batch) layer(slot, ip int, cur ink2Ref, blocks *[]ink2Ref, msgs []ink2Ref, c *ink2Ctrl) ink2Ref {
	l := &b.s.layers[ip]
	local := b.s.hp.LocalLayer[ip]
	inpSA := cur
	in := b.layerInputs(l, local, cur, *blocks, msgs, c)
	o := b.layerAttention(slot, l, local, in)
	return b.layerFFN(slot, ip, l, inpSA, o, blocks, msgs, c)
}

func (b *inkling2Batch) layerInputs(l *ink2Layer, local bool, cur ink2Ref, blocks []ink2Ref, msgs []ink2Ref, c *ink2Ctrl) [3]ink2Ref {
	p := &b.p
	hp := b.s.hp
	h := hp.Hidden
	in := [3]ink2Ref{cur, cur, cur}
	normed := false
	if l.resQRows > 0 {
		var norms []ink2Ref
		if p.fewRows && msgs == nil {
			normed = true
			norms = []ink2Ref{l.qNorm, l.kNorm, l.vNorm}
			if local {
				norms = []ink2Ref{l.attnNorm}
			}
		}
		if local {
			m := p.mixNorm(with(blocks, cur), l.resQ, 1, norms)
			in = [3]ink2Ref{m[0], m[0], m[0]}
		} else {
			m := p.mixNorm(with(blocks, cur), l.resQ, 3, norms)
			in = [3]ink2Ref{m[0], m[1], m[2]}
		}
	}
	if msgs != nil {
		if b.C == 1 {
			norms := []ink2Ref{l.qNorm, l.kNorm, l.vNorm}
			if local {
				norms = []ink2Ref{l.attnNorm, l.attnNorm, l.attnNorm}
			}
			o := b.controlC1(in[:], msgs[:3], c, []int{0, 1, 2}, norms)
			in = [3]ink2Ref{o, at(o, h), at(o, 2*h)}
			normed = true
		} else if p.fewRows {
			o := p.controls(in[:], msgs[:3], c)
			in = [3]ink2Ref{o[0], o[1], o[2]}
		} else {
			for j := 0; j < 3; j++ {
				in[j] = p.control(in[j], msgs[j], c, j)
			}
		}
	}
	switch {
	case normed:
	case local && msgs != nil && p.fewRows:
		o := p.rmsRows(in[0], l.attnNorm, 3*b.C, h, hp.NormEps)
		in = [3]ink2Ref{o, at(o, b.C*h), at(o, 2*b.C*h)}
	case local && msgs != nil:
		for j := 0; j < 3; j++ {
			in[j] = p.rms(in[j], l.attnNorm, h, hp.NormEps)
		}
	case local:
		n0 := p.rms(in[0], l.attnNorm, h, hp.NormEps)
		in = [3]ink2Ref{n0, n0, n0}
	default:
		in[0] = p.rms(in[0], l.qNorm, h, hp.NormEps)
		in[1] = p.rms(in[1], l.kNorm, h, hp.NormEps)
		in[2] = p.rms(in[2], l.vNorm, h, hp.NormEps)
	}
	return in
}

func (b *inkling2Batch) layerAttention(slot int, l *ink2Layer, local bool, in [3]ink2Ref) ink2Ref {
	p := &b.p
	s := b.s
	hp := s.hp
	kvDim := hp.KVHeads * hp.HeadDim
	kn := hp.ConvKernel
	var q, kDyn, vDyn, k, v, r, sinks, gate ink2Ref
	if b.C == 1 {
		q = b.mvC1(l.wq, in[0])
		if !local {
			kDyn = b.mvC1(l.kconv, in[1])
			vDyn = b.mvC1(l.vconv, in[2])
		}
		k, v = b.mvC1(l.wk, in[1]), b.mvC1(l.wv, in[2])
		r = b.mvC1(l.rel, in[0])
		sinks = b.mvC1(l.sink, in[0])
	} else if p.fewRows {
		fm := []ink2Mat{l.wq, l.wk, l.wv, l.rel, l.sink, l.gate}
		fx := []ink2Ref{in[0], in[1], in[2], in[0], in[0], in[0]}
		if !local {
			fm = append(fm, l.kconv, l.vconv)
			fx = append(fx, in[1], in[2])
		}
		fy := p.mmMany(fm, fx)
		q, k, v, r, sinks, gate = fy[0], fy[1], fy[2], fy[3], fy[4], fy[5]
		if !local {
			kDyn, vDyn = fy[6], fy[7]
		}
	} else {
		q = p.mm(l.wq, in[0])
		if !local {
			kDyn = p.mm(l.kconv, in[1])
			vDyn = p.mm(l.vconv, in[2])
		}
		k, v = p.mm(l.wk, in[1]), p.mm(l.wv, in[2])
		r = p.mm(l.rel, in[0])
		sinks = p.mm(l.sink, in[0])
	}
	ap := compute.Ink2AttnParams{
		Heads: hp.Heads, KVHeads: hp.KVHeads, HeadDim: hp.HeadDim, RelLen: hp.RelLength,
		QKClip: hp.QKClip, RelClip: hp.RelClip, Eps: hp.NormEps, Global: !local,
		Alpha: hp.LogScaleAlpha, Floor: hp.LogScaleFloor, Scale: float32(1 / math.Sqrt(float64(hp.HeadDim))),
	}
	extent, window := hp.RelExtent, 0
	if local {
		extent, window = hp.SlidingWindow, hp.SlidingWindow
	}
	qd := hp.Heads * hp.HeadDim
	attn := p.tmp(b.C * qd)
	cap := b.caps[slot]
	cv := compute.Ink2KVConv{KW: l.kconvW, VW: l.vconvW, Kn: kn, KHist: b.hist[slot], VHist: at(b.hist[slot], kvDim*(kn-1))}
	if !local {
		cv.KDyn, cv.VDyn = kDyn, vDyn
	}
	cv.KNorm, cv.VNorm = inkling2ConvNorm(kn, cv.KDyn), inkling2ConvNorm(kn, cv.VDyn)
	st := compute.Ink2SeqStrides{Q: l.wq.rows, R: l.rel.rows, K: l.wk.rows, V: l.wv.rows, KDyn: l.kconv.rows, VDyn: l.vconv.rows,
		Sinks: l.sink.rows, KCache: cap * kvDim, VCache: cap * kvDim, Hist: b.histStride, Scores: b.scoreStride, Out: qd, Meta: 1}
	if b.kvNVFP4Slot(slot) {
		nvStride := cap * hp.KVHeads * (hp.HeadDim / 2)
		st.KCache, st.VCache = nvStride, nvStride
	}
	b.dispatchBatchAttention(slot, l, q, r, k, v, sinks, attn, ap, extent, window, cap, cv, st)
	if b.C == 1 {
		gate = b.mvC1(l.gate, in[0])
		return b.mvGatedC1(l.wo, attn, gate, qd)
	}
	if p.fewRows {
		return p.mmGated(l.wo, attn, gate, qd)
	}
	gate = p.mm(l.gate, in[0])
	if s.err == nil {
		s.fail(s.dev.Ink2SigmoidMul(attn, gate, b.C*qd))
	}
	return p.mm(l.wo, attn)
}

func (b *inkling2Batch) dispatchBatchAttention(slot int, l *ink2Layer, q, r, k, v, sinks, attn ink2Ref, ap compute.Ink2AttnParams, extent, window, cap int, cv compute.Ink2KVConv, st compute.Ink2SeqStrides) {
	s := b.s
	if b.cascadeOn && b.prefLen > 0 {
		prefCap := b.prefCapFor(slot, inkling2BatchCaps(s.hp, s.baseCaps, b.capCtx, b.prefillT)[slot])
		if s.err == nil {
			s.fail(b.cascade.Ink2BQKVPostSuffix(q, r, k, v, l.qclip, l.relClip, b.kc[slot], b.vc[slot], b.meta, ap, b.prefLen, b.sufCap, &cv, st, b.kvHalf, b.C))
		}
		if s.err == nil {
			s.fail(b.cascade.Ink2BCascadeAttend(q, r, sinks, l.relBias, b.prefKC[slot], b.prefVC[slot], b.kc[slot], b.vc[slot], attn, b.meta, ap, extent, window, b.prefLen, prefCap, b.sufCap, st, b.kvHalf, b.C))
		}
		return
	}
	if b.seq != nil {
		if s.err == nil {
			switch {
			case b.kvNVFP4Slot(slot):
				s.fail(b.quantKV.Ink2BQKVPostNVFP4(q, r, k, v, l.qclip, l.relClip, b.kc[slot], b.vc[slot], b.ks[slot], b.vs[slot], b.kvOverflow, b.meta, ap, cap, &cv, st, b.C))
			case b.kvFP8Slot(slot):
				s.fail(b.quantKV.Ink2BQKVPostFP8(q, r, k, v, l.qclip, l.relClip, b.kc[slot], b.vc[slot], b.ks[slot], b.vs[slot], b.kvOverflow, b.meta, ap, cap, &cv, st, b.C))
			default:
				s.fail(b.seq.Ink2BQKVPost(q, r, k, v, l.qclip, l.relClip, b.kc[slot], b.vc[slot], b.meta, ap, cap, &cv, st, b.kvHalfSlot(slot), b.C))
			}
		}
		if s.err == nil {
			switch {
			case b.kvNVFP4Slot(slot):
				s.fail(b.quantKV.Ink2BAttendNVFP4(q, r, sinks, l.relBias, b.kc[slot], b.vc[slot], b.ks[slot], b.vs[slot], b.scores, attn, b.meta, ap, extent, window, cap, st, b.C))
			case b.kvFP8Slot(slot):
				s.fail(b.quantKV.Ink2BAttendFP8(q, r, sinks, l.relBias, b.kc[slot], b.vc[slot], b.ks[slot], b.vs[slot], b.scores, attn, b.meta, ap, extent, window, cap, st, b.C))
			default:
				s.fail(b.seq.Ink2BAttend(q, r, sinks, l.relBias, b.kc[slot], b.vc[slot], b.scores, attn, b.meta, ap, extent, window, cap, st, b.kvHalfSlot(slot), b.C))
			}
		}
		return
	}
	for i := 0; i < b.C && s.err == nil; i++ {
		ci := cv
		ci.KDyn, ci.VDyn = inkling2SeqRow(cv.KDyn, st.KDyn, i), inkling2SeqRow(cv.VDyn, st.VDyn, i)
		ci.KHist, ci.VHist = inkling2SeqRow(cv.KHist, st.Hist, i), inkling2SeqRow(cv.VHist, st.Hist, i)
		qi, ri, meta := inkling2SeqRow(q, st.Q, i), inkling2SeqRow(r, st.R, i), inkling2SeqRow(b.meta, st.Meta, i)
		kci, vci := inkling2SeqRow(b.kc[slot], st.KCache, i), inkling2SeqRow(b.vc[slot], st.VCache, i)
		s.fail(s.dev.Ink2QKVPost(qi, ri, inkling2SeqRow(k, st.K, i), inkling2SeqRow(v, st.V, i), l.qclip, l.relClip, kci, vci, meta, ap, cap, &ci))
		if s.err == nil {
			s.fail(s.dev.Ink2Attend(qi, ri, inkling2SeqRow(sinks, st.Sinks, i), l.relBias, kci, vci, inkling2SeqRow(b.scores, st.Scores, i),
				inkling2SeqRow(attn, st.Out, i), meta, ap, extent, window, cap))
		}
	}
}

func (b *inkling2Batch) layerFFN(slot, ip int, l *ink2Layer, inpSA, o ink2Ref, blocks *[]ink2Ref, msgs []ink2Ref, c *ink2Ctrl) ink2Ref {
	p := &b.p
	hp := b.s.hp
	h := hp.Hidden
	kvDim := hp.KVHeads * hp.HeadDim
	var ffnInp ink2Ref
	if ip%hp.AttnResBlock == 0 {
		*blocks = append(*blocks, inpSA)
		ffnInp = b.conv(slot, o, l.attnPostConv, ink2Ref{}, 2*kvDim, false)
	} else {
		ffnInp = b.conv(slot, o, l.attnPostConv, inpSA, 2*kvDim, false)
	}
	var x ink2Ref
	if b.C == 1 {
		if msgs != nil {
			x = p.mix(with(*blocks, ffnInp), l.ffnResQ, 1)[0]
			x = b.controlC1([]ink2Ref{x}, msgs[3:4], c, []int{3}, []ink2Ref{l.ffnNorm})
		} else {
			x = p.mixNorm(with(*blocks, ffnInp), l.ffnResQ, 1, []ink2Ref{l.ffnNorm})[0]
		}
		return b.moeConvC1(l, x, slot, ffnInp, 2*kvDim+h)
	}
	if p.fewRows && msgs == nil {
		x = p.mixNorm(with(*blocks, ffnInp), l.ffnResQ, 1, []ink2Ref{l.ffnNorm})[0]
	} else {
		x = p.mix(with(*blocks, ffnInp), l.ffnResQ, 1)[0]
		if msgs != nil {
			if p.fewRows {
				x = p.controlsAt([]ink2Ref{x}, msgs[3:4], c, 3)[0]
			} else {
				x = p.control(x, msgs[3], c, 3)
			}
		}
		x = p.rms(x, l.ffnNorm, h, hp.NormEps)
	}
	if b.combConv != nil {
		down, wts := p.moeRows(l, x)
		return b.combineConv(slot, down, wts, l.ffnPostConv, ffnInp, 2*kvDim+h)
	}
	x = p.moe(l, x)
	return b.conv(slot, x, l.ffnPostConv, ffnInp, 2*kvDim+h, true)
}

func (b *inkling2Batch) combineConv(slot int, down, wts, weight, resid ink2Ref, offset int) ink2Ref {
	s := b.s
	h, kn := s.hp.Hidden, s.hp.ConvKernel
	norm := inkling2ConvNorm(kn, ink2Ref{})
	out := b.p.hold(b.C * h)
	hist := at(b.hist[slot], offset*(kn-1))
	st := compute.Ink2SeqStrides{Out: h, Resid: h, Hist: b.histStride}
	if s.err == nil {
		s.fail(b.combConv.Ink2BCombineConv(down, wts, s.hp.ExpertsUsed, weight, hist, out, resid, h, kn, norm, st, b.C))
	}
	return out
}

func (b *inkling2Batch) conv(slot int, x, weight, resid ink2Ref, offset int, keep bool) ink2Ref {
	s := b.s
	h, kn := s.hp.Hidden, s.hp.ConvKernel
	norm := inkling2ConvNorm(kn, ink2Ref{})
	var out ink2Ref
	if keep {
		out = b.p.hold(b.C * h)
	} else {
		out = b.p.tmp(b.C * h)
	}
	hist := at(b.hist[slot], offset*(kn-1))
	st := compute.Ink2SeqStrides{X: h, Out: h, Resid: h, Hist: b.histStride}
	if b.seq != nil {
		if s.err == nil {
			s.fail(b.seq.Ink2BConv(x, weight, hist, out, resid, h, kn, norm, st, b.C))
		}
		return out
	}
	for i := 0; i < b.C && s.err == nil; i++ {
		s.fail(s.dev.Ink2Conv(inkling2SeqRow(x, st.X, i), weight, ink2Ref{}, inkling2SeqRow(hist, st.Hist, i), inkling2SeqRow(out, st.Out, i),
			inkling2SeqRow(resid, st.Resid, i), h, 1, kn, norm))
	}
	return out
}

func (b *inkling2Batch) mvC1(m ink2Mat, x ink2Ref) ink2Ref {
	p := &b.p
	s := b.s
	y := p.tmp(m.rows)
	if s.err != nil {
		return y
	}
	if m.t.Dtype == compute.Q8_0 && x.T.Buf() == p.scr.T.Buf() {
		if p.q8 == nil {
			p.q8 = make(map[int]ink2Ref)
		}
		q, seen := p.q8[x.Off]
		if !seen {
			q = p.tmp(m.cols/4 + m.cols/32)
			p.q8[x.Off] = q
		}
		ok, err := s.dev.Ink2MatVecQ8(m.t, x, ink2Ref{}, q, !seen, y)
		if err != nil || ok {
			s.fail(err)
			return y
		}
	}
	s.fail(s.dev.Ink2MatVec(m.t, x, y))
	return y
}

func (b *inkling2Batch) mvGatedC1(m ink2Mat, x, gate ink2Ref, n int) ink2Ref {
	p := &b.p
	s := b.s
	if s.err == nil && m.t.Dtype == compute.Q8_0 {
		y := p.tmp(m.rows)
		ok, err := s.dev.Ink2MatVecQ8(m.t, x, gate, p.tmp(m.cols/4+m.cols/32), true, y)
		if err != nil || ok {
			s.fail(err)
			return y
		}
	}
	if s.err == nil {
		s.fail(s.dev.Ink2SigmoidMul(x, gate, n))
	}
	return b.mvC1(m, x)
}

func (b *inkling2Batch) controlC1(curs, msgs []ink2Ref, c *ink2Ctrl, js []int, norms []ink2Ref) ink2Ref {
	p := &b.p
	s := b.s
	h := s.hp.Hidden
	weights := func(down, gain, forget *[4]ink2Ref) compute.Ink2Controls {
		ctl := compute.Ink2Controls{Cur: curs, Msg: msgs}
		for _, j := range js {
			ctl.Down = append(ctl.Down, down[j])
			ctl.Gain = append(ctl.Gain, gain[j])
			ctl.Forget = append(ctl.Forget, forget[j])
		}
		return ctl
	}
	g := p.tmp(len(js) * c.rank)
	out := p.tmp(len(js) * h)
	if s.err != nil {
		return out
	}
	if c.half != nil {
		if bf16, ok := s.dev.(ink2BF16Controls); ok {
			done, err := bf16.Ink2ControlBF16(weights(&c.half.down, &c.half.gain, &c.half.forget), g, out, h, c.rank, norms, s.hp.NormEps)
			if err != nil || done {
				s.fail(err)
				return out
			}
		}
	}
	s.fail(s.dev.Ink2Control(weights(&c.down, &c.gain, &c.forget), g, out, h, c.rank, norms, s.hp.NormEps))
	return out
}

func (b *inkling2Batch) expertMatVecC1(e *ink2Experts, ids, x ink2Ref, xStride int, y ink2Ref, rows int) {
	s := b.s
	hp := s.hp
	if s.err != nil {
		return
	}
	var ok bool
	var err error
	if e.devPtrs != nil && s.ptrDev != nil {
		ok, err = s.ptrDev.Ink2ExpertMatVecPtrs(e.stack, e.devPtrs, rows, ids, x, xStride, y, hp.ExpertsUsed, e.scale, nil)
	} else if !e.demandPaged {
		ok, err = s.dev.Ink2ExpertMatVec(e.stack, rows, ids, x, xStride, y, hp.ExpertsUsed, e.scale, nil)
	}
	if err != nil || ok {
		s.fail(err)
		return
	}
	if e.demandPaged || len(e.views) == 0 {
		s.fail(fmt.Errorf("inkling2 batch: demand-paged or un-viewed experts require pointer-table kernel"))
		return
	}
	got, err := s.dev.Ink2ReadInts(ids, hp.ExpertsUsed)
	if err != nil {
		s.fail(err)
		return
	}
	for t, id := range got {
		if s.err != nil {
			break
		}
		if id < 0 || int(id) >= len(e.views) {
			s.fail(fmt.Errorf("inkling2 batch: routed expert id %d out of range [0,%d)", id, len(e.views)))
			return
		}
		s.fail(s.dev.Ink2MatVec(e.views[id], at(x, t*xStride), at(y, t*rows)))
	}
	if e.scale.T.Buf() != nil && s.err == nil {
		s.fail(s.dev.Ink2ExpertScale(y, ids, e.scale, hp.ExpertsUsed, rows))
	}
}

func (b *inkling2Batch) moeConvC1(l *ink2Layer, x ink2Ref, slot int, resid ink2Ref, offset int) ink2Ref {
	p := &b.p
	s := b.s
	hp := s.hp
	k, width := hp.ExpertsUsed, hp.ExpertWidth
	logits := b.mvC1(l.router, x)
	ids, wts := p.tmp(k), p.tmp(k)
	if s.err == nil {
		s.fail(s.dev.Ink2Route(logits, l.probsBias, ids, wts, l.router.rows, k, hp.ExpertWeightsScale))
	}
	if s.err == nil && l.gateUp.pool != nil {
		if got, rerr := s.dev.Ink2ReadInts(ids, k); rerr != nil {
			s.fail(rerr)
		} else {
			s.fail(l.gateUp.pool.apply(got))
		}
	}
	gu := p.tmp(k * 2 * width)
	b.expertMatVecC1(&l.gateUp, ids, x, 0, gu, 2*width)
	padK := l.down.padK
	act := p.tmp(k * padK)
	if s.err == nil {
		s.fail(s.dev.Ink2Situ(gu, act, k, width, padK, float64(hp.SituBeta), float64(hp.SituLinearBeta)))
	}
	down := p.tmp(k * hp.Hidden)
	b.expertMatVecC1(&l.down, ids, act, padK, down, hp.Hidden)
	kn := hp.ConvKernel
	out := p.hold(hp.Hidden)
	if s.err == nil {
		s.fail(s.dev.Ink2CombineConv(down, wts, k, l.ffnPostConv, at(b.hist[slot], offset*(kn-1)), out, resid,
			hp.Hidden, kn, float32(1/math.Sqrt(float64(kn+1)))))
	}
	return out
}

func (b *inkling2Batch) forward() {
	p := &b.p
	s := b.s
	hp := s.hp
	h := hp.Hidden
	p.keepOff, p.scrOff = 0, 0
	clear(p.q8)
	clear(p.q8MMQ)
	cur := p.hold(b.C * h)
	if s.err == nil {
		s.fail(s.dev.Ink2RMS(b.in, s.tokNorm, cur, b.C, h, hp.NormEps))
	}
	visit := func() {
		p.scrOff = 0
		clear(p.q8)
		clear(p.q8MMQ)
	}
	var blocks []ink2Ref
	for il := 0; il < hp.CoreStart; il++ {
		visit()
		cur = b.layer(il, il, cur, &blocks, nil, nil)
	}
	prelude := cur
	preludeBlocks := append([]ink2Ref(nil), blocks...)
	core := hp.CoreEnd - hp.CoreStart
	for pass := 0; pass < hp.Passes; pass++ {
		var bank []ink2Ref
		var bankOut ink2Ref
		if pass > 0 {
			bank = append(bank, blocks[len(preludeBlocks)+1:]...)
			bankOut = cur
			cur = prelude
			blocks = append([]ink2Ref(nil), preludeBlocks...)
		}
		for ip := hp.CoreStart; ip < hp.CoreEnd; ip++ {
			visit()
			if pass == 0 {
				cur = b.layer(ip, ip, cur, &blocks, nil, nil)
				continue
			}
			slot := hp.Layers + (pass-1)*core + (ip - hp.CoreStart)
			c := &s.ctrls[ip-hp.CoreStart]
			msgs := p.mix(with(bank, bankOut), c.msgQ, 4)
			cur = b.layer(slot, ip, cur, &blocks, msgs, c)
		}
	}
	for il := hp.CoreEnd; il < hp.Layers; il++ {
		visit()
		cur = b.layer(il, il, cur, &blocks, nil, nil)
	}
	visit()
	var xn ink2Ref
	if p.fewRows {
		xn = p.mixNorm(with(blocks, cur), s.outResQ, 1, []ink2Ref{s.outNorm})[0]
	} else {
		x := p.mix(with(blocks, cur), s.outResQ, 1)[0]
		xn = p.rms(x, s.outNorm, h, hp.NormEps)
	}
	var logits ink2Ref
	if b.C == 1 {
		logits = b.mvC1(s.output, xn)
	} else {
		logits = p.mm(s.output, xn)
	}
	if b.seq != nil {
		if s.err == nil {
			s.fail(b.seq.Ink2BSoftcapArgmax(logits, hp.VocabUnpadded, s.output.rows, hp.FinalLogitSoftcap, b.argIdx, b.C))
		}
		return
	}
	for i := 0; i < b.C && s.err == nil; i++ {
		s.fail(s.dev.Ink2SoftcapArgmax(at(logits, i*s.output.rows), hp.VocabUnpadded, hp.FinalLogitSoftcap, at(b.argIdx, 4*i)))
	}
}

func (b *inkling2Batch) step(tokens []int) ([]int, error) {
	s := b.s
	hp := s.hp
	if len(tokens) != b.C {
		return nil, fmt.Errorf("inkling2 batch: %d tokens for %d sequences", len(tokens), b.C)
	}
	rows := make([]float32, b.C*hp.Hidden)
	meta := make([]float32, b.C)
	limit := b.ctx
	for i, t := range tokens {
		if b.pos[i] >= limit {
			return nil, fmt.Errorf("inkling2 batch: sequence %d position %d exceeds the %d-token cache", i, b.pos[i], limit)
		}
		s.w.TokEmbd.Row(t, rows[i*hp.Hidden:(i+1)*hp.Hidden])
		meta[i] = math.Float32frombits(uint32(int32(b.pos[i])))
	}
	s.fail(s.dev.Ink2Write(b.in, rows))
	s.fail(s.dev.Ink2Write(b.meta, meta))
	b.syncHotReloadGraphGen()
	switch {
	case s.err != nil:
	case b.graphReady:
		s.fail(s.dev.Ink2GraphLaunch())
	case b.graph && b.warm && !s.hostRouting && len(s.layerPools) == 0:
		if err := s.dev.Ink2GraphBegin(); err != nil {
			b.graph = false
			b.graphReady = false
			b.forward()
			break
		}
		b.forward()
		if err := s.dev.Ink2GraphEnd(); err != nil || s.err != nil {
			s.fail(err)
			b.graph = false
			b.graphReady = false
			inkling2DeviceFor(s.dev).Reset()
			break
		}
		b.graphReady = true
		b.graphGen = compute.CUDAHotReloadGraphGeneration()
		b.graphC, b.graphCtx, b.graphScoreStride = b.C, b.ctx, b.scoreStride
		b.graphCaps = slices.Clone(b.caps)
		b.graphFewRows, b.graphGrouped = b.p.fewRows, b.p.grouped
		s.fail(s.dev.Ink2GraphLaunch())
	default:
		b.forward()
		b.warm = true
	}
	if s.err != nil {
		return nil, s.err
	}
	got, err := s.dev.Ink2ReadInts(b.argIdx, 4*b.C)
	if err != nil {
		return nil, err
	}
	out := make([]int, b.C)
	for i := range out {
		out[i] = int(got[4*i])
		b.pos[i]++
	}
	if r, ok := s.be.(interface{ Recycle() }); ok {
		r.Recycle()
	}
	return out, nil
}

// Inkling2LoopBatchStats times a lockstep batched greedy decode.
type Inkling2LoopBatchStats struct {
	Sequences    int
	StateBytes   int64
	NeedBytes    int64
	DeviceTotal  int64
	FreeBefore   int64
	FreeAfter    int64
	Prompt       time.Duration
	Decode       time.Duration
	DecodeSteps  int
	DecodeTokens int
}

func (st Inkling2LoopBatchStats) AggregateTokensPerSecond() float64 {
	if st.Decode <= 0 {
		return 0
	}
	return float64(st.DecodeTokens) / st.Decode.Seconds()
}

func inkling2BatchGreedy(m *Inkling2LoopModel, be compute.Backend, prompts [][]int, n, ctx int) ([][]int, Inkling2LoopBatchStats, error) {
	st := Inkling2LoopBatchStats{Sequences: len(prompts)}
	longest := 0
	for i, pr := range prompts {
		if len(pr) == 0 {
			return nil, st, fmt.Errorf("inkling2 batch: sequence %d has an empty prompt", i)
		}
		longest = max(longest, len(pr))
	}
	st.DeviceTotal, st.FreeBefore, _ = inkling2DeviceFree(be)
	prefLen := 0
	if inkling2SwarmCascade(os.LookupEnv) && len(prompts) >= 2 {
		rows := make([]int, len(prompts))
		for i := range rows {
			rows[i] = i
		}
		prefLen = SharedPrefixLen(prompts, rows)
	}
	b, err := newInkling2BatchWithPrefix(m, be, len(prompts), ctx, longest, prefLen)
	if err != nil {
		return nil, st, err
	}
	defer b.close()
	_, st.FreeAfter, _ = inkling2DeviceFree(be)
	st.StateBytes, st.NeedBytes = b.StateBytes(), b.need
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	outs := make([][]int, len(prompts))
	tokens := make([]int, len(prompts))
	start := time.Now()
	skip := 0
	if b.prefillT > 0 {
		first := make([]int, len(prompts))
		if err := b.prefill(prompts, nil, func(row, token int) { first[row] = token }); err != nil {
			return nil, st, err
		}
		for i := range outs {
			outs[i] = append(outs[i], first[i])
		}
		skip = longest
		st.Prompt = time.Since(start)
		start = time.Now()
	}
	for t := skip; ; t++ {
		done := true
		for i, pr := range prompts {
			if t < len(pr) && skip == 0 {
				tokens[i] = pr[t]
			} else {
				tokens[i] = outs[i][len(outs[i])-1]
			}
			if len(outs[i]) < n {
				done = false
			}
		}
		if done {
			break
		}
		if t == longest && skip == 0 {
			st.Prompt = time.Since(start)
			start = time.Now()
		}
		next, err := b.step(tokens)
		if err != nil {
			return nil, st, err
		}
		if t >= longest {
			st.DecodeSteps++
		}
		for i, pr := range prompts {
			if (skip > 0 || t >= len(pr)-1) && len(outs[i]) < n {
				outs[i] = append(outs[i], next[i])
				if t >= longest {
					st.DecodeTokens++
				}
			}
		}
	}
	if st.DecodeSteps > 0 {
		st.Decode = time.Since(start)
	} else if skip == 0 {
		st.Prompt = time.Since(start)
	}
	return outs, st, nil
}
