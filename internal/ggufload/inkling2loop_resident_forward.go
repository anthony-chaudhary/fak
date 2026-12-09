package ggufload

import (
	"encoding/json"
	"fmt"
	"math"
	"runtime"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func (s *inkling2Resident) tmp(n int) ink2Ref {
	n = (n + 63) &^ 63
	if s.off+n > s.arenaFloats {
		s.fail(fmt.Errorf("inkling2 resident: arena exhausted at %d floats", s.off+n))
		return s.arena
	}
	r := compute.Ink2At(s.arena.T, s.off)
	s.off += n
	return r
}

func at(r ink2Ref, off int) ink2Ref { return compute.Ink2At(r.T, r.Off+off) }

func (s *inkling2Resident) mv(m ink2Mat, x ink2Ref) ink2Ref {
	y := s.tmp(m.rows)
	s.mvInto(m, x, y)
	return y
}

func (s *inkling2Resident) mvInto(m ink2Mat, x, y ink2Ref) {
	if s.err != nil {
		return
	}
	if m.t.Dtype == compute.Q8_0 && x.T.Buf() == s.arena.T.Buf() {
		q, seen := s.q8[x.Off]
		if !seen {
			q = s.tmp(m.cols/4 + m.cols/32)
			s.q8[x.Off] = q
		}
		ok, err := s.dev.Ink2MatVecQ8(m.t, x, ink2Ref{}, q, !seen, y)
		if err != nil || ok {
			s.fail(err)
			return
		}
	}
	s.fail(s.dev.Ink2MatVec(m.t, x, y))
}

func (s *inkling2Resident) mvGated(m ink2Mat, x, gate ink2Ref, n int) ink2Ref {
	if s.err == nil && m.t.Dtype == compute.Q8_0 {
		y := s.tmp(m.rows)
		ok, err := s.dev.Ink2MatVecQ8(m.t, x, gate, s.tmp(m.cols/4+m.cols/32), true, y)
		if err != nil || ok {
			s.fail(err)
			return y
		}
	}
	if s.err == nil {
		s.fail(s.dev.Ink2SigmoidMul(x, gate, n))
	}
	return s.mv(m, x)
}

func (s *inkling2Resident) rms(x, w ink2Ref, n int, eps float32) ink2Ref {
	y := s.tmp(n)
	if s.err == nil {
		s.fail(s.dev.Ink2RMS(x, w, y, 1, n, eps))
	}
	return y
}

func (s *inkling2Resident) mix(states []ink2Ref, queries ink2Ref, nq int) ink2Ref {
	return s.mixNorm(states, queries, nq, nil)
}

func (s *inkling2Resident) mixNorm(states []ink2Ref, queries ink2Ref, nq int, norms []ink2Ref) ink2Ref {
	out := s.tmp(nq * s.hp.Hidden)
	if s.err == nil {
		s.fail(s.dev.Ink2Mix(states, queries, nq, norms, s.hp.NormEps, out, s.hp.Hidden))
	}
	return out
}

func (s *inkling2Resident) control(curs, msgs []ink2Ref, c *ink2Ctrl, js []int, norms []ink2Ref) ink2Ref {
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
	g := s.tmp(len(js) * c.rank)
	out := s.tmp(len(js) * h)
	if s.err != nil {
		return out
	}
	if c.half != nil {
		ok, err := s.dev.(ink2BF16Controls).Ink2ControlBF16(weights(&c.half.down, &c.half.gain, &c.half.forget), g, out, h, c.rank, norms, s.hp.NormEps)
		if err != nil || ok {
			s.fail(err)
			return out
		}
	}
	s.fail(s.dev.Ink2Control(weights(&c.down, &c.gain, &c.forget), g, out, h, c.rank, norms, s.hp.NormEps))
	return out
}

func (s *inkling2Resident) conv(slot int, x, weight, dyn, resid ink2Ref, n, heads, offset int) ink2Ref {
	kn := s.hp.ConvKernel
	norm := inkling2ConvNorm(kn, dyn)
	out := s.tmp(n)
	if s.err == nil {
		s.fail(s.dev.Ink2Conv(x, weight, dyn, at(s.hist[slot], offset*(kn-1)), out, resid, n, max(heads, 1), kn, norm))
	}
	return out
}

func inkling2ConvNorm(kn int, dyn ink2Ref) float32 {
	if dyn.T.Buf() != nil {
		return float32(1 / math.Sqrt(float64(2*kn+1)))
	}
	return float32(1 / math.Sqrt(float64(kn+1)))
}

func with(blocks []ink2Ref, cur ink2Ref) []ink2Ref {
	return append(append([]ink2Ref(nil), blocks...), cur)
}

func (s *inkling2Resident) layer(slot, ip int, cur ink2Ref, blocks *[]ink2Ref, msgs []ink2Ref, c *ink2Ctrl) ink2Ref {
	hp := s.hp
	l := &s.layers[ip]
	local := hp.LocalLayer[ip]
	h := hp.Hidden
	kvDim := hp.KVHeads * hp.HeadDim
	inpSA := cur

	in := [3]ink2Ref{cur, cur, cur}
	normed := false
	if l.resQRows > 0 && msgs == nil {
		normed = true
		if local {
			m := s.mixNorm(with(*blocks, cur), l.resQ, 1, []ink2Ref{l.attnNorm})
			in = [3]ink2Ref{m, m, m}
		} else {
			m := s.mixNorm(with(*blocks, cur), l.resQ, 3, []ink2Ref{l.qNorm, l.kNorm, l.vNorm})
			in = [3]ink2Ref{m, at(m, h), at(m, 2*h)}
		}
	} else if l.resQRows > 0 {
		if local {
			m := s.mix(with(*blocks, cur), l.resQ, 1)
			in = [3]ink2Ref{m, m, m}
		} else {
			m := s.mix(with(*blocks, cur), l.resQ, 3)
			in = [3]ink2Ref{m, at(m, h), at(m, 2*h)}
		}
	}
	if msgs != nil {
		norms := []ink2Ref{l.qNorm, l.kNorm, l.vNorm}
		if local {
			norms = []ink2Ref{l.attnNorm, l.attnNorm, l.attnNorm}
		}
		o := s.control(in[:], msgs[:3], c, []int{0, 1, 2}, norms)
		in = [3]ink2Ref{o, at(o, h), at(o, 2*h)}
		normed = true
	}
	switch {
	case normed:
	case local:
		n0 := s.rms(in[0], l.attnNorm, h, hp.NormEps)
		in = [3]ink2Ref{n0, n0, n0}
	default:
		in[0] = s.rms(in[0], l.qNorm, h, hp.NormEps)
		in[1] = s.rms(in[1], l.kNorm, h, hp.NormEps)
		in[2] = s.rms(in[2], l.vNorm, h, hp.NormEps)
	}

	q := s.mv(l.wq, in[0])
	var kDyn, vDyn ink2Ref
	if !local {
		kDyn = s.mv(l.kconv, in[1])
		vDyn = s.mv(l.vconv, in[2])
	}
	k, v := s.mv(l.wk, in[1]), s.mv(l.wv, in[2])
	kn := hp.ConvKernel
	cv := &compute.Ink2KVConv{
		KW: l.kconvW, VW: l.vconvW, KDyn: kDyn, VDyn: vDyn, Kn: kn,
		KHist: s.hist[slot], VHist: at(s.hist[slot], kvDim*(kn-1)),
		KNorm: inkling2ConvNorm(kn, kDyn), VNorm: inkling2ConvNorm(kn, vDyn),
	}
	r := s.mv(l.rel, in[0])
	sinks := s.mv(l.sink, in[0])

	p := compute.Ink2AttnParams{
		Heads: hp.Heads, KVHeads: hp.KVHeads, HeadDim: hp.HeadDim, RelLen: hp.RelLength,
		QKClip: hp.QKClip, RelClip: hp.RelClip, Eps: hp.NormEps, Global: !local,
		Alpha: hp.LogScaleAlpha, Floor: hp.LogScaleFloor, Scale: float32(1 / math.Sqrt(float64(hp.HeadDim))),
	}
	meta := at(s.in, h)
	cap := s.caps[slot]
	if s.err == nil {
		switch {
		case s.kvAsymSlot(slot):
			s.fail(s.asymDev.Ink2QKVPostAsym(q, r, k, v, l.qclip, l.relClip, s.kc[slot], s.vc[slot], s.ks[slot], s.vs[slot], s.kvOverflow, meta, p, cap, cv))
		case s.kvNVFP4Slot(slot):
			s.fail(s.nvfp4Dev.Ink2QKVPostNVFP4(q, r, k, v, l.qclip, l.relClip, s.kc[slot], s.vc[slot], s.ks[slot], s.vs[slot], s.kvOverflow, meta, p, cap, cv))
		case s.kvFP8Slot(slot):
			s.fail(s.fp8Dev.Ink2QKVPostFP8(q, r, k, v, l.qclip, l.relClip, s.kc[slot], s.vc[slot], s.ks[slot], s.vs[slot], s.kvOverflow, meta, p, cap, cv))
		case s.kvHalfSlot(slot):
			s.fail(s.halfDev.Ink2QKVPostHalf(q, r, k, v, l.qclip, l.relClip, s.kc[slot], s.vc[slot], meta, p, cap, cv))
		default:
			s.fail(s.dev.Ink2QKVPost(q, r, k, v, l.qclip, l.relClip, s.kc[slot], s.vc[slot], meta, p, cap, cv))
		}
	}
	extent, window := hp.RelExtent, 0
	if local {
		extent, window = hp.SlidingWindow, hp.SlidingWindow
	}
	attn := s.tmp(hp.Heads * hp.HeadDim)
	if s.err == nil {
		switch {
		case s.kvAsymSlot(slot):
			s.fail(s.asymDev.Ink2AttendAsym(q, r, sinks, l.relBias, s.kc[slot], s.vc[slot], s.ks[slot], s.vs[slot], s.scores, attn, meta, p, extent, window, cap))
		case s.kvNVFP4Slot(slot):
			s.fail(s.nvfp4Dev.Ink2AttendNVFP4(q, r, sinks, l.relBias, s.kc[slot], s.vc[slot], s.ks[slot], s.vs[slot], s.scores, attn, meta, p, extent, window, cap))
		case s.kvFP8Slot(slot):
			s.fail(s.fp8Dev.Ink2AttendFP8(q, r, sinks, l.relBias, s.kc[slot], s.vc[slot], s.ks[slot], s.vs[slot], s.scores, attn, meta, p, extent, window, cap))
		case s.kvHalfSlot(slot):
			s.fail(s.halfDev.Ink2AttendHalf(q, r, sinks, l.relBias, s.kc[slot], s.vc[slot], s.scores, attn, meta, p, extent, window, cap))
		default:
			s.fail(s.dev.Ink2Attend(q, r, sinks, l.relBias, s.kc[slot], s.vc[slot], s.scores, attn, meta, p, extent, window, cap))
		}
	}
	gate := s.mv(l.gate, in[0])
	o := s.mvGated(l.wo, attn, gate, hp.Heads*hp.HeadDim)
	if ip%hp.AttnResBlock == 0 {
		*blocks = append(*blocks, inpSA)
		cur = s.conv(slot, o, l.attnPostConv, ink2Ref{}, ink2Ref{}, h, 0, 2*kvDim)
	} else {
		cur = s.conv(slot, o, l.attnPostConv, ink2Ref{}, inpSA, h, 0, 2*kvDim)
	}
	ffnInp := cur

	var x ink2Ref
	if msgs != nil {
		x = s.mix(with(*blocks, cur), l.ffnResQ, 1)
		x = s.control([]ink2Ref{x}, msgs[3:4], c, []int{3}, []ink2Ref{l.ffnNorm})
	} else {
		x = s.mixNorm(with(*blocks, cur), l.ffnResQ, 1, []ink2Ref{l.ffnNorm})
	}
	return s.moeConv(l, x, slot, ffnInp, 2*kvDim+h)
}

func (s *inkling2Resident) expertMatVec(e *ink2Experts, ids, x ink2Ref, xStride int, y ink2Ref, rows int, situ *compute.Ink2Situ) {
	hp := s.hp
	if s.err != nil {
		return
	}
	var ok bool
	var err error
	if e.devPtrs != nil && s.ptrDev != nil {
		ok, err = s.ptrDev.Ink2ExpertMatVecPtrs(e.stack, e.devPtrs, rows, ids, x, xStride, y, hp.ExpertsUsed, e.scale, situ)
	} else if !e.demandPaged {
		ok, err = s.dev.Ink2ExpertMatVec(e.stack, rows, ids, x, xStride, y, hp.ExpertsUsed, e.scale, situ)
	}
	if err != nil || ok {
		s.fail(err)
		return
	}
	if e.demandPaged || len(e.views) == 0 {
		s.fail(fmt.Errorf("inkling2 resident: demand-paged or un-viewed experts require pointer-table kernel"))
		return
	}
	if situ != nil {
		act := s.tmp(hp.ExpertsUsed * e.padK)
		s.fail(s.dev.Ink2Situ(x, act, hp.ExpertsUsed, situ.Width, e.padK, situ.Beta, situ.LinearBeta))
		x, xStride = act, e.padK
	}
	got, err := s.dev.Ink2ReadInts(ids, hp.ExpertsUsed)
	if err != nil {
		s.fail(err)
		return
	}
	for t, id := range got {
		if s.err == nil {
			s.fail(s.dev.Ink2MatVec(e.views[id], at(x, t*xStride), at(y, t*rows)))
		}
	}
	if e.scale.T.Buf() != nil && s.err == nil {
		s.fail(s.dev.Ink2ExpertScale(y, ids, e.scale, hp.ExpertsUsed, rows))
	}
}

func (s *inkling2Resident) moe(l *ink2Layer, x ink2Ref) ink2MoE {
	hp := s.hp
	k, width := hp.ExpertsUsed, hp.ExpertWidth
	logits := s.mv(l.router, x)
	ids := s.tmp(k)
	if s.routedIDs.T.Buf() != nil {
		ids = at(s.routedIDs, l.layerIdx*k)
	}
	wts := s.tmp(k)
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
	gu := s.tmp(k * 2 * width)
	s.expertMatVec(&l.gateUp, ids, x, 0, gu, 2*width, nil)
	padK := l.down.padK
	act := s.tmp(k * padK)
	if s.err == nil {
		s.fail(s.dev.Ink2Situ(gu, act, k, width, padK, float64(hp.SituBeta), float64(hp.SituLinearBeta)))
	}
	down := s.tmp(k * hp.Hidden)
	s.expertMatVec(&l.down, ids, act, padK, down, hp.Hidden, nil)
	return ink2MoE{down: down, wts: wts}
}

type ink2MoE struct{ down, wts ink2Ref }

func (s *inkling2Resident) moeConv(l *ink2Layer, x ink2Ref, slot int, resid ink2Ref, offset int) ink2Ref {
	hp := s.hp
	e := s.moe(l, x)
	kn := hp.ConvKernel
	out := s.tmp(hp.Hidden)
	if s.err == nil {
		s.fail(s.dev.Ink2CombineConv(e.down, e.wts, hp.ExpertsUsed, l.ffnPostConv, at(s.hist[slot], offset*(kn-1)), out, resid,
			hp.Hidden, kn, float32(1/math.Sqrt(float64(kn+1)))))
	}
	return out
}

func (s *inkling2Resident) forward() { s.forwardTo(s.argIdx, ink2Ref{}) }

func (s *inkling2Resident) forwardTo(arg, logits ink2Ref) {
	hp := s.hp
	s.off = 0
	clear(s.q8)
	cur := s.rms(s.in, s.tokNorm, hp.Hidden, hp.NormEps)
	var blocks []ink2Ref
	for il := 0; il < hp.CoreStart; il++ {
		cur = s.layer(il, il, cur, &blocks, nil, nil)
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
			if pass == 0 {
				cur = s.layer(ip, ip, cur, &blocks, nil, nil)
				continue
			}
			slot := hp.Layers + (pass-1)*core + (ip - hp.CoreStart)
			c := &s.ctrls[ip-hp.CoreStart]
			m := s.mix(with(bank, bankOut), c.msgQ, 4)
			msgs := []ink2Ref{m, at(m, hp.Hidden), at(m, 2*hp.Hidden), at(m, 3*hp.Hidden)}
			cur = s.layer(slot, ip, cur, &blocks, msgs, c)
		}
	}
	for il := hp.CoreEnd; il < hp.Layers; il++ {
		cur = s.layer(il, il, cur, &blocks, nil, nil)
	}
	x := s.mixNorm(with(blocks, cur), s.outResQ, 1, []ink2Ref{s.outNorm})
	if logits.T.Buf() == nil {
		logits = s.tmp(s.output.rows)
	}
	s.mvInto(s.output, x, logits)
	s.stepLogits = logits
	if s.err == nil {
		s.fail(s.dev.Ink2SoftcapArgmax(logits, hp.VocabUnpadded, hp.FinalLogitSoftcap, arg))
	}
}

func (s *inkling2Resident) step(token int) (int, error) {
	if s.report && s.decN == 0 && s.warm {
		if err := compute.MetalInkling2ProfileReset(); err != nil {
			s.report = false
		} else {
			s.decS0, _ = compute.MetalInkling2Stats()
			s.decT0 = time.Now()
			s.decN = -1
		}
	}
	if s.pos >= s.ctx {
		return 0, fmt.Errorf("inkling2 resident: position %d exceeds the %d-token global cache", s.pos, s.ctx)
	}
	if next, ok, err := s.pipeStep(token); ok {
		return next, err
	}
	s.embedHost(token)
	s.syncHotReloadGraphGen()
	switch {
	case s.graphReady:
		s.fail(s.dev.Ink2GraphLaunch())
	case s.graph && len(s.layerPools) == 0 && s.pos > 0 && s.warm:
		if err := s.dev.Ink2GraphBegin(); err != nil {
			s.graph = false
			s.graphReady = false
			s.forward()
			break
		}
		s.forward()
		if err := s.dev.Ink2GraphEnd(); err != nil || s.err != nil {
			s.fail(err)
			s.graph = false
			s.graphReady = false
			inkling2DeviceFor(s.dev).Reset()
			break
		}
		s.graphReady = true
		s.graphGen = compute.CUDAHotReloadGraphGeneration()
		s.fail(s.dev.Ink2GraphLaunch())
	default:
		s.forward()
		s.warm = true
	}
	s.logits = s.stepLogits
	if s.err != nil {
		return 0, s.err
	}
	got, err := s.dev.Ink2ReadInts(s.argIdx, 1)
	if err != nil {
		return 0, err
	}
	if oerr := s.maybeCheckKVOverflowOnStep(); oerr != nil {
		return 0, oerr
	}
	return s.finishStep(int(got[0])), nil
}

func (s *inkling2Resident) embedHost(token int) {
	hp := s.hp
	row := make([]float32, hp.Hidden+4)
	s.w.TokEmbd.Row(token, row[:hp.Hidden])
	row[hp.Hidden] = math.Float32frombits(uint32(int32(s.pos)))
	s.fail(s.dev.Ink2Write(s.in, row))
}

func (s *inkling2Resident) finishStep(next int) int {
	s.pos++
	s.pipeExpect(next)
	if s.decN != 0 {
		s.decN = max(s.decN, 0) + 1
		s.decS1, _ = compute.MetalInkling2Stats()
		s.decT1 = time.Now()
	}
	if r, ok := s.be.(interface{ Recycle() }); ok {
		r.Recycle()
	}
	return next
}

func (s *inkling2Resident) lastLogits() ([]float32, error) {
	if len(s.restoredLogits) > 0 && s.restoredLogitsPos == s.pos {
		return append([]float32(nil), s.restoredLogits...), nil
	}
	return s.dev.Ink2Read(s.logits, s.hp.VocabUnpadded)
}

func inkling2ResidentGreedy(m *Inkling2LoopModel, be compute.Backend, prompt []int, n int) ([]int, Inkling2LoopGreedyStats, error) {
	return inkling2ResidentGreedyUntil(m, be, prompt, n, -1)
}

func inkling2ResidentGreedyUntil(m *Inkling2LoopModel, be compute.Backend, prompt []int, n, eos int) ([]int, Inkling2LoopGreedyStats, error) {
	s, err := newInkling2Resident(m, be)
	if err != nil {
		return nil, Inkling2LoopGreedyStats{}, err
	}
	defer s.close()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	out, st, err := inkling2GreedyStepsUntil(&inkling2ResidentSession{s: s}, prompt, n, eos)
	if err == nil {
		if oerr := s.checkKVOverflowErr(); oerr != nil {
			err = oerr
		}
	}
	st.PrefillChunk = s.prefillWidest
	return out, st, err
}

func (s *inkling2Resident) localAt(slot int) bool {
	return s.hp.LocalLayer[inkling2SlotLayer(s.hp, slot)]
}

func (s *inkling2Resident) kvHalfSlot(slot int) bool {
	if s.localAt(slot) {
		return s.localKVDtype == Inkling2KVF16
	}
	return s.kvHalf
}

func (s *inkling2Resident) kvFP8Slot(slot int) bool {
	if s.localAt(slot) {
		return s.localKVDtype == Inkling2KVFP8
	}
	return s.kvFP8
}

func (s *inkling2Resident) kvAsymSlot(slot int) bool {
	return s.kvAsym && !s.localAt(slot)
}

func (s *inkling2Resident) kvNVFP4Slot(slot int) bool {
	return s.kvNVFP4 && !s.localAt(slot)
}

func (s *inkling2Resident) kvDType() Inkling2KVDType {
	switch {
	case s.kvAsym:
		return Inkling2KVAsym
	case s.kvNVFP4:
		return Inkling2KVNVFP4
	case s.kvFP8:
		return Inkling2KVFP8
	case s.kvHalf:
		return Inkling2KVF16
	default:
		return Inkling2KVF32
	}
}

var inkling2KVOverflowCheckInterval = 64

func inkling2ShouldCheckKVOverflow(pos, ctx, every int) bool {
	if every <= 0 {
		return false
	}
	nextPos := pos + 1
	return nextPos%every == 0 || (ctx > 0 && nextPos >= ctx)
}

func (s *inkling2Resident) kvOverflowActive() bool {
	return (s.kvFP8 || s.kvNVFP4 || s.kvAsym || s.localKVDtype == Inkling2KVFP8) && s.kvOverflow.T.Buf() != nil
}

func (s *inkling2Resident) checkKVOverflowErr() error {
	overflow, err := s.checkKVOverflow()
	if err != nil {
		return err
	}
	if !overflow {
		return nil
	}
	if s.kvNVFP4 || s.kvAsym {
		return ErrInkling2NVFP4ScaleOverflow
	}
	return ErrInkling2FP8ScaleOverflow
}

func (s *inkling2Resident) maybeCheckKVOverflowOnStep() error {
	if !s.kvOverflowActive() {
		return nil
	}
	if !inkling2ShouldCheckKVOverflow(s.pos, s.ctx, inkling2KVOverflowCheckInterval) {
		return nil
	}
	return s.checkKVOverflowErr()
}

func (s *inkling2Resident) checkFP8Overflow() (bool, error) {
	if !s.kvFP8 {
		return false, nil
	}
	return s.checkKVOverflow()
}

func (s *inkling2Resident) checkKVOverflow() (bool, error) {
	if !s.kvOverflowActive() {
		return false, nil
	}
	flag, err := s.dev.Ink2ReadInts(s.kvOverflow, 1)
	if err != nil {
		return false, err
	}
	return len(flag) > 0 && flag[0] != 0, nil
}

func (s *inkling2Resident) fallbackNVFP4ToHigher() error {
	useFP8 := inkling2BackendFP8KVErr(s.be) == nil
	if !useFP8 {
		if err := inkling2BackendHalfKVErr(s.be); err != nil {
			return fmt.Errorf("%w: no fp8 or f16 fallback available (%v)", ErrInkling2NVFP4ScaleOverflow, err)
		}
	}
	target := "f16"
	if useFP8 {
		target = "fp8"
	}
	inkling2KVNVFP4OverflowLog(target)
	s.dropCaptures()
	hp := s.hp
	kvDim := hp.KVHeads * hp.HeadDim
	for slot, cap := range s.caps {
		if !s.kvNVFP4Slot(slot) && !s.kvAsymSlot(slot) {
			continue
		}
		s.release(s.kc[slot], s.vc[slot], s.ks[slot], s.vs[slot])
		s.ks[slot], s.vs[slot] = ink2Ref{}, ink2Ref{}
		if useFP8 {
			codeFloats := compute.Ink2FP8KVCodeFloats(cap, hp.KVHeads, hp.HeadDim)
			scaleFloats := compute.Ink2FP8KVScaleFloats(cap, hp.KVHeads)
			s.kc[slot], s.vc[slot] = s.alloc(codeFloats), s.alloc(codeFloats)
			s.ks[slot], s.vs[slot] = s.alloc(scaleFloats), s.alloc(scaleFloats)
		} else {
			kvFloats := inkling2BatchKVFloats(cap*kvDim, true)
			s.kc[slot], s.vc[slot] = s.alloc(kvFloats), s.alloc(kvFloats)
		}
	}
	s.release(s.kvOverflow)
	s.kvOverflow = ink2Ref{}
	s.kvNVFP4 = false
	s.nvfp4Dev = nil
	s.kvAsym = false
	s.asymDev = nil
	if useFP8 {
		s.kvFP8 = true
		s.fp8Dev, _ = s.be.(compute.Inkling2FP8KVDevice)
		s.kvOverflow = s.alloc(1)
	} else {
		s.kvHalf = true
		s.halfDev, _ = s.be.(compute.Inkling2HalfKVDevice)
	}
	zero := make([]float32, s.histFloats())
	for slot := range s.hist {
		s.fail(s.dev.Ink2Write(s.hist[slot], zero))
	}
	s.pos = 0
	return s.err
}

func (s *inkling2Resident) fallbackFP8ToFP16() error {
	if err := inkling2BackendHalfKVErr(s.be); err != nil {
		return fmt.Errorf("%w: no f16 fallback available (%v)", ErrInkling2FP8ScaleOverflow, err)
	}
	inkling2KVFP8OverflowLog()
	s.dropCaptures()
	kvDim := s.hp.KVHeads * s.hp.HeadDim
	for slot, cap := range s.caps {
		if s.localAt(slot) || !s.kvFP8Slot(slot) {
			continue
		}
		s.release(s.kc[slot], s.vc[slot], s.ks[slot], s.vs[slot])
		s.ks[slot], s.vs[slot] = ink2Ref{}, ink2Ref{}
		kvFloats := inkling2BatchKVFloats(cap*kvDim, true)
		s.kc[slot], s.vc[slot] = s.alloc(kvFloats), s.alloc(kvFloats)
	}
	if s.localKVDtype != Inkling2KVFP8 {
		s.release(s.kvOverflow)
		s.kvOverflow = ink2Ref{}
	}
	s.kvFP8 = false
	if s.localKVDtype != Inkling2KVFP8 {
		s.fp8Dev = nil
	}
	s.kvHalf = true
	s.halfDev, _ = s.be.(compute.Inkling2HalfKVDevice)
	zero := make([]float32, s.histFloats())
	for slot := range s.hist {
		s.fail(s.dev.Ink2Write(s.hist[slot], zero))
	}
	s.pos = 0
	return s.err
}

func (s *inkling2Resident) downgradeAutoHalfToFP32() error {
	if (!s.kvHalf && !s.kvFP8) || !s.kvAutoHalf {
		return nil
	}
	if s.pos != 0 {
		return fmt.Errorf("inkling2 resident: cannot switch auto-%s KV to fp32 at position %d", s.kvDType(), s.pos)
	}
	s.dropCaptures()
	kvDim := s.hp.KVHeads * s.hp.HeadDim
	for slot, cap := range s.caps {
		if s.localAt(slot) || (!s.kvHalfSlot(slot) && !s.kvFP8Slot(slot)) {
			continue
		}
		if slot < len(s.kc) && slot < len(s.vc) {
			s.release(s.kc[slot], s.vc[slot])
			if s.kvFP8Slot(slot) && slot < len(s.ks) && slot < len(s.vs) {
				s.release(s.ks[slot], s.vs[slot])
				s.ks[slot], s.vs[slot] = ink2Ref{}, ink2Ref{}
			}
			kvFloats := inkling2BatchKVFloats(cap*kvDim, false)
			s.kc[slot], s.vc[slot] = s.alloc(kvFloats), s.alloc(kvFloats)
		}
	}
	if s.kvFP8 && s.localKVDtype != Inkling2KVFP8 && s.kvOverflow.T.Buf() != nil {
		s.release(s.kvOverflow)
		s.kvOverflow = ink2Ref{}
	}
	s.kvHalf = false
	s.kvFP8 = false
	s.kvAutoHalf = false
	if s.localKVDtype != Inkling2KVF16 {
		s.halfDev = nil
	}
	if s.localKVDtype != Inkling2KVFP8 {
		s.fp8Dev = nil
	}
	return s.err
}

func (s *inkling2Resident) kvSlotExpectedCounts(slot, pos int) (local bool, fullRing bool, lo, rowCodeWords, rowScaleWords, totalKCodes, totalVCodes, totalScales int) {
	hp := s.hp
	kvDim := hp.KVHeads * hp.HeadDim
	cap := s.caps[slot]
	if !s.localAt(slot) {
		if pos <= 0 {
			return false, false, 0, 0, 0, 0, 0, 0
		}
		switch {
		case s.kvAsymSlot(slot):
			return false, false, 0, 0, 0,
				compute.Ink2FP8KVCodeFloats(pos, hp.KVHeads, hp.HeadDim),
				compute.Ink2NVFP4KVCodeFloats(pos, hp.KVHeads, hp.HeadDim),
				compute.Ink2NVFP4KVScaleFloats(pos, hp.KVHeads, hp.HeadDim)
		case s.kvNVFP4Slot(slot):
			c := compute.Ink2NVFP4KVCodeFloats(pos, hp.KVHeads, hp.HeadDim)
			sc := compute.Ink2NVFP4KVScaleFloats(pos, hp.KVHeads, hp.HeadDim)
			return false, false, 0, 0, 0, c, c, sc
		case s.kvFP8Slot(slot):
			c := compute.Ink2FP8KVCodeFloats(pos, hp.KVHeads, hp.HeadDim)
			sc := compute.Ink2FP8KVScaleFloats(pos, hp.KVHeads)
			return false, false, 0, 0, 0, c, c, sc
		case s.kvHalfSlot(slot):
			n := inkling2BatchKVFloats(pos*kvDim, true)
			return false, false, 0, 0, 0, n, n, 0
		default:
			n := pos * kvDim
			return false, false, 0, 0, 0, n, n, 0
		}
	}

	lo = max(0, pos-hp.SlidingWindow)
	rows := pos - lo
	switch s.localKVDtype {
	case Inkling2KVFP8:
		rc := compute.Ink2FP8KVCodeFloats(1, hp.KVHeads, hp.HeadDim)
		rs := compute.Ink2FP8KVScaleFloats(1, hp.KVHeads)
		fc := compute.Ink2FP8KVCodeFloats(cap, hp.KVHeads, hp.HeadDim)
		fs := compute.Ink2FP8KVScaleFloats(cap, hp.KVHeads)
		if rc*cap == fc && rs*cap == fs {
			return true, false, lo, rc, rs, rows * rc, rows * rc, rows * rs
		}
		return true, true, lo, 0, 0, fc, fc, fs
	case Inkling2KVF16:
		if kvDim%2 == 0 {
			rw := kvDim / 2
			return true, false, lo, rw, 0, rows * rw, rows * rw, 0
		}
		fw := inkling2BatchKVFloats(cap*kvDim, true)
		return true, true, lo, 0, 0, fw, fw, 0
	default:
		return true, false, lo, kvDim, 0, rows * kvDim, rows * kvDim, 0
	}
}

func (s *inkling2Resident) capturePrefixCheckpoint(prefixTokens []int, scope string) (*Inkling2ResidentPrefixCheckpoint, error) {
	if s == nil || s.dev == nil {
		return nil, fmt.Errorf("inkling2 prefix: nil resident device")
	}
	if err := s.rewindable(); err != nil {
		return nil, err
	}
	hpJSON, err := json.Marshal(s.hp)
	if err != nil {
		return nil, err
	}
	pos := s.pos
	hf := s.histFloats()
	slots := make([]Inkling2PrefixSlotState, len(s.hist))
	for slot := range s.hist {
		convRaw, err := s.dev.Ink2Read(s.hist[slot], hf)
		if err != nil {
			return nil, err
		}
		local, fullRing, lo, rowCodeW, rowScaleW, kcN, vcN, scN := s.kvSlotExpectedCounts(slot, pos)
		sc := Inkling2PrefixSlotState{
			Local:    local,
			FullRing: fullRing,
			Lo:       lo,
			Cap:      s.caps[slot],
			Conv:     append([]float32(nil), convRaw...),
		}
		if !local {
			if pos > 0 {
				kRaw, err := s.dev.Ink2Read(s.kc[slot], kcN)
				if err != nil {
					return nil, err
				}
				vRaw, err := s.dev.Ink2Read(s.vc[slot], vcN)
				if err != nil {
					return nil, err
				}
				sc.K = append([]float32(nil), kRaw...)
				sc.V = append([]float32(nil), vRaw...)
				if scN > 0 {
					ksRaw, err := s.dev.Ink2Read(s.ks[slot], scN)
					if err != nil {
						return nil, err
					}
					vsRaw, err := s.dev.Ink2Read(s.vs[slot], scN)
					if err != nil {
						return nil, err
					}
					sc.KS = append([]float32(nil), ksRaw...)
					sc.VS = append([]float32(nil), vsRaw...)
				}
			}
		} else if fullRing {
			kRaw, err := s.dev.Ink2Read(s.kc[slot], kcN)
			if err != nil {
				return nil, err
			}
			vRaw, err := s.dev.Ink2Read(s.vc[slot], vcN)
			if err != nil {
				return nil, err
			}
			sc.K = append([]float32(nil), kRaw...)
			sc.V = append([]float32(nil), vRaw...)
			if scN > 0 {
				ksRaw, err := s.dev.Ink2Read(s.ks[slot], scN)
				if err != nil {
					return nil, err
				}
				vsRaw, err := s.dev.Ink2Read(s.vs[slot], scN)
				if err != nil {
					return nil, err
				}
				sc.KS = append([]float32(nil), ksRaw...)
				sc.VS = append([]float32(nil), vsRaw...)
			}
		} else if pos-lo > 0 {
			if pos-lo > s.caps[slot] {
				return nil, fmt.Errorf("inkling2 prefix: slot %d active span %d exceeds ring cap %d", slot, pos-lo, s.caps[slot])
			}
			sc.K = make([]float32, kcN)
			sc.V = make([]float32, vcN)
			if rowScaleW > 0 {
				sc.KS = make([]float32, scN)
				sc.VS = make([]float32, scN)
			}
			for _, sp := range inkling2RingSpans(lo, pos, s.caps[slot]) {
				kSpan, err := s.dev.Ink2Read(at(s.kc[slot], sp.ring*rowCodeW), sp.n*rowCodeW)
				if err != nil {
					return nil, err
				}
				copy(sc.K[sp.off*rowCodeW:(sp.off+sp.n)*rowCodeW], kSpan)
				vSpan, err := s.dev.Ink2Read(at(s.vc[slot], sp.ring*rowCodeW), sp.n*rowCodeW)
				if err != nil {
					return nil, err
				}
				copy(sc.V[sp.off*rowCodeW:(sp.off+sp.n)*rowCodeW], vSpan)
				if rowScaleW > 0 {
					ksSpan, err := s.dev.Ink2Read(at(s.ks[slot], sp.ring*rowScaleW), sp.n*rowScaleW)
					if err != nil {
						return nil, err
					}
					copy(sc.KS[sp.off*rowScaleW:(sp.off+sp.n)*rowScaleW], ksSpan)
					vsSpan, err := s.dev.Ink2Read(at(s.vs[slot], sp.ring*rowScaleW), sp.n*rowScaleW)
					if err != nil {
						return nil, err
					}
					copy(sc.VS[sp.off*rowScaleW:(sp.off+sp.n)*rowScaleW], vsSpan)
				}
			}
		}
		slots[slot] = sc
	}

	draftMeta := s.draftLayerSlots()
	draftSlots := make([]Inkling2PrefixDraftSlotState, len(draftMeta))
	for i, ds := range draftMeta {
		lo := max(0, pos-ds.window)
		rows := pos - lo
		if rows > ds.cap {
			return nil, fmt.Errorf("inkling2 prefix: draft slot %d active span %d exceeds cap %d", i, rows, ds.cap)
		}
		dck := Inkling2PrefixDraftSlotState{
			Lo:    lo,
			Hi:    pos,
			Cap:   ds.cap,
			Words: ds.words,
		}
		if rows > 0 && ds.words > 0 {
			dck.K = make([]float32, rows*ds.words)
			dck.V = make([]float32, rows*ds.words)
			for _, sp := range inkling2RingSpans(lo, pos, ds.cap) {
				kSpan, err := s.dev.Ink2Read(at(ds.kc, sp.ring*ds.words), sp.n*ds.words)
				if err != nil {
					return nil, err
				}
				copy(dck.K[sp.off*ds.words:(sp.off+sp.n)*ds.words], kSpan)
				vSpan, err := s.dev.Ink2Read(at(ds.vc, sp.ring*ds.words), sp.n*ds.words)
				if err != nil {
					return nil, err
				}
				copy(dck.V[sp.off*ds.words:(sp.off+sp.n)*ds.words], vSpan)
			}
		}
		draftSlots[i] = dck
	}

	var lastLogits []float32
	if len(s.restoredLogits) > 0 && s.restoredLogitsPos == pos {
		lastLogits = append([]float32(nil), s.restoredLogits...)
	} else if s.logits.T.Buf() != nil && s.hp.VocabUnpadded > 0 {
		raw, err := s.dev.Ink2Read(s.logits, s.hp.VocabUnpadded)
		if err != nil {
			return nil, err
		}
		lastLogits = append([]float32(nil), raw...)
	}

	ck := &Inkling2ResidentPrefixCheckpoint{
		Scope:        scope,
		PrefixTokens: append([]int(nil), prefixTokens...),
		HParamsJSON:  string(hpJSON),
		Pos:          pos,
		KVDType:      s.kvDType(),
		LocalKVDType: s.localKVDtype,
		Slots:        slots,
		DraftSlots:   draftSlots,
		LastLogits:   lastLogits,
	}
	ck.byteSize = ck.computeByteSize()
	return ck, nil
}

func (s *inkling2Resident) restorePrefixCheckpoint(ck *Inkling2ResidentPrefixCheckpoint) error {
	if s == nil || s.dev == nil {
		return fmt.Errorf("inkling2 prefix: nil resident device")
	}
	if ck == nil {
		return ErrInkling2NoCheckpoint
	}
	if err := ck.validate(); err != nil {
		return err
	}
	if err := s.rewindable(); err != nil {
		return err
	}
	if ck.Pos > s.ctx {
		return fmt.Errorf("inkling2 prefix: checkpoint pos=%d exceeds ctx=%d", ck.Pos, s.ctx)
	}
	if ck.KVDType != s.kvDType() || ck.LocalKVDType != s.localKVDtype {
		return fmt.Errorf("inkling2 prefix: dtype mismatch checkpoint=(%s,%s) session=(%s,%s)",
			ck.KVDType, ck.LocalKVDType, s.kvDType(), s.localKVDtype)
	}
	hpJSON, err := json.Marshal(s.hp)
	if err != nil {
		return err
	}
	if string(hpJSON) != ck.HParamsJSON {
		return fmt.Errorf("%w: resident hparams mismatch", model.ErrInkling2StateSnapshotScope)
	}
	if len(ck.Slots) != len(s.hist) {
		return fmt.Errorf("%w: slot count mismatch got %d want %d", model.ErrInkling2StateSnapshotScope, len(ck.Slots), len(s.hist))
	}
	draftMeta := s.draftLayerSlots()
	if len(ck.DraftSlots) != len(draftMeta) {
		return fmt.Errorf("%w: draft slot count mismatch got %d want %d", model.ErrInkling2StateSnapshotScope, len(ck.DraftSlots), len(draftMeta))
	}

	hf := s.histFloats()
	for slot, sc := range ck.Slots {
		if len(sc.Conv) != hf {
			return fmt.Errorf("%w: slot %d conv len=%d want %d", model.ErrInkling2StateSnapshotInvalid, slot, len(sc.Conv), hf)
		}
		local, fullRing, lo, _, _, kcN, vcN, scN := s.kvSlotExpectedCounts(slot, ck.Pos)
		if sc.Local != local || sc.FullRing != fullRing || sc.Lo != lo {
			return fmt.Errorf("%w: slot %d layout mismatch (local=%v/%v full=%v/%v lo=%d/%d)",
				model.ErrInkling2StateSnapshotInvalid, slot, sc.Local, local, sc.FullRing, fullRing, sc.Lo, lo)
		}
		if fullRing && sc.Cap != s.caps[slot] {
			return fmt.Errorf("%w: slot %d full-ring cap mismatch %d vs %d",
				model.ErrInkling2StateSnapshotInvalid, slot, sc.Cap, s.caps[slot])
		}
		if local && ck.Pos-sc.Lo > s.caps[slot] {
			return fmt.Errorf("%w: slot %d span %d exceeds ring cap %d",
				model.ErrInkling2StateSnapshotInvalid, slot, ck.Pos-sc.Lo, s.caps[slot])
		}
		if len(sc.K) != kcN || len(sc.V) != vcN || len(sc.KS) != scN || len(sc.VS) != scN {
			return fmt.Errorf("%w: slot %d payload len mismatch k=%d/%d v=%d/%d ks=%d/%d vs=%d/%d",
				model.ErrInkling2StateSnapshotInvalid, slot, len(sc.K), kcN, len(sc.V), vcN, len(sc.KS), scN, len(sc.VS), scN)
		}
	}
	for i, dck := range ck.DraftSlots {
		ds := draftMeta[i]
		rows := dck.Hi - dck.Lo
		if dck.Hi != ck.Pos || dck.Lo != max(0, ck.Pos-ds.window) || dck.Words != ds.words || rows > ds.cap {
			return fmt.Errorf("%w: draft slot %d layout mismatch", model.ErrInkling2StateSnapshotInvalid, i)
		}
		if len(dck.K) != rows*ds.words || len(dck.V) != rows*ds.words {
			return fmt.Errorf("%w: draft slot %d payload len mismatch", model.ErrInkling2StateSnapshotInvalid, i)
		}
	}

	for slot, sc := range ck.Slots {
		if err := s.dev.Ink2Write(s.hist[slot], sc.Conv); err != nil {
			return err
		}
		local, fullRing, _, rowCodeW, rowScaleW, _, _, _ := s.kvSlotExpectedCounts(slot, ck.Pos)
		if !local {
			if ck.Pos > 0 {
				if err := s.dev.Ink2Write(s.kc[slot], sc.K); err != nil {
					return err
				}
				if err := s.dev.Ink2Write(s.vc[slot], sc.V); err != nil {
					return err
				}
				if len(sc.KS) > 0 {
					if err := s.dev.Ink2Write(s.ks[slot], sc.KS); err != nil {
						return err
					}
					if err := s.dev.Ink2Write(s.vs[slot], sc.VS); err != nil {
						return err
					}
				}
			}
		} else if fullRing {
			if err := s.dev.Ink2Write(s.kc[slot], sc.K); err != nil {
				return err
			}
			if err := s.dev.Ink2Write(s.vc[slot], sc.V); err != nil {
				return err
			}
			if len(sc.KS) > 0 {
				if err := s.dev.Ink2Write(s.ks[slot], sc.KS); err != nil {
					return err
				}
				if err := s.dev.Ink2Write(s.vs[slot], sc.VS); err != nil {
					return err
				}
			}
		} else if ck.Pos-sc.Lo > 0 {
			for _, sp := range inkling2RingSpans(sc.Lo, ck.Pos, s.caps[slot]) {
				if err := s.dev.Ink2Write(at(s.kc[slot], sp.ring*rowCodeW), sc.K[sp.off*rowCodeW:(sp.off+sp.n)*rowCodeW]); err != nil {
					return err
				}
				if err := s.dev.Ink2Write(at(s.vc[slot], sp.ring*rowCodeW), sc.V[sp.off*rowCodeW:(sp.off+sp.n)*rowCodeW]); err != nil {
					return err
				}
				if rowScaleW > 0 {
					if err := s.dev.Ink2Write(at(s.ks[slot], sp.ring*rowScaleW), sc.KS[sp.off*rowScaleW:(sp.off+sp.n)*rowScaleW]); err != nil {
						return err
					}
					if err := s.dev.Ink2Write(at(s.vs[slot], sp.ring*rowScaleW), sc.VS[sp.off*rowScaleW:(sp.off+sp.n)*rowScaleW]); err != nil {
						return err
					}
				}
			}
		}
	}
	for i, dck := range ck.DraftSlots {
		ds := draftMeta[i]
		if dck.Hi-dck.Lo > 0 && ds.words > 0 {
			for _, sp := range inkling2RingSpans(dck.Lo, dck.Hi, ds.cap) {
				if err := s.dev.Ink2Write(at(ds.kc, sp.ring*ds.words), dck.K[sp.off*ds.words:(sp.off+sp.n)*ds.words]); err != nil {
					return err
				}
				if err := s.dev.Ink2Write(at(ds.vc, sp.ring*ds.words), dck.V[sp.off*ds.words:(sp.off+sp.n)*ds.words]); err != nil {
					return err
				}
			}
		}
	}
	if s.kvOverflow.T.Buf() != nil {
		if err := s.dev.Ink2Write(s.kvOverflow, []float32{0}); err != nil {
			return err
		}
	}
	if len(ck.LastLogits) == s.hp.VocabUnpadded {
		s.restoredLogits = append([]float32(nil), ck.LastLogits...)
		s.restoredLogitsPos = ck.Pos
		if s.logits.T.Buf() != nil {
			if err := s.dev.Ink2Write(s.logits, ck.LastLogits); err != nil {
				return err
			}
		}
	} else {
		s.restoredLogits = nil
		s.restoredLogitsPos = -1
	}
	s.pos = ck.Pos
	return s.err
}
