package ggufload

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var ink2PrefillRowsPool sync.Pool

// inkling2CohortPrefill reports whether a cohort runs its prompts through the batched
// prefill forward as one ragged token stream before lockstep decode;
// FAK_INKLING2_COHORT_PREFILL=0 feeds every prompt one position per lockstep step.
func inkling2CohortPrefill(lookup func(string) (string, bool)) bool {
	v, ok := lookup("FAK_INKLING2_COHORT_PREFILL")
	return !ok || v != "0"
}

// inkling2CohortPrefillKV decides whether a cohort with kvHalf caches runs cohort
// prefill, and with which f16 append and attend. fp32 caches follow
// FAK_INKLING2_COHORT_PREFILL alone. With f16 caches, unset/blank auto-enables f16
// cohort prefill whenever be provides ready f16 prefill ops; explicit "off"/"0"
// disables it, and explicit "f16"/"fp16" errors if the backend lacks ready f16 ops.
func inkling2CohortPrefillKV(be any, kvHalf bool, lookup func(string) (string, bool)) (bool, compute.Inkling2PrefillHalfKV, error) {
	if !inkling2CohortPrefill(lookup) {
		return false, nil, nil
	}
	if !kvHalf {
		return true, nil, nil
	}
	v, _ := lookup("FAK_INKLING2_COHORT_PREFILL_KV")
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "off", "0":
		return false, nil, nil
	case "":
		if half, ok := be.(compute.Inkling2PrefillHalfKV); ok && half.Ink2PHalfKVReady() == nil {
			return true, half, nil
		}
		return false, nil, nil
	case "f16", "fp16", "fp8", "e4m3", "e4m3fn", "nvfp4", "fp4", "e2m1":
	default:
		return false, nil, fmt.Errorf("inkling2 batch: FAK_INKLING2_COHORT_PREFILL_KV=%q is not f16, fp8, nvfp4, or off", v)
	}
	half, ok := be.(compute.Inkling2PrefillHalfKV)
	if !ok {
		return false, nil, fmt.Errorf("inkling2 batch: FAK_INKLING2_COHORT_PREFILL_KV=f16 needs a backend with the f16 prefill append and attend")
	}
	if err := half.Ink2PHalfKVReady(); err != nil {
		return false, nil, fmt.Errorf("inkling2 batch: FAK_INKLING2_COHORT_PREFILL_KV=f16: %w", err)
	}
	return true, half, nil
}

// inkling2CohortKVRow is the Ref offset, in floats, of row's cache in a slot of cap
// positions: two f16 elements per float, kvDim being even for every supported head.
func inkling2CohortKVRow(row, cap, kvDim int, half bool) int {
	if half {
		return row * cap * kvDim / 2
	}
	return row * cap * kvDim
}

// ink2PrefillSeg is the run of one sequence's prompt inside a cohort prefill chunk:
// tokens off..off+n of the chunk are that row's positions pos0..pos0+n.
type ink2PrefillSeg struct {
	row, pos0, off, n int
	// last is set on the segment holding the row's final prompt token
	last bool
}

// inkling2PrefillNextChunk packs the next chunk of at most T tokens from the rows'
// remaining prompts, row after row, advancing cursor past what it packs. lens holds
// each row's end position, so a row whose cursor has reached its end contributes
// nothing; ending a dropped row at its cursor keeps it out of every later chunk.
func ink2SegsFromPlanner(segs []PrefillSegment) []ink2PrefillSeg {
	if len(segs) == 0 {
		return nil
	}
	out := make([]ink2PrefillSeg, len(segs))
	for i, sg := range segs {
		out[i] = ink2PrefillSeg{row: sg.Row, pos0: sg.Pos0, off: sg.Off, n: sg.N, last: sg.Last}
	}
	return out
}

func inkling2PrefillNextChunk(lens, cursor []int, T int) []ink2PrefillSeg {
	return ink2SegsFromPlanner(PrefillChunkPlanner{ChunkTokens: T}.NextChunk(lens, cursor))
}

// inkling2PrefillChunks packs the prompts, row after row, into chunks of at most T
// tokens; a prompt longer than the room left in a chunk continues in the next.
func inkling2PrefillChunks(lens []int, T int) [][]ink2PrefillSeg {
	chunks := PrefillChunkPlanner{ChunkTokens: T}.PlanAll(lens)
	if len(chunks) == 0 {
		return nil
	}
	out := make([][]ink2PrefillSeg, len(chunks))
	for i, c := range chunks {
		out[i] = ink2SegsFromPlanner(c)
	}
	return out
}

// inkling2MixedPrefillPlan plans one mixed chunk of at most T tokens without changing
// cursor. A row is prefilling while its cursor is below its lens entry. Each prefilling
// row first takes up to limit tokens, in row order, so a short prompt is not queued
// behind a long one; the room left then goes to the prefilling rows in row order. Each
// row in decoding adds one decode segment after the prompt segments, and while any row
// decodes the chunk's prompt share is held to limit. Each row gets one contiguous segment.
func inkling2MixedPrefillPlan(lens, cursor, decoding []int, T, limit int) []ink2PrefillSeg {
	return ink2SegsFromPlanner(PrefillChunkPlanner{ChunkTokens: T, MixedPromptCap: limit}.PlanMixed(lens, cursor, decoding))
}

// ink2PrefillRows makes a prefill chunk a ragged batch of cohort sequences: the dense
// and expert ops run over every token of the chunk at once, and the ops that touch
// sequence state run per segment against that row of the cohort's strided arenas.
type ink2PrefillRows struct {
	b    *inkling2Batch
	segs []ink2PrefillSeg
}

// conv is ink2Prefill.conv for every segment, each against its row's history.
func (r *ink2PrefillRows) conv(p *ink2Prefill, slot int, x, weight, dyn, resid, out ink2Ref, n, heads, offset int, norm float32) {
	b := r.b
	kn := b.s.hp.ConvKernel
	for _, sg := range r.segs {
		if p.s.err != nil {
			return
		}
		hist := at(b.hist[slot], sg.row*b.histStride+offset*(kn-1))
		p.fail(p.pd.Ink2PConv(at(x, sg.off*n), weight, inkling2SeqRow(dyn, heads*kn, sg.off), hist, at(out, sg.off*n),
			inkling2SeqRow(resid, n, sg.off), n, heads, kn, norm, sg.n))
	}
}

// attend appends every segment's keys and values to its row's caches and attends its
// queries over them.
func (r *ink2PrefillRows) attend(p *ink2Prefill, slot int, l *ink2Layer, q, rel, k, v, sinks, attn ink2Ref,
	ap compute.Ink2AttnParams, extent, window int) {
	b := r.b
	hp := b.s.hp
	kvDim := hp.KVHeads * hp.HeadDim
	qd := hp.Heads * hp.HeadDim
	cap := b.caps[slot]
	for _, sg := range r.segs {
		if p.s.err != nil {
			return
		}
		qs, rs := at(q, sg.off*l.wq.rows), at(rel, sg.off*l.rel.rows)
		if b.cascadeOn && b.prefLen > 0 {
			prefCap := b.prefCapFor(slot, inkling2BatchCaps(hp, b.s.baseCaps, b.ctx, b.prefillT)[slot])
			if sg.pos0 < b.prefLen {
				post, attend := p.pd.Ink2PQKVPost, p.pd.Ink2PAttend
				if b.half != nil {
					post, attend = b.half.Ink2PQKVPostHalf, b.half.Ink2PAttendHalf
				}
				pkc, pvc := b.prefKC[slot], b.prefVC[slot]
				p.fail(post(qs, rs, at(k, sg.off*kvDim), at(v, sg.off*kvDim), l.qclip, l.relClip, pkc, pvc, ap, prefCap, sg.pos0, sg.n))
				if p.s.err == nil {
					p.fail(attend(qs, rs, at(sinks, sg.off*l.sink.rows), l.relBias, pkc, pvc, at(attn, sg.off*qd), ap, extent, window,
						prefCap, sg.pos0, sg.n))
				}
				continue
			}
			row := inkling2CohortKVRow(sg.row, b.sufCap, kvDim, b.kvHalf)
			skc, svc := at(b.kc[slot], row), at(b.vc[slot], row)
			metaRef := p.tmp(sg.n)
			metaVals := make([]float32, sg.n)
			for t := 0; t < sg.n; t++ {
				metaVals[t] = math.Float32frombits(uint32(int32(sg.pos0 + t)))
			}
			p.fail(p.s.dev.Ink2Write(metaRef, metaVals))
			st := compute.Ink2SeqStrides{Q: l.wq.rows, R: l.rel.rows, K: kvDim, V: kvDim, Sinks: l.sink.rows, Out: qd, Meta: 1}
			if p.s.err == nil {
				p.fail(b.cascade.Ink2BQKVPostSuffix(qs, rs, at(k, sg.off*kvDim), at(v, sg.off*kvDim), l.qclip, l.relClip, skc, svc, metaRef, ap, b.prefLen, b.sufCap, nil, st, b.kvHalf, sg.n))
			}
			if p.s.err == nil {
				p.fail(b.cascade.Ink2BCascadeAttend(qs, rs, at(sinks, sg.off*l.sink.rows), l.relBias, b.prefKC[slot], b.prefVC[slot], skc, svc, at(attn, sg.off*qd), metaRef, ap, extent, window, b.prefLen, prefCap, b.sufCap, st, b.kvHalf, sg.n))
			}
			continue
		}
		ksIn, vsIn := at(k, sg.off*kvDim), at(v, sg.off*kvDim)
		sinkIn, attnOut := at(sinks, sg.off*l.sink.rows), at(attn, sg.off*qd)
		switch {
		case b.kvNVFP4Slot(slot) && p.nvfp4 != nil:
			codeStride := compute.Ink2NVFP4KVCodeFloats(cap, hp.KVHeads, hp.HeadDim)
			scaleStride := compute.Ink2NVFP4KVScaleFloats(cap, hp.KVHeads, hp.HeadDim)
			kc, vc := at(b.kc[slot], sg.row*codeStride), at(b.vc[slot], sg.row*codeStride)
			ks, vs := at(b.ks[slot], sg.row*scaleStride), at(b.vs[slot], sg.row*scaleStride)
			p.fail(p.nvfp4.Ink2PQKVPostNVFP4(qs, rs, ksIn, vsIn, l.qclip, l.relClip, kc, vc, ks, vs, b.kvOverflow, ap, cap, sg.pos0, sg.n))
			if p.s.err == nil {
				p.fail(p.nvfp4.Ink2PAttendNVFP4(qs, rs, sinkIn, l.relBias, kc, vc, ks, vs, attnOut, ap, extent, window, cap, sg.pos0, sg.n))
			}
		case b.kvFP8Slot(slot) && p.fp8 != nil:
			codeStride := compute.Ink2FP8KVCodeFloats(cap, hp.KVHeads, hp.HeadDim)
			scaleStride := compute.Ink2FP8KVScaleFloats(cap, hp.KVHeads)
			kc, vc := at(b.kc[slot], sg.row*codeStride), at(b.vc[slot], sg.row*codeStride)
			ks, vs := at(b.ks[slot], sg.row*scaleStride), at(b.vs[slot], sg.row*scaleStride)
			p.fail(p.fp8.Ink2PQKVPostFP8(qs, rs, ksIn, vsIn, l.qclip, l.relClip, kc, vc, ks, vs, b.kvOverflow, ap, cap, sg.pos0, sg.n))
			if p.s.err == nil {
				p.fail(p.fp8.Ink2PAttendFP8(qs, rs, sinkIn, l.relBias, kc, vc, ks, vs, attnOut, ap, extent, window, cap, sg.pos0, sg.n))
			}
		case b.half != nil && b.kvHalfSlot(slot):
			row := inkling2CohortKVRow(sg.row, cap, kvDim, true)
			kc, vc := at(b.kc[slot], row), at(b.vc[slot], row)
			p.fail(b.half.Ink2PQKVPostHalf(qs, rs, ksIn, vsIn, l.qclip, l.relClip, kc, vc, ap, cap, sg.pos0, sg.n))
			if p.s.err == nil {
				p.fail(b.half.Ink2PAttendHalf(qs, rs, sinkIn, l.relBias, kc, vc, attnOut, ap, extent, window, cap, sg.pos0, sg.n))
			}
		default:
			row := inkling2CohortKVRow(sg.row, cap, kvDim, false)
			kc, vc := at(b.kc[slot], row), at(b.vc[slot], row)
			p.fail(p.pd.Ink2PQKVPost(qs, rs, ksIn, vsIn, l.qclip, l.relClip, kc, vc, ap, cap, sg.pos0, sg.n))
			if p.s.err == nil {
				p.fail(p.pd.Ink2PAttend(qs, rs, sinkIn, l.relBias, kc, vc, attnOut, ap, extent, window, cap, sg.pos0, sg.n))
			}
		}
	}
}

// head runs the output head on the last prompt token of every row that ends in the
// chunk, reading the weight once for all of them, and leaves row i's greedy token at
// argIdx[4i].
func (r *ink2PrefillRows) head(p *ink2Prefill, blocks []ink2Ref, cur ink2Ref) {
	s := p.s
	hp := s.hp
	h := hp.Hidden
	var ends []ink2PrefillSeg
	for _, sg := range r.segs {
		if sg.last {
			ends = append(ends, sg)
		}
	}
	if len(ends) == 0 {
		return
	}
	p.scrOff = 0
	E := len(ends)
	x := p.tmp(E * h)
	states := make([]ink2Ref, len(blocks)+1)
	for j, sg := range ends {
		row := (sg.off + sg.n - 1) * h
		for i, blk := range blocks {
			states[i] = at(blk, row)
		}
		states[len(blocks)] = at(cur, row)
		if s.err == nil {
			p.fail(s.dev.Ink2Mix(states, s.outResQ, 1, nil, 0, at(x, j*h), h))
		}
	}
	xn := p.tmp(E * h)
	if s.err == nil {
		p.fail(s.dev.Ink2RMS(x, s.outNorm, xn, E, h, hp.NormEps))
	}
	logits := p.tmp(E * s.output.rows)
	if s.err == nil {
		p.fail(p.pd.Ink2PMatMul(s.output.t, xn, logits, E))
	}
	for j, sg := range ends {
		if s.err == nil {
			p.fail(s.dev.Ink2SoftcapArgmax(at(logits, j*s.output.rows), hp.VocabUnpadded, hp.FinalLogitSoftcap, at(r.b.argIdx, 4*sg.row)))
		}
	}
}

// prefill runs every row's prompt through the batched prefill forward, chunked at
// prefillT tokens across rows, into each row's caches and histories, leaving row i at
// position cursor[i] exactly as feeding the prompt one lockstep step at a time would.
// Every prompt must be non-empty. keep is polled before each chunk for every row that
// still has prompt left; a row it refuses has its remaining prompt dropped from every
// later chunk, so a cancelled row stops costing compute at the next chunk. A nil keep
// keeps every row. first is called with each kept row's greedy token as soon as the
// chunk that ends its prompt has run.
func (b *inkling2Batch) prefill(prompts [][]int, keep func(row int) bool, first func(row, token int)) error {
	if b.prefillT < 1 {
		return fmt.Errorf("inkling2 batch: state sized without cohort prefill")
	}
	if len(prompts) != b.C {
		return fmt.Errorf("inkling2 batch: %d prompts for %d sequences", len(prompts), b.C)
	}
	end := make([]int, b.C)
	for i, pr := range prompts {
		if len(pr) == 0 {
			return fmt.Errorf("inkling2 batch: sequence %d has an empty prompt", i)
		}
		// a row restored from the prefix store starts past its cached tokens
		if b.pos[i] >= len(pr) || len(pr) > b.ctx {
			return fmt.Errorf("inkling2 batch: sequence %d at position %d cannot prefill %d tokens into %d", i, b.pos[i], len(pr), b.ctx)
		}
		end[i] = len(pr)
	}
	cursor := append([]int(nil), b.pos...)
	if err := b.prefillShared(prompts, end, cursor, keep); err != nil {
		return err
	}
	for {
		more := false
		for i := range cursor {
			if cursor[i] < end[i] && keep != nil && !keep(i) {
				end[i] = cursor[i]
			}
			more = more || cursor[i] < end[i]
		}
		if !more {
			break
		}
		segs := inkling2PrefillNextChunk(end, cursor, b.prefillT)
		toks := make([][]int, len(segs))
		for k, sg := range segs {
			toks[k] = prompts[sg.row][sg.pos0 : sg.pos0+sg.n]
		}
		if err := b.prefillChunk(segs, toks, first); err != nil {
			return err
		}
	}
	b.endPrefill(cursor)
	if !b.keepPrefill {
		b.releasePrefillArenas()
	}
	return nil
}

// prefillChunk runs one ragged chunk: toks[k] are the tokens of segs[k], embedded at
// the segment's offset in the chunk, and the forward writes each segment into its own
// row. first is called with the greedy token of every segment that ends its row.
func (b *inkling2Batch) prefillChunk(segs []ink2PrefillSeg, toks [][]int, first func(row, token int)) error {
	if err := b.ensurePrefillArenas(); err != nil {
		return err
	}
	s := b.s
	h := s.hp.Hidden
	n := 0
	for _, sg := range segs {
		n = max(n, sg.off+sg.n)
	}
	need := n * h
	var buf []float32
	if pooled, ok := ink2PrefillRowsPool.Get().(*[]float32); ok && cap(*pooled) >= need {
		buf = (*pooled)[:need]
	} else {
		buf = make([]float32, need)
	}
	for k, sg := range segs {
		for j, tok := range toks[k] {
			s.w.TokEmbd.Row(tok, buf[(sg.off+j)*h:(sg.off+j+1)*h])
		}
	}
	s.fail(s.dev.Ink2Write(b.in, buf))
	ink2PrefillRowsPool.Put(&buf)
	keep, scr, keepFloats, scrFloats := b.p.keep, b.p.scr, b.p.keepFloats, b.p.scrFloats
	if b.prefillT > b.capC {
		keep, scr, keepFloats, scrFloats = b.prefillKeep, b.prefillScr, b.prefillKeepFloats, b.prefillScrFloats
	}
	p := &ink2Prefill{s: s, pd: b.p.pd, rows: b.p.rows, grouped: inkling2GroupedExperts(), in: b.in,
		keep: keep, scr: scr, keepFloats: keepFloats, scrFloats: scrFloats}
	if b.kvMode == Inkling2KVNVFP4 {
		p.nvfp4, _ = s.be.(compute.Inkling2NVFP4KVDevice)
	} else if b.kvMode == Inkling2KVFP8 {
		p.fp8, _ = s.be.(compute.Inkling2FP8KVDevice)
	}
	p.T = n
	p.cohort = &ink2PrefillRows{b: b, segs: segs}
	p.forward(false)
	if s.err != nil {
		return s.err
	}
	return b.deliverFirst(segs, first)
}

// endPrefill leaves each row at its cursor for the lockstep decode that follows.
func (b *inkling2Batch) endPrefill(cursor []int) {
	copy(b.pos, cursor)
	if r, ok := b.s.be.(interface{ Recycle() }); ok {
		r.Recycle()
	}
}

// deliverFirst reads the greedy tokens of the rows that ended their prompt in this
// chunk; the head wrote each one to its row's slot of argIdx, which no later chunk
// rewrites.
func (b *inkling2Batch) deliverFirst(segs []ink2PrefillSeg, first func(row, token int)) error {
	ended := false
	for _, sg := range segs {
		ended = ended || sg.last
	}
	if !ended || first == nil {
		return nil
	}
	got, err := b.s.dev.Ink2ReadInts(b.argIdx, 4*b.C)
	if err != nil {
		return err
	}
	for _, sg := range segs {
		if sg.last {
			first(sg.row, int(got[4*sg.row]))
		}
	}
	return nil
}

// park holds a finished row below the cache bound: every step advances every row, and
// a prefilled row starts decoding at its own prompt length, so a finished short-budget
// row would otherwise step past ctx while a longer row still decodes.
func (b *inkling2Batch) park(i int) { b.pos[i] = min(b.pos[i], b.ctx-1) }

// inkling2CohortSharedPrefixMin reads FAK_INKLING2_COHORT_SHARED_PREFIX, the shortest
// common prompt prefix a cohort prefill computes once for every row sharing it.
// Unset, empty, zero, negative and unparsable all mean off. It stays off by default
// until a device receipt shows the copied state decodes as the recomputed state does.
func inkling2CohortSharedPrefixMin(lookup func(string) (string, bool)) int {
	v, ok := lookup("FAK_INKLING2_COHORT_SHARED_PREFIX")
	if !ok {
		return 0
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil || n < 0 {
		return 0
	}
	return n
}

// inkling2CohortLongPrefillDefault is the default mixed-chunk prompt token cap when
// FAK_NATIVE_LONG_PREFILL_TOKEN_THRESHOLD is unset or blank, enabling continuous
// admission and interleaving decode tokens alongside long prefills by default.
const inkling2CohortLongPrefillDefault = 512

// inkling2CohortLongPrefillCap reads FAK_NATIVE_LONG_PREFILL_TOKEN_THRESHOLD, the knob
// of the native scheduler's long-prefill token threshold, so the cohort gives a row
// whose prompt has ended its decode tokens in the chunks of a long prompt still
// prefilling, and caps that prompt's share of each such chunk. Unset or blank defaults
// to inkling2CohortLongPrefillDefault (512); explicit "0", negative, or unparsable
// disables it.
func inkling2CohortLongPrefillCap(lookup func(string) (string, bool)) int {
	v, ok := lookup("FAK_NATIVE_LONG_PREFILL_TOKEN_THRESHOLD")
	if !ok || strings.TrimSpace(v) == "" {
		return inkling2CohortLongPrefillDefault
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil || n < 0 {
		return 0
	}
	return n
}
