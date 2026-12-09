package ggufload

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const inkling2BatchSpecEnv = "FAK_INKLING2_BATCH_SPEC"

type ink2BatchVerifySeg struct {
	row, pos0, off, n int
	fed               []int
}

type inkling2BatchRowDrafter interface {
	Draft(history []int, pos, k int) []int
	Observe(fed []int, keep int) error
	ObserveCost(width int, took time.Duration)
	NeedsVerifyTap() bool
}

type inkling2BatchLookupRow struct {
	d *inkling2LookupDrafter
}

func newInkling2BatchLookupRow(prompt []int) *inkling2BatchLookupRow {
	return &inkling2BatchLookupRow{d: newInkling2LookupDrafter(prompt)}
}

func (r *inkling2BatchLookupRow) Draft(history []int, _ int, k int) []int {
	return r.d.Draft(history, k)
}

func (r *inkling2BatchLookupRow) Observe(fed []int, keep int) error {
	return r.d.Observe(nil, fed, keep)
}

func (r *inkling2BatchLookupRow) ObserveCost(width int, took time.Duration) {
	r.d.ObserveCost(width, took)
}

func (*inkling2BatchLookupRow) NeedsVerifyTap() bool { return false }

type inkling2BatchNeuralRow interface {
	Draft(anchor, pos, k int) ([]int, error)
	Observe(fed []int, keep int)
	HasContext() bool
	ResetContext()
}

type inkling2BatchHybridRow struct {
	hybrid *inkling2HybridDrafter
	neural inkling2BatchNeuralRow
}

func newInkling2BatchHybridRow(prompt []int, neural inkling2BatchNeuralRow) *inkling2BatchHybridRow {
	return &inkling2BatchHybridRow{
		hybrid: newInkling2HybridDrafter(prompt, nil),
		neural: neural,
	}
}

func (r *inkling2BatchHybridRow) Draft(history []int, pos, k int) []int {
	if props := r.hybrid.Draft(history, k); len(props) > 0 {
		return props
	}
	if r.neural == nil {
		return nil
	}
	if !r.neural.HasContext() {
		return []int{}
	}
	props, err := r.neural.Draft(history[len(history)-1], pos, k)
	if err != nil {
		return nil
	}
	return props
}

func (r *inkling2BatchHybridRow) Observe(fed []int, keep int) error {
	if r.neural != nil {
		r.neural.Observe(fed, keep)
	}
	return nil
}

func (r *inkling2BatchHybridRow) ObserveCost(int, time.Duration) {}

func (r *inkling2BatchHybridRow) NeedsVerifyTap() bool {
	return r.neural != nil
}

type inkling2BatchDFlash2Rings struct {
	d        *ink2DFlash2Draft
	rowKC    [][]ink2Ref
	rowVC    [][]ink2Ref
	hasCtx   []bool
	owned    []compute.Tensor
	posDev   ink2Ref
	rowBound []inkling2BatchNeuralRow
}

type inkling2BatchDFlash2Row struct {
	rings *inkling2BatchDFlash2Rings
	row   int
	width *inkling2DFlash2Width
}

func newInkling2BatchDFlash2Rings(b *inkling2Batch, dm *Inkling2DFlash2Model, posDev ink2Ref) (*inkling2BatchDFlash2Rings, error) {
	if dm == nil {
		return nil, nil
	}
	d, err := b.s.attachDFlash2(dm)
	if err != nil {
		return nil, err
	}
	b.s.draft = nil
	kvDim := d.cfg.KVHeads * d.cfg.HeadDim
	r := &inkling2BatchDFlash2Rings{
		d:      d,
		rowKC:  make([][]ink2Ref, b.capC),
		rowVC:  make([][]ink2Ref, b.capC),
		hasCtx: make([]bool, b.capC),
		posDev: posDev,
	}
	for row := 0; row < b.capC; row++ {
		r.rowKC[row] = make([]ink2Ref, len(d.layers))
		r.rowVC[row] = make([]ink2Ref, len(d.layers))
		if row == 0 {
			for l := range d.layers {
				r.rowKC[0][l] = d.layers[l].kc
				r.rowVC[0][l] = d.layers[l].vc
			}
			continue
		}
		for l := range d.layers {
			tk, err := b.allocTensor(inkling2DFlash2Ring * kvDim)
			if err != nil {
				r.release(b.s.be)
				return nil, err
			}
			r.owned = append(r.owned, tk)
			tv, err := b.allocTensor(inkling2DFlash2Ring * kvDim)
			if err != nil {
				r.release(b.s.be)
				return nil, err
			}
			r.owned = append(r.owned, tv)
			r.rowKC[row][l] = compute.Ink2At(tk, 0)
			r.rowVC[row][l] = compute.Ink2At(tv, 0)
		}
	}
	r.rowBound = make([]inkling2BatchNeuralRow, b.capC)
	for row := 0; row < b.capC; row++ {
		r.rowBound[row] = &inkling2BatchDFlash2Row{rings: r, row: row}
	}
	return r, nil
}

func (r *inkling2BatchDFlash2Rings) bindRow(row int) {
	for l := range r.d.layers {
		r.d.layers[l].kc = r.rowKC[row][l]
		r.d.layers[l].vc = r.rowVC[row][l]
	}
}

func (r *inkling2BatchDFlash2Rings) commitSegments(s *inkling2Resident, taps []ink2Ref, segs []ink2BatchVerifySeg) {
	d := r.d
	c := &d.cfg
	if len(taps) != len(c.DFlash.Taps) {
		s.fail(fmt.Errorf("inkling2 batch dflash2: %d target taps, want %d", len(taps), len(c.DFlash.Taps)))
		return
	}
	H, kvDim := c.Hidden, c.KVHeads*c.HeadDim
	fd := d.fused()
	sliceTaps := make([]ink2Ref, len(taps))
	for _, sg := range segs {
		if s.err != nil {
			return
		}
		r.bindRow(sg.row)
		s.fail(s.dev.Ink2Write(r.posDev, []float32{intBits(sg.pos0)}))
		for g0 := 0; g0 < sg.n && s.err == nil; g0 += inkling2DFlash2Rows {
			n := min(inkling2DFlash2Rows, sg.n-g0)
			for i, t := range taps {
				sliceTaps[i] = at(t, (sg.off+g0)*H)
			}
			d.run(d.dd.Ink2DFLinear(sliceTaps, d.fc, d.ch, n))
			d.run(s.dev.Ink2RMS(d.ch, d.hiddenNorm, d.chn, n, H, d.eps))
			for l := range d.layers {
				L := &d.layers[l]
				if fd != nil {
					d.run(fd.Ink2DFLinearMulti([]ink2Ref{d.chn}, []compute.Tensor{L.wk, L.wv}, []ink2Ref{d.ck, d.cv}, n))
				} else {
					d.run(d.dd.Ink2DFLinear([]ink2Ref{d.chn}, L.wk, d.ck, n))
					d.run(d.dd.Ink2DFLinear([]ink2Ref{d.chn}, L.wv, d.cv, n))
				}
				d.run(d.dd.Ink2DFQKRope(d.ck, L.kNorm, L.kc, r.posDev, n, c.KVHeads, c.HeadDim, inkling2DFlash2Ring, g0, true, d.eps, c.Rope.Theta))
				d.run(d.dd.Ink2DFRingStore(d.cv, L.vc, r.posDev, n, kvDim, inkling2DFlash2Ring, g0))
			}
		}
		r.hasCtx[sg.row] = true
	}
}

func (r *inkling2BatchDFlash2Rings) release(be compute.Backend) {
	if r == nil {
		return
	}
	for _, t := range r.owned {
		be.Free(t)
	}
	r.owned = nil
	if r.d != nil {
		r.d.close()
		r.d = nil
	}
}

func (row *inkling2BatchDFlash2Row) HasContext() bool { return row.rings.hasCtx[row.row] }

func (row *inkling2BatchDFlash2Row) ResetContext() {
	row.rings.hasCtx[row.row] = false
	row.width = nil
}

func (row *inkling2BatchDFlash2Row) Draft(anchor, pos, k int) ([]int, error) {
	d := row.rings.d
	limit := min(k, d.cfg.DFlash.Block-1)
	if limit < 1 {
		return []int{}, nil
	}
	if row.width == nil || row.width.max != limit {
		row.width = newInkling2DFlash2Width(limit)
	}
	n := row.width.choose()
	if n == 0 {
		return []int{}, nil
	}
	row.rings.bindRow(row.row)
	return d.propose(anchor, pos, n)
}

func (row *inkling2BatchDFlash2Row) Observe(fed []int, keep int) {
	if row.width == nil || len(fed) != row.width.pending+1 {
		return
	}
	if row.width.pending > 0 {
		row.width.observe(row.width.pending, keep-1)
	}
	row.width.pending = 0
}

type inkling2BatchDSparkRings struct {
	d        *ink2DeviceDraft
	rowKC    [][]ink2Ref
	rowVC    [][]ink2Ref
	rowKS    [][]ink2Ref
	rowVS    [][]ink2Ref
	rowFRNN  []ink2Ref
	hasCtx   []bool
	owned    []compute.Tensor
	posDev   ink2Ref
	rowBound []inkling2BatchNeuralRow
}

type inkling2BatchDSparkRow struct {
	rings *inkling2BatchDSparkRings
	row   int
}

func newInkling2BatchDSparkRings(b *inkling2Batch, dm *Inkling2DSparkModel, posDev ink2Ref) (*inkling2BatchDSparkRings, error) {
	if dm == nil {
		return nil, nil
	}
	d, err := b.s.attachDraft(dm)
	if err != nil {
		return nil, err
	}
	b.s.draft = nil
	hp := d.hp
	kvDim := hp.KVHeads * hp.HeadDim
	r := &inkling2BatchDSparkRings{
		d:       d,
		rowKC:   make([][]ink2Ref, b.capC),
		rowVC:   make([][]ink2Ref, b.capC),
		rowKS:   make([][]ink2Ref, b.capC),
		rowVS:   make([][]ink2Ref, b.capC),
		rowFRNN: make([]ink2Ref, b.capC),
		hasCtx:  make([]bool, b.capC),
		posDev:  posDev,
	}
	for row := 0; row < b.capC; row++ {
		r.rowKC[row] = make([]ink2Ref, len(d.layers))
		r.rowVC[row] = make([]ink2Ref, len(d.layers))
		r.rowKS[row] = make([]ink2Ref, len(d.layers))
		r.rowVS[row] = make([]ink2Ref, len(d.layers))
		if row == 0 {
			for l := range d.layers {
				r.rowKC[0][l] = d.layers[l].kc
				r.rowVC[0][l] = d.layers[l].vc
				r.rowKS[0][l] = d.layers[l].ks
				r.rowVS[0][l] = d.layers[l].vs
			}
			r.rowFRNN[0] = d.frnn
			continue
		}
		for l, L := range d.layers {
			if d.fp8KV {
				codeFloats := compute.Ink2FP8KVCodeFloats(L.cap, hp.KVHeads, hp.HeadDim)
				scaleFloats := compute.Ink2FP8KVScaleFloats(L.cap, hp.KVHeads)
				tk, err := b.allocTensor(codeFloats)
				if err != nil {
					r.release(b.s.be)
					return nil, err
				}
				r.owned = append(r.owned, tk)
				tv, err := b.allocTensor(codeFloats)
				if err != nil {
					r.release(b.s.be)
					return nil, err
				}
				r.owned = append(r.owned, tv)
				tks, err := b.allocTensor(scaleFloats)
				if err != nil {
					r.release(b.s.be)
					return nil, err
				}
				r.owned = append(r.owned, tks)
				tvs, err := b.allocTensor(scaleFloats)
				if err != nil {
					r.release(b.s.be)
					return nil, err
				}
				r.owned = append(r.owned, tvs)
				r.rowKC[row][l], r.rowVC[row][l] = compute.Ink2At(tk, 0), compute.Ink2At(tv, 0)
				r.rowKS[row][l], r.rowVS[row][l] = compute.Ink2At(tks, 0), compute.Ink2At(tvs, 0)
			} else {
				tk, err := b.allocTensor(L.cap * kvDim)
				if err != nil {
					r.release(b.s.be)
					return nil, err
				}
				r.owned = append(r.owned, tk)
				tv, err := b.allocTensor(L.cap * kvDim)
				if err != nil {
					r.release(b.s.be)
					return nil, err
				}
				r.owned = append(r.owned, tv)
				r.rowKC[row][l], r.rowVC[row][l] = compute.Ink2At(tk, 0), compute.Ink2At(tv, 0)
			}
		}
		if d.shortlist > 0 && d.frnnCap > 0 {
			tf, err := b.allocTensor(d.frnnCap * hp.Hidden)
			if err != nil {
				r.release(b.s.be)
				return nil, err
			}
			r.owned = append(r.owned, tf)
			r.rowFRNN[row] = compute.Ink2At(tf, 0)
		}
	}
	r.rowBound = make([]inkling2BatchNeuralRow, b.capC)
	for row := 0; row < b.capC; row++ {
		r.rowBound[row] = &inkling2BatchDSparkRow{rings: r, row: row}
	}
	return r, nil
}

func (r *inkling2BatchDSparkRings) bindRow(row int) {
	for l := range r.d.layers {
		r.d.layers[l].kc = r.rowKC[row][l]
		r.d.layers[l].vc = r.rowVC[row][l]
		r.d.layers[l].ks = r.rowKS[row][l]
		r.d.layers[l].vs = r.rowVS[row][l]
	}
	r.d.frnn = r.rowFRNN[row]
}

func (r *inkling2BatchDSparkRings) commitSegments(p *ink2Prefill, taps []ink2Ref, segs []ink2BatchVerifySeg) {
	d := r.d
	s, hp := d.s, d.hp
	if len(taps) != hp.Taps {
		s.fail(fmt.Errorf("inkling2 batch dspark: %d target taps, want %d", len(taps), hp.Taps))
		return
	}
	kvDim := hp.KVHeads * hp.HeadDim
	sliceTaps := make([]ink2Ref, len(taps))
	for _, sg := range segs {
		if s.err != nil {
			return
		}
		r.bindRow(sg.row)
		s.fail(s.dev.Ink2Write(r.posDev, []float32{intBits(sg.pos0)}))
		for i, t := range taps {
			sliceTaps[i] = at(t, sg.off*hp.Hidden)
		}
		p.scrOff = 0
		for l := range d.layers {
			L := &d.layers[l]
			ctx := p.tmp(sg.n * hp.Hidden)
			if s.err == nil {
				s.fail(d.dd.Ink2DFuse(sliceTaps, L.alpha, L.dfNorm, ctx, sg.n, hp.Hidden, hp.NormEps))
			}
			k, v := p.tmp(sg.n*kvDim), p.tmp(sg.n*kvDim)
			if s.err == nil {
				s.fail(p.pd.Ink2PMatMul(L.wkCtx.t, ctx, k, sg.n))
			}
			if s.err == nil {
				s.fail(p.pd.Ink2PMatMul(L.wvCtx.t, ctx, v, sg.n))
			}
			if s.err == nil {
				if d.fp8KV {
					s.fail(d.fp8dd.Ink2DQKFP8(k, L.kNormCtx, L.kc, L.ks, d.kvOverflow, r.posDev, sg.n, hp.KVHeads, hp.HeadDim, L.cap, true, hp.NormEps, hp.RopeTheta))
				} else {
					s.fail(d.dd.Ink2DQK(k, L.kNormCtx, L.kc, r.posDev, sg.n, hp.KVHeads, hp.HeadDim, L.cap, true, hp.NormEps, hp.RopeTheta))
				}
			}
			if s.err == nil {
				if d.fp8KV {
					s.fail(d.fp8dd.Ink2DRingStoreFP8(v, L.vc, L.vs, d.kvOverflow, r.posDev, sg.n, hp.KVHeads, hp.HeadDim, L.cap))
				} else {
					s.fail(d.dd.Ink2DRingStore(v, L.vc, r.posDev, sg.n, kvDim, L.cap))
				}
			}
		}
		if d.shortlist > 0 && s.err == nil {
			f := p.tmp(sg.n * hp.Hidden)
			s.fail(d.dd.Ink2DFuse(sliceTaps, d.mkAlpha, d.mkNorm, f, sg.n, hp.Hidden, hp.NormEps))
			if s.err == nil {
				s.fail(d.dd.Ink2DRingStore(f, d.frnn, r.posDev, sg.n, hp.Hidden, d.frnnCap))
			}
		}
		r.hasCtx[sg.row] = true
	}
}

func (r *inkling2BatchDSparkRings) release(be compute.Backend) {
	if r == nil {
		return
	}
	for _, t := range r.owned {
		be.Free(t)
	}
	r.owned = nil
	r.d = nil
}

func (row *inkling2BatchDSparkRow) HasContext() bool { return row.rings.hasCtx[row.row] }

func (row *inkling2BatchDSparkRow) ResetContext() { row.rings.hasCtx[row.row] = false }

func (row *inkling2BatchDSparkRow) Draft(anchor, pos, k int) ([]int, error) {
	row.rings.bindRow(row.row)
	return row.rings.d.propose(anchor, pos, k)
}

func (*inkling2BatchDSparkRow) Observe([]int, int) {}

type inkling2BatchSpec struct {
	b          *inkling2Batch
	vd         compute.Inkling2VerifyDevice
	depth      int
	capC       int
	maxSeg     int
	maxM       int
	channels   int
	logStride  int
	keepFloats int
	scrFloats  int

	verifyIn     ink2Ref
	verifyKeep   ink2Ref
	verifyScr    ink2Ref
	verifyLogits ink2Ref
	verifyIdx    ink2Ref
	posDev       ink2Ref
	convLog      []ink2Ref
	owned        []compute.Tensor

	dflash2     *inkling2BatchDFlash2Rings
	dspark      *inkling2BatchDSparkRings
	tapVisits   []int
	rowDrafters []inkling2BatchRowDrafter
	rowStarted  []time.Time
}

func (bt *Inkling2LoopCohorts) SetServeSpec(spec *Inkling2ServeSpec) {
	if bt == nil {
		return
	}
	bt.serveSpec = spec
	if bt.batchSpec != nil {
		bt.batchSpec.release()
		bt.batchSpec = nil
	}
}

func (bt *Inkling2LoopCohorts) BatchSpecStats() Inkling2SpecStats {
	if bt == nil {
		return Inkling2SpecStats{}
	}
	return bt.specStats
}

func inkling2BatchSpecHasNeural(serveSpec *Inkling2ServeSpec) bool {
	return serveSpec != nil && serveSpec.Active() && (serveSpec.dflash2 != nil || serveSpec.dspark != nil)
}

// Batch spec is opt-in: at C=2 it measured slower than no-spec and was not
// bit-exact against the C=1 oracle, so an unset env never enables it.
func inkling2BatchSpecDepthFrom(lookup func(string) (string, bool), serveSpec *Inkling2ServeSpec, hasCustomDrafter bool) int {
	if v, ok := inkling2Lookup(lookup, inkling2BatchSpecEnv); ok {
		s := strings.ToLower(strings.TrimSpace(v))
		switch s {
		case "0", "off", "false":
			return 0
		case "":
		case "1", "on", "true":
			if serveSpec != nil && serveSpec.Active() {
				return min(serveSpec.Depth(), inkling2SpecMaxDraft)
			}
			return 4
		default:
			if n, err := strconv.Atoi(s); err == nil && n >= 1 {
				return min(n, inkling2SpecMaxDraft)
			}
			return 0
		}
	}
	if serveSpec != nil && serveSpec.Active() && serveSpec.dspark != nil && inkling2SpecExplicit(lookup) && inkling2SpecDepthFrom(lookup) > 0 {
		return min(serveSpec.Depth(), inkling2SpecMaxDraft)
	}
	if hasCustomDrafter {
		return 4
	}
	return 0
}

func (bt *Inkling2LoopCohorts) ensureBatchSpec(b *inkling2Batch) (*inkling2BatchSpec, error) {
	depth := inkling2BatchSpecDepthFrom(bt.env(), bt.serveSpec, bt.batchSpecDrafter != nil)
	if depth <= 0 || b == nil || b.s == nil {
		return nil, nil
	}
	vd, ok := b.s.be.(compute.Inkling2VerifyDevice)
	if !ok {
		return nil, nil
	}
	if bt.batchSpec != nil && bt.batchSpec.b == b && bt.batchSpec.depth == depth && bt.batchSpec.capC == b.capC {
		return bt.batchSpec, nil
	}
	if bt.batchSpec != nil {
		bt.batchSpec.release()
		bt.batchSpec = nil
	}
	bs, err := newInkling2BatchSpec(b, vd, depth, bt.serveSpec)
	if err != nil {
		return nil, err
	}
	bt.batchSpec = bs
	return bs, nil
}

func newInkling2BatchSpec(b *inkling2Batch, vd compute.Inkling2VerifyDevice, depth int, serveSpec *Inkling2ServeSpec) (*inkling2BatchSpec, error) {
	s := b.s
	hp := s.hp
	maxSeg := depth + 1
	maxM := b.capC * maxSeg
	kvDim := hp.KVHeads * hp.HeadDim
	channels := 2*kvDim + 2*hp.Hidden
	logStride := channels * (hp.ConvKernel - 1 + maxSeg)
	keepF, scrF := s.prefillArenas(maxM)
	scrF += maxM*s.output.rows + 64
	if few := min(maxM, inkling2FewRowsLimit); few > 0 {
		scrF += inkling2BatchFewRowsScratch(hp, few)
	}
	bs := &inkling2BatchSpec{
		b:           b,
		vd:          vd,
		depth:       depth,
		capC:        b.capC,
		maxSeg:      maxSeg,
		maxM:        maxM,
		channels:    channels,
		logStride:   logStride,
		keepFloats:  keepF,
		scrFloats:   scrF,
		convLog:     make([]ink2Ref, len(b.hist)),
		rowDrafters: make([]inkling2BatchRowDrafter, b.capC),
		rowStarted:  make([]time.Time, b.capC),
	}
	alloc := func(n int) (ink2Ref, error) {
		t, err := b.allocTensor(n)
		if err != nil {
			return ink2Ref{}, err
		}
		bs.owned = append(bs.owned, t)
		return compute.Ink2At(t, 0), nil
	}
	var err error
	if bs.verifyIn, err = alloc(maxM * hp.Hidden); err != nil {
		bs.release()
		return nil, err
	}
	if bs.verifyKeep, err = alloc(keepF); err != nil {
		bs.release()
		return nil, err
	}
	if bs.verifyScr, err = alloc(scrF); err != nil {
		bs.release()
		return nil, err
	}
	if bs.verifyLogits, err = alloc(maxM * s.output.rows); err != nil {
		bs.release()
		return nil, err
	}
	if bs.verifyIdx, err = alloc(4 * maxM); err != nil {
		bs.release()
		return nil, err
	}
	if bs.posDev, err = alloc(4); err != nil {
		bs.release()
		return nil, err
	}
	for slot := range bs.convLog {
		if bs.convLog[slot], err = alloc(b.capC * logStride); err != nil {
			bs.release()
			return nil, err
		}
	}
	if serveSpec != nil && serveSpec.Active() {
		switch serveSpec.DraftKind() {
		case inkling2DraftDFlash:
			if serveSpec.dflash2 != nil {
				if rings, rerr := newInkling2BatchDFlash2Rings(b, serveSpec.dflash2, bs.posDev); rerr == nil && rings != nil {
					bs.dflash2 = rings
					bs.tapVisits = rings.d.tapVisits()
				}
			}
		case inkling2DraftDSpark:
			if serveSpec.dspark != nil {
				if rings, rerr := newInkling2BatchDSparkRings(b, serveSpec.dspark, bs.posDev); rerr == nil && rings != nil {
					bs.dspark = rings
					bs.tapVisits = rings.d.tapVisits()
				}
			}
		}
	}
	return bs, nil
}

func (bs *inkling2BatchSpec) release() {
	if bs == nil {
		return
	}
	be := bs.b.s.be
	if bs.dflash2 != nil {
		bs.dflash2.release(be)
		bs.dflash2 = nil
	}
	if bs.dspark != nil {
		bs.dspark.release(be)
		bs.dspark = nil
	}
	for _, t := range bs.owned {
		be.Free(t)
	}
	bs.owned = nil
	bs.convLog = nil
	inkling2TrimIdle(be)
}

func (bs *inkling2BatchSpec) drafterFor(bt *Inkling2LoopCohorts, row int, lane *inkling2BatchLane) inkling2BatchRowDrafter {
	if bs.rowDrafters[row] != nil && bs.rowStarted[row].Equal(lane.started) {
		return bs.rowDrafters[row]
	}
	bs.rowStarted[row] = lane.started
	if bt.batchSpecDrafter != nil {
		bs.rowDrafters[row] = bt.batchSpecDrafter(row, lane.req.Prompt)
		return bs.rowDrafters[row]
	}
	if bs.dflash2 != nil {
		nr := bs.dflash2.rowBound[row]
		nr.ResetContext()
		bs.rowDrafters[row] = newInkling2BatchHybridRow(lane.req.Prompt, nr)
		return bs.rowDrafters[row]
	}
	if bs.dspark != nil {
		nr := bs.dspark.rowBound[row]
		nr.ResetContext()
		bs.rowDrafters[row] = newInkling2BatchHybridRow(lane.req.Prompt, nr)
		return bs.rowDrafters[row]
	}
	bs.rowDrafters[row] = newInkling2BatchLookupRow(lane.req.Prompt)
	return bs.rowDrafters[row]
}

func (bt *Inkling2LoopCohorts) tryBatchSpecStep(b *inkling2Batch, lanes []inkling2BatchLane) (bool, error) {
	bs, err := bt.ensureBatchSpec(b)
	if err != nil || bs == nil {
		return false, err
	}
	activeRows := make([]int, 0, len(lanes))
	for i := range lanes {
		lane := &lanes[i]
		if lane.done {
			continue
		}
		if b.pos[i] < len(lane.req.Prompt) || lane.turn.Generated == 0 {
			return false, nil
		}
		activeRows = append(activeRows, i)
	}
	if len(activeRows) == 0 {
		return false, nil
	}

	segs := make([]ink2BatchVerifySeg, 0, len(activeRows))
	drafters := make([]inkling2BatchRowDrafter, len(activeRows))
	off := 0
	anyDraft := false
	needsTap := false
	draftStart := time.Now()
	for idx, row := range activeRows {
		lane := &lanes[row]
		d := bs.drafterFor(bt, row, lane)
		drafters[idx] = d
		remBudget := lane.req.MaxTokens - lane.turn.Generated - 1
		remCtx := b.ctx - b.pos[row] - 1
		maxK := min(bs.depth, remBudget, remCtx)
		var props []int
		if maxK > 0 {
			props = d.Draft(lane.gen, b.pos[row], maxK)
			if len(props) > maxK {
				props = props[:maxK]
			}
		}
		if len(props) > 0 {
			anyDraft = true
		}
		if d.NeedsVerifyTap() {
			needsTap = true
		}
		fed := make([]int, 1+len(props))
		fed[0] = lane.last
		copy(fed[1:], props)
		segs = append(segs, ink2BatchVerifySeg{
			row:  row,
			pos0: b.pos[row],
			off:  off,
			n:    len(fed),
			fed:  fed,
		})
		off += len(fed)
	}
	bt.specStats.Draft += time.Since(draftStart)

	if !anyDraft && !needsTap {
		bt.specStats.PlainSteps++
		return false, nil
	}

	t0 := time.Now()
	preds, err := bs.verifyForward(segs, off, bt.env())
	if err != nil {
		return false, err
	}
	took := time.Since(t0)
	bt.specStats.Verify += took
	bt.specStats.Verifies++

	now := time.Now()
	kn := b.s.hp.ConvKernel
	past := kn - 1
	for idx, sg := range segs {
		lane := &lanes[sg.row]
		rowPreds := preds[sg.off : sg.off+sg.n]
		draft := sg.fed[1:]
		accepted := 0
		for accepted < len(draft) && draft[accepted] == rowPreds[accepted] {
			accepted++
		}
		committed := 0
		emittedAccepted := 0
		for j := 0; j < accepted; j++ {
			committed++
			lane.accept(draft[j], now)
			if !lane.done {
				emittedAccepted++
			} else {
				if lane.result.Err == nil && !lane.turn.Stopped {
					emittedAccepted++
				}
				break
			}
		}
		if !lane.done {
			committed++
			lane.accept(rowPreds[accepted], now)
		}
		if committed < sg.n {
			for slot := range b.hist {
				if err := bs.vd.Ink2PConvCommit(
					at(b.hist[slot], sg.row*b.histStride),
					at(bs.convLog[slot], sg.row*bs.logStride),
					bs.channels, past, past+sg.n, committed,
				); err != nil {
					return false, err
				}
			}
		}
		b.pos[sg.row] += committed
		bt.specStats.Drafted += len(draft)
		bt.specStats.Accepted += emittedAccepted
		if err := drafters[idx].Observe(sg.fed, committed); err != nil {
			return false, err
		}
		drafters[idx].ObserveCost(sg.n, took)
	}
	if r, ok := b.s.be.(interface{ Recycle() }); ok {
		r.Recycle()
	}
	return true, nil
}

func (bs *inkling2BatchSpec) verifyForward(segs []ink2BatchVerifySeg, M int, lookup func(string) (string, bool)) ([]int, error) {
	b := bs.b
	s := b.s
	hp := s.hp
	h := hp.Hidden
	rows := make([]float32, M*h)
	for _, sg := range segs {
		for j, tok := range sg.fed {
			s.w.TokEmbd.Row(tok, rows[(sg.off+j)*h:(sg.off+j+1)*h])
		}
	}
	s.fail(s.dev.Ink2Write(bs.verifyIn, rows))
	if s.err != nil {
		return nil, s.err
	}

	fewRows := M <= inkling2FewRowsLimit && inkling2BatchFewRows(s.be, M, lookup) != nil
	p := &ink2Prefill{
		s:          s,
		pd:         b.p.pd,
		vd:         bs.vd,
		rows:       b.p.rows,
		T:          M,
		keep:       bs.verifyKeep,
		scr:        bs.verifyScr,
		keepFloats: bs.keepFloats,
		scrFloats:  bs.scrFloats,
		grouped:    inkling2BatchGrouped(M, lookup),
		fewRows:    fewRows,
		in:         bs.verifyIn,
	}
	if b.kvMode == Inkling2KVNVFP4 {
		p.nvfp4, _ = s.be.(compute.Inkling2NVFP4KVDevice)
	} else if b.kvMode == Inkling2KVFP8 {
		p.fp8, _ = s.be.(compute.Inkling2FP8KVDevice)
	}

	cur := p.hold(M * h)
	p.rmsInto(bs.verifyIn, s.tokNorm, cur, h, hp.NormEps)

	var taps []ink2Ref
	nv := 0
	visit := func() {
		p.scrOff = 0
		clear(p.q8)
		clear(p.q8MMQ)
		if len(bs.tapVisits) > 0 {
			for _, v := range bs.tapVisits {
				if v == nv {
					taps = append(taps, cur)
				}
			}
		}
		nv++
	}

	var blocks []ink2Ref
	for il := 0; il < hp.CoreStart; il++ {
		visit()
		cur = bs.layer(p, segs, il, il, cur, &blocks, nil, nil)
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
				cur = bs.layer(p, segs, ip, ip, cur, &blocks, nil, nil)
				continue
			}
			slot := hp.Layers + (pass-1)*core + (ip - hp.CoreStart)
			c := &s.ctrls[ip-hp.CoreStart]
			msgs := p.mix(with(bank, bankOut), c.msgQ, 4)
			cur = bs.layer(p, segs, slot, ip, cur, &blocks, msgs, c)
		}
	}
	for il := hp.CoreEnd; il < hp.Layers; il++ {
		visit()
		cur = bs.layer(p, segs, il, il, cur, &blocks, nil, nil)
	}

	p.scrOff = 0
	clear(p.q8)
	clear(p.q8MMQ)
	xn := p.mixNorm(with(blocks, cur), s.outResQ, 1, []ink2Ref{s.outNorm})[0]
	if bs.dflash2 != nil {
		bs.dflash2.commitSegments(s, append(taps, xn), segs)
	} else if bs.dspark != nil {
		bs.dspark.commitSegments(p, append(taps, xn), segs)
	}

	if s.err == nil {
		var ok bool
		var err error
		if M <= inkling2FewRowsLimit {
			ok, err = bs.vd.Ink2VRows(s.output.t, xn, bs.verifyLogits, M)
		}
		if err == nil && !ok {
			err = p.pd.Ink2PMatMul(s.output.t, xn, bs.verifyLogits, M)
		}
		p.fail(err)
	}
	if s.err == nil {
		if b.seq != nil {
			p.fail(b.seq.Ink2BSoftcapArgmax(bs.verifyLogits, hp.VocabUnpadded, s.output.rows, hp.FinalLogitSoftcap, bs.verifyIdx, M))
		} else {
			for t := 0; t < M && s.err == nil; t++ {
				p.fail(s.dev.Ink2SoftcapArgmax(at(bs.verifyLogits, t*s.output.rows), hp.VocabUnpadded, hp.FinalLogitSoftcap, at(bs.verifyIdx, 4*t)))
			}
		}
	}
	if s.err != nil {
		return nil, s.err
	}
	got, err := s.dev.Ink2ReadInts(bs.verifyIdx, 4*M)
	if err != nil {
		return nil, err
	}
	out := make([]int, M)
	for t := range out {
		out[t] = int(got[4*t])
	}
	return out, nil
}

func (bs *inkling2BatchSpec) convSegs(p *ink2Prefill, segs []ink2BatchVerifySeg, slot int, x, weight, dyn, resid, out ink2Ref, n, heads, offset int, norm float32) {
	b := bs.b
	kn := b.s.hp.ConvKernel
	for _, sg := range segs {
		if p.s.err != nil {
			return
		}
		L := kn - 1 + sg.n
		hist := at(b.hist[slot], sg.row*b.histStride+offset*(kn-1))
		logRef := at(bs.convLog[slot], sg.row*bs.logStride+offset*L)
		p.fail(bs.vd.Ink2PConvLog(
			at(x, sg.off*n), weight, inkling2SeqRow(dyn, heads*kn, sg.off),
			hist, logRef, at(out, sg.off*n), inkling2SeqRow(resid, n, sg.off),
			n, heads, kn, norm, sg.n,
		))
	}
}

func (bs *inkling2BatchSpec) attendSeg(p *ink2Prefill, segs []ink2BatchVerifySeg, slot int, l *ink2Layer, q, rel, k, v, sinks, attn ink2Ref,
	ap compute.Ink2AttnParams, extent, window int) {
	pSegs := make([]ink2PrefillSeg, len(segs))
	for i, sg := range segs {
		pSegs[i] = ink2PrefillSeg{row: sg.row, pos0: sg.pos0, off: sg.off, n: sg.n}
	}
	(&ink2PrefillRows{b: bs.b, segs: pSegs}).attend(p, slot, l, q, rel, k, v, sinks, attn, ap, extent, window)
}

func (bs *inkling2BatchSpec) layer(p *ink2Prefill, segs []ink2BatchVerifySeg, slot, ip int, cur ink2Ref, blocks *[]ink2Ref, msgs []ink2Ref, c *ink2Ctrl) ink2Ref {
	s := p.s
	hp := s.hp
	l := &s.layers[ip]
	local := hp.LocalLayer[ip]
	h := hp.Hidden
	kvDim := hp.KVHeads * hp.HeadDim
	kn := hp.ConvKernel
	inpSA := cur

	in := [3]ink2Ref{cur, cur, cur}
	normed := false
	if l.resQRows > 0 {
		var norms []ink2Ref
		if msgs == nil {
			normed = true
			norms = []ink2Ref{l.qNorm, l.kNorm, l.vNorm}
			if local {
				norms = []ink2Ref{l.attnNorm}
			}
		}
		if local {
			m := p.mixNorm(with(*blocks, cur), l.resQ, 1, norms)
			in = [3]ink2Ref{m[0], m[0], m[0]}
		} else {
			m := p.mixNorm(with(*blocks, cur), l.resQ, 3, norms)
			in = [3]ink2Ref{m[0], m[1], m[2]}
		}
	}
	if msgs != nil {
		if p.fewRows {
			o := p.controls(in[:], msgs[:3], c)
			in = [3]ink2Ref{o[0], o[1], o[2]}
		} else if o, ok := p.controlBatch(in[:], msgs[:3], c); ok {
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
		o := p.rmsRows(in[0], l.attnNorm, 3*p.T, h, hp.NormEps)
		in = [3]ink2Ref{o, at(o, p.T*h), at(o, 2*p.T*h)}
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

	fm := []ink2Mat{l.wq, l.wk, l.wv, l.rel, l.sink, l.gate}
	fx := []ink2Ref{in[0], in[1], in[2], in[0], in[0], in[0]}
	if !local {
		fm = append(fm, l.kconv, l.vconv)
		fx = append(fx, in[1], in[2])
	}
	fy := p.mmMany(fm, fx)
	q, r, sinks, gate := fy[0], fy[3], fy[4], fy[5]
	var kDyn, vDyn ink2Ref
	if !local {
		kDyn, vDyn = fy[6], fy[7]
	}

	k, v := p.tmp(p.T*kvDim), p.tmp(p.T*kvDim)
	bs.convSegs(p, segs, slot, fy[1], l.kconvW, kDyn, ink2Ref{}, k, kvDim, hp.KVHeads, 0, inkling2ConvNorm(kn, kDyn))
	bs.convSegs(p, segs, slot, fy[2], l.vconvW, vDyn, ink2Ref{}, v, kvDim, hp.KVHeads, kvDim, inkling2ConvNorm(kn, vDyn))

	ap := compute.Ink2AttnParams{
		Heads: hp.Heads, KVHeads: hp.KVHeads, HeadDim: hp.HeadDim, RelLen: hp.RelLength,
		QKClip: hp.QKClip, RelClip: hp.RelClip, Eps: hp.NormEps, Global: !local,
		Alpha: hp.LogScaleAlpha, Floor: hp.LogScaleFloor, Scale: float32(1 / math.Sqrt(float64(hp.HeadDim))),
	}
	extent, window := hp.RelExtent, 0
	if local {
		extent, window = hp.SlidingWindow, hp.SlidingWindow
	}
	attn := p.tmp(p.T * hp.Heads * hp.HeadDim)
	bs.attendSeg(p, segs, slot, l, q, r, k, v, sinks, attn, ap, extent, window)

	o := p.mmGated(l.wo, attn, gate, hp.Heads*hp.HeadDim)
	ffnInp := p.tmp(p.T * h)
	if ip%hp.AttnResBlock == 0 {
		*blocks = append(*blocks, inpSA)
		bs.convSegs(p, segs, slot, o, l.attnPostConv, ink2Ref{}, ink2Ref{}, ffnInp, h, 1, 2*kvDim, inkling2ConvNorm(kn, ink2Ref{}))
	} else {
		bs.convSegs(p, segs, slot, o, l.attnPostConv, ink2Ref{}, inpSA, ffnInp, h, 1, 2*kvDim, inkling2ConvNorm(kn, ink2Ref{}))
	}

	var x ink2Ref
	if msgs != nil {
		x = p.mix(with(*blocks, ffnInp), l.ffnResQ, 1)[0]
		if p.fewRows {
			x = p.controlsAt([]ink2Ref{x}, msgs[3:4], c, 3)[0]
		} else {
			x = p.control(x, msgs[3], c, 3)
		}
		x = p.rms(x, l.ffnNorm, h, hp.NormEps)
	} else {
		x = p.mixNorm(with(*blocks, ffnInp), l.ffnResQ, 1, []ink2Ref{l.ffnNorm})[0]
	}
	down, wts := p.moeRows(l, x)
	comb := p.tmp(p.T * h)
	if s.err == nil {
		p.fail(p.pd.Ink2PCombine(down, wts, comb, hp.ExpertsUsed, h, p.T))
	}
	out := p.hold(p.T * h)
	bs.convSegs(p, segs, slot, comb, l.ffnPostConv, ink2Ref{}, ffnInp, out, h, 1, 2*kvDim+h, inkling2ConvNorm(kn, ink2Ref{}))
	return out
}
