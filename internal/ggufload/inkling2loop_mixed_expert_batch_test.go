package ggufload

import (
	"math"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type mixedExpertFakeDev struct {
	*fakeInk2Cohort
	weights       map[compute.Buffer][]float32
	viewExpertID  map[compute.Buffer]int
	indexedCalls  map[compute.Dtype]int
	groupedCalls  map[compute.Dtype]int
	sortedCalls   map[compute.Dtype]int
	matVecOrder   []int
	scaleCalls    int
	idsReadCount  int
	rejectGrouped map[compute.Dtype]bool
}

func newMixedExpertFakeDev() *mixedExpertFakeDev {
	return &mixedExpertFakeDev{
		fakeInk2Cohort: newFakeInk2Cohort(),
		weights:        map[compute.Buffer][]float32{},
		viewExpertID:   map[compute.Buffer]int{},
		indexedCalls:   map[compute.Dtype]int{},
		groupedCalls:   map[compute.Dtype]int{},
		sortedCalls:    map[compute.Dtype]int{},
		rejectGrouped:  map[compute.Dtype]bool{},
	}
}

func (d *mixedExpertFakeDev) Ink2ReadInts(src compute.Ink2Ref, n int) ([]int32, error) {
	d.idsReadCount++
	raw := d.rows(src)[:n]
	out := make([]int32, n)
	for i, v := range raw {
		out[i] = int32(math.Float32bits(v))
	}
	return out, nil
}

func (d *mixedExpertFakeDev) Ink2MatVec(w compute.Tensor, x, y compute.Ink2Ref) error {
	if eid, ok := d.viewExpertID[w.Buf()]; ok {
		d.matVecOrder = append(d.matVecOrder, eid)
	}
	rows, cols := w.Shape[0], w.Shape[1]
	wv := d.weights[w.Buf()]
	xv := d.rows(x)[:cols]
	yv := d.rows(y)[:rows]
	for r := 0; r < rows; r++ {
		var sum float64
		for c := 0; c < cols; c++ {
			sum += float64(wv[r*cols+c]) * float64(xv[c])
		}
		yv[r] = float32(sum)
	}
	return nil
}

func (d *mixedExpertFakeDev) Ink2ExpertScale(y, ids, scale compute.Ink2Ref, k, rows int) error {
	d.scaleCalls++
	yv := d.rows(y)
	idBits := d.rows(ids)
	sv := d.rows(scale)
	for p := 0; p < k; p++ {
		eid := int(int32(math.Float32bits(idBits[p])))
		sc := sv[eid]
		for r := 0; r < rows; r++ {
			yv[p*rows+r] *= sc
		}
	}
	return nil
}

func (d *mixedExpertFakeDev) Ink2ExpertMatVec(stack compute.Tensor, expertRows int, ids, x compute.Ink2Ref, xStride int, y compute.Ink2Ref, k int, scale compute.Ink2Ref, _ *compute.Ink2Situ) (bool, error) {
	if !inkling2IndexedExpert(stack.Dtype) {
		return false, nil
	}
	d.indexedCalls[stack.Dtype]++
	d.runStackDot(stack, expertRows, ids, x, 1, xStride, y, k, scale)
	return true, nil
}

func (d *mixedExpertFakeDev) Ink2PExpertGrouped(stack compute.Tensor, expertRows, _ int, ids, x compute.Ink2Ref, xDiv, xStride int, y compute.Ink2Ref, npairs int, scale, _ compute.Ink2Ref, _ bool) (bool, error) {
	if !inkling2IndexedExpert(stack.Dtype) || d.rejectGrouped[stack.Dtype] {
		return false, nil
	}
	d.groupedCalls[stack.Dtype]++
	d.runStackDot(stack, expertRows, ids, x, xDiv, xStride, y, npairs, scale)
	return true, nil
}

func (d *mixedExpertFakeDev) Ink2PExpertSorted(stack compute.Tensor, expertRows, _ int, ids, x compute.Ink2Ref, xDiv, xStride int, y compute.Ink2Ref, npairs int, scale, _, _, _, _ compute.Ink2Ref) (bool, error) {
	if !inkling2IndexedExpert(stack.Dtype) {
		return false, nil
	}
	d.sortedCalls[stack.Dtype]++
	d.runStackDot(stack, expertRows, ids, x, xDiv, xStride, y, npairs, scale)
	return true, nil
}

func (d *mixedExpertFakeDev) runStackDot(stack compute.Tensor, expertRows int, ids, x compute.Ink2Ref, xDiv, xStride int, y compute.Ink2Ref, npairs int, scale compute.Ink2Ref) {
	cols := stack.Shape[1]
	wv := d.weights[stack.Buf()]
	idBits := d.rows(ids)
	yv := d.rows(y)
	var sv []float32
	if scale.T.Buf() != nil {
		sv = d.rows(scale)
	}
	for p := 0; p < npairs; p++ {
		eid := int(int32(math.Float32bits(idBits[p])))
		xv := d.rows(x)[(p/xDiv)*xStride:]
		sc := float32(1)
		if sv != nil {
			sc = sv[eid]
		}
		for r := 0; r < expertRows; r++ {
			var sum float64
			base := (eid*expertRows + r) * cols
			for c := 0; c < cols; c++ {
				sum += float64(wv[base+c]) * float64(xv[c])
			}
			yv[p*expertRows+r] = float32(sum) * sc
		}
	}
}

func (d *mixedExpertFakeDev) makeExpertSet(dt compute.Dtype, nexp, rows, cols int, withViews bool) (ink2Experts, []float32) {
	data := make([]float32, nexp*rows*cols)
	for i := range data {
		data[i] = float32(((i*17+3)%19)-9) * 0.125
	}
	stack := compute.NewF32(d, []int{nexp * rows, cols}, data)
	stack.Dtype = dt
	d.weights[stack.Buf()] = data
	var views []compute.Tensor
	if withViews {
		views = make([]compute.Tensor, nexp)
		for e := 0; e < nexp; e++ {
			slice := append([]float32(nil), data[e*rows*cols:(e+1)*rows*cols]...)
			vt := compute.NewF32(d, []int{rows, cols}, slice)
			vt.Dtype = dt
			d.weights[vt.Buf()] = slice
			d.viewExpertID[vt.Buf()] = e
			views[e] = vt
		}
	}
	return ink2Experts{stack: stack, views: views, rows: rows, padK: cols}, data
}

func (d *mixedExpertFakeDev) allocFloats(t *testing.T, vals []float32) compute.Ink2Ref {
	t.Helper()
	ten, err := d.Ink2Alloc(len(vals))
	if err != nil {
		t.Fatal(err)
	}
	ref := compute.Ink2At(ten, 0)
	if err := d.Ink2Write(ref, vals); err != nil {
		t.Fatal(err)
	}
	return ref
}

func encodeExpertIDs(ids []int32) []float32 {
	out := make([]float32, len(ids))
	for i, id := range ids {
		out[i] = math.Float32frombits(uint32(id))
	}
	return out
}

func TestInkling2MixedExpertBatchGroupedAndHostRouted(t *testing.T) {
	dev := newMixedExpertFakeDev()
	const (
		nexp = 4
		rows = 3
		cols = 4
		k    = 2
		B    = 4
	)
	npairs := B * k
	routeIDs := []int32{2, 0, 3, 2, 0, 1, 2, 3}
	idsRef := dev.allocFloats(t, encodeExpertIDs(routeIDs))
	xVals := make([]float32, B*cols)
	for i := range xVals {
		xVals[i] = float32(i+1) * 0.25
	}
	xRef := dev.allocFloats(t, xVals)
	scaleVals := []float32{0.5, 1.25, 0.75, 1.5}
	scaleRef := dev.allocFloats(t, scaleVals)

	q4Exp, q4W := dev.makeExpertSet(compute.Q4_K, nexp, rows, cols, true)
	q4Exp.scale = scaleRef
	q5Exp, _ := dev.makeExpertSet(compute.Q5_K, nexp, rows, cols, true)
	q6Exp, _ := dev.makeExpertSet(compute.Q6_K, nexp, rows, cols, true)
	q8Exp, _ := dev.makeExpertSet(compute.Q8_0, nexp, rows, cols, true)
	f32Exp, f32W := dev.makeExpertSet(compute.F32, nexp, rows, cols, true)
	f32Exp.scale = scaleRef

	scrTen, err := dev.Ink2Alloc(1 << 16)
	if err != nil {
		t.Fatal(err)
	}
	s := &inkling2Resident{be: dev, dev: dev, hp: model.Inkling2LoopHParams{ExpertsUsed: k}}
	p := &ink2Prefill{s: s, pd: dev, T: B, grouped: true, scr: compute.Ink2At(scrTen, 0), scrFloats: 1 << 16}

	beforeHost := hostFallbackStageCount(routedExpertHostFallbackStage)

	yQ4 := dev.allocFloats(t, make([]float32, npairs*rows))
	var bkt ink2Bucket
	p.experts(&q4Exp, idsRef, xRef, k, cols, yQ4, rows, &bkt)
	if s.err != nil {
		t.Fatalf("Q4_K grouped failed: %v", s.err)
	}
	for _, ex := range []*ink2Experts{&q5Exp, &q6Exp, &q8Exp} {
		yTmp := dev.allocFloats(t, make([]float32, npairs*rows))
		p.experts(ex, idsRef, xRef, k, cols, yTmp, rows, &bkt)
		if s.err != nil {
			t.Fatalf("%s grouped failed: %v", ex.stack.Dtype, s.err)
		}
	}

	yF32 := dev.allocFloats(t, make([]float32, npairs*rows))
	p.experts(&f32Exp, idsRef, xRef, k, cols, yF32, rows, &bkt)
	if s.err != nil {
		t.Fatalf("F32 host-routed batch fallback failed: %v", s.err)
	}

	if dev.groupedCalls[compute.Q4_K] != 1 || dev.groupedCalls[compute.Q5_K] != 1 ||
		dev.groupedCalls[compute.Q6_K] != 1 || dev.groupedCalls[compute.Q8_0] != 1 {
		t.Fatalf("indexed dtypes did not stay on grouped kernel: %+v", dev.groupedCalls)
	}
	if dev.idsReadCount != 1 {
		t.Fatalf("ids readback count = %d, want 1 (only the F32 tensor)", dev.idsReadCount)
	}
	if got := hostFallbackStageCount(routedExpertHostFallbackStage) - beforeHost; got != 1 {
		t.Fatalf("host-routed fallback count delta = %d, want 1", got)
	}
	if dev.scaleCalls != 1 {
		t.Fatalf("scale calls = %d, want 1", dev.scaleCalls)
	}
	if len(dev.matVecOrder) != npairs {
		t.Fatalf("matvec calls = %d, want %d", len(dev.matVecOrder), npairs)
	}
	for i := 1; i < len(dev.matVecOrder); i++ {
		if dev.matVecOrder[i] < dev.matVecOrder[i-1] {
			t.Fatalf("host-routed matvec order not grouped by expert id: %v", dev.matVecOrder)
		}
	}

	checkRef := func(name string, ref compute.Ink2Ref, w []float32) {
		t.Helper()
		got, err := dev.Ink2Read(ref, npairs*rows)
		if err != nil {
			t.Fatal(err)
		}
		for pair := 0; pair < npairs; pair++ {
			eid := int(routeIDs[pair])
			tok := pair / k
			for r := 0; r < rows; r++ {
				var sum float64
				for c := 0; c < cols; c++ {
					sum += float64(w[(eid*rows+r)*cols+c]) * float64(xVals[tok*cols+c])
				}
				want := float32(sum) * scaleVals[eid]
				if diff := math.Abs(float64(got[pair*rows+r] - want)); diff > 1e-5 {
					t.Fatalf("%s pair=%d row=%d: got %v want %v", name, pair, r, got[pair*rows+r], want)
				}
			}
		}
	}
	checkRef("Q4_K", yQ4, q4W)
	checkRef("F32", yF32, f32W)

	dev.matVecOrder = nil
	xPairVals := make([]float32, npairs*cols)
	for i := range xPairVals {
		xPairVals[i] = float32(i+1) * 0.1
	}
	xPairRef := dev.allocFloats(t, xPairVals)
	yPairF32 := dev.allocFloats(t, make([]float32, npairs*rows))
	p.pairExperts(&f32Exp, idsRef, xPairRef, cols, yPairF32, rows, npairs, false)
	if s.err != nil {
		t.Fatalf("pairExperts F32 fallback failed: %v", s.err)
	}
	gotPair, err := dev.Ink2Read(yPairF32, npairs*rows)
	if err != nil {
		t.Fatal(err)
	}
	for pair := 0; pair < npairs; pair++ {
		eid := int(routeIDs[pair])
		for r := 0; r < rows; r++ {
			var sum float64
			for c := 0; c < cols; c++ {
				sum += float64(f32W[(eid*rows+r)*cols+c]) * float64(xPairVals[pair*cols+c])
			}
			want := float32(sum) * scaleVals[eid]
			if diff := math.Abs(float64(gotPair[pair*rows+r] - want)); diff > 1e-5 {
				t.Fatalf("pairExperts F32 pair=%d row=%d: got %v want %v", pair, r, gotPair[pair*rows+r], want)
			}
		}
	}
}

func TestInkling2HostRoutedExpertsBoundsAndNoViewsRefusal(t *testing.T) {
	dev := newMixedExpertFakeDev()
	const (
		nexp = 2
		rows = 2
		cols = 4
	)
	f32Exp, _ := dev.makeExpertSet(compute.F32, nexp, rows, cols, true)
	badIDs := dev.allocFloats(t, encodeExpertIDs([]int32{0, 5}))
	xRef := dev.allocFloats(t, make([]float32, 2*cols))
	yRef := dev.allocFloats(t, make([]float32, 2*rows))
	scrTen, err := dev.Ink2Alloc(1024)
	if err != nil {
		t.Fatal(err)
	}
	s := &inkling2Resident{be: dev, dev: dev, hp: model.Inkling2LoopHParams{ExpertsUsed: 2}}
	p := &ink2Prefill{s: s, pd: dev, T: 1, grouped: true, scr: compute.Ink2At(scrTen, 0), scrFloats: 1024}
	var bkt ink2Bucket
	p.experts(&f32Exp, badIDs, xRef, 2, cols, yRef, rows, &bkt)
	if s.err == nil || !strings.Contains(s.err.Error(), "out of range") {
		t.Fatalf("out-of-range id err = %v, want out of range error", s.err)
	}

	noViewsExp, _ := dev.makeExpertSet(compute.F32, nexp, rows, cols, false)
	s2 := &inkling2Resident{be: dev, dev: dev, hp: model.Inkling2LoopHParams{ExpertsUsed: 2}}
	p2 := &ink2Prefill{s: s2, pd: dev, T: 1, grouped: true, scr: compute.Ink2At(scrTen, 0), scrFloats: 1024}
	var bkt2 ink2Bucket
	p2.experts(&noViewsExp, badIDs, xRef, 2, cols, yRef, rows, &bkt2)
	if s2.err == nil || !strings.Contains(s2.err.Error(), "has no indexed kernel") {
		t.Fatalf("unviewed F32 err = %v, want indexed kernel error", s2.err)
	}
}

type fakeMixedEmbed struct{ hidden int }

func (e fakeMixedEmbed) Row(_ int, dst []float32) { clear(dst[:e.hidden]) }

func TestInkling2BatchResidentAllowsMixedExpertDtypesAndGuardsGraph(t *testing.T) {
	makeModel := func(guType, dnType compute.Dtype, withViews bool) (*Inkling2LoopModel, *mixedExpertFakeDev) {
		dev := newMixedExpertFakeDev()
		const (
			hidden = 4
			heads  = 1
			kvH    = 1
			hd     = 4
			nexp   = 2
			ew     = 2
		)
		denseMat := func(r, c int) model.Inkling2LoopMatrix {
			return &model.Inkling2LoopDenseMatrix{R: r, C: c, Data: make([]float32, r*c)}
		}
		gu, _ := dev.makeExpertSet(guType, nexp, 2*ew, hidden, withViews)
		dn, _ := dev.makeExpertSet(dnType, nexp, hidden, ew, withViews)
		hp := model.Inkling2LoopHParams{
			Hidden: hidden, Layers: 1, CoreStart: 0, CoreEnd: 1, Passes: 1,
			Heads: heads, KVHeads: kvH, HeadDim: hd,
			SlidingWindow: 4, ConvKernel: 2, AttnResBlock: 1,
			Experts: nexp, ExpertsUsed: 1, ExpertWidth: ew,
			LocalLayer: []bool{false},
		}
		w := &model.Inkling2LoopWeights{
			TokEmbd:        fakeMixedEmbed{hidden: hidden},
			TokNorm:        make([]float32, hidden),
			OutputNorm:     make([]float32, hidden),
			OutputResQuery: make([]float32, hidden),
			Output:         denseMat(4, hidden),
			Layers: []model.Inkling2LoopLayerWeights{{
				QInpNorm: make([]float32, hidden), KInpNorm: make([]float32, hidden), VInpNorm: make([]float32, hidden),
				Wq: denseMat(heads*hd, hidden), Wk: denseMat(kvH*hd, hidden), Wv: denseMat(kvH*hd, hidden),
				Wo: denseMat(hidden, heads*hd), Gate: denseMat(heads*hd, hidden),
				Rel: denseMat(heads, hidden), SinkProj: denseMat(heads, hidden),
				KConvProj: denseMat(kvH*hd, hidden), VConvProj: denseMat(kvH*hd, hidden),
				KConv: make([]float32, kvH*hd*2), VConv: make([]float32, kvH*hd*2),
				AttnPostConv: make([]float32, hidden*2), FFNPostConv: make([]float32, hidden*2),
				FFNNorm: make([]float32, hidden), FFNResQuery: make([]float32, hidden),
				Router: denseMat(nexp, hidden),
				GateUp: &inkling2DeviceExperts{be: dev, stack: gu.stack, w: gu.views, rows: gu.rows, cols: hidden, padK: hidden},
				Down:   &inkling2DeviceExperts{be: dev, stack: dn.stack, w: dn.views, rows: dn.rows, cols: ew, padK: ew},
			}},
		}
		return &Inkling2LoopModel{HP: hp, Weights: w}, dev
	}

	mIndexed, devIndexed := makeModel(compute.Q4_K, compute.Q6_K, true)
	sIndexed, err := newInkling2BatchResident(mIndexed, devIndexed)
	if err != nil {
		t.Fatalf("newInkling2BatchResident(Q4_K+Q6_K) error: %v", err)
	}
	defer sIndexed.close()
	if sIndexed.hostRouting {
		t.Fatal("Q4_K+Q6_K must not set hostRouting")
	}
	lookupDefault := func(string) (string, bool) { return "", false }
	if !inkling2BatchGraphAllowed(sIndexed, lookupDefault) {
		t.Fatal("all-indexed Q4_K+Q6_K batch must keep graph capture eligible")
	}

	mMixed, devMixed := makeModel(compute.Q4_K, compute.F32, true)
	sMixed, err := newInkling2BatchResident(mMixed, devMixed)
	if err != nil {
		t.Fatalf("newInkling2BatchResident(Q4_K+F32 with views) error: %v", err)
	}
	defer sMixed.close()
	if !sMixed.hostRouting {
		t.Fatal("mixed Q4_K+F32 must set hostRouting")
	}
	if !sMixed.batched {
		t.Fatal("mixed Q4_K+F32 with per-expert views must keep batched prefill enabled")
	}
	if inkling2BatchGraphAllowed(sMixed, lookupDefault) {
		t.Fatal("hostRouting batch must disable graph capture")
	}

	mUnviewed, devUnviewed := makeModel(compute.Q4_K, compute.F32, false)
	if _, err := newInkling2BatchResident(mUnviewed, devUnviewed); err == nil {
		t.Fatal("newInkling2BatchResident(F32 without views) = nil, want refusal")
	}
}
