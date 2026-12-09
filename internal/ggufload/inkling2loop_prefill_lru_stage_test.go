package ggufload

import (
	"math"
	"strings"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type lruStageTestDev struct {
	compute.Backend
	compute.Inkling2Device
	compute.Inkling2PrefillDevice
	compute.Inkling2ExpertPtrDevice
	bufs        map[compute.Buffer][]float32
	groupedRuns int
	groupedArgs []lruStageGroupedCall
	copyCalls   int
	copyBytes   int64
	ptrWrites   int
}

type lruStageGroupedCall struct {
	stack     compute.Tensor
	nexp      int
	bucketed  bool
	copyCalls int
}

func newLRUStageTestDev() *lruStageTestDev {
	return &lruStageTestDev{bufs: map[compute.Buffer][]float32{}}
}

func (d *lruStageTestDev) Name() string { return "lru-stage-test" }

func (d *lruStageTestDev) Ink2Alloc(n int) (compute.Tensor, error) {
	buf := make([]float32, n)
	t := compute.NewF32(d, []int{n}, buf)
	d.bufs[t.Buf()] = buf
	return t, nil
}

func (d *lruStageTestDev) Ink2Write(dst ink2Ref, src []float32) error {
	buf := d.bufs[dst.T.Buf()]
	copy(buf[dst.Off:dst.Off+len(src)], src)
	return nil
}

func (d *lruStageTestDev) Ink2Read(src ink2Ref, n int) ([]float32, error) {
	buf := d.bufs[src.T.Buf()]
	out := make([]float32, n)
	copy(out, buf[src.Off:src.Off+n])
	return out, nil
}

func (d *lruStageTestDev) Ink2ReadInts(src ink2Ref, n int) ([]int32, error) {
	buf := d.bufs[src.T.Buf()]
	out := make([]int32, n)
	for i := 0; i < n; i++ {
		out[i] = int32(math.Float32bits(buf[src.Off+i]))
	}
	return out, nil
}

func (d *lruStageTestDev) Ink2CopyExpertAsync(dstSlotDevPtr, srcHostPtr unsafe.Pointer, nbytes int) error {
	d.copyCalls++
	d.copyBytes += int64(nbytes)
	dst := unsafe.Slice((*byte)(dstSlotDevPtr), nbytes)
	src := unsafe.Slice((*byte)(srcHostPtr), nbytes)
	copy(dst, src)
	return nil
}

func (d *lruStageTestDev) Ink2PtrTableWrite(devPtrs unsafe.Pointer, hostPtrs []unsafe.Pointer) error {
	d.ptrWrites++
	return nil
}

func (d *lruStageTestDev) Ink2PMatMul(w compute.Tensor, x, y ink2Ref, T int) error {
	wBuf := d.bufs[w.Buf()]
	xBuf := d.bufs[x.T.Buf()]
	yBuf := d.bufs[y.T.Buf()]
	rows, cols := w.Shape[0], w.Shape[1]
	for t := 0; t < T; t++ {
		for r := 0; r < rows; r++ {
			var acc float32
			for c := 0; c < cols; c++ {
				acc += wBuf[r*cols+c] * xBuf[x.Off+t*cols+c]
			}
			yBuf[y.Off+t*rows+r] = acc
		}
	}
	return nil
}

func (d *lruStageTestDev) Ink2PRoute(logits, bias, ids, wts ink2Ref, nexp, k int, scale float32, T int) error {
	lBuf := d.bufs[logits.T.Buf()]
	idBuf := d.bufs[ids.T.Buf()]
	wtBuf := d.bufs[wts.T.Buf()]
	for t := 0; t < T; t++ {
		used := make([]bool, nexp)
		for s := 0; s < k; s++ {
			best := -1
			bestVal := float32(-1e30)
			for e := 0; e < nexp; e++ {
				if used[e] {
					continue
				}
				v := lBuf[logits.Off+t*nexp+e]
				if v > bestVal {
					bestVal = v
					best = e
				}
			}
			used[best] = true
			idBuf[ids.Off+t*k+s] = math.Float32frombits(uint32(best))
			wtBuf[wts.Off+t*k+s] = scale / float32(k)
		}
	}
	return nil
}

func (d *lruStageTestDev) Ink2PSitu(gu, act ink2Ref, npairs, width, actStride int, beta, linearBeta float64) error {
	gBuf := d.bufs[gu.T.Buf()]
	aBuf := d.bufs[act.T.Buf()]
	for p := 0; p < npairs; p++ {
		for i := 0; i < width; i++ {
			g := gBuf[gu.Off+p*2*width+i]
			u := gBuf[gu.Off+p*2*width+width+i]
			sig := float32(1.0 / (1.0 + math.Exp(-beta*float64(g))))
			aBuf[act.Off+p*actStride+i] = (g*sig + float32(linearBeta)*g) * u
		}
	}
	return nil
}

func (d *lruStageTestDev) Ink2PExpertGrouped(stack compute.Tensor, expertRows, nexp int, ids, x ink2Ref, xDiv, xStride int, y ink2Ref, npairs int, scale, scratch ink2Ref, bucketed bool) (bool, error) {
	d.groupedRuns++
	d.groupedArgs = append(d.groupedArgs, lruStageGroupedCall{stack: stack, nexp: nexp, bucketed: bucketed, copyCalls: d.copyCalls})
	wBuf := d.bufs[stack.Buf()]
	idBuf := d.bufs[ids.T.Buf()]
	xBuf := d.bufs[x.T.Buf()]
	yBuf := d.bufs[y.T.Buf()]
	var sBuf []float32
	if scale.T.Buf() != nil {
		sBuf = d.bufs[scale.T.Buf()]
	}

	for p := 0; p < npairs; p++ {
		eid := int(int32(math.Float32bits(idBuf[ids.Off+p])))
		if eid < 0 || eid >= nexp {
			continue
		}
		xBase := x.Off + (p/xDiv)*xStride
		wBase := eid * expertRows * xStride
		yBase := y.Off + p*expertRows
		sc := float32(1)
		if sBuf != nil {
			sc = sBuf[scale.Off+eid]
		}
		for r := 0; r < expertRows; r++ {
			var acc float32
			for c := 0; c < xStride; c++ {
				acc += wBuf[wBase+r*xStride+c] * xBuf[xBase+c]
			}
			yBuf[yBase+r] = acc * sc
		}
	}
	return true, nil
}

func (d *lruStageTestDev) Ink2PExpertSorted(stack compute.Tensor, expertRows, nexp int, ids, x ink2Ref, xDiv, xStride int, y ink2Ref, npairs int, scale, scratch, sortIds, sortX, sortY ink2Ref) (bool, error) {
	return false, nil
}

func TestInkling2PrefillLRUStageEnvFlag(t *testing.T) {
	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "")
	if !inkling2PrefillLRUStage(true) {
		t.Fatalf("unset: demand-paged experts must stage by default")
	}
	if inkling2PrefillLRUStage(false) {
		t.Fatalf("unset: resident LRU experts keep the unstaged path")
	}
	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "1")
	if !inkling2PrefillLRUStage(false) {
		t.Fatalf("1 must force staging even without demand paging")
	}
	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "0")
	if inkling2PrefillLRUStage(true) {
		t.Fatalf("0 must opt out even for demand-paged experts")
	}
}

func TestInkling2PrefillLRUStageResolution(t *testing.T) {
	env := func(m map[string]string) func(string) (string, bool) {
		return func(k string) (string, bool) { v, ok := m[k]; return v, ok }
	}
	const key = "FAK_INKLING2_PREFILL_LRU_STAGE"
	cases := []struct {
		name        string
		env         map[string]string
		demandPaged bool
		want        bool
	}{
		{"unset demand-paged stages", map[string]string{}, true, true},
		{"unset resident stays unstaged", map[string]string{}, false, false},
		{"empty demand-paged stages", map[string]string{key: ""}, true, true},
		{"unknown value follows demand paging", map[string]string{key: "maybe"}, true, true},
		{"1 forces on", map[string]string{key: "1"}, false, true},
		{"only 1 forces on; true follows demand paging", map[string]string{key: " TRUE "}, false, false},
		{"0 opts out", map[string]string{key: "0"}, true, false},
		{"false opts out", map[string]string{key: " FALSE "}, true, false},
		{"off opts out", map[string]string{key: "off"}, true, false},
		{"no opts out", map[string]string{key: "no"}, true, false},
	}
	for _, tc := range cases {
		if got := inkling2PrefillLRUStageFor(env(tc.env), tc.demandPaged); got != tc.want {
			t.Errorf("%s: got %v want %v", tc.name, got, tc.want)
		}
	}
	if !inkling2PrefillLRUStageFor(nil, true) || inkling2PrefillLRUStageFor(nil, false) {
		t.Errorf("nil lookup must follow demand paging")
	}
}

func TestInkling2PrefillLRUStagePartitionWaves(t *testing.T) {
	ids := []int32{10, 3, 10, 7, 1, 2, 3, 9, -1, 15, 0, 14, 13, 12, 11, 8}
	waves, maxPairs := partitionLRUExpertWaves(ids, 16, 4, nil)
	if len(waves) != 4 {
		t.Fatalf("expected 4 waves, got %d", len(waves))
	}
	if maxPairs != 6 {
		t.Fatalf("expected maxPairs=6, got %d", maxPairs)
	}
	seenPairs := make(map[int]int32)
	for wi, w := range waves {
		if len(w.experts) == 0 || len(w.experts) > 4 {
			t.Fatalf("wave %d invalid expert count %d", wi, len(w.experts))
		}
		for j, pid := range w.pairs {
			seenPairs[pid] = w.ids[j]
		}
	}
	if len(seenPairs) != len(ids)-1 {
		t.Fatalf("expected %d valid pairs, got %d", len(ids)-1, len(seenPairs))
	}
	for pid, eid := range seenPairs {
		if ids[pid] != eid {
			t.Fatalf("pair %d id mismatch: got %d want %d", pid, eid, ids[pid])
		}
	}
}

func float32SliceAsBytes(s []float32) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4)
}

func TestInkling2PrefillLRUStageExpertsParity(t *testing.T) {
	const (
		nexp       = 24
		slots      = 6
		rows       = 4
		cols       = 4
		T          = 8
		k          = 2
		npairs     = T * k
		expertSize = rows * cols * 4
	)

	dev := newLRUStageTestDev()
	wData := make([]float32, nexp*rows*cols)
	for i := range wData {
		wData[i] = float32((i%19)-9) * 0.125
	}
	mappedStack := compute.NewF32(dev, []int{nexp * rows, cols}, wData)
	dev.bufs[mappedStack.Buf()] = wData

	vramData := make([]float32, slots*rows*cols)
	vramStack := compute.NewF32(dev, []int{slots * rows, cols}, vramData)
	dev.bufs[vramStack.Buf()] = vramData

	scaleData := make([]float32, nexp)
	for i := range scaleData {
		scaleData[i] = 0.5 + float32(i%7)*0.25
	}
	scaleT, err := dev.Ink2Alloc(nexp)
	if err != nil {
		t.Fatal(err)
	}
	if err := dev.Ink2Write(compute.Ink2At(scaleT, 0), scaleData); err != nil {
		t.Fatal(err)
	}

	routed := []int32{
		0, 7, 12, 19, 3, 7, 23, 14,
		1, 12, 18, 20, 5, 23, 9, 15,
	}
	idBits := make([]float32, npairs)
	for i, id := range routed {
		idBits[i] = math.Float32frombits(uint32(id))
	}
	idsT, _ := dev.Ink2Alloc(npairs)
	_ = dev.Ink2Write(compute.Ink2At(idsT, 0), idBits)

	xData := make([]float32, T*cols)
	for i := range xData {
		xData[i] = float32((i%13)-6) * 0.25
	}
	xT, _ := dev.Ink2Alloc(T * cols)
	_ = dev.Ink2Write(compute.Ink2At(xT, 0), xData)

	yRefT, _ := dev.Ink2Alloc(npairs * rows)
	yStagedT, _ := dev.Ink2Alloc(npairs * rows)
	scrT, _ := dev.Ink2Alloc(1 << 16)

	s := &inkling2Resident{dev: dev}
	s.hp.ExpertsUsed = k

	mappedBytes := float32SliceAsBytes(wData)
	vramBytes := float32SliceAsBytes(vramData)
	devPtrDummy := make([]unsafe.Pointer, nexp)
	st := &ink2ExpertBufStack{
		devPtrs:     unsafe.Pointer(&devPtrDummy[0]),
		hostPtrs:    make([]unsafe.Pointer, nexp),
		mappedBase:  unsafe.Pointer(&mappedBytes[0]),
		vramBase:    unsafe.Pointer(&vramBytes[0]),
		vramStack:   vramStack,
		expertBytes: expertSize,
	}
	for e := 0; e < slots; e++ {
		copy(vramBytes[e*expertSize:(e+1)*expertSize], mappedBytes[e*expertSize:(e+1)*expertSize])
	}
	pool := &ink2LayerLRUPool{
		lru:    newInk2ExpertLRU(nexp, slots),
		ptrDev: dev,
		gateUp: st,
	}

	e := &ink2Experts{
		stack:   mappedStack,
		rows:    rows,
		padK:    cols,
		scale:   compute.Ink2At(scaleT, 0),
		devPtrs: st.devPtrs,
		pool:    pool,
	}

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "0")
	pRef := &ink2Prefill{
		s:         s,
		pd:        dev,
		T:         T,
		grouped:   true,
		scr:       compute.Ink2At(scrT, 0),
		scrFloats: 1 << 16,
	}
	var bRef ink2Bucket
	pRef.experts(e, compute.Ink2At(idsT, 0), compute.Ink2At(xT, 0), k, cols, compute.Ink2At(yRefT, 0), rows, &bRef)
	if s.err != nil {
		t.Fatalf("ref failed: %v", s.err)
	}
	want, _ := dev.Ink2Read(compute.Ink2At(yRefT, 0), npairs*rows)

	dev.groupedRuns = 0
	dev.groupedArgs = nil
	dev.copyCalls = 0
	dev.ptrWrites = 0

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "1")
	pStaged := &ink2Prefill{
		s:         s,
		pd:        dev,
		T:         T,
		grouped:   true,
		scr:       compute.Ink2At(scrT, 0),
		scrFloats: 1 << 16,
	}
	var bStaged ink2Bucket
	pStaged.experts(e, compute.Ink2At(idsT, 0), compute.Ink2At(xT, 0), k, cols, compute.Ink2At(yStagedT, 0), rows, &bStaged)
	if s.err != nil {
		t.Fatalf("staged failed: %v", s.err)
	}
	got, _ := dev.Ink2Read(compute.Ink2At(yStagedT, 0), npairs*rows)

	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("parity mismatch at %d: got %v (%08x) want %v (%08x)", i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
	if dev.groupedRuns != 3 {
		t.Fatalf("expected 3 wave grouped runs for 13 unique experts across 6 slots, got %d", dev.groupedRuns)
	}
	for i, call := range dev.groupedArgs {
		if call.stack.Buf() != vramStack.Buf() || call.nexp != slots {
			t.Fatalf("wave %d expected vramStack with nexp=%d, got nexp=%d", i, slots, call.nexp)
		}
	}
	if dev.copyCalls == 0 {
		t.Fatalf("expected DMA copy calls for missed experts")
	}

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "")
	dev.groupedRuns = 0
	dev.groupedArgs = nil
	ePaged := *e
	ePaged.demandPaged = true
	yAutoT, _ := dev.Ink2Alloc(npairs * rows)
	pAuto := &ink2Prefill{
		s:         s,
		pd:        dev,
		T:         T,
		grouped:   true,
		scr:       compute.Ink2At(scrT, 0),
		scrFloats: 1 << 16,
	}
	var bAuto ink2Bucket
	pAuto.experts(&ePaged, compute.Ink2At(idsT, 0), compute.Ink2At(xT, 0), k, cols, compute.Ink2At(yAutoT, 0), rows, &bAuto)
	if s.err != nil {
		t.Fatalf("demand-paged prefill with unset env failed: %v", s.err)
	}
	if dev.groupedRuns == 0 {
		t.Fatalf("demand-paged prefill with unset env did not take the staged path")
	}
	auto, _ := dev.Ink2Read(compute.Ink2At(yAutoT, 0), npairs*rows)
	for i := range want {
		if math.Float32bits(auto[i]) != math.Float32bits(want[i]) {
			t.Fatalf("auto-staged parity mismatch at %d: got %v want %v", i, auto[i], want[i])
		}
	}

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "0")
	pOff := &ink2Prefill{s: s, pd: dev, T: T, grouped: true, scr: compute.Ink2At(scrT, 0), scrFloats: 1 << 16}
	var bOff ink2Bucket
	pOff.experts(&ePaged, compute.Ink2At(idsT, 0), compute.Ink2At(xT, 0), k, cols, compute.Ink2At(yAutoT, 0), rows, &bOff)
	if s.err == nil || !strings.Contains(s.err.Error(), "demand-paged experts require staged LRU execution") {
		t.Fatalf("opt-out on demand-paged experts: err = %v, want the staged-LRU refusal", s.err)
	}
	s.err = nil
}

func TestInkling2PrefillLRUStageMoERowsReuseParity(t *testing.T) {
	const (
		nexp   = 16
		slots  = 4
		hidden = 4
		width  = 3
		padK   = 4
		T      = 6
		k      = 2
		npairs = T * k
		guRows = 2 * width
		guSize = guRows * hidden * 4
		dnSize = hidden * padK * 4
	)

	dev := newLRUStageTestDev()
	routerW := make([]float32, nexp*hidden)
	for i := range routerW {
		routerW[i] = float32((i%11)-5) * 0.1
	}
	routerT := compute.NewF32(dev, []int{nexp, hidden}, routerW)
	dev.bufs[routerT.Buf()] = routerW

	guData := make([]float32, nexp*guRows*hidden)
	for i := range guData {
		guData[i] = float32((i%17)-8) * 0.125
	}
	guMapped := compute.NewF32(dev, []int{nexp * guRows, hidden}, guData)
	dev.bufs[guMapped.Buf()] = guData

	guVRAMData := make([]float32, slots*guRows*hidden)
	guVRAM := compute.NewF32(dev, []int{slots * guRows, hidden}, guVRAMData)
	dev.bufs[guVRAM.Buf()] = guVRAMData

	dnData := make([]float32, nexp*hidden*padK)
	for i := range dnData {
		dnData[i] = float32((i%13)-6) * 0.125
	}
	dnMapped := compute.NewF32(dev, []int{nexp * hidden, padK}, dnData)
	dev.bufs[dnMapped.Buf()] = dnData

	dnVRAMData := make([]float32, slots*hidden*padK)
	dnVRAM := compute.NewF32(dev, []int{slots * hidden, padK}, dnVRAMData)
	dev.bufs[dnVRAM.Buf()] = dnVRAMData

	guScaleData := make([]float32, nexp)
	dnScaleData := make([]float32, nexp)
	for i := 0; i < nexp; i++ {
		guScaleData[i] = 0.75 + float32(i%4)*0.25
		dnScaleData[i] = 0.50 + float32(i%5)*0.25
	}
	guScaleT, _ := dev.Ink2Alloc(nexp)
	dnScaleT, _ := dev.Ink2Alloc(nexp)
	_ = dev.Ink2Write(compute.Ink2At(guScaleT, 0), guScaleData)
	_ = dev.Ink2Write(compute.Ink2At(dnScaleT, 0), dnScaleData)

	xData := make([]float32, T*hidden)
	for i := range xData {
		xData[i] = float32((i%9)-4) * 0.3
	}
	xT, _ := dev.Ink2Alloc(T * hidden)
	_ = dev.Ink2Write(compute.Ink2At(xT, 0), xData)
	scrT, _ := dev.Ink2Alloc(1 << 16)

	guMappedBytes := float32SliceAsBytes(guData)
	guVRAMBytes := float32SliceAsBytes(guVRAMData)
	dnMappedBytes := float32SliceAsBytes(dnData)
	dnVRAMBytes := float32SliceAsBytes(dnVRAMData)

	guPtrs := make([]unsafe.Pointer, nexp)
	dnPtrs := make([]unsafe.Pointer, nexp)
	guSt := &ink2ExpertBufStack{
		devPtrs:     unsafe.Pointer(&guPtrs[0]),
		hostPtrs:    make([]unsafe.Pointer, nexp),
		mappedBase:  unsafe.Pointer(&guMappedBytes[0]),
		vramBase:    unsafe.Pointer(&guVRAMBytes[0]),
		vramStack:   guVRAM,
		expertBytes: guSize,
	}
	dnSt := &ink2ExpertBufStack{
		devPtrs:     unsafe.Pointer(&dnPtrs[0]),
		hostPtrs:    make([]unsafe.Pointer, nexp),
		mappedBase:  unsafe.Pointer(&dnMappedBytes[0]),
		vramBase:    unsafe.Pointer(&dnVRAMBytes[0]),
		vramStack:   dnVRAM,
		expertBytes: dnSize,
	}
	for e := 0; e < slots; e++ {
		copy(guVRAMBytes[e*guSize:(e+1)*guSize], guMappedBytes[e*guSize:(e+1)*guSize])
		copy(dnVRAMBytes[e*dnSize:(e+1)*dnSize], dnMappedBytes[e*dnSize:(e+1)*dnSize])
	}
	pool := &ink2LayerLRUPool{
		lru:    newInk2ExpertLRU(nexp, slots),
		ptrDev: dev,
		gateUp: guSt,
		down:   dnSt,
	}

	s := &inkling2Resident{dev: dev}
	s.hp.Hidden = hidden
	s.hp.ExpertsUsed = k
	s.hp.ExpertWidth = width
	s.hp.ExpertWeightsScale = 1
	s.hp.SituBeta = 1
	s.hp.SituLinearBeta = 0

	layer := &ink2Layer{
		router: ink2Mat{t: routerT, rows: nexp, cols: hidden},
		gateUp: ink2Experts{stack: guMapped, rows: guRows, padK: hidden, scale: compute.Ink2At(guScaleT, 0), devPtrs: guSt.devPtrs, pool: pool},
		down:   ink2Experts{stack: dnMapped, rows: hidden, padK: padK, scale: compute.Ink2At(dnScaleT, 0), devPtrs: dnSt.devPtrs, pool: pool},
	}

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "0")
	pRef := &ink2Prefill{s: s, pd: dev, T: T, grouped: true, scr: compute.Ink2At(scrT, 0), scrFloats: 1 << 16}
	refDown, refWts := pRef.moeRows(layer, compute.Ink2At(xT, 0))
	if s.err != nil {
		t.Fatalf("ref moeRows failed: %v", s.err)
	}
	wantDown, _ := dev.Ink2Read(refDown, npairs*hidden)
	wantWts, _ := dev.Ink2Read(refWts, npairs)

	dev.groupedRuns = 0
	dev.groupedArgs = nil
	dev.copyCalls = 0
	dev.ptrWrites = 0

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "1")
	pStaged := &ink2Prefill{s: s, pd: dev, T: T, grouped: true, scr: compute.Ink2At(scrT, 0), scrFloats: 1 << 16}
	gotDownRef, gotWtsRef := pStaged.moeRows(layer, compute.Ink2At(xT, 0))
	if s.err != nil {
		t.Fatalf("staged moeRows failed: %v", s.err)
	}
	gotDown, _ := dev.Ink2Read(gotDownRef, npairs*hidden)
	gotWts, _ := dev.Ink2Read(gotWtsRef, npairs)

	for i := range wantDown {
		if math.Float32bits(gotDown[i]) != math.Float32bits(wantDown[i]) {
			t.Fatalf("down mismatch at %d: got %v (%08x) want %v (%08x)", i, gotDown[i], math.Float32bits(gotDown[i]), wantDown[i], math.Float32bits(wantDown[i]))
		}
	}
	for i := range wantWts {
		if math.Float32bits(gotWts[i]) != math.Float32bits(wantWts[i]) {
			t.Fatalf("wts mismatch at %d: got %v want %v", i, gotWts[i], wantWts[i])
		}
	}
	if dev.groupedRuns == 0 || dev.groupedRuns%2 != 0 {
		t.Fatalf("expected even groupedRuns (gateUp + down per wave), got %d", dev.groupedRuns)
	}
	for i := 0; i < len(dev.groupedArgs); i += 2 {
		if dev.groupedArgs[i].stack.Buf() != guVRAM.Buf() || dev.groupedArgs[i].bucketed {
			t.Fatalf("wave %d gateUp expected guVRAM with bucketed=false", i/2)
		}
		if dev.groupedArgs[i+1].stack.Buf() != dnVRAM.Buf() || !dev.groupedArgs[i+1].bucketed {
			t.Fatalf("wave %d down expected dnVRAM with bucketed=true", i/2)
		}
	}

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "")
	paged := *layer
	paged.gateUp.demandPaged = true
	paged.down.demandPaged = true
	dev.groupedRuns = 0
	dev.groupedArgs = nil
	pAuto := &ink2Prefill{s: s, pd: dev, T: T, grouped: true, scr: compute.Ink2At(scrT, 0), scrFloats: 1 << 16}
	autoDownRef, _ := pAuto.moeRows(&paged, compute.Ink2At(xT, 0))
	if s.err != nil {
		t.Fatalf("demand-paged moeRows with unset env failed: %v", s.err)
	}
	if dev.groupedRuns == 0 {
		t.Fatalf("demand-paged moeRows with unset env did not take the staged path")
	}
	autoDown, _ := dev.Ink2Read(autoDownRef, npairs*hidden)
	for i := range wantDown {
		if math.Float32bits(autoDown[i]) != math.Float32bits(wantDown[i]) {
			t.Fatalf("auto-staged down mismatch at %d: got %v want %v", i, autoDown[i], wantDown[i])
		}
	}
}

type pairwiseVerifyTestDev struct {
	*lruStageTestDev
	compute.Inkling2VerifyDevice
	matVecCalls    int
	matVecPtrCalls int
	guWeights      []float32
	dnWeights      []float32
	hidden         int
	width          int
	nexp           int
}

func (d *pairwiseVerifyTestDev) Ink2VRows(w compute.Tensor, x, y ink2Ref, rows int) (bool, error) {
	return false, nil
}

func (d *pairwiseVerifyTestDev) Ink2VRepeatRows(src, dst ink2Ref, cols, T, k int) error {
	sbuf := d.bufs[src.T.Buf()]
	dbuf := d.bufs[dst.T.Buf()]
	for t := 0; t < T; t++ {
		for s := 0; s < k; s++ {
			copy(dbuf[dst.Off+(t*k+s)*cols:dst.Off+(t*k+s+1)*cols], sbuf[src.Off+t*cols:src.Off+(t+1)*cols])
		}
	}
	return nil
}

func (d *pairwiseVerifyTestDev) Ink2ExpertMatVec(stack compute.Tensor, expertRows int, ids, x ink2Ref, xStride int, y ink2Ref, n int, scale ink2Ref, situ *compute.Ink2Situ) (bool, error) {
	d.matVecCalls++
	return d.evalPairwise(expertRows, ids, x, xStride, y, n)
}

func (d *pairwiseVerifyTestDev) Ink2ExpertMatVecPtrs(stack compute.Tensor, ptrTable unsafe.Pointer, expertRows int, ids, x ink2Ref, xStride int, y ink2Ref, n int, scale ink2Ref, situ *compute.Ink2Situ) (bool, error) {
	d.matVecPtrCalls++
	return d.evalPairwise(expertRows, ids, x, xStride, y, n)
}

func (d *pairwiseVerifyTestDev) evalPairwise(expertRows int, ids, x ink2Ref, xStride int, y ink2Ref, n int) (bool, error) {
	idBuf := d.bufs[ids.T.Buf()]
	xBuf := d.bufs[x.T.Buf()]
	yBuf := d.bufs[y.T.Buf()]
	var w []float32
	if expertRows == 2*d.width {
		w = d.guWeights
	} else {
		w = d.dnWeights
	}
	for p := 0; p < n; p++ {
		eid := int(int32(math.Float32bits(idBuf[ids.Off+p])))
		for r := 0; r < expertRows; r++ {
			var acc float32
			for c := 0; c < xStride; c++ {
				acc += w[(eid*expertRows+r)*xStride+c] * xBuf[x.Off+p*xStride+c]
			}
			yBuf[y.Off+p*expertRows+r] = acc
		}
	}
	return true, nil
}

func TestInkling2PrefillPairwiseVerifyUsesLRUBatch(t *testing.T) {
	const (
		T      = 4
		hidden = 4
		nexp   = 8
		k      = 2
		width  = 2
		slots  = 6
	)
	base := newLRUStageTestDev()
	dev := &pairwiseVerifyTestDev{
		lruStageTestDev: base,
		hidden:          hidden,
		width:           width,
		nexp:            nexp,
		guWeights:       make([]float32, nexp*2*width*hidden),
		dnWeights:       make([]float32, nexp*hidden*width),
	}
	for i := range dev.guWeights {
		dev.guWeights[i] = float32((i%9)-4) * 0.125
	}
	for i := range dev.dnWeights {
		dev.dnWeights[i] = float32((i%7)-3) * 0.25
	}

	routerW := make([]float32, nexp*hidden)
	for i := range routerW {
		routerW[i] = float32((i%5)-2) * 0.1
	}
	routerT := compute.NewF32(dev, []int{nexp, hidden}, routerW)
	dev.bufs[routerT.Buf()] = routerW

	guSize := 2 * width * hidden * 4
	dnSize := hidden * width * 4
	guHost := make([]byte, nexp*guSize)
	dnHost := make([]byte, nexp*dnSize)
	guVRAMBytes := make([]byte, slots*guSize)
	dnVRAMBytes := make([]byte, slots*dnSize)
	guStack := compute.NewF32(dev, []int{nexp * 2 * width, hidden}, make([]float32, nexp*2*width*hidden))
	dnStack := compute.NewF32(dev, []int{nexp * hidden, width}, make([]float32, nexp*hidden*width))
	guVRAM := compute.NewF32(dev, []int{slots * 2 * width, hidden}, make([]float32, slots*2*width*hidden))
	dnVRAM := compute.NewF32(dev, []int{slots * hidden, width}, make([]float32, slots*hidden*width))
	guPtrs := make([]unsafe.Pointer, nexp)
	dnPtrs := make([]unsafe.Pointer, nexp)

	lru := newInk2ExpertLRU(nexp, slots)
	pool := &ink2LayerLRUPool{
		lru:    lru,
		ptrDev: dev,
		gateUp: &ink2ExpertBufStack{
			devPtrs:     unsafe.Pointer(&guPtrs[0]),
			hostPtrs:    make([]unsafe.Pointer, nexp),
			mappedBase:  unsafe.Pointer(&guHost[0]),
			vramBase:    unsafe.Pointer(&guVRAMBytes[0]),
			vramStack:   guVRAM,
			expertBytes: guSize,
		},
		down: &ink2ExpertBufStack{
			devPtrs:     unsafe.Pointer(&dnPtrs[0]),
			hostPtrs:    make([]unsafe.Pointer, nexp),
			mappedBase:  unsafe.Pointer(&dnHost[0]),
			vramBase:    unsafe.Pointer(&dnVRAMBytes[0]),
			vramStack:   dnVRAM,
			expertBytes: dnSize,
		},
	}

	layer := &ink2Layer{
		router: ink2Mat{t: routerT, rows: nexp, cols: hidden},
		gateUp: ink2Experts{stack: guStack, devPtrs: unsafe.Pointer(&guPtrs[0]), pool: pool},
		down:   ink2Experts{stack: dnStack, devPtrs: unsafe.Pointer(&dnPtrs[0]), pool: pool, padK: width},
	}

	s := &inkling2Resident{
		be:     dev,
		dev:    dev,
		ptrDev: dev,
	}
	s.hp.Hidden = hidden
	s.hp.ExpertsUsed = k
	s.hp.ExpertWidth = width
	s.hp.ExpertWeightsScale = 1
	s.hp.SituBeta = 1
	s.hp.SituLinearBeta = 1

	xT, _ := dev.Ink2Alloc(T * hidden)
	xData := make([]float32, T*hidden)
	for i := range xData {
		xData[i] = float32(i+1) * 0.1
	}
	_ = dev.Ink2Write(compute.Ink2At(xT, 0), xData)
	scrT, _ := dev.Ink2Alloc(1 << 16)

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "0")
	pRef := &ink2Prefill{s: s, pd: dev, vd: dev, T: T, fewRows: true, grouped: false, scr: compute.Ink2At(scrT, 0), scrFloats: 1 << 16}
	wantDownRef, _ := pRef.moeRows(layer, compute.Ink2At(xT, 0))
	if s.err != nil {
		t.Fatalf("ref moeRows failed: %v", s.err)
	}
	wantDown, _ := dev.Ink2Read(wantDownRef, T*k*hidden)
	if dev.matVecCalls != 2 || dev.matVecPtrCalls != 0 {
		t.Fatalf("expected 2 matVecCalls and 0 ptrCalls when disabled, got %d/%d", dev.matVecCalls, dev.matVecPtrCalls)
	}

	dev.matVecCalls = 0
	dev.copyCalls = 0
	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "1")
	pLRU := &ink2Prefill{s: s, pd: dev, vd: dev, T: T, fewRows: true, grouped: false, scr: compute.Ink2At(scrT, 0), scrFloats: 1 << 16}
	gotDownRef, _ := pLRU.moeRows(layer, compute.Ink2At(xT, 0))
	if s.err != nil {
		t.Fatalf("lru pairwise moeRows failed: %v", s.err)
	}
	gotDown, _ := dev.Ink2Read(gotDownRef, T*k*hidden)
	for i := range wantDown {
		if math.Float32bits(gotDown[i]) != math.Float32bits(wantDown[i]) {
			t.Fatalf("down mismatch at %d: got %08x want %08x", i, math.Float32bits(gotDown[i]), math.Float32bits(wantDown[i]))
		}
	}
	if dev.matVecPtrCalls != 2 || dev.matVecCalls != 0 {
		t.Fatalf("expected 2 matVecPtrCalls and 0 matVecCalls, got %d/%d", dev.matVecPtrCalls, dev.matVecCalls)
	}

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "")
	paged := *layer
	paged.gateUp.demandPaged = true
	paged.down.demandPaged = true
	dev.matVecCalls, dev.matVecPtrCalls = 0, 0
	pAuto := &ink2Prefill{s: s, pd: dev, vd: dev, T: T, fewRows: true, grouped: false, scr: compute.Ink2At(scrT, 0), scrFloats: 1 << 16}
	autoDownRef, _ := pAuto.moeRows(&paged, compute.Ink2At(xT, 0))
	if s.err != nil {
		t.Fatalf("demand-paged pairwise moeRows with unset env failed: %v", s.err)
	}
	if dev.matVecPtrCalls != 2 || dev.matVecCalls != 0 {
		t.Fatalf("demand-paged unset env: expected 2 matVecPtrCalls and 0 matVecCalls, got %d/%d", dev.matVecPtrCalls, dev.matVecCalls)
	}
	autoDown, _ := dev.Ink2Read(autoDownRef, T*k*hidden)
	for i := range wantDown {
		if math.Float32bits(autoDown[i]) != math.Float32bits(wantDown[i]) {
			t.Fatalf("auto pairwise down mismatch at %d: got %08x want %08x", i, math.Float32bits(autoDown[i]), math.Float32bits(wantDown[i]))
		}
	}
}

func TestInkling2PrefillLRUStageResidentFirstWave0(t *testing.T) {
	const (
		nexp       = 16
		slots      = 4
		rows       = 4
		cols       = 4
		T          = 8
		k          = 2
		npairs     = T * k
		expertSize = rows * cols * 4
	)

	dev := newLRUStageTestDev()
	wData := make([]float32, nexp*rows*cols)
	for i := range wData {
		wData[i] = float32((i%19)-9) * 0.125
	}
	mappedStack := compute.NewF32(dev, []int{nexp * rows, cols}, wData)
	dev.bufs[mappedStack.Buf()] = wData

	vramData := make([]float32, slots*rows*cols)
	vramStack := compute.NewF32(dev, []int{slots * rows, cols}, vramData)
	dev.bufs[vramStack.Buf()] = vramData

	scaleData := make([]float32, nexp)
	for i := range scaleData {
		scaleData[i] = 0.5 + float32(i%5)*0.25
	}
	scaleT, err := dev.Ink2Alloc(nexp)
	if err != nil {
		t.Fatal(err)
	}
	if err := dev.Ink2Write(compute.Ink2At(scaleT, 0), scaleData); err != nil {
		t.Fatal(err)
	}

	routed := []int32{
		0, 1, 2, 3, 10, 11, 12, 13,
		0, 10, 1, 11, 2, 12, 3, 13,
	}
	idBits := make([]float32, npairs)
	for i, id := range routed {
		idBits[i] = math.Float32frombits(uint32(id))
	}
	idsT, _ := dev.Ink2Alloc(npairs)
	_ = dev.Ink2Write(compute.Ink2At(idsT, 0), idBits)

	xData := make([]float32, T*cols)
	for i := range xData {
		xData[i] = float32((i%13)-6) * 0.25
	}
	xT, _ := dev.Ink2Alloc(T * cols)
	_ = dev.Ink2Write(compute.Ink2At(xT, 0), xData)

	yRefT, _ := dev.Ink2Alloc(npairs * rows)
	yStagedT, _ := dev.Ink2Alloc(npairs * rows)
	scrT, _ := dev.Ink2Alloc(1 << 16)

	s := &inkling2Resident{dev: dev}
	s.hp.ExpertsUsed = k

	mappedBytes := float32SliceAsBytes(wData)
	vramBytes := float32SliceAsBytes(vramData)
	devPtrDummy := make([]unsafe.Pointer, nexp)
	st := &ink2ExpertBufStack{
		devPtrs:     unsafe.Pointer(&devPtrDummy[0]),
		hostPtrs:    make([]unsafe.Pointer, nexp),
		mappedBase:  unsafe.Pointer(&mappedBytes[0]),
		vramBase:    unsafe.Pointer(&vramBytes[0]),
		vramStack:   vramStack,
		expertBytes: expertSize,
	}
	pool := &ink2LayerLRUPool{
		lru:    newInk2ExpertLRU(nexp, slots),
		ptrDev: dev,
		gateUp: st,
	}
	if err := pool.applyWave([]int32{10, 11, 12, 13}); err != nil {
		t.Fatalf("seed applyWave: %v", err)
	}

	waves, maxPairs := partitionLRUExpertWaves(routed, nexp, slots, func(eid int) bool {
		return pool.lru.expertIdx[eid] >= 0
	})
	if len(waves) != 2 || maxPairs != 8 {
		t.Fatalf("expected 2 waves with maxPairs=8, got %d waves maxPairs=%d", len(waves), maxPairs)
	}
	wantWave0 := []int32{10, 11, 12, 13}
	for i, wantID := range wantWave0 {
		if i >= len(waves[0].experts) || waves[0].experts[i] != wantID {
			t.Fatalf("wave 0 experts = %v, want %v", waves[0].experts, wantWave0)
		}
	}
	wantWave1 := []int32{0, 1, 2, 3}
	for i, wantID := range wantWave1 {
		if i >= len(waves[1].experts) || waves[1].experts[i] != wantID {
			t.Fatalf("wave 1 experts = %v, want %v", waves[1].experts, wantWave1)
		}
	}

	e := &ink2Experts{
		stack:   mappedStack,
		rows:    rows,
		padK:    cols,
		scale:   compute.Ink2At(scaleT, 0),
		devPtrs: st.devPtrs,
		pool:    pool,
	}

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "0")
	pRef := &ink2Prefill{
		s:         s,
		pd:        dev,
		T:         T,
		grouped:   true,
		scr:       compute.Ink2At(scrT, 0),
		scrFloats: 1 << 16,
	}
	var bRef ink2Bucket
	pRef.experts(e, compute.Ink2At(idsT, 0), compute.Ink2At(xT, 0), k, cols, compute.Ink2At(yRefT, 0), rows, &bRef)
	if s.err != nil {
		t.Fatalf("ref failed: %v", s.err)
	}
	want, _ := dev.Ink2Read(compute.Ink2At(yRefT, 0), npairs*rows)

	dev.groupedRuns = 0
	dev.groupedArgs = nil
	dev.copyCalls = 0
	dev.ptrWrites = 0

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "1")
	pStaged := &ink2Prefill{
		s:         s,
		pd:        dev,
		T:         T,
		grouped:   true,
		scr:       compute.Ink2At(scrT, 0),
		scrFloats: 1 << 16,
	}
	var bStaged ink2Bucket
	pStaged.experts(e, compute.Ink2At(idsT, 0), compute.Ink2At(xT, 0), k, cols, compute.Ink2At(yStagedT, 0), rows, &bStaged)
	if s.err != nil {
		t.Fatalf("staged failed: %v", s.err)
	}
	got, _ := dev.Ink2Read(compute.Ink2At(yStagedT, 0), npairs*rows)

	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("parity mismatch at %d: got %v (%08x) want %v (%08x)", i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
	if dev.groupedRuns != 2 {
		t.Fatalf("expected 2 grouped runs, got %d", dev.groupedRuns)
	}
	if dev.groupedArgs[0].copyCalls != 0 {
		t.Fatalf("expected 0 refills on wave 0, got %d copyCalls", dev.groupedArgs[0].copyCalls)
	}
	if dev.groupedArgs[1].copyCalls != slots || dev.copyCalls != slots {
		t.Fatalf("expected %d cold refills on wave 1, got wave1=%d total=%d", slots, dev.groupedArgs[1].copyCalls, dev.copyCalls)
	}
}

func TestInkling2PrefillPairwiseC2WavesOverSlotLimit(t *testing.T) {
	const (
		T      = 2
		hidden = 4
		nexp   = 12
		k      = 4
		width  = 2
		slots  = 4
	)
	base := newLRUStageTestDev()
	dev := &pairwiseVerifyTestDev{
		lruStageTestDev: base,
		hidden:          hidden,
		width:           width,
		nexp:            nexp,
		guWeights:       make([]float32, nexp*2*width*hidden),
		dnWeights:       make([]float32, nexp*hidden*width),
	}
	for i := range dev.guWeights {
		dev.guWeights[i] = float32((i%9)-4) * 0.125
	}
	for i := range dev.dnWeights {
		dev.dnWeights[i] = float32((i%7)-3) * 0.25
	}

	routerW := make([]float32, nexp*hidden)
	for i := range routerW {
		routerW[i] = float32((i%11)-5) * 0.15
	}
	routerT := compute.NewF32(dev, []int{nexp, hidden}, routerW)
	dev.bufs[routerT.Buf()] = routerW

	guSize := 2 * width * hidden * 4
	dnSize := hidden * width * 4
	guHost := make([]byte, nexp*guSize)
	dnHost := make([]byte, nexp*dnSize)
	guVRAMBytes := make([]byte, slots*guSize)
	dnVRAMBytes := make([]byte, slots*dnSize)
	guStack := compute.NewF32(dev, []int{nexp * 2 * width, hidden}, make([]float32, nexp*2*width*hidden))
	dnStack := compute.NewF32(dev, []int{nexp * hidden, width}, make([]float32, nexp*hidden*width))
	guVRAM := compute.NewF32(dev, []int{slots * 2 * width, hidden}, make([]float32, slots*2*width*hidden))
	dnVRAM := compute.NewF32(dev, []int{slots * hidden, width}, make([]float32, slots*hidden*width))
	guPtrs := make([]unsafe.Pointer, nexp)
	dnPtrs := make([]unsafe.Pointer, nexp)

	lru := newInk2ExpertLRU(nexp, slots)
	pool := &ink2LayerLRUPool{
		lru:    lru,
		ptrDev: dev,
		gateUp: &ink2ExpertBufStack{
			devPtrs:     unsafe.Pointer(&guPtrs[0]),
			hostPtrs:    make([]unsafe.Pointer, nexp),
			mappedBase:  unsafe.Pointer(&guHost[0]),
			vramBase:    unsafe.Pointer(&guVRAMBytes[0]),
			vramStack:   guVRAM,
			expertBytes: guSize,
		},
		down: &ink2ExpertBufStack{
			devPtrs:     unsafe.Pointer(&dnPtrs[0]),
			hostPtrs:    make([]unsafe.Pointer, nexp),
			mappedBase:  unsafe.Pointer(&dnHost[0]),
			vramBase:    unsafe.Pointer(&dnVRAMBytes[0]),
			vramStack:   dnVRAM,
			expertBytes: dnSize,
		},
	}

	layer := &ink2Layer{
		router: ink2Mat{t: routerT, rows: nexp, cols: hidden},
		gateUp: ink2Experts{stack: guStack, devPtrs: unsafe.Pointer(&guPtrs[0]), pool: pool, demandPaged: true},
		down:   ink2Experts{stack: dnStack, devPtrs: unsafe.Pointer(&dnPtrs[0]), pool: pool, padK: width, demandPaged: true},
	}

	s := &inkling2Resident{
		be:         dev,
		dev:        dev,
		ptrDev:     dev,
		layerPools: []*ink2LayerLRUPool{pool},
	}
	s.hp.Hidden = hidden
	s.hp.ExpertsUsed = k
	s.hp.ExpertWidth = width
	s.hp.ExpertWeightsScale = 1
	s.hp.SituBeta = 1
	s.hp.SituLinearBeta = 1

	xT, _ := dev.Ink2Alloc(T * hidden)
	xData := []float32{1.0, -0.5, 0.25, 0.75, -1.0, 0.75, -0.25, 0.5}
	_ = dev.Ink2Write(compute.Ink2At(xT, 0), xData)
	scrT, _ := dev.Ink2Alloc(1 << 16)

	refLayer := &ink2Layer{
		router: layer.router,
		gateUp: ink2Experts{stack: guStack},
		down:   ink2Experts{stack: dnStack, padK: width},
	}
	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "0")
	pRef := &ink2Prefill{s: &inkling2Resident{be: dev, dev: dev, hp: s.hp}, pd: dev, vd: dev, T: T, fewRows: true, grouped: false, scr: compute.Ink2At(scrT, 0), scrFloats: 1 << 16}
	wantDownRef, _ := pRef.moeRows(refLayer, compute.Ink2At(xT, 0))
	if pRef.s.err != nil {
		t.Fatalf("ref moeRows failed: %v", pRef.s.err)
	}
	wantDown, _ := dev.Ink2Read(wantDownRef, T*k*hidden)

	t.Setenv("FAK_INKLING2_PREFILL_LRU_STAGE", "")
	dev.matVecPtrCalls = 0
	dev.copyCalls = 0
	pLRU := &ink2Prefill{s: s, pd: dev, vd: dev, T: T, fewRows: true, grouped: false, scr: compute.Ink2At(scrT, 0), scrFloats: 1 << 16}
	gotDownRef, _ := pLRU.moeRows(layer, compute.Ink2At(xT, 0))
	if s.err != nil {
		t.Fatalf("c2 pairwise wave moeRows failed: %v", s.err)
	}
	gotDown, _ := dev.Ink2Read(gotDownRef, T*k*hidden)
	for i := range wantDown {
		if math.Float32bits(gotDown[i]) != math.Float32bits(wantDown[i]) {
			t.Fatalf("down mismatch at %d: got %08x want %08x", i, math.Float32bits(gotDown[i]), math.Float32bits(wantDown[i]))
		}
	}
	if dev.matVecPtrCalls < 4 || dev.copyCalls == 0 {
		t.Fatalf("expected multi-wave ptr calls >=4 and refills >0, got ptrCalls=%d copyCalls=%d", dev.matVecPtrCalls, dev.copyCalls)
	}
}
