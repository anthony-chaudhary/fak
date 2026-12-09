package ggufload

import (
	"container/list"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

const (
	inkling2ExpertLRUEnv           = "FAK_INKLING2_EXPERT_LRU"
	inkling2ExpertLRUAdmitEnv      = "FAK_INKLING2_EXPERT_LRU_ADMIT"
	inkling2ExpertLRUHeadroom      = "FAK_INKLING2_LRU_RESERVE_BYTES"
	inkling2ExpertLRUFullEnv       = "FAK_INKLING2_LRU_FULL_LAYERS"
	inkling2ExpertLRUDemandHostEnv = "FAK_INKLING2_LRU_DEMAND_HOST"
	defaultLRUHeadroomReserve      = int64(6) << 30   // 6 GiB cap reserved for KV cache + CUDA graph
	minLRUHeadroomReserve          = int64(512) << 20 // 512 MiB floor on small GPUs
	defaultLRUFullLayers           = 16
)

type inkling2ExpertLRUMode int

const (
	inkling2ExpertLRUOff inkling2ExpertLRUMode = iota
	inkling2ExpertLRUOn
	inkling2ExpertLRUAuto
)

func inkling2ExpertLRUModeFor(lookup func(string) (string, bool)) inkling2ExpertLRUMode {
	if lookup == nil {
		return inkling2ExpertLRUAuto
	}
	v, ok := lookup(inkling2ExpertLRUEnv)
	if !ok {
		return inkling2ExpertLRUAuto
	}
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "", "auto":
		return inkling2ExpertLRUAuto
	case "1", "true", "on":
		return inkling2ExpertLRUOn
	default:
		return inkling2ExpertLRUOff
	}
}

func inkling2ExpertLRUEnabled(lookup func(string) (string, bool)) bool {
	return inkling2ExpertLRUModeFor(lookup) != inkling2ExpertLRUOff
}

// Inkling2ExpertLRUExplicitOn reports whether FAK_INKLING2_EXPERT_LRU is explicitly on; auto does not count.
func Inkling2ExpertLRUExplicitOn() bool {
	return inkling2ExpertLRUModeFor(os.LookupEnv) == inkling2ExpertLRUOn
}

func inkling2LRUDemandHostEnabled(lookup func(string) (string, bool)) bool {
	if lookup == nil {
		return true
	}
	v, ok := lookup(inkling2ExpertLRUDemandHostEnv)
	if !ok {
		return true
	}
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "0", "false", "off", "no":
		return false
	default:
		return true
	}
}

func inkling2LRUDemandHostActive(lookup func(string) (string, bool), admitThreshold, slotsPerLayer, expertsUsed int) bool {
	if !inkling2LRUDemandHostEnabled(lookup) {
		return false
	}
	if admitThreshold != 1 {
		return false
	}
	if expertsUsed > 0 && slotsPerLayer < expertsUsed {
		return false
	}
	return slotsPerLayer >= 1
}

func inkling2ExpertLRUAdmitThreshold(lookup func(string) (string, bool)) int {
	v, ok := lookup(inkling2ExpertLRUAdmitEnv)
	if !ok || strings.TrimSpace(v) == "" {
		return 1
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil || n < 1 {
		return 1
	}
	return n
}

func inkling2LRUReserveBytesAuto(lookup func(string) (string, bool), freeVRAM, budget int64) int64 {
	if lookup != nil {
		if v, ok := lookup(inkling2ExpertLRUHeadroom); ok && strings.TrimSpace(v) != "" {
			if n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64); err == nil && n >= 0 {
				return n
			}
		}
	}
	ref := freeVRAM
	if ref <= 0 {
		ref = budget
	}
	if ref <= 0 {
		return defaultLRUHeadroomReserve
	}
	r := ref / 4
	if r < minLRUHeadroomReserve {
		r = minLRUHeadroomReserve
	}
	if r > defaultLRUHeadroomReserve {
		r = defaultLRUHeadroomReserve
	}
	if r > ref/2 {
		r = ref / 2
	}
	return r
}

func inkling2LRUFullLayers(lookup func(string) (string, bool), totalLayers int) int {
	n := defaultLRUFullLayers
	if lookup != nil {
		if v, ok := lookup(inkling2ExpertLRUFullEnv); ok && strings.TrimSpace(v) != "" {
			if parsed, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && parsed >= 0 {
				n = parsed
			}
		}
	}
	if n > totalLayers {
		n = totalLayers
	}
	return n
}

// inkling2LRUFullLayersAuto sizes fullLayers dynamically from availVRAM and
// hostUsableRAM (negative when unknown) unless FAK_INKLING2_LRU_FULL_LAYERS is
// explicitly set.
func inkling2LRUFullLayersAuto(lookup func(string) (string, bool), totalLayers, numExperts, expertsUsed int, pairBytes, availVRAM, hostUsableRAM int64) int {
	if lookup != nil {
		if v, ok := lookup(inkling2ExpertLRUFullEnv); ok && strings.TrimSpace(v) != "" {
			if parsed, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && parsed >= 0 {
				if parsed > totalLayers {
					return totalLayers
				}
				return parsed
			}
		}
	}
	if totalLayers <= 0 || numExperts <= 0 || pairBytes <= 0 || availVRAM <= 0 {
		return 0
	}
	fullLayerBytes := int64(numExperts) * pairBytes

	minFull := 0
	if hostUsableRAM >= 0 {
		maxLRULayers := int(hostUsableRAM / fullLayerBytes)
		if maxLRULayers < totalLayers {
			minFull = totalLayers - maxLRULayers
		}
	}

	targetSlots := numExperts / 4
	if expertsUsed*2 > targetSlots {
		targetSlots = expertsUsed * 2
	}
	if targetSlots < 1 {
		targetSlots = 1
	}
	if targetSlots > numExperts {
		targetSlots = numExperts
	}

	for _, wantSlots := range []int{targetSlots, 1} {
		for f := totalLayers; f >= minFull; f-- {
			lruLayers := totalLayers - f
			rem := availVRAM - int64(f)*fullLayerBytes
			if rem < 0 {
				continue
			}
			if lruLayers == 0 {
				return f
			}
			if rem/int64(lruLayers)/pairBytes >= int64(wantSlots) {
				return f
			}
		}
	}
	return minFull
}

// ink2ExpertLRU manages a fixed-capacity per-layer LRU slot pool in VRAM.
// Slots 0..cap-1 live in a contiguous VRAM tensor; uncached experts fall back
// to their pinned mapped-host pointer so CUDA graph replay never breaks.
type ink2ExpertLRU struct {
	numExperts     int
	expertLimit    int
	admitThreshold int
	order          *list.List
	nodes          []*list.Element
	expertIdx      []int // expert id -> VRAM slot [0..expertLimit-1], or -1 if uncached
	slotOwner      []int // VRAM slot -> expert id
	missSeen       []int
	freeSlots      []int
	activeGen      int
	activeMark     []int

	hits    atomic.Int64
	misses  atomic.Int64
	refills atomic.Int64
}

func newInk2ExpertLRU(numExperts, expertLimit int) *ink2ExpertLRU {
	return newInk2ExpertLRUWithAdmit(numExperts, expertLimit, 1)
}

func newInk2ExpertLRUBase(numExperts, expertLimit, admitThreshold int) *ink2ExpertLRU {
	if expertLimit > numExperts {
		expertLimit = numExperts
	}
	if expertLimit < 0 {
		expertLimit = 0
	}
	if admitThreshold < 1 {
		admitThreshold = 1
	}
	l := &ink2ExpertLRU{
		numExperts:     numExperts,
		expertLimit:    expertLimit,
		admitThreshold: admitThreshold,
		order:          list.New(),
		nodes:          make([]*list.Element, numExperts),
		expertIdx:      make([]int, numExperts),
		slotOwner:      make([]int, expertLimit),
		missSeen:       make([]int, numExperts),
		activeMark:     make([]int, numExperts),
	}
	for i := range l.expertIdx {
		l.expertIdx[i] = -1
	}
	for s := range l.slotOwner {
		l.slotOwner[s] = -1
	}
	return l
}

func newInk2ExpertLRUWithAdmit(numExperts, expertLimit, admitThreshold int) *ink2ExpertLRU {
	l := newInk2ExpertLRUBase(numExperts, expertLimit, admitThreshold)
	for s := 0; s < l.expertLimit; s++ {
		l.expertIdx[s] = s
		l.slotOwner[s] = s
		l.nodes[s] = l.order.PushFront(s)
	}
	return l
}

func newInk2ExpertLRULazy(numExperts, expertLimit, admitThreshold int) *ink2ExpertLRU {
	l := newInk2ExpertLRUBase(numExperts, expertLimit, admitThreshold)
	if l.expertLimit > 0 {
		l.freeSlots = make([]int, l.expertLimit)
		for s := 0; s < l.expertLimit; s++ {
			l.freeSlots[s] = l.expertLimit - 1 - s
		}
	}
	return l
}

// access records a batch of routed expert IDs for one token and returns the
// (expertID, vramSlot, evictedExpertID) refills needed for misses.
type ink2SlotRefill struct {
	expertID int
	slot     int
	evicted  int
}

func (l *ink2ExpertLRU) access(ids []int32) []ink2SlotRefill {
	if l == nil || l.expertLimit <= 0 {
		return nil
	}
	l.activeGen++
	gen := l.activeGen
	for _, rawID := range ids {
		eid := int(rawID)
		if eid < 0 || eid >= l.numExperts {
			continue
		}
		l.activeMark[eid] = gen
		if l.expertIdx[eid] >= 0 {
			l.hits.Add(1)
			l.order.MoveToFront(l.nodes[eid])
		}
	}
	var refills []ink2SlotRefill
	for _, rawID := range ids {
		eid := int(rawID)
		if eid < 0 || eid >= l.numExperts || l.expertIdx[eid] >= 0 {
			continue
		}
		l.misses.Add(1)
		l.missSeen[eid]++
		if l.missSeen[eid] < l.admitThreshold {
			continue
		}
		l.missSeen[eid] = 0
		if len(l.freeSlots) == 0 {
			back := l.order.Back()
			if back == nil || l.activeMark[back.Value.(int)] == gen {
				continue
			}
		}
		refills = append(refills, l.admit(eid))
	}
	return refills
}

func (l *ink2ExpertLRU) admit(eid int) ink2SlotRefill {
	var slot int
	victim := -1
	if n := len(l.freeSlots); n > 0 {
		slot = l.freeSlots[n-1]
		l.freeSlots = l.freeSlots[:n-1]
	} else {
		back := l.order.Back()
		victim = back.Value.(int)
		slot = l.expertIdx[victim]
		l.order.Remove(back)
		l.nodes[victim] = nil
		l.expertIdx[victim] = -1
	}
	l.expertIdx[eid] = slot
	l.slotOwner[slot] = eid
	l.nodes[eid] = l.order.PushFront(eid)
	l.refills.Add(1)
	return ink2SlotRefill{
		expertID: eid,
		slot:     slot,
		evicted:  victim,
	}
}

func (l *ink2ExpertLRU) stats() (hits, misses, refills int64) {
	if l == nil {
		return 0, 0, 0
	}
	return l.hits.Load(), l.misses.Load(), l.refills.Load()
}

// ink2LayerLRUPool binds one layer's gateUp + down VRAM slot pools and device pointer tables.
type ink2LayerLRUPool struct {
	lru    *ink2ExpertLRU
	ptrDev compute.Inkling2ExpertPtrDevice
	gateUp *ink2ExpertBufStack
	down   *ink2ExpertBufStack
}

type ink2ExpertBufStack struct {
	devPtrs     unsafe.Pointer
	hostPtrs    []unsafe.Pointer
	mappedBase  unsafe.Pointer
	hostRaw     []byte
	demandHost  bool
	vramBase    unsafe.Pointer
	vramStack   compute.Tensor
	expertBytes int
}

func (p *ink2ExpertBufStack) mappedPtr(eid int) unsafe.Pointer {
	return unsafe.Add(p.mappedBase, eid*p.expertBytes)
}

func (p *ink2ExpertBufStack) uncachedPtr(eid int) unsafe.Pointer {
	if p.demandHost {
		return nil
	}
	return p.mappedPtr(eid)
}

func (p *ink2ExpertBufStack) vramPtr(slot int) unsafe.Pointer {
	return unsafe.Add(p.vramBase, slot*p.expertBytes)
}

func (p *ink2LayerLRUPool) apply(ids []int32) error {
	return p.applyRefills(p.lru.access(ids))
}

type inkling2LRULayout struct {
	fullLayers     int
	lruLayers      int
	fullLayerBytes int64
	fullTotalBytes int64
	lruAvailVRAM   int64
	slotsPerLayer  int
}

func inkling2PlanLRULayout(lookup func(string) (string, bool), layers, numExperts, expertsUsed int, pairBytes, availVRAM, hostUsableRAM int64) inkling2LRULayout {
	fullLayers := inkling2LRUFullLayersAuto(lookup, layers, numExperts, expertsUsed, pairBytes, availVRAM, hostUsableRAM)
	lruLayers := layers - fullLayers
	fullLayerBytes := int64(numExperts) * pairBytes
	fullTotalBytes := int64(fullLayers) * fullLayerBytes
	lruAvailVRAM := availVRAM - fullTotalBytes
	slotsPerLayer := 0
	if lruLayers > 0 && lruAvailVRAM > 0 {
		slotsPerLayer = int((lruAvailVRAM / int64(lruLayers)) / pairBytes)
		if slotsPerLayer > numExperts {
			slotsPerLayer = numExperts
		}
	}
	return inkling2LRULayout{
		fullLayers:     fullLayers,
		lruLayers:      lruLayers,
		fullLayerBytes: fullLayerBytes,
		fullTotalBytes: fullTotalBytes,
		lruAvailVRAM:   lruAvailVRAM,
		slotsPerLayer:  slotsPerLayer,
	}
}

func inkling2HostUsableRAM() int64 {
	if inkling2HostMemoryProbe == nil {
		return -1
	}
	total, avail, known := inkling2HostMemoryProbe()
	if !known || avail < 0 || avail == compute.FreeUnknown {
		return -1
	}
	return max(0, avail-inkling2RAMHeadroom(total))
}

// bindExpertLRUPool sets up a per-layer VRAM LRU expert slot pool across
// all MoE layers when FAK_INKLING2_EXPERT_LRU is 1/true/on, or auto (default
// when unset/empty) when mapped-host experts are needed and the backend supports
// MappedHostWeightUploader + Inkling2ExpertPtrDevice.
func (s *inkling2DeviceSet) bindExpertLRUPool(m *Inkling2LoopModel, budget int64) (bool, error) {
	mode := inkling2ExpertLRUModeFor(os.LookupEnv)
	if mode == inkling2ExpertLRUOff {
		return false, nil
	}
	if mode == inkling2ExpertLRUAuto {
		if s.placement.ColdLayers == 0 || BackendSharesHostRAM(s.be) {
			return false, nil
		}
	}
	uploader, okMap := s.be.(compute.MappedHostWeightUploader)
	ptrDev, okPtr := s.be.(compute.Inkling2ExpertPtrDevice)
	if !okPtr || (!okMap && !inkling2LRUDemandHostEnabled(os.LookupEnv)) {
		if mode == inkling2ExpertLRUAuto {
			return false, nil
		}
		return false, fmt.Errorf("inkling2: %s requires mapped-host + expert-ptr backend support", inkling2ExpertLRUEnv)
	}
	layers := len(m.Weights.Layers)
	if layers == 0 {
		return false, nil
	}
	pairBytes, err := s.measureExpertLRUPairBytes(m)
	if err != nil || pairBytes <= 0 {
		return false, err
	}
	_, freeVRAM, vramKnown := compute.DeviceMemoryInfo(s.be)
	if !vramKnown || freeVRAM == compute.FreeUnknown || freeVRAM <= 0 {
		freeVRAM = 0
	}
	reserve := inkling2LRUReserveBytesAuto(os.LookupEnv, freeVRAM, budget)
	hostUsableRAM := inkling2HostUsableRAM()
	numExperts := m.HP.Experts
	if mode == inkling2ExpertLRUAuto {
		availVRAM := budget - s.placement.DenseBytes - reserve
		if availVRAM <= 0 {
			return false, nil
		}
		layout := inkling2PlanLRULayout(os.LookupEnv, layers, numExperts, m.HP.ExpertsUsed, pairBytes, availVRAM, hostUsableRAM)
		if layout.lruAvailVRAM < 0 || (layout.lruLayers > 0 && (layout.lruAvailVRAM == 0 || layout.slotsPerLayer < 1)) {
			return false, nil
		}
		if layout.lruLayers > 0 && hostUsableRAM >= 0 && int64(layout.lruLayers)*layout.fullLayerBytes > hostUsableRAM {
			return false, nil
		}
	}
	denseOnly := make([]bool, layers)
	if err := s.uploadStreamed(m, denseOnly, inkling2UploadReadaheadOn(s.be), 0, nil); err != nil {
		return false, err
	}
	availVRAM := budget - s.placement.DenseBytes - reserve
	if availVRAM <= 0 {
		return false, fmt.Errorf("inkling2: LRU pool has no VRAM after dense (%d) + reserve (%d) within budget (%d)", s.placement.DenseBytes, reserve, budget)
	}
	layout := inkling2PlanLRULayout(os.LookupEnv, layers, numExperts, m.HP.ExpertsUsed, pairBytes, availVRAM, hostUsableRAM)
	if layout.lruAvailVRAM < 0 || (layout.lruLayers > 0 && layout.lruAvailVRAM == 0) {
		return false, fmt.Errorf("inkling2: LRU pool has no VRAM for %d LRU layers after %d full layers (%d B) within %d B", layout.lruLayers, layout.fullLayers, layout.fullTotalBytes, availVRAM)
	}
	if layout.lruLayers > 0 && layout.slotsPerLayer < 1 {
		return false, fmt.Errorf("inkling2: LRU pool slotsPerLayer=%d (<1); reduce %s or %s", layout.slotsPerLayer, inkling2ExpertLRUFullEnv, inkling2ExpertLRUHeadroom)
	}
	admitThreshold := inkling2ExpertLRUAdmitThreshold(os.LookupEnv)
	demandHost := inkling2LRUDemandHostActive(os.LookupEnv, admitThreshold, layout.slotsPerLayer, m.HP.ExpertsUsed)
	if !demandHost && !okMap {
		return false, fmt.Errorf("inkling2: %s requires mapped-host + expert-ptr backend support", inkling2ExpertLRUEnv)
	}
	totalMappedBytes, totalVRAMSlotsBytes, err := s.bindAllExpertLRULayers(m, uploader, ptrDev, layout, numExperts, admitThreshold, okMap, demandHost)
	if err != nil {
		return false, err
	}
	s.placement.ResidentLayers = layers
	s.placement.ResidentBytes = totalVRAMSlotsBytes
	s.placement.ColdLayers = 0
	s.placement.ColdBytes = 0
	s.placement.MappedHostStacks = layout.lruLayers * 2
	s.placement.MappedHostBytes = totalMappedBytes
	s.placement.RAMBytes, s.placement.NVMeBytes = 0, 0
	s.placement.RAMLayers, s.placement.NVMeLayers = 0, 0
	if err := ptrDev.Ink2StreamSync(); err != nil {
		return false, err
	}
	hostKind := "mapped-host"
	if demandHost {
		hostKind = "demand-paged mmap"
	}
	fmt.Fprintf(os.Stderr, "inkling2 expert-lru: %d full VRAM layers + %d LRU layers x %d/%d slots/layer (%.2f GiB VRAM, %.2f GiB %s)\n",
		layout.fullLayers, layout.lruLayers, layout.slotsPerLayer, numExperts, inkling2GiB(totalVRAMSlotsBytes), inkling2GiB(totalMappedBytes), hostKind)
	return true, nil
}

func (s *inkling2DeviceSet) measureExpertLRUPairBytes(m *Inkling2LoopModel) (int64, error) {
	var pairBytes int64
	for _, e := range []model.Inkling2LoopExperts{m.Weights.Layers[0].GateUp, m.Weights.Layers[0].Down} {
		if q, ok := e.(*inkling2QuantExperts); ok {
			_, _, nbytes, err := inkling2MappedExpertSource(s.be, q)
			if err != nil {
				return 0, err
			}
			pairBytes += int64(nbytes / q.experts)
		}
	}
	return pairBytes, nil
}

func (s *inkling2DeviceSet) bindAllExpertLRULayers(
	m *Inkling2LoopModel,
	uploader compute.MappedHostWeightUploader,
	ptrDev compute.Inkling2ExpertPtrDevice,
	layout inkling2LRULayout,
	numExperts, admitThreshold int,
	okMap, demandHost bool,
) (int64, int64, error) {
	var totalMappedBytes, totalVRAMSlotsBytes int64
	for il := range m.Weights.Layers {
		lw := &m.Weights.Layers[il]
		if il < layout.fullLayers {
			var err error
			if lw.GateUp, err = s.experts(lw.GateUp); err != nil {
				return 0, 0, err
			}
			if lw.Down, err = s.experts(lw.Down); err != nil {
				return 0, 0, err
			}
			totalVRAMSlotsBytes += layout.fullLayerBytes
			continue
		}
		var lru *ink2ExpertLRU
		if demandHost {
			lru = newInk2ExpertLRULazy(numExperts, layout.slotsPerLayer, admitThreshold)
		} else {
			lru = newInk2ExpertLRUWithAdmit(numExperts, layout.slotsPerLayer, admitThreshold)
		}
		pool := &ink2LayerLRUPool{lru: lru, ptrDev: ptrDev}
		for _, target := range []struct {
			dst      *model.Inkling2LoopExperts
			isGateUp bool
		}{
			{&lw.GateUp, true},
			{&lw.Down, false},
		} {
			mapped, vram, err := s.bindExpertLRUStack(uploader, ptrDev, pool, target.dst, il, layout.slotsPerLayer, okMap, demandHost, target.isGateUp)
			if err != nil {
				return 0, 0, err
			}
			totalMappedBytes += mapped
			totalVRAMSlotsBytes += vram
		}
		s.lruPools = append(s.lruPools, pool)
	}
	return totalMappedBytes, totalVRAMSlotsBytes, nil
}

func (s *inkling2DeviceSet) bindExpertLRUStack(
	uploader compute.MappedHostWeightUploader,
	ptrDev compute.Inkling2ExpertPtrDevice,
	pool *ink2LayerLRUPool,
	dst *model.Inkling2LoopExperts,
	il, slotsPerLayer int,
	okMap, demandHost, isGateUp bool,
) (int64, int64, error) {
	q, ok := (*dst).(*inkling2QuantExperts)
	if !ok {
		return 0, 0, fmt.Errorf("inkling2: LRU pool expects packed experts, got %T", *dst)
	}
	source, padK, nbytes, err := inkling2MappedExpertSource(s.be, q)
	if err != nil {
		return 0, 0, err
	}
	expertBytes := nbytes / q.experts
	useDemand := demandHost && len(q.raw) == nbytes && len(q.raw) > 0
	var mappedRoot compute.Tensor
	var mappedBase unsafe.Pointer
	var hostRaw []byte
	if useDemand {
		hostRaw = q.raw
		mappedBase = unsafe.Pointer(&hostRaw[0])
	} else {
		if !okMap {
			return 0, 0, fmt.Errorf("inkling2: mapped-host backend required for layer %d format %v", il, q.typ)
		}
		var mapped bool
		mappedRoot, mapped, err = uploader.UploadMappedHostWeight(source, source.Dtype, int64(nbytes))
		if err != nil {
			return 0, 0, err
		}
		if !mapped {
			return 0, 0, fmt.Errorf("inkling2: mapped-host allocation declined layer %d (%d bytes)", il, nbytes)
		}
		s.keep(mappedRoot)
		mappedBase = ptrDev.Ink2TensorBasePtr(mappedRoot)
	}

	slotShape := []int{slotsPerLayer * q.rows, padK}
	zeroRaw := make([]byte, slotsPerLayer*expertBytes)
	var slotHost compute.Tensor
	if q.typ == TensorQ3_K {
		slotHost = compute.NewQ3K(s.be, slotShape, zeroRaw)
	} else {
		slotHost = compute.NewRawIQ(s.be, source.Dtype, slotShape, zeroRaw)
	}
	vramPool := s.be.Upload(slotHost, source.Dtype)
	s.keep(vramPool)

	devPtrs, err := ptrDev.Ink2PtrTableAlloc(q.experts)
	if err != nil {
		return 0, 0, err
	}
	s.cleanup = append(s.cleanup, func() { ptrDev.Ink2PtrTableFree(devPtrs) })

	vramBase := ptrDev.Ink2TensorBasePtr(vramPool)
	st := &ink2ExpertBufStack{
		devPtrs:     devPtrs,
		hostPtrs:    make([]unsafe.Pointer, q.experts),
		mappedBase:  mappedBase,
		hostRaw:     hostRaw,
		demandHost:  useDemand,
		vramBase:    vramBase,
		vramStack:   vramPool,
		expertBytes: expertBytes,
	}
	if !demandHost {
		for e := 0; e < q.experts; e++ {
			if e < slotsPerLayer {
				dstPtr := st.vramPtr(e)
				srcPtr := st.mappedPtr(e)
				if err := ptrDev.Ink2CopyExpertAsync(dstPtr, srcPtr, expertBytes); err != nil {
					return 0, 0, err
				}
				st.hostPtrs[e] = dstPtr
			} else {
				st.hostPtrs[e] = st.uncachedPtr(e)
			}
		}
	} else if !useDemand {
		for e := 0; e < q.experts; e++ {
			st.hostPtrs[e] = st.uncachedPtr(e)
		}
	}
	if err := ptrDev.Ink2PtrTableWrite(devPtrs, st.hostPtrs); err != nil {
		return 0, 0, err
	}
	if isGateUp {
		pool.gateUp = st
	} else {
		pool.down = st
	}
	stackTensor := mappedRoot
	if useDemand {
		stackTensor = vramPool
		stackTensor.Shape = []int{q.experts * q.rows, padK}
	}
	*dst = &inkling2DeviceExperts{
		be:          s.be,
		stack:       stackTensor,
		devPtrs:     devPtrs,
		pool:        pool,
		demandPaged: useDemand,
		rows:        q.rows,
		cols:        q.cols,
		padK:        padK,
	}
	return int64(nbytes), int64(slotsPerLayer * expertBytes), nil
}
