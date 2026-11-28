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
	inkling2ExpertLRUEnv       = "FAK_INKLING2_EXPERT_LRU"
	inkling2ExpertLRUAdmitEnv  = "FAK_INKLING2_EXPERT_LRU_ADMIT"
	inkling2ExpertLRUHeadroom  = "FAK_INKLING2_LRU_RESERVE_BYTES"
	inkling2ExpertLRUFullEnv   = "FAK_INKLING2_LRU_FULL_LAYERS"
	defaultLRUHeadroomReserve  = int64(6) << 30 // 6 GiB reserved for KV cache + CUDA graph
	defaultLRUFullLayers       = 16
)

func inkling2ExpertLRUEnabled(lookup func(string) (string, bool)) bool {
	v, ok := lookup(inkling2ExpertLRUEnv)
	return ok && strings.TrimSpace(v) == "1"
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

func inkling2LRUReserveBytes(lookup func(string) (string, bool)) int64 {
	if v, ok := lookup(inkling2ExpertLRUHeadroom); ok && strings.TrimSpace(v) != "" {
		if n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64); err == nil && n >= 0 {
			return n
		}
	}
	return defaultLRUHeadroomReserve
}

func inkling2LRUFullLayers(lookup func(string) (string, bool), totalLayers int) int {
	n := defaultLRUFullLayers
	if v, ok := lookup(inkling2ExpertLRUFullEnv); ok && strings.TrimSpace(v) != "" {
		if parsed, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && parsed >= 0 {
			n = parsed
		}
	}
	if n > totalLayers {
		n = totalLayers
	}
	return n
}

// ink2ExpertLRU manages a fixed-capacity per-layer LRU slot pool in VRAM.
// Slots 0..cap-1 live in a contiguous VRAM tensor; uncached experts fall back
// to their pinned mapped-host pointer so CUDA graph replay never breaks.
type ink2ExpertLRU struct {
	numExperts     int
	capSlots       int
	admitThreshold int
	order          *list.List
	nodes          []*list.Element
	slotOf         []int // expert id -> VRAM slot [0..capSlots-1], or -1 if uncached
	slotOwner      []int // VRAM slot -> expert id
	missSeen       []int

	hits    atomic.Int64
	misses  atomic.Int64
	refills atomic.Int64
}

func newInk2ExpertLRU(numExperts, capSlots int) *ink2ExpertLRU {
	return newInk2ExpertLRUWithAdmit(numExperts, capSlots, 1)
}

func newInk2ExpertLRUWithAdmit(numExperts, capSlots, admitThreshold int) *ink2ExpertLRU {
	if capSlots > numExperts {
		capSlots = numExperts
	}
	if capSlots < 0 {
		capSlots = 0
	}
	if admitThreshold < 1 {
		admitThreshold = 1
	}
	l := &ink2ExpertLRU{
		numExperts:     numExperts,
		capSlots:       capSlots,
		admitThreshold: admitThreshold,
		order:          list.New(),
		nodes:          make([]*list.Element, numExperts),
		slotOf:         make([]int, numExperts),
		slotOwner:      make([]int, capSlots),
		missSeen:       make([]int, numExperts),
	}
	for i := range l.slotOf {
		l.slotOf[i] = -1
	}
	for s := 0; s < capSlots; s++ {
		l.slotOf[s] = s
		l.slotOwner[s] = s
		l.nodes[s] = l.order.PushFront(s)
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
	if l == nil || l.capSlots <= 0 {
		return nil
	}
	var refills []ink2SlotRefill
	for _, rawID := range ids {
		eid := int(rawID)
		if eid < 0 || eid >= l.numExperts {
			continue
		}
		if l.slotOf[eid] >= 0 {
			l.hits.Add(1)
			l.order.MoveToFront(l.nodes[eid])
			continue
		}
		l.misses.Add(1)
		l.missSeen[eid]++
		if l.missSeen[eid] < l.admitThreshold {
			continue
		}
		l.missSeen[eid] = 0
		back := l.order.Back()
		victim := back.Value.(int)
		slot := l.slotOf[victim]
		l.order.Remove(back)
		l.nodes[victim] = nil
		l.slotOf[victim] = -1

		l.slotOf[eid] = slot
		l.slotOwner[slot] = eid
		l.nodes[eid] = l.order.PushFront(eid)
		l.refills.Add(1)
		refills = append(refills, ink2SlotRefill{
			expertID: eid,
			slot:     slot,
			evicted:  victim,
		})
	}
	return refills
}

func (l *ink2ExpertLRU) stats() (hits, misses, refills int64) {
	if l == nil {
		return 0, 0, 0
	}
	return l.hits.Load(), l.misses.Load(), l.refills.Load()
}

// ink2LayerLRUPool binds one layer's gateUp + down VRAM slot pools and device pointer tables.
type ink2LayerLRUPool struct {
	lru          *ink2ExpertLRU
	ptrDev       compute.Inkling2ExpertPtrDevice
	gateUp       *ink2ExpertPoolStack
	down         *ink2ExpertPoolStack
}

type ink2ExpertPoolStack struct {
	devPtrs     unsafe.Pointer
	hostPtrs    []unsafe.Pointer
	mappedBase  unsafe.Pointer
	vramBase    unsafe.Pointer
	expertBytes int
}

func (p *ink2ExpertPoolStack) mappedPtr(eid int) unsafe.Pointer {
	return unsafe.Add(p.mappedBase, eid*p.expertBytes)
}

func (p *ink2ExpertPoolStack) vramPtr(slot int) unsafe.Pointer {
	return unsafe.Add(p.vramBase, slot*p.expertBytes)
}

func (p *ink2LayerLRUPool) apply(ids []int32) error {
	refills := p.lru.access(ids)
	if len(refills) == 0 {
		return nil
	}
	for _, r := range refills {
		for _, st := range []*ink2ExpertPoolStack{p.gateUp, p.down} {
			if st == nil {
				continue
			}
			dst := st.vramPtr(r.slot)
			src := st.mappedPtr(r.expertID)
			if err := p.ptrDev.Ink2CopyExpertAsync(dst, src, st.expertBytes); err != nil {
				return err
			}
			st.hostPtrs[r.evicted] = st.mappedPtr(r.evicted)
			st.hostPtrs[r.expertID] = dst
		}
	}
	for _, st := range []*ink2ExpertPoolStack{p.gateUp, p.down} {
		if st == nil {
			continue
		}
		if err := p.ptrDev.Ink2PtrTableWrite(st.devPtrs, st.hostPtrs); err != nil {
			return err
		}
	}
	return nil
}

// bindInkling2ExpertLRUPool sets up a per-layer VRAM LRU expert slot pool across
// all MoE layers when FAK_INKLING2_EXPERT_LRU=1 and the backend supports
// MappedHostWeightUploader + Inkling2ExpertPtrDevice.
func (s *inkling2DeviceSet) bindExpertLRUPool(m *Inkling2LoopModel, budget int64) (bool, error) {
	if !inkling2ExpertLRUEnabled(os.LookupEnv) {
		return false, nil
	}
	uploader, okMap := s.be.(compute.MappedHostWeightUploader)
	ptrDev, okPtr := s.be.(compute.Inkling2ExpertPtrDevice)
	if !okMap || !okPtr {
		return false, fmt.Errorf("inkling2: %s requires mapped-host + expert-ptr backend support", inkling2ExpertLRUEnv)
	}
	layers := len(m.Weights.Layers)
	if layers == 0 {
		return false, nil
	}

	// Upload dense weights first so we know exact remaining VRAM for expert slots.
	denseOnly := make([]bool, layers)
	if err := s.uploadStreamed(m, denseOnly, inkling2UploadReadaheadOn(s.be), 0, nil); err != nil {
		return false, err
	}

	denseBytes := s.placement.DenseBytes
	reserve := inkling2LRUReserveBytes(os.LookupEnv)
	availVRAM := budget - denseBytes - reserve
	if availVRAM <= 0 {
		return false, fmt.Errorf("inkling2: LRU pool has no VRAM after dense (%d) + reserve (%d) within budget (%d)", denseBytes, reserve, budget)
	}

	// Compute per-expert bytes for gateUp + down on layer 0 (uniform across layers).
	var pairBytes int64
	for _, e := range []model.Inkling2LoopExperts{m.Weights.Layers[0].GateUp, m.Weights.Layers[0].Down} {
		if q, ok := e.(*inkling2QuantExperts); ok {
			_, _, nbytes, err := inkling2MappedExpertSource(s.be, q)
			if err != nil {
				return false, err
			}
			pairBytes += int64(nbytes / q.experts)
		}
	}
	if pairBytes <= 0 {
		return false, nil
	}
	numExperts := m.HP.Experts
	fullLayers := inkling2LRUFullLayers(os.LookupEnv, layers)
	lruLayers := layers - fullLayers
	fullLayerBytes := int64(numExperts) * pairBytes
	fullTotalBytes := int64(fullLayers) * fullLayerBytes
	lruAvailVRAM := availVRAM - fullTotalBytes
	if lruLayers > 0 && lruAvailVRAM <= 0 {
		return false, fmt.Errorf("inkling2: LRU pool has no VRAM for %d LRU layers after %d full layers (%d B) within %d B", lruLayers, fullLayers, fullTotalBytes, availVRAM)
	}
	slotsPerLayer := 0
	if lruLayers > 0 {
		slotsPerLayer = int((lruAvailVRAM / int64(lruLayers)) / pairBytes)
		if slotsPerLayer > numExperts {
			slotsPerLayer = numExperts
		}
		if slotsPerLayer < 1 {
			return false, fmt.Errorf("inkling2: LRU pool slotsPerLayer=%d (<1); reduce %s or %s", slotsPerLayer, inkling2ExpertLRUFullEnv, inkling2ExpertLRUHeadroom)
		}
	}

	admitThreshold := inkling2ExpertLRUAdmitThreshold(os.LookupEnv)
	var totalMappedBytes, totalVRAMSlotsBytes int64
	for il := range m.Weights.Layers {
		lw := &m.Weights.Layers[il]
		if il < fullLayers {
			var err error
			if lw.GateUp, err = s.experts(lw.GateUp); err != nil {
				return false, err
			}
			if lw.Down, err = s.experts(lw.Down); err != nil {
				return false, err
			}
			totalVRAMSlotsBytes += fullLayerBytes
			continue
		}
		lru := newInk2ExpertLRUWithAdmit(numExperts, slotsPerLayer, admitThreshold)
		pool := &ink2LayerLRUPool{lru: lru, ptrDev: ptrDev}

		bindOne := func(dst *model.Inkling2LoopExperts, isGateUp bool) error {
			q, ok := (*dst).(*inkling2QuantExperts)
			if !ok {
				return fmt.Errorf("inkling2: LRU pool expects packed experts, got %T", *dst)
			}
			source, padK, nbytes, err := inkling2MappedExpertSource(s.be, q)
			if err != nil {
				return err
			}
			expertBytes := nbytes / q.experts
			mappedRoot, ok, err := uploader.UploadMappedHostWeight(source, source.Dtype, int64(nbytes))
			if err != nil {
				return err
			}
			if !ok {
				return fmt.Errorf("inkling2: mapped-host allocation declined layer %d (%d bytes)", il, nbytes)
			}
			s.keep(mappedRoot)
			totalMappedBytes += int64(nbytes)

			// Allocate VRAM slot buffer for slotsPerLayer experts.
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
			totalVRAMSlotsBytes += int64(slotsPerLayer * expertBytes)

			devPtrs, err := ptrDev.Ink2PtrTableAlloc(q.experts)
			if err != nil {
				return err
			}
			s.cleanup = append(s.cleanup, func() { ptrDev.Ink2PtrTableFree(devPtrs) })

			mappedBase := ptrDev.Ink2TensorBasePtr(mappedRoot)
			vramBase := ptrDev.Ink2TensorBasePtr(vramPool)
			st := &ink2ExpertPoolStack{
				devPtrs:     devPtrs,
				hostPtrs:    make([]unsafe.Pointer, q.experts),
				mappedBase:  mappedBase,
				vramBase:    vramBase,
				expertBytes: expertBytes,
			}
			for e := 0; e < q.experts; e++ {
				if e < slotsPerLayer {
					dstPtr := st.vramPtr(e)
					srcPtr := st.mappedPtr(e)
					if err := ptrDev.Ink2CopyExpertAsync(dstPtr, srcPtr, expertBytes); err != nil {
						return err
					}
					st.hostPtrs[e] = dstPtr
				} else {
					st.hostPtrs[e] = st.mappedPtr(e)
				}
			}
			if err := ptrDev.Ink2PtrTableWrite(devPtrs, st.hostPtrs); err != nil {
				return err
			}
			if isGateUp {
				pool.gateUp = st
			} else {
				pool.down = st
			}
			*dst = &inkling2DeviceExperts{
				be:      s.be,
				stack:   mappedRoot,
				devPtrs: devPtrs,
				pool:    pool,
				rows:    q.rows,
				cols:    q.cols,
				padK:    padK,
			}
			return nil
		}

		if err := bindOne(&lw.GateUp, true); err != nil {
			return false, err
		}
		if err := bindOne(&lw.Down, false); err != nil {
			return false, err
		}
		s.lruPools = append(s.lruPools, pool)
	}

	s.placement.ResidentLayers = layers
	s.placement.ResidentBytes = totalVRAMSlotsBytes
	s.placement.ColdLayers = 0
	s.placement.ColdBytes = 0
	s.placement.MappedHostStacks = lruLayers * 2
	s.placement.MappedHostBytes = totalMappedBytes
	s.placement.RAMBytes, s.placement.NVMeBytes = 0, 0
	s.placement.RAMLayers, s.placement.NVMeLayers = 0, 0
	if err := ptrDev.Ink2StreamSync(); err != nil {
		return false, err
	}
	fmt.Fprintf(os.Stderr, "inkling2 expert-lru: %d full VRAM layers + %d LRU layers x %d/%d slots/layer (%.2f GiB VRAM, %.2f GiB mapped-host)\n",
		fullLayers, lruLayers, slotsPerLayer, numExperts, inkling2GiB(totalVRAMSlotsBytes), inkling2GiB(totalMappedBytes))
	return true, nil
}
