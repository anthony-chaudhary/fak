package compute

import (
	"container/list"
	"fmt"
	"sync"
	"sync/atomic"
	"unsafe"
)

// ExpertPoolSizingConfig describes the memory budget and MoE topology used to
// size per-layer VRAM expert slot pools across model families (Qwen3-MoE,
// DeepSeek-V3/R1, GLM-MoE, Mixtral, and Inkling2).
type ExpertPoolSizingConfig struct {
	TotalVRAMBytes int64
	DenseBytes     int64
	ReserveBytes   int64
	HeadroomRatio  float64
	NumMoELayers   int
	NumExperts     int
	ExpertBytes    int64
	FullLayers     int
}

// ExpertPoolSizing holds the computed per-layer slot counts and memory
// breakdown for a multi-layer MoE LRU pool.
type ExpertPoolSizing struct {
	AvailableVRAMBytes   int64
	FullLayers           int
	LRULayers            int
	SlotsPerLayer        int
	FullLayerBytes       int64
	TotalFullVRAMBytes   int64
	TotalLRUVRAMBytes    int64
	TotalMappedHostBytes int64
	AllResident          bool
}

// ComputeExpertPoolSizing computes how many VRAM expert slots each LRU MoE
// layer can hold after accounting for dense weights, VRAM headroom/reserve,
// and fully-resident MoE layers.
func ComputeExpertPoolSizing(cfg ExpertPoolSizingConfig) (ExpertPoolSizing, error) {
	if cfg.TotalVRAMBytes <= 0 {
		return ExpertPoolSizing{}, fmt.Errorf("expert_slot_pool: TotalVRAMBytes must be > 0, got %d", cfg.TotalVRAMBytes)
	}
	if cfg.DenseBytes < 0 || cfg.ReserveBytes < 0 {
		return ExpertPoolSizing{}, fmt.Errorf("expert_slot_pool: DenseBytes (%d) and ReserveBytes (%d) must be >= 0", cfg.DenseBytes, cfg.ReserveBytes)
	}
	if cfg.NumMoELayers < 0 {
		return ExpertPoolSizing{}, fmt.Errorf("expert_slot_pool: NumMoELayers must be >= 0, got %d", cfg.NumMoELayers)
	}
	if cfg.NumExperts <= 0 {
		return ExpertPoolSizing{}, fmt.Errorf("expert_slot_pool: NumExperts must be > 0, got %d", cfg.NumExperts)
	}
	if cfg.ExpertBytes <= 0 {
		return ExpertPoolSizing{}, fmt.Errorf("expert_slot_pool: ExpertBytes must be > 0, got %d", cfg.ExpertBytes)
	}

	budgetAfterReserve := BudgetAfterHeadroomFloor(cfg.TotalVRAMBytes, cfg.HeadroomRatio, cfg.ReserveBytes)
	avail := budgetAfterReserve - cfg.DenseBytes
	if cfg.NumMoELayers == 0 {
		if avail < 0 {
			avail = 0
		}
		return ExpertPoolSizing{
			AvailableVRAMBytes: avail,
			AllResident:        true,
		}, nil
	}
	if avail <= 0 {
		return ExpertPoolSizing{}, fmt.Errorf("expert_slot_pool: no VRAM remaining after dense (%d) + reserve (%d) within %d", cfg.DenseBytes, cfg.ReserveBytes, cfg.TotalVRAMBytes)
	}

	fullLayers := cfg.FullLayers
	if fullLayers < 0 {
		fullLayers = 0
	}
	if fullLayers > cfg.NumMoELayers {
		fullLayers = cfg.NumMoELayers
	}
	lruLayers := cfg.NumMoELayers - fullLayers

	fullLayerBytes := int64(cfg.NumExperts) * cfg.ExpertBytes
	totalFullBytes := int64(fullLayers) * fullLayerBytes
	lruAvail := avail - totalFullBytes
	if lruLayers > 0 && lruAvail <= 0 {
		return ExpertPoolSizing{}, fmt.Errorf("expert_slot_pool: no VRAM for %d LRU layers after %d full layers (%d B) within %d B", lruLayers, fullLayers, totalFullBytes, avail)
	}

	slotsPerLayer := cfg.NumExperts
	if lruLayers > 0 {
		slotsPerLayer = int((lruAvail / int64(lruLayers)) / cfg.ExpertBytes)
		if slotsPerLayer > cfg.NumExperts {
			slotsPerLayer = cfg.NumExperts
		}
		if slotsPerLayer < 1 {
			return ExpertPoolSizing{}, fmt.Errorf("expert_slot_pool: slotsPerLayer=%d (<1) for %d LRU layers (avail=%d B, expertBytes=%d B)", slotsPerLayer, lruLayers, lruAvail, cfg.ExpertBytes)
		}
	}

	totalLRUBytes := int64(lruLayers) * int64(slotsPerLayer) * cfg.ExpertBytes
	totalMappedBytes := int64(lruLayers) * fullLayerBytes
	return ExpertPoolSizing{
		AvailableVRAMBytes:   avail,
		FullLayers:           fullLayers,
		LRULayers:            lruLayers,
		SlotsPerLayer:        slotsPerLayer,
		FullLayerBytes:       fullLayerBytes,
		TotalFullVRAMBytes:   totalFullBytes,
		TotalLRUVRAMBytes:    totalLRUBytes,
		TotalMappedHostBytes: totalMappedBytes,
		AllResident:          lruLayers == 0 || slotsPerLayer == cfg.NumExperts,
	}, nil
}

// ExpertSlotRefill describes a single VRAM slot eviction and refill produced by
// an Access call.
type ExpertSlotRefill struct {
	ExpertID        int
	Slot            int
	EvictedExpertID int
}

// ExpertSlotStats holds cumulative hit, miss, refill, and blocked-eviction
// counters for an ExpertSlotPool.
type ExpertSlotStats struct {
	Hits            int64
	Misses          int64
	Refills         int64
	EvictionBlocked int64
}

// ExpertSlotPool manages a fixed-capacity per-layer LRU slot pool in VRAM.
// Slots 0..expertLimit-1 are initially populated with experts 0..expertLimit-1.
// Eviction never evicts an expert ID that is active in the same Access batch.
type ExpertSlotPool struct {
	mu             sync.Mutex
	numExperts     int
	expertLimit    int
	admitThreshold int

	order      *list.List
	nodes      []*list.Element
	expertIdx  []int // expertID -> VRAM slot [0..expertLimit-1], or -1 if uncached
	slotOwner  []int // VRAM slot -> expertID, or -1 if empty
	missSeen   []int
	batchEpoch []uint64
	epoch      uint64

	hits            atomic.Int64
	misses          atomic.Int64
	refills         atomic.Int64
	evictionBlocked atomic.Int64
}

// NewExpertSlotPool creates a thread-safe LRU slot pool with admitThreshold=1.
func NewExpertSlotPool(numExperts, expertLimit int) *ExpertSlotPool {
	return NewExpertSlotPoolWithAdmit(numExperts, expertLimit, 1)
}

// NewExpertSlotPoolWithAdmit creates a thread-safe LRU slot pool that admits a
// cold expert after admitThreshold misses.
func NewExpertSlotPoolWithAdmit(numExperts, expertLimit, admitThreshold int) *ExpertSlotPool {
	if numExperts < 0 {
		numExperts = 0
	}
	if expertLimit > numExperts {
		expertLimit = numExperts
	}
	if expertLimit < 0 {
		expertLimit = 0
	}
	if admitThreshold < 1 {
		admitThreshold = 1
	}

	p := &ExpertSlotPool{
		numExperts:     numExperts,
		expertLimit:    expertLimit,
		admitThreshold: admitThreshold,
		order:          list.New(),
		nodes:          make([]*list.Element, numExperts),
		expertIdx:      make([]int, numExperts),
		slotOwner:      make([]int, expertLimit),
		missSeen:       make([]int, numExperts),
		batchEpoch:     make([]uint64, numExperts),
	}
	for i := range p.expertIdx {
		p.expertIdx[i] = -1
	}
	for s := 0; s < expertLimit; s++ {
		p.expertIdx[s] = s
		p.slotOwner[s] = s
		p.nodes[s] = p.order.PushFront(s)
	}
	return p
}

// NumExperts returns the total number of experts in the layer.
func (p *ExpertSlotPool) NumExperts() int { return p.numExperts }

// ExpertLimit returns the number of VRAM slots managed by the pool.
func (p *ExpertSlotPool) ExpertLimit() int { return p.expertLimit }

// AdmitThreshold returns the miss threshold required before admitting an expert.
func (p *ExpertSlotPool) AdmitThreshold() int { return p.admitThreshold }

// SlotOf returns the VRAM slot holding expertID, or -1 if uncached/out-of-range.
func (p *ExpertSlotPool) SlotOf(expertID int) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	if expertID < 0 || expertID >= p.numExperts {
		return -1
	}
	return p.expertIdx[expertID]
}

// SlotOwner returns the expertID currently occupying slot, or -1 if out-of-range.
func (p *ExpertSlotPool) SlotOwner(slot int) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	if slot < 0 || slot >= p.expertLimit {
		return -1
	}
	return p.slotOwner[slot]
}

// Stats returns a snapshot of the pool's hit, miss, refill, and blocked-eviction counters.
func (p *ExpertSlotPool) Stats() ExpertSlotStats {
	if p == nil {
		return ExpertSlotStats{}
	}
	return ExpertSlotStats{
		Hits:            p.hits.Load(),
		Misses:          p.misses.Load(),
		Refills:         p.refills.Load(),
		EvictionBlocked: p.evictionBlocked.Load(),
	}
}

// ResetStats zeroes the pool's counters without altering slot residency.
func (p *ExpertSlotPool) ResetStats() {
	if p == nil {
		return
	}
	p.hits.Store(0)
	p.misses.Store(0)
	p.refills.Store(0)
	p.evictionBlocked.Store(0)
}

// Access records a batch of routed expert IDs (int32) and returns the refills
// needed for admitted misses. Resident experts whose IDs appear in ids are
// never evicted during the same Access batch.
func (p *ExpertSlotPool) Access(ids []int32) []ExpertSlotRefill {
	if p == nil || p.expertLimit <= 0 || len(ids) == 0 {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	ep := p.nextBatchEpochLocked()
	for _, rawID := range ids {
		eid := int(rawID)
		if eid >= 0 && eid < p.numExperts {
			p.batchEpoch[eid] = ep
		}
	}

	var refills []ExpertSlotRefill
	for _, rawID := range ids {
		p.accessOneLocked(int(rawID), ep, &refills)
	}
	return refills
}

// AccessInts is the int-slice counterpart to Access.
func (p *ExpertSlotPool) AccessInts(ids []int) []ExpertSlotRefill {
	if p == nil || p.expertLimit <= 0 || len(ids) == 0 {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	ep := p.nextBatchEpochLocked()
	for _, eid := range ids {
		if eid >= 0 && eid < p.numExperts {
			p.batchEpoch[eid] = ep
		}
	}

	var refills []ExpertSlotRefill
	for _, eid := range ids {
		p.accessOneLocked(eid, ep, &refills)
	}
	return refills
}

func (p *ExpertSlotPool) nextBatchEpochLocked() uint64 {
	p.epoch++
	if p.epoch == 0 {
		clear(p.batchEpoch)
		p.epoch = 1
	}
	return p.epoch
}

func (p *ExpertSlotPool) accessOneLocked(eid int, ep uint64, refills *[]ExpertSlotRefill) {
	if eid < 0 || eid >= p.numExperts {
		return
	}
	if p.expertIdx[eid] >= 0 {
		p.hits.Add(1)
		p.order.MoveToFront(p.nodes[eid])
		return
	}

	p.misses.Add(1)
	p.missSeen[eid]++
	if p.missSeen[eid] < p.admitThreshold {
		return
	}

	// Pick the least-recently-used resident expert that is NOT active in this batch.
	var victimElem *list.Element
	for e := p.order.Back(); e != nil; e = e.Prev() {
		cand := e.Value.(int)
		if p.batchEpoch[cand] != ep {
			victimElem = e
			break
		}
	}
	if victimElem == nil {
		// Every resident slot is actively needed by this batch; defer eviction
		// so active experts keep their VRAM slots intact.
		p.evictionBlocked.Add(1)
		return
	}

	p.missSeen[eid] = 0
	victim := victimElem.Value.(int)
	slot := p.expertIdx[victim]
	p.order.Remove(victimElem)
	p.nodes[victim] = nil
	p.expertIdx[victim] = -1

	p.expertIdx[eid] = slot
	p.slotOwner[slot] = eid
	p.nodes[eid] = p.order.PushFront(eid)
	p.refills.Add(1)
	*refills = append(*refills, ExpertSlotRefill{
		ExpertID:        eid,
		Slot:            slot,
		EvictedExpertID: victim,
	})
}

// MultiLayerExpertSlotPool coordinates per-layer ExpertSlotPools across an MoE
// model's LRU layers and aggregates hit/miss/refill statistics.
type MultiLayerExpertSlotPool struct {
	sizing ExpertPoolSizing
	layers []*ExpertSlotPool
}

// NewMultiLayerExpertSlotPool builds per-layer ExpertSlotPools for all MoE
// layers according to cfg (full-resident layers get expertLimit=NumExperts; LRU
// layers get expertLimit=sizing.SlotsPerLayer).
func NewMultiLayerExpertSlotPool(cfg ExpertPoolSizingConfig, admitThreshold int) (*MultiLayerExpertSlotPool, error) {
	sizing, err := ComputeExpertPoolSizing(cfg)
	if err != nil {
		return nil, err
	}
	layers := make([]*ExpertSlotPool, cfg.NumMoELayers)
	for l := 0; l < cfg.NumMoELayers; l++ {
		expertLimit := cfg.NumExperts
		if l >= sizing.FullLayers {
			expertLimit = sizing.SlotsPerLayer
		}
		layers[l] = NewExpertSlotPoolWithAdmit(cfg.NumExperts, expertLimit, admitThreshold)
	}
	return &MultiLayerExpertSlotPool{
		sizing: sizing,
		layers: layers,
	}, nil
}

// Sizing returns the computed multi-layer sizing breakdown.
func (m *MultiLayerExpertSlotPool) Sizing() ExpertPoolSizing { return m.sizing }

// Layer returns the ExpertSlotPool for layer, or nil if out of range.
func (m *MultiLayerExpertSlotPool) Layer(layer int) *ExpertSlotPool {
	if m == nil || layer < 0 || layer >= len(m.layers) {
		return nil
	}
	return m.layers[layer]
}

// TotalStats aggregates stats across all MoE layers.
func (m *MultiLayerExpertSlotPool) TotalStats() ExpertSlotStats {
	var total ExpertSlotStats
	if m == nil {
		return total
	}
	for _, lp := range m.layers {
		st := lp.Stats()
		total.Hits += st.Hits
		total.Misses += st.Misses
		total.Refills += st.Refills
		total.EvictionBlocked += st.EvictionBlocked
	}
	return total
}

// ExpertPtrPatch represents a single pointer-table update for one expert.
type ExpertPtrPatch struct {
	ExpertID int
	Slot     int // VRAM slot index when InVRAM is true; -1 when mapped-host
	Ptr      unsafe.Pointer
	InVRAM   bool
}

// ExpertCopyOp describes an async H2D copy from a mapped/host expert weight
// buffer into a VRAM slot buffer.
type ExpertCopyOp struct {
	ExpertID int
	Slot     int
	Dst      unsafe.Pointer
	Src      unsafe.Pointer
	Bytes    int
}

// ExpertPtrTable maintains an indirect per-expert pointer table mapping each
// expert ID to either its resident VRAM slot pointer or its mapped-host
// fallback pointer, and generates copy ops + sparse patch lists from refills.
type ExpertPtrTable struct {
	mu          sync.Mutex
	expertBytes int
	mappedPtrs  []unsafe.Pointer
	vramPtrs    []unsafe.Pointer
	hostPtrs    []unsafe.Pointer
}

// NewExpertPtrTable constructs an ExpertPtrTable over contiguous strided
// mapped-host and VRAM slot buffers.
func NewExpertPtrTable(numExperts, expertLimit int, mappedBase, vramBase unsafe.Pointer, expertBytes int) (*ExpertPtrTable, error) {
	if numExperts <= 0 {
		return nil, fmt.Errorf("expert_slot_pool: numExperts must be > 0, got %d", numExperts)
	}
	if expertLimit < 0 || expertLimit > numExperts {
		return nil, fmt.Errorf("expert_slot_pool: expertLimit (%d) out of range [0,%d]", expertLimit, numExperts)
	}
	if expertBytes <= 0 {
		return nil, fmt.Errorf("expert_slot_pool: expertBytes must be > 0, got %d", expertBytes)
	}

	mappedPtrs := make([]unsafe.Pointer, numExperts)
	for e := 0; e < numExperts; e++ {
		mappedPtrs[e] = unsafe.Add(mappedBase, e*expertBytes)
	}
	vramPtrs := make([]unsafe.Pointer, expertLimit)
	for s := 0; s < expertLimit; s++ {
		vramPtrs[s] = unsafe.Add(vramBase, s*expertBytes)
	}
	return NewExpertPtrTableFromSlices(mappedPtrs, vramPtrs, expertBytes)
}

// NewExpertPtrTableFromSlices constructs an ExpertPtrTable from explicit
// per-expert fallback pointers and per-slot VRAM pointers.
func NewExpertPtrTableFromSlices(mappedPtrs, vramPtrs []unsafe.Pointer, expertBytes int) (*ExpertPtrTable, error) {
	if len(mappedPtrs) == 0 {
		return nil, fmt.Errorf("expert_slot_pool: mappedPtrs must be non-empty")
	}
	if len(vramPtrs) > len(mappedPtrs) {
		return nil, fmt.Errorf("expert_slot_pool: len(vramPtrs) (%d) > len(mappedPtrs) (%d)", len(vramPtrs), len(mappedPtrs))
	}
	if expertBytes <= 0 {
		return nil, fmt.Errorf("expert_slot_pool: expertBytes must be > 0, got %d", expertBytes)
	}

	mCopy := make([]unsafe.Pointer, len(mappedPtrs))
	copy(mCopy, mappedPtrs)
	vCopy := make([]unsafe.Pointer, len(vramPtrs))
	copy(vCopy, vramPtrs)

	hostPtrs := make([]unsafe.Pointer, len(mappedPtrs))
	for e := range hostPtrs {
		if e < len(vCopy) {
			hostPtrs[e] = vCopy[e]
		} else {
			hostPtrs[e] = mCopy[e]
		}
	}

	return &ExpertPtrTable{
		expertBytes: expertBytes,
		mappedPtrs:  mCopy,
		vramPtrs:    vCopy,
		hostPtrs:    hostPtrs,
	}, nil
}

// InitialCopies returns the initial warm-fill copy operations for slots
// 0..expertLimit-1 (copying experts 0..expertLimit-1 into their initial VRAM slots).
func (t *ExpertPtrTable) InitialCopies() []ExpertCopyOp {
	t.mu.Lock()
	defer t.mu.Unlock()
	ops := make([]ExpertCopyOp, len(t.vramPtrs))
	for s := range t.vramPtrs {
		ops[s] = ExpertCopyOp{
			ExpertID: s,
			Slot:     s,
			Dst:      t.vramPtrs[s],
			Src:      t.mappedPtrs[s],
			Bytes:    t.expertBytes,
		}
	}
	return ops
}

// ApplyRefills updates the host pointer table for the given refills and returns
// the required H2D copy operations and sparse pointer-table patches.
func (t *ExpertPtrTable) ApplyRefills(refills []ExpertSlotRefill) ([]ExpertCopyOp, []ExpertPtrPatch) {
	if len(refills) == 0 {
		return nil, nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	copies := make([]ExpertCopyOp, 0, len(refills))
	patches := make([]ExpertPtrPatch, 0, len(refills)*2)
	for _, r := range refills {
		if r.Slot < 0 || r.Slot >= len(t.vramPtrs) {
			continue
		}
		if r.ExpertID < 0 || r.ExpertID >= len(t.mappedPtrs) {
			continue
		}
		dst := t.vramPtrs[r.Slot]
		src := t.mappedPtrs[r.ExpertID]
		copies = append(copies, ExpertCopyOp{
			ExpertID: r.ExpertID,
			Slot:     r.Slot,
			Dst:      dst,
			Src:      src,
			Bytes:    t.expertBytes,
		})
		if r.EvictedExpertID >= 0 && r.EvictedExpertID < len(t.hostPtrs) {
			evPtr := t.mappedPtrs[r.EvictedExpertID]
			t.hostPtrs[r.EvictedExpertID] = evPtr
			patches = append(patches, ExpertPtrPatch{
				ExpertID: r.EvictedExpertID,
				Slot:     -1,
				Ptr:      evPtr,
				InVRAM:   false,
			})
		}
		t.hostPtrs[r.ExpertID] = dst
		patches = append(patches, ExpertPtrPatch{
			ExpertID: r.ExpertID,
			Slot:     r.Slot,
			Ptr:      dst,
			InVRAM:   true,
		})
	}
	return copies, patches
}

// HostPtrs returns a snapshot of the full per-expert pointer table.
func (t *ExpertPtrTable) HostPtrs() []unsafe.Pointer {
	t.mu.Lock()
	defer t.mu.Unlock()
	out := make([]unsafe.Pointer, len(t.hostPtrs))
	copy(out, t.hostPtrs)
	return out
}

// Ptr returns the current pointer for expertID, or nil if out of range.
func (t *ExpertPtrTable) Ptr(expertID int) unsafe.Pointer {
	t.mu.Lock()
	defer t.mu.Unlock()
	if expertID < 0 || expertID >= len(t.hostPtrs) {
		return nil
	}
	return t.hostPtrs[expertID]
}
