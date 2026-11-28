package compute

import (
	"container/list"
	"fmt"
	"sync"
	"sync/atomic"
	"unsafe"
)

// ExpertTier identifies which storage/memory tier currently holds an expert.
type ExpertTier uint8

const (
	// TierNVMe indicates the expert is resident only on NVMe backing storage.
	TierNVMe ExpertTier = iota
	// TierHostRAM indicates the expert is staged in pinned/host RAM.
	TierHostRAM
	// TierVRAM indicates the expert is hot-resident in a VRAM buffer.
	TierVRAM
)

// String returns a human-readable tier label.
func (t ExpertTier) String() string {
	switch t {
	case TierNVMe:
		return "nvme"
	case TierHostRAM:
		return "host_ram"
	case TierVRAM:
		return "vram"
	default:
		return "unknown"
	}
}

// Tier3Promotion describes a queued or completed async promotion between tiers.
type Tier3Promotion struct {
	ExpertID        int
	FromTier        ExpertTier
	ToTier          ExpertTier
	VRAMIndex       int // assigned VRAM index when promoted to TierVRAM; -1 otherwise
	EvictedExpertID int // expert evicted from destination tier, or -1 if none
}

// Tier3Demotion describes an eviction-driven demotion to a colder tier.
type Tier3Demotion struct {
	ExpertID int
	FromTier ExpertTier
	ToTier   ExpertTier
}

// Tier3StepReceipt summarizes tier hits, promotions, demotions, and queued
// async work from a coordinator Access or DrainPromotions step.
type Tier3StepReceipt struct {
	Refills  []ExpertSlotRefill
	Promoted []Tier3Promotion
	Demoted  []Tier3Demotion
	Queued   []int
	VRAMHits int
	RAMHits  int
	NVMeHits int
}

// Tier3Stats holds cumulative tier-hit and movement counters for
// ExpertTier3Coordinator.
type Tier3Stats struct {
	VRAMHits            int64
	RAMHits             int64
	NVMeHits            int64
	PromotionsQueued    int64
	PromotionsCompleted int64
	DemotionsToRAM      int64
	DemotionsToNVMe     int64
}

// ExpertTier3Coordinator coordinates 3-tier NVMe -> Host RAM -> VRAM async
// promotion and eviction-driven demotion over an ExpertSlotPool.
type ExpertTier3Coordinator struct {
	mu         sync.Mutex
	numExperts int
	vramLimit  int
	ramLimit   int

	vram     *ExpertSlotPool
	tiers    []ExpertTier
	ramOrder *list.List
	ramNodes []*list.Element

	promoQueue []Tier3Promotion
	queued     []bool

	vramHits            atomic.Int64
	ramHits             atomic.Int64
	nvmeHits            atomic.Int64
	promotionsQueued    atomic.Int64
	promotionsCompleted atomic.Int64
	demotionsToRAM      atomic.Int64
	demotionsToNVMe     atomic.Int64
}

// NewExpertTier3Coordinator creates a 3-tier coordinator managing numExperts
// across vramLimit VRAM entries (backed by ExpertSlotPool) and ramLimit Host RAM
// entries, with remaining experts backed on NVMe.
func NewExpertTier3Coordinator(numExperts, vramLimit, ramLimit, admitThreshold int) (*ExpertTier3Coordinator, error) {
	if numExperts <= 0 {
		return nil, fmt.Errorf("expert_tier3_manager: numExperts must be > 0, got %d", numExperts)
	}
	if vramLimit < 0 || vramLimit > numExperts {
		return nil, fmt.Errorf("expert_tier3_manager: vramLimit (%d) out of range [0,%d]", vramLimit, numExperts)
	}
	if ramLimit < 0 {
		return nil, fmt.Errorf("expert_tier3_manager: ramLimit must be >= 0, got %d", ramLimit)
	}

	vram := NewExpertSlotPoolWithAdmit(numExperts, vramLimit, admitThreshold)
	tiers := make([]ExpertTier, numExperts)
	ramOrder := list.New()
	ramNodes := make([]*list.Element, numExperts)

	for e := 0; e < vramLimit; e++ {
		tiers[e] = TierVRAM
	}
	ramEnd := vramLimit + ramLimit
	if ramEnd > numExperts {
		ramEnd = numExperts
	}
	for e := vramLimit; e < ramEnd; e++ {
		tiers[e] = TierHostRAM
		ramNodes[e] = ramOrder.PushFront(e)
	}
	for e := ramEnd; e < numExperts; e++ {
		tiers[e] = TierNVMe
	}

	return &ExpertTier3Coordinator{
		numExperts: numExperts,
		vramLimit:  vramLimit,
		ramLimit:   ramLimit,
		vram:       vram,
		tiers:      tiers,
		ramOrder:   ramOrder,
		ramNodes:   ramNodes,
		queued:     make([]bool, numExperts),
	}, nil
}

// TierOf returns the current residency tier of expertID, or TierNVMe if out of range.
func (c *ExpertTier3Coordinator) TierOf(expertID int) ExpertTier {
	c.mu.Lock()
	defer c.mu.Unlock()
	if expertID < 0 || expertID >= c.numExperts {
		return TierNVMe
	}
	return c.tiers[expertID]
}

// VRAMIndexOf returns the resident VRAM index for expertID, or -1 if not in VRAM.
func (c *ExpertTier3Coordinator) VRAMIndexOf(expertID int) int {
	if c == nil || c.vram == nil {
		return -1
	}
	return c.vram.SlotOf(expertID)
}

// ResidencyCounts returns the current count of experts in (VRAM, HostRAM, NVMe).
func (c *ExpertTier3Coordinator) ResidencyCounts() (vram, ram, nvme int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, t := range c.tiers {
		switch t {
		case TierVRAM:
			vram++
		case TierHostRAM:
			ram++
		case TierNVMe:
			nvme++
		}
	}
	return vram, ram, nvme
}

// PendingPromotions returns a snapshot of the async promotion queue.
func (c *ExpertTier3Coordinator) PendingPromotions() []Tier3Promotion {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]Tier3Promotion, len(c.promoQueue))
	copy(out, c.promoQueue)
	return out
}

// Stats returns a snapshot of cumulative tier-hit and movement counters.
func (c *ExpertTier3Coordinator) Stats() Tier3Stats {
	if c == nil {
		return Tier3Stats{}
	}
	return Tier3Stats{
		VRAMHits:            c.vramHits.Load(),
		RAMHits:             c.ramHits.Load(),
		NVMeHits:            c.nvmeHits.Load(),
		PromotionsQueued:    c.promotionsQueued.Load(),
		PromotionsCompleted: c.promotionsCompleted.Load(),
		DemotionsToRAM:      c.demotionsToRAM.Load(),
		DemotionsToNVMe:     c.demotionsToNVMe.Load(),
	}
}

// Access processes a batch of int32 expert IDs, updating tier residency,
// demoting VRAM-evicted experts to Host RAM (or NVMe), and queuing async
// promotions for cold misses that are not immediately admitted to VRAM.
func (c *ExpertTier3Coordinator) Access(ids []int32) Tier3StepReceipt {
	if c == nil || len(ids) == 0 {
		return Tier3StepReceipt{}
	}
	intIDs := make([]int, len(ids))
	for i, id := range ids {
		intIDs[i] = int(id)
	}
	return c.AccessInts(intIDs)
}

// AccessInts is the int-slice counterpart to Access.
func (c *ExpertTier3Coordinator) AccessInts(ids []int) Tier3StepReceipt {
	var receipt Tier3StepReceipt
	if c == nil || len(ids) == 0 {
		return receipt
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	for _, eid := range ids {
		if eid < 0 || eid >= c.numExperts {
			continue
		}
		switch c.tiers[eid] {
		case TierVRAM:
			c.vramHits.Add(1)
			receipt.VRAMHits++
		case TierHostRAM:
			c.ramHits.Add(1)
			receipt.RAMHits++
			if c.ramNodes[eid] != nil {
				c.ramOrder.MoveToFront(c.ramNodes[eid])
			}
		case TierNVMe:
			c.nvmeHits.Add(1)
			receipt.NVMeHits++
		}
	}

	refills := c.vram.AccessInts(ids)
	receipt.Refills = refills

	promotedNow := make(map[int]bool, len(refills))
	for _, r := range refills {
		promotedNow[r.ExpertID] = true
		c.applyVRAMRefillLocked(r, &receipt)
	}

	// Queue async promotions for accessed experts that remain outside VRAM.
	for _, eid := range ids {
		if eid < 0 || eid >= c.numExperts || promotedNow[eid] {
			continue
		}
		if c.tiers[eid] == TierVRAM {
			continue
		}
		target := TierVRAM
		if c.tiers[eid] == TierNVMe && c.ramLimit > 0 && c.vram.AdmitThreshold() > 1 {
			target = TierHostRAM
		}
		if c.enqueuePromotionLocked(eid, target) {
			receipt.Queued = append(receipt.Queued, eid)
		}
	}

	return receipt
}

// EnqueuePromotion explicitly queues an async promotion for expertID toward target.
// Returns true if a new promotion was queued.
func (c *ExpertTier3Coordinator) EnqueuePromotion(expertID int, target ExpertTier) bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.enqueuePromotionLocked(expertID, target)
}

func (c *ExpertTier3Coordinator) enqueuePromotionLocked(expertID int, target ExpertTier) bool {
	if expertID < 0 || expertID >= c.numExperts {
		return false
	}
	cur := c.tiers[expertID]
	if cur >= target || c.queued[expertID] {
		return false
	}
	if target == TierHostRAM && c.ramLimit == 0 {
		return false
	}
	if target == TierVRAM && c.vramLimit == 0 {
		return false
	}
	c.queued[expertID] = true
	c.promoQueue = append(c.promoQueue, Tier3Promotion{
		ExpertID:        expertID,
		FromTier:        cur,
		ToTier:          target,
		VRAMIndex:       -1,
		EvictedExpertID: -1,
	})
	c.promotionsQueued.Add(1)
	return true
}

// DrainPromotions executes up to maxBatch queued async promotions (or all if
// maxBatch <= 0), returning a receipt of all tier transitions performed.
func (c *ExpertTier3Coordinator) DrainPromotions(maxBatch int) Tier3StepReceipt {
	var receipt Tier3StepReceipt
	if c == nil {
		return receipt
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if len(c.promoQueue) == 0 {
		return receipt
	}
	n := len(c.promoQueue)
	if maxBatch > 0 && maxBatch < n {
		n = maxBatch
	}

	batch := make([]Tier3Promotion, n)
	copy(batch, c.promoQueue[:n])
	c.promoQueue = c.promoQueue[n:]

	for _, p := range batch {
		c.queued[p.ExpertID] = false
		if c.tiers[p.ExpertID] >= p.ToTier {
			continue
		}
		switch p.ToTier {
		case TierHostRAM:
			c.promoteToRAMLocked(p.ExpertID, &receipt)
		case TierVRAM:
			if c.vramLimit == 0 {
				continue
			}
			// Drive the underlying pool up to AdmitThreshold so async promotion
			// deterministically lands in VRAM when capacity > 0.
			admit := c.vram.AdmitThreshold()
			for attempt := 0; attempt < admit && c.tiers[p.ExpertID] != TierVRAM; attempt++ {
				refills := c.vram.AccessInts([]int{p.ExpertID})
				receipt.Refills = append(receipt.Refills, refills...)
				for _, r := range refills {
					c.applyVRAMRefillLocked(r, &receipt)
				}
			}
		}
	}

	return receipt
}

func (c *ExpertTier3Coordinator) applyVRAMRefillLocked(r ExpertSlotRefill, receipt *Tier3StepReceipt) {
	if r.EvictedExpertID >= 0 && r.EvictedExpertID < c.numExperts {
		c.demoteFromVRAMLocked(r.EvictedExpertID, receipt)
	}

	fromTier := c.tiers[r.ExpertID]
	if fromTier == TierHostRAM {
		c.removeFromRAMLocked(r.ExpertID)
	}
	c.tiers[r.ExpertID] = TierVRAM
	c.promotionsCompleted.Add(1)
	receipt.Promoted = append(receipt.Promoted, Tier3Promotion{
		ExpertID:        r.ExpertID,
		FromTier:        fromTier,
		ToTier:          TierVRAM,
		VRAMIndex:       r.Slot,
		EvictedExpertID: r.EvictedExpertID,
	})
}

func (c *ExpertTier3Coordinator) demoteFromVRAMLocked(expertID int, receipt *Tier3StepReceipt) {
	if c.ramLimit <= 0 {
		c.tiers[expertID] = TierNVMe
		c.demotionsToNVMe.Add(1)
		receipt.Demoted = append(receipt.Demoted, Tier3Demotion{
			ExpertID: expertID,
			FromTier: TierVRAM,
			ToTier:   TierNVMe,
		})
		return
	}

	c.evictRAMIfFullLocked(receipt)
	c.tiers[expertID] = TierHostRAM
	c.ramNodes[expertID] = c.ramOrder.PushFront(expertID)
	c.demotionsToRAM.Add(1)
	receipt.Demoted = append(receipt.Demoted, Tier3Demotion{
		ExpertID: expertID,
		FromTier: TierVRAM,
		ToTier:   TierHostRAM,
	})
}

func (c *ExpertTier3Coordinator) promoteToRAMLocked(expertID int, receipt *Tier3StepReceipt) {
	if c.ramLimit <= 0 || c.tiers[expertID] != TierNVMe {
		return
	}
	c.evictRAMIfFullLocked(receipt)
	c.tiers[expertID] = TierHostRAM
	c.ramNodes[expertID] = c.ramOrder.PushFront(expertID)
	c.promotionsCompleted.Add(1)
	receipt.Promoted = append(receipt.Promoted, Tier3Promotion{
		ExpertID:        expertID,
		FromTier:        TierNVMe,
		ToTier:          TierHostRAM,
		VRAMIndex:       -1,
		EvictedExpertID: -1,
	})
}

func (c *ExpertTier3Coordinator) evictRAMIfFullLocked(receipt *Tier3StepReceipt) {
	for c.ramOrder.Len() >= c.ramLimit {
		back := c.ramOrder.Back()
		if back == nil {
			break
		}
		victim := back.Value.(int)
		c.ramOrder.Remove(back)
		c.ramNodes[victim] = nil
		c.tiers[victim] = TierNVMe
		c.demotionsToNVMe.Add(1)
		receipt.Demoted = append(receipt.Demoted, Tier3Demotion{
			ExpertID: victim,
			FromTier: TierHostRAM,
			ToTier:   TierNVMe,
		})
	}
}

func (c *ExpertTier3Coordinator) removeFromRAMLocked(expertID int) {
	if expertID < 0 || expertID >= c.numExperts {
		return
	}
	if node := c.ramNodes[expertID]; node != nil {
		c.ramOrder.Remove(node)
		c.ramNodes[expertID] = nil
	}
}

// KVPageDMATransfer describes a single pre-attention H2D bulk-DMA refill
// operation for an offloaded sparse KV page.
type KVPageDMATransfer struct {
	PageID        int
	FrameIndex    int
	EvictedPageID int
	Bytes         int
	Dst           unsafe.Pointer
	Src           unsafe.Pointer
}

// SparseKVRefillReceipt records the residency outcome and bulk-DMA refill plan
// for a single pre-attention KV-page access batch.
type SparseKVRefillReceipt struct {
	RequestedPages  []int32
	FrameIndices    []int
	Hits            int
	Misses          int
	Refills         int
	EvictionBlocked int
	DMABytes        int64
	Transfers       []KVPageDMATransfer
	Patches         []ExpertPtrPatch
}

// SparseKVPageManager manages sparse offloaded KV-page residency and
// pre-attention bulk-DMA refill scheduling over an ExpertSlotPool.
type SparseKVPageManager struct {
	mu            sync.Mutex
	numPages      int
	vramPageLimit int
	pageBytes     int
	cache         *ExpertSlotPool
	ptrTable      *ExpertPtrTable
}

// NewSparseKVPageManager constructs a sparse KV-page residency manager.
// hostBase and vramBase may be nil for metadata-only/simulated DMA planning;
// when both are non-nil, an ExpertPtrTable is maintained for pointer patching.
func NewSparseKVPageManager(
	numPages, vramPageLimit, pageBytes, admitThreshold int,
	hostBase, vramBase unsafe.Pointer,
) (*SparseKVPageManager, error) {
	if numPages <= 0 {
		return nil, fmt.Errorf("expert_tier3_manager: numPages must be > 0, got %d", numPages)
	}
	if vramPageLimit < 0 || vramPageLimit > numPages {
		return nil, fmt.Errorf("expert_tier3_manager: vramPageLimit (%d) out of range [0,%d]", vramPageLimit, numPages)
	}
	if pageBytes <= 0 {
		return nil, fmt.Errorf("expert_tier3_manager: pageBytes must be > 0, got %d", pageBytes)
	}

	var ptrTable *ExpertPtrTable
	if hostBase != nil && vramBase != nil {
		var err error
		ptrTable, err = NewExpertPtrTable(numPages, vramPageLimit, hostBase, vramBase, pageBytes)
		if err != nil {
			return nil, err
		}
	}

	return &SparseKVPageManager{
		numPages:      numPages,
		vramPageLimit: vramPageLimit,
		pageBytes:     pageBytes,
		cache:         NewExpertSlotPoolWithAdmit(numPages, vramPageLimit, admitThreshold),
		ptrTable:      ptrTable,
	}, nil
}

// NumPages returns the total number of offloaded KV pages tracked.
func (m *SparseKVPageManager) NumPages() int { return m.numPages }

// VRAMPageLimit returns the number of resident KV page frames in VRAM.
func (m *SparseKVPageManager) VRAMPageLimit() int { return m.vramPageLimit }

// PageBytes returns the byte size of each KV page.
func (m *SparseKVPageManager) PageBytes() int { return m.pageBytes }

// IsResident reports whether pageID is currently resident in VRAM.
func (m *SparseKVPageManager) IsResident(pageID int) bool {
	if m == nil || m.cache == nil {
		return false
	}
	return m.cache.SlotOf(pageID) >= 0
}

// FrameOf returns the VRAM frame index for pageID, or -1 if uncached.
func (m *SparseKVPageManager) FrameOf(pageID int) int {
	if m == nil || m.cache == nil {
		return -1
	}
	return m.cache.SlotOf(pageID)
}

// PageOwner returns the pageID currently occupying frameIndex, or -1 if invalid.
func (m *SparseKVPageManager) PageOwner(frameIndex int) int {
	if m == nil || m.cache == nil {
		return -1
	}
	return m.cache.SlotOwner(frameIndex)
}

// Stats returns cumulative hit, miss, refill, and blocked-eviction counters.
func (m *SparseKVPageManager) Stats() ExpertSlotStats {
	if m == nil || m.cache == nil {
		return ExpertSlotStats{}
	}
	return m.cache.Stats()
}

// ResetStats zeroes the underlying cache counters without changing residency.
func (m *SparseKVPageManager) ResetStats() {
	if m != nil && m.cache != nil {
		m.cache.ResetStats()
	}
}

// PrepareAttention ensures the requested sparse KV pageIDs are evaluated
// against VRAM residency in a single batch epoch (guaranteeing active pages in
// the batch are never evicted by each other) and returns the bulk-DMA H2D
// refill transfers needed before attention execution.
func (m *SparseKVPageManager) PrepareAttention(pageIDs []int32) SparseKVRefillReceipt {
	var receipt SparseKVRefillReceipt
	if m == nil || m.cache == nil || len(pageIDs) == 0 {
		return receipt
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	before := m.cache.Stats()
	refills := m.cache.Access(pageIDs)
	after := m.cache.Stats()

	receipt.RequestedPages = append([]int32(nil), pageIDs...)
	receipt.Hits = int(after.Hits - before.Hits)
	receipt.Misses = int(after.Misses - before.Misses)
	receipt.Refills = int(after.Refills - before.Refills)
	receipt.EvictionBlocked = int(after.EvictionBlocked - before.EvictionBlocked)

	if len(refills) > 0 {
		receipt.Transfers = make([]KVPageDMATransfer, len(refills))
		if m.ptrTable != nil {
			copies, patches := m.ptrTable.ApplyRefills(refills)
			receipt.Patches = patches
			for i, r := range refills {
				var dst, src unsafe.Pointer
				if i < len(copies) {
					dst = copies[i].Dst
					src = copies[i].Src
				}
				receipt.Transfers[i] = KVPageDMATransfer{
					PageID:        r.ExpertID,
					FrameIndex:    r.Slot,
					EvictedPageID: r.EvictedExpertID,
					Bytes:         m.pageBytes,
					Dst:           dst,
					Src:           src,
				}
			}
		} else {
			for i, r := range refills {
				receipt.Transfers[i] = KVPageDMATransfer{
					PageID:        r.ExpertID,
					FrameIndex:    r.Slot,
					EvictedPageID: r.EvictedExpertID,
					Bytes:         m.pageBytes,
				}
			}
		}
		receipt.DMABytes = int64(len(refills)) * int64(m.pageBytes)
	}

	receipt.FrameIndices = make([]int, len(pageIDs))
	for i, pid := range pageIDs {
		receipt.FrameIndices[i] = m.cache.SlotOf(int(pid))
	}
	return receipt
}

// PrepareAttentionInts is the int-slice counterpart to PrepareAttention.
func (m *SparseKVPageManager) PrepareAttentionInts(pageIDs []int) SparseKVRefillReceipt {
	if len(pageIDs) == 0 {
		return SparseKVRefillReceipt{}
	}
	ids32 := make([]int32, len(pageIDs))
	for i, id := range pageIDs {
		ids32[i] = int32(id)
	}
	return m.PrepareAttention(ids32)
}

// LoRAAdapterSpec describes a registered LoRA adapter's identity and memory footprint.
type LoRAAdapterSpec struct {
	Name  string
	Rank  int
	Alpha float32
	Bytes int64
}

// LoRASwapOp describes a single VRAM adapter-bank load or hot-swap eviction.
type LoRASwapOp struct {
	AdapterName        string
	AdapterID          int
	BankIndex          int
	EvictedAdapterName string
	EvictedAdapterID   int
	Bytes              int64
}

// LoRASwapReceipt summarizes a multi-LoRA batch activation or hot-swap.
type LoRASwapReceipt struct {
	RequestedAdapters []string
	BankIndices       []int
	Swaps             []LoRASwapOp
	Hits              int
	Misses            int
	EvictionBlocked   int
}

// LoRAAdapterManager coordinates multi-LoRA adapter hot-swap residency in VRAM
// using an underlying ExpertSlotPool.
type LoRAAdapterManager struct {
	mu               sync.Mutex
	maxAdapters      int
	vramAdapterLimit int
	cache            *ExpertSlotPool
	nameToID         map[string]int
	specs            []LoRAAdapterSpec
	loaded           []bool
}

// NewLoRAAdapterManager creates a multi-LoRA residency manager with capacity for
// maxAdapters registered adapters and vramAdapterLimit concurrent VRAM banks.
func NewLoRAAdapterManager(maxAdapters, vramAdapterLimit, admitThreshold int) (*LoRAAdapterManager, error) {
	if maxAdapters <= 0 {
		return nil, fmt.Errorf("expert_tier3_manager: maxAdapters must be > 0, got %d", maxAdapters)
	}
	if vramAdapterLimit < 0 || vramAdapterLimit > maxAdapters {
		return nil, fmt.Errorf("expert_tier3_manager: vramAdapterLimit (%d) out of range [0,%d]", vramAdapterLimit, maxAdapters)
	}

	return &LoRAAdapterManager{
		maxAdapters:      maxAdapters,
		vramAdapterLimit: vramAdapterLimit,
		cache:            NewExpertSlotPoolWithAdmit(maxAdapters, vramAdapterLimit, admitThreshold),
		nameToID:         make(map[string]int, maxAdapters),
		specs:            make([]LoRAAdapterSpec, 0, maxAdapters),
		loaded:           make([]bool, maxAdapters),
	}, nil
}

// MaxAdapters returns the maximum number of adapters that can be registered.
func (m *LoRAAdapterManager) MaxAdapters() int { return m.maxAdapters }

// VRAMAdapterLimit returns the number of concurrent VRAM adapter banks.
func (m *LoRAAdapterManager) VRAMAdapterLimit() int { return m.vramAdapterLimit }

// RegisteredCount returns the number of currently registered LoRA adapters.
func (m *LoRAAdapterManager) RegisteredCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.specs)
}

// RegisterAdapter registers a LoRA adapter spec and returns its dense integer ID.
// Re-registering an existing adapter name returns its existing ID.
func (m *LoRAAdapterManager) RegisterAdapter(spec LoRAAdapterSpec) (int, error) {
	if spec.Name == "" {
		return -1, fmt.Errorf("expert_tier3_manager: adapter Name must be non-empty")
	}
	if spec.Rank < 0 {
		return -1, fmt.Errorf("expert_tier3_manager: adapter Rank must be >= 0, got %d", spec.Rank)
	}
	if spec.Bytes < 0 {
		return -1, fmt.Errorf("expert_tier3_manager: adapter Bytes must be >= 0, got %d", spec.Bytes)
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if id, ok := m.nameToID[spec.Name]; ok {
		m.specs[id] = spec
		return id, nil
	}
	if len(m.specs) >= m.maxAdapters {
		return -1, fmt.Errorf("expert_tier3_manager: adapter registry full (%d/%d)", len(m.specs), m.maxAdapters)
	}
	id := len(m.specs)
	m.nameToID[spec.Name] = id
	m.specs = append(m.specs, spec)
	return id, nil
}

// IsResident reports whether the named adapter is currently loaded in a VRAM bank.
func (m *LoRAAdapterManager) IsResident(name string) bool {
	return m.BankOf(name) >= 0
}

// BankOf returns the VRAM bank index holding the named adapter, or -1 if not resident.
func (m *LoRAAdapterManager) BankOf(name string) int {
	if m == nil {
		return -1
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	id, ok := m.nameToID[name]
	if !ok || !m.loaded[id] {
		return -1
	}
	return m.cache.SlotOf(id)
}

// Stats returns cumulative hit, miss, refill, and blocked-eviction counters.
func (m *LoRAAdapterManager) Stats() ExpertSlotStats {
	if m == nil || m.cache == nil {
		return ExpertSlotStats{}
	}
	return m.cache.Stats()
}

// ResetStats zeroes the underlying cache counters without altering residency.
func (m *LoRAAdapterManager) ResetStats() {
	if m != nil && m.cache != nil {
		m.cache.ResetStats()
	}
}

// HotSwap activates a single adapter by name, returning the resulting swap receipt.
func (m *LoRAAdapterManager) HotSwap(name string) (LoRASwapReceipt, error) {
	return m.ActivateBatch([]string{name})
}

// ActivateBatch ensures all named adapters in a request batch are evaluated
// against VRAM residency together (active adapters in the same batch never
// evict one another) and returns the required hot-swap operations.
func (m *LoRAAdapterManager) ActivateBatch(adapterNames []string) (LoRASwapReceipt, error) {
	var receipt LoRASwapReceipt
	if m == nil {
		return receipt, fmt.Errorf("expert_tier3_manager: nil LoRAAdapterManager")
	}
	if len(adapterNames) == 0 {
		return receipt, nil
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	ids := make([]int, len(adapterNames))
	for i, name := range adapterNames {
		id, ok := m.nameToID[name]
		if !ok {
			return LoRASwapReceipt{}, fmt.Errorf("expert_tier3_manager: unregistered adapter %q", name)
		}
		ids[i] = id
	}

	before := m.cache.Stats()
	refills := m.cache.AccessInts(ids)
	after := m.cache.Stats()

	receipt.RequestedAdapters = append([]string(nil), adapterNames...)
	receipt.Hits = int(after.Hits - before.Hits)
	receipt.Misses = int(after.Misses - before.Misses)
	receipt.EvictionBlocked = int(after.EvictionBlocked - before.EvictionBlocked)

	for _, r := range refills {
		if r.EvictedExpertID >= 0 && r.EvictedExpertID < len(m.loaded) {
			m.loaded[r.EvictedExpertID] = false
		}
		m.loaded[r.ExpertID] = true
		evName := ""
		if r.EvictedExpertID >= 0 && r.EvictedExpertID < len(m.specs) {
			evName = m.specs[r.EvictedExpertID].Name
		}
		receipt.Swaps = append(receipt.Swaps, LoRASwapOp{
			AdapterName:        m.specs[r.ExpertID].Name,
			AdapterID:          r.ExpertID,
			BankIndex:          r.Slot,
			EvictedAdapterName: evName,
			EvictedAdapterID:   r.EvictedExpertID,
			Bytes:              m.specs[r.ExpertID].Bytes,
		})
	}

	// Emit initial load ops for newly-registered adapters that were pre-mapped to
	// an initial VRAM bank in ExpertSlotPool without a refill event.
	receipt.BankIndices = make([]int, len(ids))
	for i, id := range ids {
		bank := m.cache.SlotOf(id)
		if bank >= 0 && !m.loaded[id] {
			m.loaded[id] = true
			receipt.Swaps = append(receipt.Swaps, LoRASwapOp{
				AdapterName:      m.specs[id].Name,
				AdapterID:        id,
				BankIndex:        bank,
				EvictedAdapterID: -1,
				Bytes:            m.specs[id].Bytes,
			})
		}
		receipt.BankIndices[i] = bank
	}

	return receipt, nil
}
