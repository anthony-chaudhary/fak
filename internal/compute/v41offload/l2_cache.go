package v41offload

import (
	"fmt"
	"sync"
)

type L2CacheConfig struct {
	BudgetBytes    int64
	MaxBudgetBytes int64
	ExpertBytes    int64
	SlabBytes      int64
}

type L2Stats struct {
	Capacity    int
	Resident    int
	Pinned      int
	Hits        uint64
	Misses      uint64
	Evictions   uint64
	PinFailures uint64
	ArenaBytes  int64
	BudgetBytes int64
	MaxBytes    int64
	StrideBytes int64
	ExpertBytes int64
}

type l2Node struct {
	key      ExpertKey
	prev     int32
	next     int32
	pinCount int32
	hitCount uint32
	resident bool
	writing  bool
}

type L2Cache struct {
	mu          sync.Mutex
	rawArena    []byte
	arena       []byte
	nodes       []l2Node
	index       expertIndex
	head        int32
	tail        int32
	freeHead    int32
	capacity    int
	resident    int
	pinned      int
	expertBytes int64
	strideBytes int64
	budgetBytes int64
	maxBytes    int64
	hits        uint64
	misses      uint64
	evictions   uint64
	pinFailures uint64
}

func NewL2Cache(cfg L2CacheConfig) (*L2Cache, error) {
	if cfg.ExpertBytes <= 0 {
		return nil, fmt.Errorf("%w: expertBytes=%d", ErrInvalidConfig, cfg.ExpertBytes)
	}
	maxCap := cfg.MaxBudgetBytes
	if maxCap <= 0 {
		maxCap = DefaultAegisL2MaxBytes
	}
	budget := cfg.BudgetBytes
	if budget <= 0 {
		budget = maxCap
	}
	if budget > maxCap {
		return nil, fmt.Errorf("%w: requested=%d max=%d", ErrL2BudgetExceeded, budget, maxCap)
	}
	stride := cfg.SlabBytes
	if stride <= 0 {
		stride = alignUp(cfg.ExpertBytes, DirectIOAlign)
	} else {
		if stride < cfg.ExpertBytes || stride%DirectIOAlign != 0 {
			return nil, fmt.Errorf("%w: slabBytes=%d must be >= expertBytes=%d and 4KiB-aligned", ErrInvalidConfig, stride, cfg.ExpertBytes)
		}
	}
	slots := int(budget / stride)
	if slots <= 0 {
		return nil, fmt.Errorf("%w: budget=%d < stride=%d", ErrInvalidConfig, budget, stride)
	}
	arenaBytes := int64(slots) * stride
	if arenaBytes > maxCap {
		return nil, fmt.Errorf("%w: arena=%d max=%d", ErrL2BudgetExceeded, arenaBytes, maxCap)
	}

	raw, aligned := allocAlignedBytes(arenaBytes, DirectIOAlign)
	nodes := make([]l2Node, slots)
	for i := 0; i < slots; i++ {
		next := int32(i + 1)
		if i == slots-1 {
			next = -1
		}
		nodes[i] = l2Node{prev: -1, next: next}
	}

	return &L2Cache{
		rawArena:    raw,
		arena:       aligned,
		nodes:       nodes,
		index:       newExpertIndex(slots),
		head:        -1,
		tail:        -1,
		freeHead:    0,
		capacity:    slots,
		expertBytes: cfg.ExpertBytes,
		strideBytes: stride,
		budgetBytes: budget,
		maxBytes:    maxCap,
	}, nil
}

func (c *L2Cache) Capacity() int {
	return c.capacity
}

func (c *L2Cache) StrideBytes() int64 {
	return c.strideBytes
}

func (c *L2Cache) ExpertBytes() int64 {
	return c.expertBytes
}

func (c *L2Cache) ArenaBytes() int64 {
	return int64(len(c.arena))
}

func (c *L2Cache) slabFull(slotID int32) []byte {
	off := int(slotID) * int(c.strideBytes)
	end := off + int(c.strideBytes)
	return c.arena[off:end:end]
}

func (c *L2Cache) slabPayload(slotID int32) []byte {
	off := int(slotID) * int(c.strideBytes)
	end := off + int(c.expertBytes)
	return c.arena[off:end:end]
}

func (c *L2Cache) SlabSlice(slotID int32) []byte {
	if slotID < 0 || int(slotID) >= c.capacity {
		return nil
	}
	return c.slabFull(slotID)
}

func (c *L2Cache) unlink(id int32) {
	n := &c.nodes[id]
	if n.prev != -1 {
		c.nodes[n.prev].next = n.next
	} else {
		c.head = n.next
	}
	if n.next != -1 {
		c.nodes[n.next].prev = n.prev
	} else {
		c.tail = n.prev
	}
	n.prev = -1
	n.next = -1
}

func (c *L2Cache) pushFront(id int32) {
	n := &c.nodes[id]
	n.prev = -1
	n.next = c.head
	if c.head != -1 {
		c.nodes[c.head].prev = id
	} else {
		c.tail = id
	}
	c.head = id
}

func (c *L2Cache) moveToFront(id int32) {
	if c.head == id {
		return
	}
	c.unlink(id)
	c.pushFront(id)
}

func (c *L2Cache) Lookup(key ExpertKey) (slotID int32, data []byte, hit bool) {
	c.mu.Lock()
	id := c.index.get(key)
	if id == -1 || !c.nodes[id].resident {
		c.misses++
		c.mu.Unlock()
		return -1, nil, false
	}
	c.hits++
	c.nodes[id].hitCount++
	c.moveToFront(id)
	buf := c.slabPayload(id)
	c.mu.Unlock()
	return id, buf, true
}

func (c *L2Cache) lookupWithHits(key ExpertKey, pin bool) (slotID int32, hitCount uint32, hit bool) {
	c.mu.Lock()
	id := c.index.get(key)
	if id == -1 || !c.nodes[id].resident {
		c.misses++
		c.mu.Unlock()
		return -1, 0, false
	}
	c.hits++
	n := &c.nodes[id]
	n.hitCount++
	hc := n.hitCount
	if pin {
		if n.pinCount == 0 {
			c.pinned++
		}
		n.pinCount++
	}
	c.moveToFront(id)
	c.mu.Unlock()
	return id, hc, true
}

func (c *L2Cache) Contains(key ExpertKey) (slotID int32, ok bool) {
	c.mu.Lock()
	id := c.index.get(key)
	res := id != -1 && c.nodes[id].resident
	c.mu.Unlock()
	if !res {
		return -1, false
	}
	return id, true
}

func (c *L2Cache) Pin(key ExpertKey) (slotID int32, data []byte, ok bool) {
	c.mu.Lock()
	id := c.index.get(key)
	if id == -1 || !c.nodes[id].resident {
		c.mu.Unlock()
		return -1, nil, false
	}
	n := &c.nodes[id]
	if n.pinCount == 0 {
		c.pinned++
	}
	n.pinCount++
	c.moveToFront(id)
	buf := c.slabPayload(id)
	c.mu.Unlock()
	return id, buf, true
}

func (c *L2Cache) Unpin(key ExpertKey) bool {
	c.mu.Lock()
	id := c.index.get(key)
	if id == -1 {
		c.mu.Unlock()
		return false
	}
	ok := c.unpinLocked(id)
	c.mu.Unlock()
	return ok
}

func (c *L2Cache) UnpinSlot(slotID int32) bool {
	c.mu.Lock()
	if slotID < 0 || int(slotID) >= c.capacity {
		c.mu.Unlock()
		return false
	}
	ok := c.unpinLocked(slotID)
	c.mu.Unlock()
	return ok
}

func (c *L2Cache) unpinLocked(id int32) bool {
	n := &c.nodes[id]
	if n.pinCount <= 0 {
		return false
	}
	n.pinCount--
	if n.pinCount == 0 {
		c.pinned--
	}
	return true
}

func (c *L2Cache) AcquireWriteSlab(key ExpertKey) (slotID int32, alignedBuf []byte, evicted ExpertKey, didEvict bool, hit bool, err error) {
	c.mu.Lock()
	if id := c.index.get(key); id != -1 {
		n := &c.nodes[id]
		if n.resident {
			c.hits++
			n.hitCount++
			c.moveToFront(id)
			buf := c.slabFull(id)
			c.mu.Unlock()
			return id, buf, ExpertKey{}, false, true, nil
		}
		if n.writing {
			c.mu.Unlock()
			return id, nil, ExpertKey{}, false, false, ErrAllSlotsPinned
		}
	}

	c.misses++
	var victim int32 = -1
	if c.freeHead != -1 {
		victim = c.freeHead
		c.freeHead = c.nodes[victim].next
		c.nodes[victim].next = -1
		c.nodes[victim].prev = -1
	} else {
		cur := c.tail
		for cur != -1 {
			if c.nodes[cur].pinCount == 0 && !c.nodes[cur].writing {
				victim = cur
				break
			}
			cur = c.nodes[cur].prev
		}
		if victim == -1 {
			c.pinFailures++
			c.mu.Unlock()
			return -1, nil, ExpertKey{}, false, false, ErrAllSlotsPinned
		}
		evicted = c.nodes[victim].key
		didEvict = true
		c.index.delete(evicted)
		c.unlink(victim)
		c.resident--
		c.evictions++
	}

	n := &c.nodes[victim]
	n.key = key
	n.resident = false
	n.writing = true
	n.pinCount = 1
	n.hitCount = 0
	c.pinned++
	c.index.set(key, victim)
	c.pushFront(victim)
	buf := c.slabFull(victim)
	c.mu.Unlock()
	return victim, buf, evicted, didEvict, false, nil
}

func (c *L2Cache) CommitWriteSlab(slotID int32, ok bool) {
	c.mu.Lock()
	if slotID < 0 || int(slotID) >= c.capacity {
		c.mu.Unlock()
		return
	}
	n := &c.nodes[slotID]
	if !n.writing {
		c.mu.Unlock()
		return
	}
	n.writing = false
	if n.pinCount > 0 {
		n.pinCount--
		if n.pinCount == 0 {
			c.pinned--
		}
	}
	if ok {
		n.resident = true
		n.hitCount = 1
		c.resident++
	} else {
		c.index.delete(n.key)
		c.unlink(slotID)
		n.key = ExpertKey{}
		n.resident = false
		n.next = c.freeHead
		n.prev = -1
		c.freeHead = slotID
	}
	c.mu.Unlock()
}

func (c *L2Cache) Put(key ExpertKey, src []byte) (slotID int32, evicted ExpertKey, didEvict bool, err error) {
	if int64(len(src)) > c.strideBytes {
		return -1, ExpertKey{}, false, ErrPayloadTooLarge
	}
	id, buf, ev, didEv, hit, aerr := c.AcquireWriteSlab(key)
	if aerr != nil {
		return -1, ExpertKey{}, false, aerr
	}
	if hit {
		copy(buf, src)
		return id, ExpertKey{}, false, nil
	}
	copy(buf, src)
	c.CommitWriteSlab(id, true)
	return id, ev, didEv, nil
}

func (c *L2Cache) Stats() L2Stats {
	c.mu.Lock()
	st := L2Stats{
		Capacity:    c.capacity,
		Resident:    c.resident,
		Pinned:      c.pinned,
		Hits:        c.hits,
		Misses:      c.misses,
		Evictions:   c.evictions,
		PinFailures: c.pinFailures,
		ArenaBytes:  int64(len(c.arena)),
		BudgetBytes: c.budgetBytes,
		MaxBytes:    c.maxBytes,
		StrideBytes: c.strideBytes,
		ExpertBytes: c.expertBytes,
	}
	c.mu.Unlock()
	return st
}

type ExpertSlotRef struct {
	Key          ExpertKey
	SlotID       int32
	DeviceOffset int64
	HitCount     uint32
}

type SplitPlan struct {
	Layer      int32
	L1GPUHits  []ExpertSlotRef
	L2CPUHits  []ExpertSlotRef
	L2Promotes []ExpertSlotRef
	L3Misses   []ExpertKey
}

func NewSplitPlan(maxExperts int) *SplitPlan {
	if maxExperts < 8 {
		maxExperts = 8
	}
	return &SplitPlan{
		L1GPUHits:  make([]ExpertSlotRef, 0, maxExperts),
		L2CPUHits:  make([]ExpertSlotRef, 0, maxExperts),
		L2Promotes: make([]ExpertSlotRef, 0, maxExperts),
		L3Misses:   make([]ExpertKey, 0, maxExperts),
	}
}

func (p *SplitPlan) Reset(layer int32) {
	p.Layer = layer
	p.L1GPUHits = p.L1GPUHits[:0]
	p.L2CPUHits = p.L2CPUHits[:0]
	p.L2Promotes = p.L2Promotes[:0]
	p.L3Misses = p.L3Misses[:0]
}

type SplitPlannerConfig struct {
	PromoteThreshold    uint32
	MaxPromotesPerLayer int
	PinL1Hits           bool
	PinL2Hits           bool
	RunPromotedOnCPU    bool
}

type SplitPlanner struct {
	l1  *L1LRU
	l2  *L2Cache
	cfg SplitPlannerConfig
}

func NewSplitPlanner(l1 *L1LRU, l2 *L2Cache, cfg SplitPlannerConfig) *SplitPlanner {
	return &SplitPlanner{
		l1:  l1,
		l2:  l2,
		cfg: cfg,
	}
}

func (sp *SplitPlanner) PlanInto(plan *SplitPlan, layer int32, expertIDs []int32) {
	plan.Reset(layer)
	for i := 0; i < len(expertIDs); i++ {
		key := ExpertKey{Layer: layer, ExpertID: expertIDs[i]}
		if sp.l1 != nil {
			var (
				slotID int32
				off    int64
				hit    bool
			)
			if sp.cfg.PinL1Hits {
				slotID, off, hit = sp.l1.Pin(key)
				if hit {
					sp.l1.mu.Lock()
					sp.l1.hits++
					sp.l1.mu.Unlock()
				}
			} else {
				slotID, off, hit = sp.l1.Lookup(key)
			}
			if hit {
				plan.L1GPUHits = append(plan.L1GPUHits, ExpertSlotRef{
					Key:          key,
					SlotID:       slotID,
					DeviceOffset: off,
				})
				continue
			}
		}

		if sp.l2 != nil {
			slotID, hitCount, hit := sp.l2.lookupWithHits(key, sp.cfg.PinL2Hits)
			if hit {
				ref := ExpertSlotRef{
					Key:      key,
					SlotID:   slotID,
					HitCount: hitCount,
				}
				shouldPromote := sp.cfg.PromoteThreshold > 0 &&
					hitCount >= sp.cfg.PromoteThreshold &&
					(sp.cfg.MaxPromotesPerLayer <= 0 || len(plan.L2Promotes) < sp.cfg.MaxPromotesPerLayer)
				if shouldPromote {
					plan.L2Promotes = append(plan.L2Promotes, ref)
					if sp.cfg.RunPromotedOnCPU {
						plan.L2CPUHits = append(plan.L2CPUHits, ref)
					}
				} else {
					plan.L2CPUHits = append(plan.L2CPUHits, ref)
				}
				continue
			}
		}

		plan.L3Misses = append(plan.L3Misses, key)
	}
}
