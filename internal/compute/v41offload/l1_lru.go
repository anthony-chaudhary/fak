package v41offload

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

const (
	KiB                     = int64(1) << 10
	MiB                     = int64(1) << 20
	GiB                     = int64(1) << 30
	DirectIOAlign           = int64(4096)
	DefaultAegisVRAMBytes   = 16 * GiB
	DefaultAegisL1MinBytes  = 8704 * MiB
	DefaultAegisL2MaxBytes  = 21 * GiB
	DefaultEngramCacheBytes = 256 * MiB
	DefaultEngramShardIdx   = uint16(6)
)

var (
	ErrInvalidConfig     = errors.New("v41offload: invalid configuration")
	ErrAllSlotsPinned    = errors.New("v41offload: all slots pinned")
	ErrL2BudgetExceeded  = errors.New("v41offload: L2 budget exceeds strict RSS cap")
	ErrEngramCapExceeded = errors.New("v41offload: engram cache exceeds strict byte cap")
	ErrUnalignedDirectIO = errors.New("v41offload: unaligned O_DIRECT buffer, offset, or length")
	ErrDirectIORequired  = errors.New("v41offload: O_DIRECT open required but unsupported")
	ErrExpertNotMapped   = errors.New("v41offload: expert missing from shard offset table")
	ErrShardOutOfRange   = errors.New("v41offload: shard index out of range")
	ErrStreamerClosed    = errors.New("v41offload: L3 streamer closed")
	ErrPayloadTooLarge   = errors.New("v41offload: payload exceeds slot capacity")
	ErrPrefetcherClosed  = errors.New("v41offload: prefetcher closed")
)

type ExpertKey struct {
	Layer    int32
	ExpertID int32
}

func alignUp(n, align int64) int64 {
	if align <= 1 {
		return n
	}
	rem := n % align
	if rem == 0 {
		return n
	}
	return n + (align - rem)
}

func allocAlignedBytes(totalBytes int64, align int64) ([]byte, []byte) {
	if totalBytes <= 0 {
		return nil, nil
	}
	if align <= 1 {
		b := make([]byte, totalBytes)
		return b, b
	}
	raw := make([]byte, totalBytes+align)
	base := uintptr(unsafe.Pointer(&raw[0]))
	mask := uintptr(align - 1)
	rem := int(base & mask)
	pad := 0
	if rem != 0 {
		pad = int(align) - rem
	}
	aligned := raw[pad : pad+int(totalBytes) : pad+int(totalBytes)]
	return raw, aligned
}

func nextPow2(n int) int {
	p := 1
	for p < n {
		p <<= 1
	}
	return p
}

func hashExpertKey(k ExpertKey) uint32 {
	x := (uint64(uint32(k.Layer)) << 32) | uint64(uint32(k.ExpertID))
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	x *= 0xc4ceb9fe1a85ec53
	x ^= x >> 33
	return uint32(x)
}

type keySlotEntry struct {
	key  ExpertKey
	slot int32
}

type expertIndex struct {
	entries []keySlotEntry
	mask    uint32
}

func newExpertIndex(capacity int) expertIndex {
	sz := nextPow2(capacity * 2)
	if sz < 8 {
		sz = 8
	}
	entries := make([]keySlotEntry, sz)
	for i := range entries {
		entries[i].slot = -1
	}
	return expertIndex{
		entries: entries,
		mask:    uint32(sz - 1),
	}
}

func (idx *expertIndex) get(k ExpertKey) int32 {
	pos := hashExpertKey(k) & idx.mask
	for {
		e := idx.entries[pos]
		if e.slot == -1 {
			return -1
		}
		if e.key == k {
			return e.slot
		}
		pos = (pos + 1) & idx.mask
	}
}

func (idx *expertIndex) set(k ExpertKey, slot int32) {
	pos := hashExpertKey(k) & idx.mask
	for {
		e := &idx.entries[pos]
		if e.slot == -1 || e.key == k {
			e.key = k
			e.slot = slot
			return
		}
		pos = (pos + 1) & idx.mask
	}
}

func (idx *expertIndex) delete(k ExpertKey) {
	pos := hashExpertKey(k) & idx.mask
	for {
		e := idx.entries[pos]
		if e.slot == -1 {
			return
		}
		if e.key == k {
			break
		}
		pos = (pos + 1) & idx.mask
	}
	i := pos
	idx.entries[i].slot = -1
	j := (i + 1) & idx.mask
	for idx.entries[j].slot != -1 {
		ideal := hashExpertKey(idx.entries[j].key) & idx.mask
		if ((j - ideal) & idx.mask) >= ((j - i) & idx.mask) {
			idx.entries[i] = idx.entries[j]
			idx.entries[j].slot = -1
			i = j
		}
		j = (j + 1) & idx.mask
	}
}

func L1SlotCount(freeVRAMBytes, expertBytes int64) (int, error) {
	if expertBytes <= 0 || freeVRAMBytes < expertBytes {
		return 0, fmt.Errorf("%w: freeVRAM=%d expertBytes=%d", ErrInvalidConfig, freeVRAMBytes, expertBytes)
	}
	return int(freeVRAMBytes / expertBytes), nil
}

type L1LRUConfig struct {
	Capacity       int
	FreeVRAMBytes  int64
	ExpertBytes    int64
	SlotBaseOffset int64
}

type L1Stats struct {
	Capacity        int
	Resident        int
	Pinned          int
	Hits            uint64
	Misses          uint64
	Evictions       uint64
	PinFailures     uint64
	VRAMBudgetBytes int64
	ExpertBytes     int64
}

type l1Node struct {
	key      ExpertKey
	prev     int32
	next     int32
	pinCount int32
	resident bool
}

type L1LRU struct {
	mu          sync.Mutex
	nodes       []l1Node
	index       expertIndex
	head        int32
	tail        int32
	freeHead    int32
	capacity    int
	resident    int
	pinned      int
	expertBytes int64
	baseOffset  int64
	vramBudget  int64
	hits        uint64
	misses      uint64
	evictions   uint64
	pinFailures uint64
}

func NewL1LRU(cfg L1LRUConfig) (*L1LRU, error) {
	if cfg.ExpertBytes <= 0 {
		return nil, fmt.Errorf("%w: expertBytes=%d", ErrInvalidConfig, cfg.ExpertBytes)
	}
	capSlots := cfg.Capacity
	budget := cfg.FreeVRAMBytes
	if capSlots <= 0 {
		if budget <= 0 {
			return nil, fmt.Errorf("%w: capacity and freeVRAMBytes both <= 0", ErrInvalidConfig)
		}
		n, err := L1SlotCount(budget, cfg.ExpertBytes)
		if err != nil {
			return nil, err
		}
		capSlots = n
	} else if budget <= 0 {
		budget = int64(capSlots) * cfg.ExpertBytes
	} else if int64(capSlots)*cfg.ExpertBytes > budget {
		return nil, fmt.Errorf("%w: slots(%d)*expertBytes(%d) > freeVRAMBytes(%d)", ErrInvalidConfig, capSlots, cfg.ExpertBytes, budget)
	}
	if cfg.SlotBaseOffset < 0 {
		return nil, fmt.Errorf("%w: negative slotBaseOffset=%d", ErrInvalidConfig, cfg.SlotBaseOffset)
	}

	nodes := make([]l1Node, capSlots)
	for i := 0; i < capSlots; i++ {
		next := int32(i + 1)
		if i == capSlots-1 {
			next = -1
		}
		nodes[i] = l1Node{prev: -1, next: next}
	}

	return &L1LRU{
		nodes:       nodes,
		index:       newExpertIndex(capSlots),
		head:        -1,
		tail:        -1,
		freeHead:    0,
		capacity:    capSlots,
		expertBytes: cfg.ExpertBytes,
		baseOffset:  cfg.SlotBaseOffset,
		vramBudget:  int64(capSlots) * cfg.ExpertBytes,
	}, nil
}

func (l *L1LRU) Capacity() int {
	return l.capacity
}

func (l *L1LRU) ExpertBytes() int64 {
	return l.expertBytes
}

func (l *L1LRU) slotOffset(slotID int32) int64 {
	return l.baseOffset + int64(slotID)*l.expertBytes
}

func (l *L1LRU) unlink(id int32) {
	n := &l.nodes[id]
	if n.prev != -1 {
		l.nodes[n.prev].next = n.next
	} else {
		l.head = n.next
	}
	if n.next != -1 {
		l.nodes[n.next].prev = n.prev
	} else {
		l.tail = n.prev
	}
	n.prev = -1
	n.next = -1
}

func (l *L1LRU) pushFront(id int32) {
	n := &l.nodes[id]
	n.prev = -1
	n.next = l.head
	if l.head != -1 {
		l.nodes[l.head].prev = id
	} else {
		l.tail = id
	}
	l.head = id
}

func (l *L1LRU) moveToFront(id int32) {
	if l.head == id {
		return
	}
	l.unlink(id)
	l.pushFront(id)
}

func (l *L1LRU) Lookup(key ExpertKey) (slotID int32, deviceOffset int64, hit bool) {
	l.mu.Lock()
	id := l.index.get(key)
	if id == -1 {
		l.misses++
		l.mu.Unlock()
		return -1, 0, false
	}
	l.hits++
	l.moveToFront(id)
	off := l.slotOffset(id)
	l.mu.Unlock()
	return id, off, true
}

func (l *L1LRU) Contains(key ExpertKey) (slotID int32, ok bool) {
	l.mu.Lock()
	id := l.index.get(key)
	l.mu.Unlock()
	if id == -1 {
		return -1, false
	}
	return id, true
}

func (l *L1LRU) Touch(key ExpertKey) bool {
	l.mu.Lock()
	id := l.index.get(key)
	if id == -1 {
		l.mu.Unlock()
		return false
	}
	l.moveToFront(id)
	l.mu.Unlock()
	return true
}

func (l *L1LRU) Pin(key ExpertKey) (slotID int32, deviceOffset int64, ok bool) {
	l.mu.Lock()
	id := l.index.get(key)
	if id == -1 {
		l.mu.Unlock()
		return -1, 0, false
	}
	n := &l.nodes[id]
	if n.pinCount == 0 {
		l.pinned++
	}
	n.pinCount++
	l.moveToFront(id)
	off := l.slotOffset(id)
	l.mu.Unlock()
	return id, off, true
}

func (l *L1LRU) Unpin(key ExpertKey) bool {
	l.mu.Lock()
	id := l.index.get(key)
	if id == -1 {
		l.mu.Unlock()
		return false
	}
	ok := l.unpinLocked(id)
	l.mu.Unlock()
	return ok
}

func (l *L1LRU) UnpinSlot(slotID int32) bool {
	l.mu.Lock()
	if slotID < 0 || int(slotID) >= l.capacity || !l.nodes[slotID].resident {
		l.mu.Unlock()
		return false
	}
	ok := l.unpinLocked(slotID)
	l.mu.Unlock()
	return ok
}

func (l *L1LRU) unpinLocked(id int32) bool {
	n := &l.nodes[id]
	if n.pinCount <= 0 {
		return false
	}
	n.pinCount--
	if n.pinCount == 0 {
		l.pinned--
	}
	return true
}

func (l *L1LRU) Allocate(key ExpertKey, pin bool) (slotID int32, deviceOffset int64, evicted ExpertKey, didEvict bool, hit bool, err error) {
	l.mu.Lock()
	if id := l.index.get(key); id != -1 {
		l.hits++
		n := &l.nodes[id]
		if pin {
			if n.pinCount == 0 {
				l.pinned++
			}
			n.pinCount++
		}
		l.moveToFront(id)
		off := l.slotOffset(id)
		l.mu.Unlock()
		return id, off, ExpertKey{}, false, true, nil
	}

	l.misses++
	var victim int32 = -1
	if l.freeHead != -1 {
		victim = l.freeHead
		l.freeHead = l.nodes[victim].next
		l.nodes[victim].next = -1
		l.nodes[victim].prev = -1
		l.resident++
	} else {
		cur := l.tail
		for cur != -1 {
			if l.nodes[cur].pinCount == 0 {
				victim = cur
				break
			}
			cur = l.nodes[cur].prev
		}
		if victim == -1 {
			l.pinFailures++
			l.mu.Unlock()
			return -1, 0, ExpertKey{}, false, false, ErrAllSlotsPinned
		}
		evicted = l.nodes[victim].key
		didEvict = true
		l.index.delete(evicted)
		l.unlink(victim)
		l.evictions++
	}

	n := &l.nodes[victim]
	n.key = key
	n.resident = true
	if pin {
		n.pinCount = 1
		l.pinned++
	} else {
		n.pinCount = 0
	}
	l.index.set(key, victim)
	l.pushFront(victim)
	off := l.slotOffset(victim)
	l.mu.Unlock()
	return victim, off, evicted, didEvict, false, nil
}

func (l *L1LRU) Evict(key ExpertKey) bool {
	l.mu.Lock()
	id := l.index.get(key)
	if id == -1 || l.nodes[id].pinCount > 0 {
		l.mu.Unlock()
		return false
	}
	l.index.delete(key)
	l.unlink(id)
	n := &l.nodes[id]
	n.resident = false
	n.key = ExpertKey{}
	n.next = l.freeHead
	n.prev = -1
	l.freeHead = id
	l.resident--
	l.evictions++
	l.mu.Unlock()
	return true
}

func (l *L1LRU) Stats() L1Stats {
	l.mu.Lock()
	st := L1Stats{
		Capacity:        l.capacity,
		Resident:        l.resident,
		Pinned:          l.pinned,
		Hits:            l.hits,
		Misses:          l.misses,
		Evictions:       l.evictions,
		PinFailures:     l.pinFailures,
		VRAMBudgetBytes: l.vramBudget,
		ExpertBytes:     l.expertBytes,
	}
	l.mu.Unlock()
	return st
}

func (l *L1LRU) HitRate() float64 {
	l.mu.Lock()
	total := l.hits + l.misses
	hits := l.hits
	l.mu.Unlock()
	if total == 0 {
		return 0
	}
	return float64(hits) / float64(total)
}
