package radixkv

// DefaultDraftClockSlots is the bounded 64-slot capacity for streamed draft-head experts.
const DefaultDraftClockSlots = 64

type clockSlot struct {
	key  uint64
	used bool
	ref  bool
	pins int
}

// DraftClockCache implements a bounded CLOCK replacement cache with pin
// protection for streamed draft-head experts.
type DraftClockCache struct {
	slots []clockSlot
	index map[uint64]int
	hand  int
}

// NewDraftClockCache creates a CLOCK cache with capacity slots (defaults to 64 if <= 0).
func NewDraftClockCache(capacity int) *DraftClockCache {
	if capacity <= 0 {
		capacity = DefaultDraftClockSlots
	}
	return &DraftClockCache{
		slots: make([]clockSlot, capacity),
		index: make(map[uint64]int, capacity),
	}
}

// Capacity returns the fixed slot count.
func (c *DraftClockCache) Capacity() int { return len(c.slots) }

// Lookup checks whether key is resident and sets its CLOCK reference bit if touch is true.
func (c *DraftClockCache) Lookup(key uint64, touch bool) (slot int, hit bool) {
	idx, ok := c.index[key]
	if !ok {
		return -1, false
	}
	if touch {
		c.slots[idx].ref = true
	}
	return idx, true
}

// Pin increments the pin count for a resident key.
func (c *DraftClockCache) Pin(key uint64) bool {
	idx, ok := c.index[key]
	if !ok {
		return false
	}
	c.slots[idx].pins++
	c.slots[idx].ref = true
	return true
}

// Unpin decrements the pin count for a resident key.
func (c *DraftClockCache) Unpin(key uint64) {
	idx, ok := c.index[key]
	if !ok || c.slots[idx].pins == 0 {
		return
	}
	c.slots[idx].pins--
}

// Admit places key into a free or CLOCK-evicted unpinned slot. Returns false if all slots are pinned.
func (c *DraftClockCache) Admit(key uint64) (slot int, evicted uint64, hadEviction bool, ok bool) {
	if idx, exists := c.index[key]; exists {
		c.slots[idx].ref = true
		return idx, 0, false, true
	}
	n := len(c.slots)
	for steps := 0; steps < 2*n; steps++ {
		s := &c.slots[c.hand]
		idx := c.hand
		c.hand = (c.hand + 1) % n
		if !s.used {
			*s = clockSlot{key: key, used: true, ref: true}
			c.index[key] = idx
			return idx, 0, false, true
		}
		if s.pins > 0 {
			continue
		}
		if s.ref {
			s.ref = false
			continue
		}
		old := s.key
		delete(c.index, old)
		*s = clockSlot{key: key, used: true, ref: true}
		c.index[key] = idx
		return idx, old, true, true
	}
	return -1, 0, false, false
}
