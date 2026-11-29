package ggufload

// GraphArenaSlot holds a cached graph signature and its reusable buffer key.
type GraphArenaSlot struct {
	Signature uint64
	Active    bool
}

// DualGraphReuseCache maintains two independent graph-reuse arenas keyed by
// hasOutputs (n_outputs > 0) so alternating draft and verify steps do not
// evict each other.
type DualGraphReuseCache struct {
	draft  GraphArenaSlot // hasOutputs == false
	verify GraphArenaSlot // hasOutputs == true
}

// LookupOrUpdate checks whether the arena for hasOutputs already holds the
// given signature and is active. Returns true on a cache hit (reuse), or
// updates the slot and returns false on a miss (rebuild).
func (c *DualGraphReuseCache) LookupOrUpdate(hasOutputs bool, signature uint64) bool {
	slot := &c.draft
	if hasOutputs {
		slot = &c.verify
	}
	if slot.Active && slot.Signature == signature {
		return true
	}
	slot.Signature = signature
	slot.Active = true
	return false
}

// Invalidate marks both arenas inactive.
func (c *DualGraphReuseCache) Invalidate() {
	c.draft.Active = false
	c.verify.Active = false
}
