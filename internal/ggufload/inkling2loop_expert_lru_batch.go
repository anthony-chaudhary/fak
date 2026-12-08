package ggufload

import "fmt"

// dedupRoutedExpertIDs returns unique non-negative expert IDs from a batched
// or speculative (T>1) routing slice, preserving first-seen order.
func dedupRoutedExpertIDs(ids []int32) []int32 {
	if len(ids) == 0 {
		return nil
	}
	seen := make(map[int32]struct{}, len(ids))
	var out []int32
	for _, id := range ids {
		if id < 0 {
			continue
		}
		if _, ok := seen[id]; ok {
			continue
		}
		seen[id] = struct{}{}
		out = append(out, id)
	}
	return out
}

// checkBatchSlotCapacity enforces slotsPerLayer >= unique(ids) so a T>1 batch
// cannot evict an expert needed by another token in the same batch.
func checkBatchSlotCapacity(slotsPerLayer int, ids []int32) ([]int32, error) {
	unique := dedupRoutedExpertIDs(ids)
	if len(unique) == 0 {
		return nil, nil
	}
	if slotsPerLayer < len(unique) {
		return unique, fmt.Errorf("inkling2: slotsPerLayer=%d < unique routed experts=%d", slotsPerLayer, len(unique))
	}
	return unique, nil
}

func filterValidUniqueExpertIDs(ids []int32, numExperts int) []int32 {
	unique := dedupRoutedExpertIDs(ids)
	if len(unique) == 0 {
		return nil
	}
	out := unique[:0]
	for _, id := range unique {
		if int(id) < numExperts {
			out = append(out, id)
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// accessBatch records a T>1 deduplicated batch of routed expert IDs.
// It enforces expertLimit >= len(unique) and touches all cached experts before
// evicting any victims so active experts in the batch are never evicted.
func (l *ink2ExpertLRU) accessBatch(ids []int32) ([]ink2SlotRefill, error) {
	return l.accessBatchWithAdmit(ids, false)
}

func (l *ink2ExpertLRU) accessBatchWithAdmit(ids []int32, forceAdmit bool) ([]ink2SlotRefill, error) {
	if l == nil || l.expertLimit <= 0 {
		return nil, fmt.Errorf("inkling2: LRU pool is uninitialized or has 0 slots")
	}
	valid := filterValidUniqueExpertIDs(ids, l.numExperts)
	if len(valid) == 0 {
		return nil, nil
	}
	if len(valid) > l.expertLimit {
		return nil, fmt.Errorf("inkling2: slotsPerLayer=%d < unique routed experts=%d", l.expertLimit, len(valid))
	}

	// Phase 1: move all already-cached experts in the batch to MRU front first
	// so Phase 2 evictions never pick an expert active in this batch.
	var misses []int
	for _, rawID := range valid {
		eid := int(rawID)
		if l.expertIdx[eid] >= 0 {
			l.hits.Add(1)
			l.order.MoveToFront(l.nodes[eid])
			continue
		}
		misses = append(misses, eid)
	}

	// Phase 2: admit missing experts.
	var refills []ink2SlotRefill
	for _, eid := range misses {
		l.misses.Add(1)
		l.missSeen[eid]++
		if !forceAdmit && l.missSeen[eid] < l.admitThreshold {
			continue
		}
		l.missSeen[eid] = 0
		refills = append(refills, l.admit(eid))
	}
	return refills, nil
}

func (p *ink2LayerLRUPool) applyBatch(ids []int32) error {
	refills, err := p.lru.accessBatchWithAdmit(ids, false)
	if err != nil {
		return err
	}
	return p.applyRefills(refills)
}

func (p *ink2LayerLRUPool) applyWave(ids []int32) error {
	refills, err := p.lru.accessBatchWithAdmit(ids, true)
	if err != nil {
		return err
	}
	return p.applyRefills(refills)
}

func (p *ink2LayerLRUPool) applyRefills(refills []ink2SlotRefill) error {
	if len(refills) == 0 {
		return nil
	}
	for _, r := range refills {
		for _, st := range []*ink2ExpertBufStack{p.gateUp, p.down} {
			if st == nil {
				continue
			}
			dst := st.vramPtr(r.slot)
			src := st.mappedPtr(r.expertID)
			if err := p.ptrDev.Ink2CopyExpertAsync(dst, src, st.expertBytes); err != nil {
				return err
			}
			if r.evicted >= 0 {
				st.hostPtrs[r.evicted] = st.uncachedPtr(r.evicted)
			}
			st.hostPtrs[r.expertID] = dst
		}
	}
	for _, st := range []*ink2ExpertBufStack{p.gateUp, p.down} {
		if st == nil {
			continue
		}
		if err := p.ptrDev.Ink2PtrTableWrite(st.devPtrs, st.hostPtrs); err != nil {
			return err
		}
	}
	return nil
}

// ink2PrefetchPlan describes the DMA delta needed on the secondary prefetch
// stream (Stream=1) for layer L+1 while layer L executes on the compute stream.
type ink2PrefetchPlan struct {
	Layer      int
	Stream     int
	UniqueIDs  []int32
	CachedIDs  []int32
	MissingIDs []int32
	Refills    []ink2SlotRefill
}

// planLayerPrefetchDelta computes a non-mutating L+1 prefetch delta for lru,
// enforcing slotsPerLayer >= unique(ids) and selecting LRU victims that are not
// present in the incoming batch.
func planLayerPrefetchDelta(layer int, lru *ink2ExpertLRU, ids []int32) (*ink2PrefetchPlan, error) {
	if layer < 0 {
		return nil, fmt.Errorf("inkling2: invalid prefetch layer %d", layer)
	}
	if lru == nil || lru.expertLimit <= 0 {
		return nil, fmt.Errorf("inkling2: prefetch target layer %d has no LRU pool", layer)
	}
	valid := filterValidUniqueExpertIDs(ids, lru.numExperts)
	if len(valid) > lru.expertLimit {
		return nil, fmt.Errorf("inkling2: layer %d slotsPerLayer=%d < unique routed experts=%d", layer, lru.expertLimit, len(valid))
	}

	plan := &ink2PrefetchPlan{
		Layer:     layer,
		Stream:    1,
		UniqueIDs: valid,
	}
	if len(valid) == 0 {
		return plan, nil
	}

	pinned := make(map[int]struct{}, len(valid))
	for _, rawID := range valid {
		eid := int(rawID)
		pinned[eid] = struct{}{}
		if lru.expertIdx[eid] >= 0 {
			plan.CachedIDs = append(plan.CachedIDs, rawID)
		} else {
			plan.MissingIDs = append(plan.MissingIDs, rawID)
		}
	}
	if len(plan.MissingIDs) == 0 {
		return plan, nil
	}

	missIdx := 0
	for i := len(lru.freeSlots) - 1; i >= 0 && missIdx < len(plan.MissingIDs); i-- {
		plan.Refills = append(plan.Refills, ink2SlotRefill{
			expertID: int(plan.MissingIDs[missIdx]),
			slot:     lru.freeSlots[i],
			evicted:  -1,
		})
		missIdx++
	}
	for e := lru.order.Back(); e != nil && missIdx < len(plan.MissingIDs); e = e.Prev() {
		victim := e.Value.(int)
		if _, isPinned := pinned[victim]; isPinned {
			continue
		}
		plan.Refills = append(plan.Refills, ink2SlotRefill{
			expertID: int(plan.MissingIDs[missIdx]),
			slot:     lru.expertIdx[victim],
			evicted:  victim,
		})
		missIdx++
	}
	return plan, nil
}

// ink2TwoStreamPlanner coordinates L+1 prefetch delta planning on stream 1
// across a stack of per-layer LRU pools.
type ink2TwoStreamPlanner struct {
	lrus []*ink2ExpertLRU
}

func newInk2TwoStreamPlanner(lrus []*ink2ExpertLRU) *ink2TwoStreamPlanner {
	return &ink2TwoStreamPlanner{lrus: lrus}
}

func planExpertWaves(l *ink2ExpertLRU, ids []int32) ([][]int32, error) {
	if l == nil || l.expertLimit <= 0 {
		return nil, fmt.Errorf("inkling2: LRU pool is uninitialized or has 0 slots")
	}
	valid := filterValidUniqueExpertIDs(ids, l.numExperts)
	if len(valid) == 0 {
		return nil, nil
	}
	if len(valid) <= l.expertLimit {
		return [][]int32{valid}, nil
	}
	var resident, missing []int32
	for _, eid := range valid {
		if l.expertIdx[int(eid)] >= 0 {
			resident = append(resident, eid)
		} else {
			missing = append(missing, eid)
		}
	}
	ordered := make([]int32, 0, len(valid))
	ordered = append(ordered, resident...)
	ordered = append(ordered, missing...)
	var waves [][]int32
	for i := 0; i < len(ordered); i += l.expertLimit {
		end := min(i+l.expertLimit, len(ordered))
		waves = append(waves, ordered[i:end])
	}
	return waves, nil
}

func (l *ink2ExpertLRU) accessBatchWaves(ids []int32) ([][]int32, [][]ink2SlotRefill, error) {
	waves, err := planExpertWaves(l, ids)
	if err != nil || len(waves) == 0 {
		return waves, nil, err
	}
	out := make([][]ink2SlotRefill, len(waves))
	for i, w := range waves {
		refills, err := l.accessBatch(w)
		if err != nil {
			return nil, nil, err
		}
		out[i] = refills
	}
	return waves, out, nil
}

// planNext returns the L+1 prefetch delta for currentLayer+1, or (nil, nil)
// when currentLayer is the final layer.
func (p *ink2TwoStreamPlanner) planNext(currentLayer int, nextIDs []int32) (*ink2PrefetchPlan, error) {
	if p == nil {
		return nil, nil
	}
	nextLayer := currentLayer + 1
	if nextLayer < 0 || nextLayer >= len(p.lrus) {
		return nil, nil
	}
	return planLayerPrefetchDelta(nextLayer, p.lrus[nextLayer], nextIDs)
}
