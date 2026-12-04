package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// MoEPrefillWave holds one slot-bounded wave of unique MoE experts and the
// routed (pair index, expert ID) entries served by that wave.
type MoEPrefillWave struct {
	Experts []int32
	Pairs   []int
	IDs     []int32
}

// PlanPrefillWaves partitions hostIDs into waves of at most lb.pool.ExpertLimit()
// unique experts, placing already-resident experts in Wave 0 first so cached
// experts are hit before any eviction occurs.
func (b *MoEExpertBinder) PlanPrefillWaves(layer int, hostIDs []int32) ([]MoEPrefillWave, error) {
	return b.planPrefillWaves(layer, hostIDs, false)
}

func (b *MoEExpertBinder) PlanPingPongPrefillWaves(layer int, hostIDs []int32) ([]MoEPrefillWave, error) {
	return b.planPrefillWaves(layer, hostIDs, true)
}

func (b *MoEExpertBinder) planPrefillWaves(layer int, hostIDs []int32, halfPool bool) ([]MoEPrefillWave, error) {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return nil, fmt.Errorf("moe_expert_binder: binder is closed")
	}
	lb, err := b.bindingFor(layer)
	if err != nil {
		return nil, err
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()
	if !lb.bound || lb.pool == nil {
		return nil, fmt.Errorf("moe_expert_binder: layer %d is not bound", layer)
	}

	slots := lb.pool.ExpertLimit()
	if slots <= 0 {
		return nil, fmt.Errorf("moe_expert_binder: layer %d has invalid slot limit %d", layer, slots)
	}
	if len(hostIDs) == 0 {
		return nil, nil
	}

	width := slots
	if halfPool {
		width = max(1, slots/2)
	}

	nexp := lb.pool.NumExperts()
	seen := make(map[int32]struct{}, len(hostIDs))
	var resident, cold []int32
	for _, rawID := range hostIDs {
		eid := int(rawID)
		if eid < 0 || eid >= nexp {
			continue
		}
		if _, ok := seen[rawID]; ok {
			continue
		}
		seen[rawID] = struct{}{}
		if lb.pool.SlotOf(eid) >= 0 {
			resident = append(resident, rawID)
		} else {
			cold = append(cold, rawID)
		}
	}
	ordered := make([]int32, 0, len(resident)+len(cold))
	ordered = append(ordered, resident...)
	ordered = append(ordered, cold...)
	if len(ordered) == 0 {
		return nil, nil
	}

	nwaves := (len(ordered) + width - 1) / width
	waves := make([]MoEPrefillWave, nwaves)
	expToWave := make(map[int32]int, len(ordered))
	for i, eid := range ordered {
		w := i / width
		waves[w].Experts = append(waves[w].Experts, eid)
		expToWave[eid] = w
	}
	for pairIdx, rawID := range hostIDs {
		w, ok := expToWave[rawID]
		if !ok {
			continue
		}
		waves[w].Pairs = append(waves[w].Pairs, pairIdx)
		waves[w].IDs = append(waves[w].IDs, rawID)
	}
	return waves, nil
}

// PreparePrefillWave bulk-DMAs missed experts in wave into layer's VRAM slot
// pool on stream, patches the HAL pointer table, and returns each wave entry's
// resolved VRAM slot index (or -1 if not resident).
func (b *MoEExpertBinder) PreparePrefillWave(layer int, wave MoEPrefillWave, stream compute.ExpertRefillStream) ([]int32, int, error) {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return nil, 0, fmt.Errorf("moe_expert_binder: binder is closed")
	}
	lb, err := b.bindingFor(layer)
	if err != nil {
		return nil, 0, err
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()
	refills, err := b.prepareLocked(lb, wave.Experts, stream)
	if err != nil {
		return nil, 0, err
	}
	slotIDs := make([]int32, len(wave.IDs))
	for i, rawID := range wave.IDs {
		slotIDs[i] = int32(lb.pool.SlotOf(int(rawID)))
	}
	return slotIDs, refills, nil
}

func (b *MoEExpertBinder) PreparePrefillWavePinned(layer int, wave MoEPrefillWave, stream compute.ExpertRefillStream) (slotIDs []int32, pinnedSlots []int, refills int, err error) {
	b.closeMu.RLock()
	defer b.closeMu.RUnlock()
	if b.closed {
		return nil, nil, 0, fmt.Errorf("moe_expert_binder: binder is closed")
	}
	lb, err := b.bindingFor(layer)
	if err != nil {
		return nil, nil, 0, err
	}

	lb.mu.Lock()
	defer lb.mu.Unlock()
	refills, err = b.prepareLocked(lb, wave.Experts, stream)
	if err != nil {
		return nil, nil, 0, err
	}

	seen := make(map[int]struct{}, len(wave.Experts))
	pinnedSlots = make([]int, 0, len(wave.Experts))
	for _, rawID := range wave.Experts {
		slot := lb.pool.SlotOf(int(rawID))
		if slot < 0 {
			continue
		}
		if _, ok := seen[slot]; ok {
			continue
		}
		if _, err := lb.pins.Pin(slot, compute.ExpertStreamCompute); err != nil {
			for _, s := range pinnedSlots {
				_, _ = lb.pins.Unpin(s, compute.ExpertStreamCompute)
			}
			return nil, nil, 0, err
		}
		seen[slot] = struct{}{}
		pinnedSlots = append(pinnedSlots, slot)
	}

	slotIDs = make([]int32, len(wave.IDs))
	for i, rawID := range wave.IDs {
		slotIDs[i] = int32(lb.pool.SlotOf(int(rawID)))
	}
	return slotIDs, pinnedSlots, refills, nil
}

func (b *MoEExpertBinder) ReleasePrefillWavePins(layer int, pinnedSlots []int) error {
	return b.UnpinLayerSlots(layer, pinnedSlots)
}
