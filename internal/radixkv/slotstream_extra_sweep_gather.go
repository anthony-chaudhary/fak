package radixkv

import "sort"

// SweepGatherRequest describes a prefill or decode expert gather batch.
type SweepGatherRequest struct {
	ExpertIDs []int
	IsSweep   bool // true for sequential prefill sweeps that must not promote/evict hot decode slots
}

// SweepGatherPlan holds sorted unique expert IDs and whether cache promotion is suppressed.
type SweepGatherPlan struct {
	SortedIndices     []int
	SuppressPromotion bool
}

// PlanScanResistantGather deduplicates and sorts expert indices for coalesced
// gather and suppresses cache promotion on bulk prefill sweeps.
func PlanScanResistantGather(req SweepGatherRequest) SweepGatherPlan {
	if len(req.ExpertIDs) == 0 {
		return SweepGatherPlan{SuppressPromotion: req.IsSweep}
	}
	seen := make(map[int]struct{}, len(req.ExpertIDs))
	sorted := make([]int, 0, len(req.ExpertIDs))
	for _, id := range req.ExpertIDs {
		if _, ok := seen[id]; ok {
			continue
		}
		seen[id] = struct{}{}
		sorted = append(sorted, id)
	}
	sort.Ints(sorted)
	return SweepGatherPlan{
		SortedIndices:     sorted,
		SuppressPromotion: req.IsSweep,
	}
}
