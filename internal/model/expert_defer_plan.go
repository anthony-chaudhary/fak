package model

import (
	"fmt"
	"sort"
)

func expertDeferProtectedK(k, maxDeferred int) (int, error) {
	if k < 1 {
		return 0, fmt.Errorf("model: expert defer k = %d, want >= 1", k)
	}
	if maxDeferred < 0 || maxDeferred > k-1 {
		return 0, fmt.Errorf("model: expert defer maxDeferred = %d out of range [0, %d]", maxDeferred, k-1)
	}
	return k - maxDeferred, nil
}

// expertDeferPartition is one token's routed top-k split into the work that runs at its own layer and the
// work that runs one layer late. Immediate and Deferred are disjoint and their concatenation is a
// permutation of the input picks: a deferred expert is POSTPONED, never dropped, which is what makes
// the layer-late reconcile a SUM onto the emitted vector rather than a recompute.
type expertDeferPartition struct {
	// Immediate is the protected set — the highest-router-weight picks, ordered by descending
	// weight (ties by ascending expert index, torch.topk's order).
	Immediate []routePick
	// Deferred is the complement — the lowest-router-weight picks, in the same order. It is nil
	// when nothing is deferred, so the identity grade allocates nothing.
	Deferred []routePick
}

func partitionDeferredExperts(picks []routePick, maxDeferred int) (expertDeferPartition, error) {
	protectedK, err := expertDeferProtectedK(len(picks), maxDeferred)
	if err != nil {
		return expertDeferPartition{}, err
	}
	if protectedK >= len(picks) {
		return expertDeferPartition{Immediate: picks}, nil
	}
	ranked := make([]routePick, len(picks))
	copy(ranked, picks)
	sort.Slice(ranked, func(a, b int) bool {
		if ranked[a].weight != ranked[b].weight {
			return ranked[a].weight > ranked[b].weight
		}
		return ranked[a].expert < ranked[b].expert
	})
	return expertDeferPartition{
		Immediate: ranked[:protectedK:protectedK],
		Deferred:  ranked[protectedK:],
	}, nil
}
