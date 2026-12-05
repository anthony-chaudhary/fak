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

type expertDeferPartition struct {
	Immediate []routePick
	Deferred  []routePick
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
