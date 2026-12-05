package model

import "sort"

type ExpertPlacementScore struct {
	Coverage float64 `json:"coverage"`
	Drift    float64 `json:"drift"`
}

func ScoreExpertPlacement(freq []int64, residentMask []bool, k int) ExpertPlacementScore {
	var served, total int64
	for e, f := range freq {
		if f < 0 {
			f = 0
		}
		total += f
		if e < len(residentMask) && residentMask[e] {
			served += f
		}
	}
	var score ExpertPlacementScore
	if total > 0 {
		score.Coverage = float64(served) / float64(total)
	}

	if k <= 0 {
		return score // no top-k window to compare against — drift is undefined, reported as 0.
	}
	topk := observedTopK(freq, k)
	overlap := 0
	for _, e := range topk {
		if e < len(residentMask) && residentMask[e] {
			overlap++
		}
	}
	score.Drift = 1 - float64(overlap)/float64(k)
	return score
}

func observedTopK(freq []int64, k int) []int {
	idx := make([]int, len(freq))
	for e := range freq {
		idx[e] = e
	}
	sort.SliceStable(idx, func(a, b int) bool {
		fa, fb := freq[idx[a]], freq[idx[b]]
		if fa != fb {
			return fa > fb // larger frequency first
		}
		return idx[a] < idx[b] // stable tie-break: lower expert id wins
	})
	if k > len(idx) {
		k = len(idx)
	}
	return idx[:k]
}

func ExpertAccessHistogram(events []ExpertAccessTraceEvent, numExperts int) []int64 {
	if numExperts <= 0 {
		return nil
	}
	hist := make([]int64, numExperts)
	for _, ev := range events {
		if ev.Expert < 0 || ev.Expert >= numExperts {
			continue
		}
		hist[ev.Expert]++
	}
	return hist
}
