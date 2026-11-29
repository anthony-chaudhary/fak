// SPDX-License-Identifier: Apache-2.0

package model

import (
	"errors"
	"fmt"
	"slices"
)

// PicchioBatchPlan separates hit pins, victim reservations (never-while-loading), and miss reads.
type PicchioBatchPlan struct {
	Hits     []int
	Victims  []int
	Misses   []int
	TopKOrds []int
}

// PlanExpertStreamingBatch executes the 3-pass batch loader plan:
// 1) resolve resident hits, 2) reserve non-loading LRU victims, 3) list miss reads in top-k order.
func PlanExpertStreamingBatch(picks []int, resident map[int]bool, loading map[int]bool, lruOrder []int, capacity int) (PicchioBatchPlan, error) {
	if capacity <= 0 {
		return PicchioBatchPlan{}, fmt.Errorf("model: capacity %d must be > 0", capacity)
	}
	var plan PicchioBatchPlan
	plan.TopKOrds = append(plan.TopKOrds, picks...)
	pickSet := make(map[int]bool, len(picks))
	for _, id := range picks {
		if pickSet[id] {
			continue
		}
		pickSet[id] = true
		if resident[id] {
			plan.Hits = append(plan.Hits, id)
		} else {
			plan.Misses = append(plan.Misses, id)
		}
	}
	freeSlots := capacity - len(resident)
	needVictims := len(plan.Misses) - freeSlots
	if needVictims < 0 {
		needVictims = 0
	}
	for _, cand := range lruOrder {
		if len(plan.Victims) >= needVictims {
			break
		}
		if pickSet[cand] || loading[cand] || !resident[cand] {
			continue
		}
		plan.Victims = append(plan.Victims, cand)
	}
	if len(plan.Victims) < needVictims {
		return plan, errors.New("model: insufficient evictable non-loading victims")
	}
	return plan, nil
}

// NextLayerPrefetchGate gates L+1 router-prediction prefetch by rolling prediction accuracy.
type NextLayerPrefetchGate struct {
	MinAccuracy float64
	Total       int
	Hits        int
}

// ShouldPrefetch returns true while warm-up (< 4 samples) or rolling accuracy >= MinAccuracy.
func (g *NextLayerPrefetchGate) ShouldPrefetch() bool {
	if g.Total < 4 {
		return true
	}
	return float64(g.Hits)/float64(g.Total) >= g.MinAccuracy
}

// Observe records predicted vs actual next-layer expert picks.
func (g *NextLayerPrefetchGate) Observe(predicted, actual []int) {
	if len(actual) == 0 {
		return
	}
	actualSet := make(map[int]bool, len(actual))
	for _, id := range actual {
		actualSet[id] = true
	}
	for _, p := range predicted {
		g.Total++
		if actualSet[p] {
			g.Hits++
		}
	}
}

// GroupedDecodeTeam assigns active routed experts into deterministic worker-team batches.
type GroupedDecodeTeam struct {
	TeamID    int
	ExpertIDs []int
}

// PlanGroupedDecodeTeams partitions unique active experts across teamCount worker teams.
func PlanGroupedDecodeTeams(activeExperts []int, teamCount int) ([]GroupedDecodeTeam, error) {
	if teamCount <= 0 {
		return nil, fmt.Errorf("model: teamCount %d must be > 0", teamCount)
	}
	seen := make(map[int]bool, len(activeExperts))
	uniq := make([]int, 0, len(activeExperts))
	for _, id := range activeExperts {
		if !seen[id] {
			seen[id] = true
			uniq = append(uniq, id)
		}
	}
	slices.Sort(uniq)
	teams := make([]GroupedDecodeTeam, teamCount)
	for i := range teams {
		teams[i].TeamID = i
	}
	for idx, id := range uniq {
		t := idx % teamCount
		teams[t].ExpertIDs = append(teams[t].ExpertIDs, id)
	}
	return teams, nil
}
