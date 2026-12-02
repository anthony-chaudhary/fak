package compute

import (
	"fmt"
	"sort"
)

// v41_prefill_routed_groups.go -- host-side grouping of one prefill layer's routed picks for the
// fused device routed MoE (cuda/v41_prefill_routed.cuh). The routing list is known on the host
// before the layer runs, so the expert-major grouping is an O(pairs) host pass here rather than a
// device counting sort; the device then sees only grouped (row, weight) pairs and one offset array.
// This file carries no build tag so the grouping contract is testable without CUDA.

// V41RoutedPick is one route of a token: a used expert and its weight.
type V41RoutedPick struct {
	Expert int
	Weight float32
}

// V41RoutedGroups is the grouped routing list of one layer. Experts is the used-expert order (ascending
// expert id, which is the blob order); group u covers pairs [GroupOff[u], GroupOff[u+1]). Rows and
// Weights are the per-pair token row (as f32, exact below 2^24) and route weight in group order.
type V41RoutedGroups struct {
	Experts  []int
	GroupOff []int32
	Rows     []float32
	Weights  []float32
}

// V41BuildRoutedGroups groups perToken[t] (the picks of token t) into expert-major groups. A token may
// pick an expert at most once: a duplicate would put two pairs of one token in one group, which the
// device scatter does not serialize. Within a group, rows keep ascending token order. It applies no
// token or expert bound; the layer seam uses V41BuildRoutedGroupsBounded.
func V41BuildRoutedGroups(perToken [][]V41RoutedPick) (V41RoutedGroups, error) {
	return v41BuildRoutedGroups(perToken, -1, -1)
}

// V41BuildRoutedGroupsBounded is V41BuildRoutedGroups with the layer bounds enforced: every token index
// must be below T (len(perToken) may not exceed T) and every expert id must be below E. T and E must be
// positive.
func V41BuildRoutedGroupsBounded(perToken [][]V41RoutedPick, T, E int) (V41RoutedGroups, error) {
	if T <= 0 || E <= 0 {
		return V41RoutedGroups{}, fmt.Errorf("compute: v41 routed groups: refused bounds T=%d E=%d", T, E)
	}
	return v41BuildRoutedGroups(perToken, T, E)
}

// v41BuildRoutedGroups does the grouping. A negative tokenLimit or expertLimit means unbounded.
func v41BuildRoutedGroups(perToken [][]V41RoutedPick, tokenLimit, expertLimit int) (V41RoutedGroups, error) {
	if tokenLimit >= 0 && len(perToken) > tokenLimit {
		return V41RoutedGroups{}, fmt.Errorf("compute: v41 routed groups: %d tokens exceed T=%d", len(perToken), tokenLimit)
	}
	type pair struct {
		row    int
		weight float32
	}
	byExpert := map[int][]pair{}
	for t, picks := range perToken {
		seen := make(map[int]bool, len(picks))
		for _, p := range picks {
			if p.Expert < 0 {
				return V41RoutedGroups{}, fmt.Errorf("compute: v41 routed groups: token %d has negative expert %d", t, p.Expert)
			}
			if expertLimit >= 0 && p.Expert >= expertLimit {
				return V41RoutedGroups{}, fmt.Errorf("compute: v41 routed groups: token %d expert %d >= E=%d", t, p.Expert, expertLimit)
			}
			if seen[p.Expert] {
				return V41RoutedGroups{}, fmt.Errorf("compute: v41 routed groups: token %d picks expert %d twice", t, p.Expert)
			}
			seen[p.Expert] = true
			byExpert[p.Expert] = append(byExpert[p.Expert], pair{row: t, weight: p.Weight})
		}
	}
	var out V41RoutedGroups
	out.Experts = make([]int, 0, len(byExpert))
	for e := range byExpert {
		out.Experts = append(out.Experts, e)
	}
	sort.Ints(out.Experts)
	out.GroupOff = make([]int32, 0, len(out.Experts)+1)
	out.GroupOff = append(out.GroupOff, 0)
	for _, e := range out.Experts {
		for _, p := range byExpert[e] {
			out.Rows = append(out.Rows, float32(p.row))
			out.Weights = append(out.Weights, p.weight)
		}
		out.GroupOff = append(out.GroupOff, int32(len(out.Rows)))
	}
	return out, nil
}
