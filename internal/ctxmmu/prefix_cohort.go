package ctxmmu

import (
	"fmt"
	"slices"
	"sort"
)

type DecodeRoute uint8

const (
	RouteStandardDecode DecodeRoute = iota
	RouteCascadeAttention
)

func (r DecodeRoute) String() string {
	switch r {
	case RouteCascadeAttention:
		return "cascade_attention"
	default:
		return "standard_decode"
	}
}

type PrefixCohortConfig struct {
	MinCohortSize   int
	MinPrefixTokens int
}

func (c PrefixCohortConfig) normalized() PrefixCohortConfig {
	if c.MinCohortSize < 2 {
		c.MinCohortSize = 2
	}
	if c.MinPrefixTokens < 1 {
		c.MinPrefixTokens = 1
	}
	return c
}

type PrefixCohortRequest struct {
	ID     int64
	Tokens []int
}

type PrefixCohort struct {
	SharedPrefix    []int
	SharedPrefixLen int
	Requests        []PrefixCohortRequest
	Indices         []int
	Route           DecodeRoute
}

type PrefixCohortPartition struct {
	Cohorts          []PrefixCohort
	Singletons       []PrefixCohortRequest
	SingletonIndices []int
	Config           PrefixCohortConfig
}

func PartitionPrefixCohorts(reqs []PrefixCohortRequest, cfg PrefixCohortConfig) PrefixCohortPartition {
	cfg = cfg.normalized()
	out := PrefixCohortPartition{Config: cfg}
	if len(reqs) == 0 {
		return out
	}

	trie := NewPromptTrie()
	terminalIndices := make(map[*TrieNode][]int, len(reqs))
	for i, req := range reqs {
		node := trie.Insert(req.Tokens, nil)
		terminalIndices[node] = append(terminalIndices[node], i)
	}

	var walk func(node *TrieNode) []int
	walk = func(node *TrieNode) []int {
		if node == nil {
			return nil
		}
		var unassigned []int
		if len(node.Children) > 0 {
			childTokens := make([]int, 0, len(node.Children))
			for tok := range node.Children {
				childTokens = append(childTokens, tok)
			}
			sort.Ints(childTokens)
			for _, tok := range childTokens {
				unassigned = append(unassigned, walk(node.Children[tok])...)
			}
		}
		unassigned = append(unassigned, terminalIndices[node]...)

		if node.Depth >= cfg.MinPrefixTokens && len(unassigned) >= cfg.MinCohortSize {
			sort.Ints(unassigned)
			prefix := extractNodePrefix(node)
			cohortReqs := make([]PrefixCohortRequest, len(unassigned))
			for i, idx := range unassigned {
				cohortReqs[i] = reqs[idx]
			}
			out.Cohorts = append(out.Cohorts, PrefixCohort{
				SharedPrefix:    prefix,
				SharedPrefixLen: len(prefix),
				Requests:        cohortReqs,
				Indices:         unassigned,
				Route:           RouteCascadeAttention,
			})
			return nil
		}
		return unassigned
	}

	remaining := walk(trie.Root())
	sort.Ints(remaining)
	out.SingletonIndices = remaining
	out.Singletons = make([]PrefixCohortRequest, len(remaining))
	for i, idx := range remaining {
		out.Singletons[i] = reqs[idx]
	}

	sort.Slice(out.Cohorts, func(i, j int) bool {
		return out.Cohorts[i].Indices[0] < out.Cohorts[j].Indices[0]
	})
	return out
}

func extractNodePrefix(node *TrieNode) []int {
	if node == nil || node.Depth == 0 {
		return nil
	}
	prefix := make([]int, node.Depth)
	curr := node
	for i := node.Depth - 1; i >= 0 && curr != nil; i-- {
		prefix[i] = curr.Token
		curr = curr.Parent
	}
	return prefix
}

func VerifyNoCrossCohortLeakage(reqs []PrefixCohortRequest, p PrefixCohortPartition) error {
	seen := make(map[int]int, len(reqs))
	for cIdx, c := range p.Cohorts {
		if c.Route != RouteCascadeAttention {
			return fmt.Errorf("cohort %d has route %v, want %v", cIdx, c.Route, RouteCascadeAttention)
		}
		if len(c.Indices) < p.Config.MinCohortSize {
			return fmt.Errorf("cohort %d size %d < min %d", cIdx, len(c.Indices), p.Config.MinCohortSize)
		}
		if c.SharedPrefixLen < p.Config.MinPrefixTokens || len(c.SharedPrefix) != c.SharedPrefixLen {
			return fmt.Errorf("cohort %d shared prefix len %d invalid (min %d)", cIdx, c.SharedPrefixLen, p.Config.MinPrefixTokens)
		}
		for _, idx := range c.Indices {
			if idx < 0 || idx >= len(reqs) {
				return fmt.Errorf("cohort %d index %d out of range", cIdx, idx)
			}
			if prev, dup := seen[idx]; dup {
				return fmt.Errorf("request %d leaked across cohorts (%d and %d)", idx, prev, cIdx)
			}
			seen[idx] = cIdx
			if len(reqs[idx].Tokens) < c.SharedPrefixLen || !slices.Equal(reqs[idx].Tokens[:c.SharedPrefixLen], c.SharedPrefix) {
				return fmt.Errorf("request %d does not match cohort %d shared prefix", idx, cIdx)
			}
		}
	}
	for _, idx := range p.SingletonIndices {
		if idx < 0 || idx >= len(reqs) {
			return fmt.Errorf("singleton index %d out of range", idx)
		}
		if prev, dup := seen[idx]; dup {
			return fmt.Errorf("singleton %d leaked from cohort %d", idx, prev)
		}
		seen[idx] = -1
	}
	if len(seen) != len(reqs) {
		return fmt.Errorf("partition covered %d requests, want %d", len(seen), len(reqs))
	}
	return nil
}
