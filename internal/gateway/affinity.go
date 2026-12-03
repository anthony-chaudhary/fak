package gateway

// affinity.go — deterministic Highest-Random-Weight (HRW / Rendezvous) affinity
// with minimal remapping on membership change (fak#13160).

import (
	"math"
	"sort"
)

// HRWNode pairs a unique node identifier with a positive selection weight.
type HRWNode struct {
	ID     string
	Weight float64
}

// HRWAffinity computes deterministic rendezvous-hash node selection over a
// canonicalized membership set. Identical membership sets always produce the
// same selection regardless of input slice order.
type HRWAffinity struct {
	nodes     []HRWNode
	allUnitWt bool
}

// NewHRWAffinity constructs an unweighted HRWAffinity over the given node IDs.
// Duplicate or empty IDs are deduplicated/ignored and canonicalized deterministically.
func NewHRWAffinity(nodeIDs []string) *HRWAffinity {
	weighted := make([]HRWNode, 0, len(nodeIDs))
	for _, id := range nodeIDs {
		if id == "" {
			continue
		}
		weighted = append(weighted, HRWNode{ID: id, Weight: 1.0})
	}
	return NewWeightedHRWAffinity(weighted)
}

// NewWeightedHRWAffinity constructs an HRWAffinity with positive per-node weights.
// Nodes with Weight <= 0 or NaN/Inf are ignored; duplicate IDs keep the last positive weight.
func NewWeightedHRWAffinity(nodes []HRWNode) *HRWAffinity {
	byID := make(map[string]float64, len(nodes))
	for _, n := range nodes {
		if n.ID == "" || n.Weight <= 0 || math.IsNaN(n.Weight) || math.IsInf(n.Weight, 0) {
			continue
		}
		byID[n.ID] = n.Weight
	}
	canon := make([]HRWNode, 0, len(byID))
	unit := true
	for id, w := range byID {
		if w != 1.0 {
			unit = false
		}
		canon = append(canon, HRWNode{ID: id, Weight: w})
	}
	sort.Slice(canon, func(i, j int) bool {
		return canon[i].ID < canon[j].ID
	})
	return &HRWAffinity{
		nodes:     canon,
		allUnitWt: unit,
	}
}

// Nodes returns the canonical sorted node IDs in the current membership set.
func (a *HRWAffinity) Nodes() []string {
	if a == nil || len(a.nodes) == 0 {
		return nil
	}
	out := make([]string, len(a.nodes))
	for i, n := range a.nodes {
		out[i] = n.ID
	}
	return out
}

// Select returns the deterministic highest-random-weight node ID for key.
// Returns ("", false) only when membership is empty.
func (a *HRWAffinity) Select(key string) (string, bool) {
	if a == nil || len(a.nodes) == 0 {
		return "", false
	}
	if a.allUnitWt {
		bestID := a.nodes[0].ID
		bestScore := hrwHash64(key, bestID)
		for i := 1; i < len(a.nodes); i++ {
			id := a.nodes[i].ID
			sc := hrwHash64(key, id)
			if sc > bestScore {
				bestScore = sc
				bestID = id
			}
		}
		return bestID, true
	}
	bestID := a.nodes[0].ID
	bestScore := hrwWeightedScore(key, a.nodes[0].ID, a.nodes[0].Weight)
	for i := 1; i < len(a.nodes); i++ {
		n := a.nodes[i]
		sc := hrwWeightedScore(key, n.ID, n.Weight)
		if sc > bestScore {
			bestScore = sc
			bestID = n.ID
		}
	}
	return bestID, true
}

// Rank returns up to limit node IDs ordered from highest to lowest HRW score for key
// (or all nodes when limit <= 0 or limit >= len(nodes)).
func (a *HRWAffinity) Rank(key string, limit int) []string {
	if a == nil || len(a.nodes) == 0 {
		return nil
	}
	type scored struct {
		id  string
		u64 uint64
		f64 float64
	}
	items := make([]scored, len(a.nodes))
	for i, n := range a.nodes {
		if a.allUnitWt {
			items[i] = scored{id: n.ID, u64: hrwHash64(key, n.ID)}
		} else {
			items[i] = scored{id: n.ID, f64: hrwWeightedScore(key, n.ID, n.Weight)}
		}
	}
	sort.Slice(items, func(i, j int) bool {
		if a.allUnitWt {
			if items[i].u64 != items[j].u64 {
				return items[i].u64 > items[j].u64
			}
			return items[i].id < items[j].id
		}
		if items[i].f64 != items[j].f64 {
			return items[i].f64 > items[j].f64
		}
		return items[i].id < items[j].id
	})
	if limit > 0 && limit < len(items) {
		items = items[:limit]
	}
	out := make([]string, len(items))
	for i, it := range items {
		out[i] = it.id
	}
	return out
}

// SelectHRW performs stateless deterministic HRW selection over nodeIDs for key.
func SelectHRW(key string, nodeIDs []string) (string, bool) {
	if len(nodeIDs) == 0 {
		return "", false
	}
	bestID := ""
	var bestScore uint64
	found := false
	for _, id := range nodeIDs {
		if id == "" {
			continue
		}
		sc := hrwHash64(key, id)
		if !found || sc > bestScore || (sc == bestScore && id < bestID) {
			bestID = id
			bestScore = sc
			found = true
		}
	}
	return bestID, found
}

// SelectReplicaHRW selects a PlannerReplica from candidates deterministically via HRW.
func SelectReplicaHRW(candidates []PlannerReplica, key string) (PlannerReplica, bool) {
	if len(candidates) == 0 {
		return PlannerReplica{}, false
	}
	bestIdx := -1
	var bestScore uint64
	for i, c := range candidates {
		if c.Name == "" {
			continue
		}
		sc := hrwHash64(key, c.Name)
		if bestIdx == -1 || sc > bestScore || (sc == bestScore && c.Name < candidates[bestIdx].Name) {
			bestIdx = i
			bestScore = sc
		}
	}
	if bestIdx < 0 {
		return PlannerReplica{}, false
	}
	return candidates[bestIdx], true
}

// hrwHash64 computes an allocation-free 64-bit FNV-1a + SplitMix64 avalanche digest
// over (key, 0x00, nodeID) so closely named nodes ("node-1", "node-2") diffuse uniformly.
func hrwHash64(key, nodeID string) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	h := uint64(offset64)
	for i := 0; i < len(key); i++ {
		h ^= uint64(key[i])
		h *= prime64
	}
	h ^= 0xff
	h *= prime64
	for i := 0; i < len(nodeID); i++ {
		h ^= uint64(nodeID[i])
		h *= prime64
	}
	// SplitMix64 finalizer for full 64-bit bit-avalanche.
	h ^= h >> 30
	h *= 0xbf58476d1ce4e5b9
	h ^= h >> 27
	h *= 0x94d049bb133111eb
	h ^= h >> 31
	return h
}

// hrwWeightedScore computes logarithmic rendezvous weight w / -ln(u) for u in (0, 1].
func hrwWeightedScore(key, nodeID string, weight float64) float64 {
	// Map 53 top bits into (0, 1] strictly positive to avoid ln(0).
	const inv2Pow53 = 1.0 / (1 << 53)
	top53 := (hrwHash64(key, nodeID) >> 11) + 1
	u := float64(top53) * inv2Pow53
	if u >= 1.0 {
		return math.MaxFloat64
	}
	return weight / (-math.Log(u))
}
