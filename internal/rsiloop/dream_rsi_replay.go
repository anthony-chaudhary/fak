package rsiloop

import (
	"math"
	"sort"
)

// RevealedSnapshot exposes only the prefix of nodes already revealed to a
// policy, structurally preventing access to unrevealed scores or outcomes.
type RevealedSnapshot struct {
	RootID       string
	Nodes        map[string]AttemptNode
	LegalActions []string
	Round        int
}

// Transition abstracts online execution vs offline replay over a recorded tree.
type Transition interface {
	Reveal(targetID string) (AttemptNode, bool)
}

// ReplayTransition reveals the earliest-created unrevealed child of targetID
// from a frozen AttemptTree without invoking any external agent or evaluator.
type ReplayTransition struct {
	Tree     *AttemptTree
	Revealed map[string]bool
}

// NewReplayTransition initializes a replay transition seeded at the root.
func NewReplayTransition(tree *AttemptTree) *ReplayTransition {
	return &ReplayTransition{
		Tree:     tree,
		Revealed: map[string]bool{tree.RootID: true},
	}
}

// Reveal returns the next unrevealed child of targetID, or false if out of support.
func (r *ReplayTransition) Reveal(targetID string) (AttemptNode, bool) {
	if !r.Revealed[targetID] {
		return AttemptNode{}, false
	}
	for _, cid := range r.Tree.Children[targetID] {
		if !r.Revealed[cid] {
			r.Revealed[cid] = true
			return r.Tree.Nodes[cid], true
		}
	}
	return AttemptNode{}, false
}

// TreePolicy selects a batch of up to width target IDs from the revealed prefix.
type TreePolicy func(snap RevealedSnapshot, width int) []string

// ReplayResult captures the outcome of replaying a TreePolicy on one world.
type ReplayResult struct {
	BestScore         float64
	RevealedCount     int
	TotalCost         float64
	Rounds            int
	EffectiveRounds   int
	OutOfSupportCount int
}

// EffectiveRounds computes ceil(k / width) sequential round cost for a batch of size k.
func EffectiveRounds(batchSize, width int) int {
	if batchSize <= 0 || width <= 0 {
		return 0
	}
	return int(math.Ceil(float64(batchSize) / float64(width)))
}

// RunTreeReplay executes policy against a frozen AttemptTree for at most
// maxRounds, enforcing prefix-only visibility and counting out-of-support actions.
func RunTreeReplay(tree *AttemptTree, width, maxRounds int, policy TreePolicy) ReplayResult {
	if tree == nil || width <= 0 || maxRounds <= 0 || policy == nil {
		return ReplayResult{}
	}
	tr := NewReplayTransition(tree)
	var res ReplayResult

	for round := 1; round <= maxRounds; round++ {
		legal := tree.LegalActions(tr.Revealed)
		if len(legal) == 0 {
			break
		}
		visible := make(map[string]AttemptNode, len(tr.Revealed))
		for id := range tr.Revealed {
			visible[id] = tree.Nodes[id]
		}
		sort.Strings(legal)
		batch := policy(RevealedSnapshot{
			RootID:       tree.RootID,
			Nodes:        visible,
			LegalActions: legal,
			Round:        round,
		}, width)
		if len(batch) == 0 {
			break
		}
		if len(batch) > width {
			batch = batch[:width]
		}
		res.Rounds++
		res.EffectiveRounds += EffectiveRounds(len(batch), width)

		for _, target := range batch {
			node, ok := tr.Reveal(target)
			if !ok {
				res.OutOfSupportCount++
				continue
			}
			res.RevealedCount++
			res.TotalCost += node.Cost
			if node.Valid && node.Score > res.BestScore {
				res.BestScore = node.Score
			}
		}
	}
	return res
}
