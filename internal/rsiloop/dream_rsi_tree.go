package rsiloop

import (
	"errors"
	"fmt"
	"sort"
)

// AttemptOutcome classifies the recorded outcome of a single discovery attempt.
type AttemptOutcome string

const (
	OutcomeSuccess             AttemptOutcome = "success"
	OutcomeHardUnrecoverable   AttemptOutcome = "hard_unrecoverable"
	OutcomeRepairableImpl      AttemptOutcome = "repairable_impl"
	OutcomeUnderexplored       AttemptOutcome = "underexplored"
	OutcomeRepeatedUnpromising AttemptOutcome = "repeatedly_unpromising"
)

// AttemptNode is a single recorded node in a branching discovery attempt tree.
type AttemptNode struct {
	ID       string
	ParentID string
	BranchID string
	Seq      int
	Score    float64
	Cost     float64
	Valid    bool
	Outcome  AttemptOutcome
}

// AttemptTree represents a parent-linked discovery history where each non-root
// node has a single parent and branches are ordered by creation sequence.
type AttemptTree struct {
	RootID   string
	Nodes    map[string]AttemptNode
	Children map[string][]string
}

// BuildAttemptTree reconstructs and validates a parent-linked AttemptTree from
// flat recorded rows, rejecting missing parents, duplicate IDs, and cycles.
func BuildAttemptTree(rootID string, rows []AttemptNode) (*AttemptTree, error) {
	if rootID == "" {
		return nil, errors.New("dream_rsi: root ID is required")
	}
	tree := &AttemptTree{
		RootID:   rootID,
		Nodes:    make(map[string]AttemptNode, len(rows)+1),
		Children: make(map[string][]string),
	}
	tree.Nodes[rootID] = AttemptNode{ID: rootID, Valid: true}

	for _, r := range rows {
		if r.ID == "" || r.ID == rootID {
			return nil, fmt.Errorf("dream_rsi: invalid node ID %q", r.ID)
		}
		if _, dup := tree.Nodes[r.ID]; dup {
			return nil, fmt.Errorf("dream_rsi: duplicate node ID %q", r.ID)
		}
		if r.ParentID == "" {
			r.ParentID = rootID
		}
		tree.Nodes[r.ID] = r
	}

	for id, n := range tree.Nodes {
		if id == rootID {
			continue
		}
		if _, ok := tree.Nodes[n.ParentID]; !ok {
			return nil, fmt.Errorf("dream_rsi: node %q references missing parent %q", id, n.ParentID)
		}
		tree.Children[n.ParentID] = append(tree.Children[n.ParentID], id)
	}

	for p, kids := range tree.Children {
		sort.SliceStable(kids, func(i, j int) bool {
			ni, nj := tree.Nodes[kids[i]], tree.Nodes[kids[j]]
			if ni.Seq != nj.Seq {
				return ni.Seq < nj.Seq
			}
			return ni.ID < nj.ID
		})
		tree.Children[p] = kids
	}

	// Cycle check via DFS from root.
	visited := make(map[string]bool, len(tree.Nodes))
	var walk func(string) error
	walk = func(id string) error {
		if visited[id] {
			return fmt.Errorf("dream_rsi: cycle detected at node %q", id)
		}
		visited[id] = true
		for _, child := range tree.Children[id] {
			if err := walk(child); err != nil {
				return err
			}
		}
		return nil
	}
	if err := walk(rootID); err != nil {
		return nil, err
	}
	if len(visited) != len(tree.Nodes) {
		return nil, errors.New("dream_rsi: disconnected cycle in attempt tree")
	}
	return tree, nil
}

// LegalActions returns {root} union revealed leaves that still have an
// unrevealed child (or all revealed leaves when unrevealedSet is nil).
func (t *AttemptTree) LegalActions(revealed map[string]bool) []string {
	actions := []string{}
	if t.hasUnrevealedChild(t.RootID, revealed) {
		actions = append(actions, t.RootID)
	}
	var leaves []string
	for id := range revealed {
		if id == t.RootID {
			continue
		}
		if t.hasUnrevealedChild(id, revealed) && !t.hasRevealedChild(id, revealed) {
			leaves = append(leaves, id)
		}
	}
	sort.Strings(leaves)
	return append(actions, leaves...)
}

func (t *AttemptTree) hasUnrevealedChild(id string, revealed map[string]bool) bool {
	for _, c := range t.Children[id] {
		if !revealed[c] {
			return true
		}
	}
	return false
}

func (t *AttemptTree) hasRevealedChild(id string, revealed map[string]bool) bool {
	for _, c := range t.Children[id] {
		if revealed[c] {
			return true
		}
	}
	return false
}
