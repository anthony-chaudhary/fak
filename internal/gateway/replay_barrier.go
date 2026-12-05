package gateway

import (
	"sort"
	"sync"
)

// TraceEventSpan represents a single replayable event on a named stream with
// [StartNS, EndNS] execution bounds.
type TraceEventSpan struct {
	ID       string
	StreamID string
	StartNS  int64
	EndNS    int64
}

// InferCrossStreamPredecessors builds an interval-frontier dependency map from
// event ID to sorted predecessor event IDs on other streams. For each event e,
// the predecessor on each other stream is the latest-ending event on that
// stream whose EndNS <= e.StartNS.
func InferCrossStreamPredecessors(events []TraceEventSpan) map[string][]string {
	out := make(map[string][]string, len(events))
	if len(events) == 0 {
		return out
	}

	sorted := make([]TraceEventSpan, len(events))
	copy(sorted, events)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].StartNS != sorted[j].StartNS {
			return sorted[i].StartNS < sorted[j].StartNS
		}
		if sorted[i].EndNS != sorted[j].EndNS {
			return sorted[i].EndNS < sorted[j].EndNS
		}
		return sorted[i].ID < sorted[j].ID
	})

	for _, ev := range sorted {
		bestByStream := make(map[string]TraceEventSpan)
		for _, cand := range sorted {
			if cand.ID == ev.ID || cand.StreamID == ev.StreamID {
				continue
			}
			if cand.EndNS > ev.StartNS {
				continue
			}
			prev, ok := bestByStream[cand.StreamID]
			if !ok || cand.EndNS > prev.EndNS || (cand.EndNS == prev.EndNS && cand.ID > prev.ID) {
				bestByStream[cand.StreamID] = cand
			}
		}
		if len(bestByStream) == 0 {
			out[ev.ID] = nil
			continue
		}
		preds := make([]string, 0, len(bestByStream))
		for _, p := range bestByStream {
			preds = append(preds, p.ID)
		}
		sort.Strings(preds)
		out[ev.ID] = preds
	}
	return out
}

// ReplayBarrierCoordinator coordinates deterministic cross-stream DAG
// completion for finite-lifecycle agentic trace replay.
type ReplayBarrierCoordinator struct {
	mu         sync.Mutex
	deps       map[string][]string
	dependents map[string][]string
	completed  map[string]bool
}

// NewReplayBarrierCoordinator initializes a barrier coordinator from a
// dependency map (eventID -> predecessor IDs).
func NewReplayBarrierCoordinator(deps map[string][]string) *ReplayBarrierCoordinator {
	c := &ReplayBarrierCoordinator{
		deps:       make(map[string][]string, len(deps)),
		dependents: make(map[string][]string, len(deps)),
		completed:  make(map[string]bool, len(deps)),
	}
	for id, preds := range deps {
		cp := make([]string, len(preds))
		copy(cp, preds)
		c.deps[id] = cp
		for _, p := range cp {
			c.dependents[p] = append(c.dependents[p], id)
		}
	}
	return c
}

// IsReady reports whether all predecessors for eventID have completed.
func (c *ReplayBarrierCoordinator) IsReady(eventID string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.isReadyLocked(eventID)
}

func (c *ReplayBarrierCoordinator) isReadyLocked(eventID string) bool {
	for _, p := range c.deps[eventID] {
		if !c.completed[p] {
			return false
		}
	}
	return true
}

// MarkCompleted records eventID as completed and returns a sorted slice of
// dependent event IDs that are now ready and not yet completed.
func (c *ReplayBarrierCoordinator) MarkCompleted(eventID string) []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.completed[eventID] = true

	var unblocked []string
	for _, dep := range c.dependents[eventID] {
		if !c.completed[dep] && c.isReadyLocked(dep) {
			unblocked = append(unblocked, dep)
		}
	}
	sort.Strings(unblocked)
	return unblocked
}

// AllCompleted reports whether every registered event in the DAG is completed.
func (c *ReplayBarrierCoordinator) AllCompleted() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	for id := range c.deps {
		if !c.completed[id] {
			return false
		}
	}
	return true
}
