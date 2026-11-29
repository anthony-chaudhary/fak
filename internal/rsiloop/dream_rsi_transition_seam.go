package rsiloop

// OnlineTransition adapts a live executor callback to the shared Transition interface.
type OnlineTransition struct {
	Execute func(targetID string) (AttemptNode, bool)
}

// Reveal invokes the live executor for targetID.
func (o *OnlineTransition) Reveal(targetID string) (AttemptNode, bool) {
	if o == nil || o.Execute == nil {
		return AttemptNode{}, false
	}
	return o.Execute(targetID)
}

// DriverResult records the shared-interface execution summary across online or replay runs.
type DriverResult struct {
	RevealedIDs []string
	BestScore   float64
	TotalCost   float64
	Misses      int
}

// RunWithTransition executes a sequence of target selections against any Transition
// (online or replay) using the exact same decision loop.
func RunWithTransition(tr Transition, targets []string) DriverResult {
	var res DriverResult
	if tr == nil {
		return res
	}
	for _, id := range targets {
		node, ok := tr.Reveal(id)
		if !ok {
			res.Misses++
			continue
		}
		res.RevealedIDs = append(res.RevealedIDs, node.ID)
		res.TotalCost += node.Cost
		if node.Valid && node.Score > res.BestScore {
			res.BestScore = node.Score
		}
	}
	return res
}
