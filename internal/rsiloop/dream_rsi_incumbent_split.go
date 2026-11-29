package rsiloop

// SplitWorldsDeterministic partitions worlds into train and held-out slices
// without mutating the input slice.
func SplitWorldsDeterministic(worlds []ReplayResult, heldFraction float64) EvalWorldSplit {
	if len(worlds) == 0 {
		return EvalWorldSplit{}
	}
	if heldFraction <= 0 {
		heldFraction = 0.25
	}
	if heldFraction >= 1 {
		heldFraction = 0.5
	}
	heldCount := int(float64(len(worlds)) * heldFraction)
	if heldCount < 1 && len(worlds) >= 2 {
		heldCount = 1
	}
	splitAt := len(worlds) - heldCount
	train := make([]ReplayResult, splitAt)
	copy(train, worlds[:splitAt])
	held := make([]ReplayResult, heldCount)
	copy(held, worlds[splitAt:])
	return EvalWorldSplit{Train: train, Held: held}
}

// EnsureIncumbentInPool prepends the incumbent if it is not already first,
// guaranteeing monotone non-worse candidate selection.
func EnsureIncumbentInPool(incumbentID string, candidateIDs []string) []string {
	out := make([]string, 0, len(candidateIDs)+1)
	out = append(out, incumbentID)
	for _, id := range candidateIDs {
		if id != incumbentID {
			out = append(out, id)
		}
	}
	return out
}
