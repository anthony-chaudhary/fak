package rsiloop

// DiversityReport measures branch spread in a parallel batch.
type DiversityReport struct {
	BatchSize        int
	UniqueBranches   int
	BranchRatio      float64
	DiversityWarning bool
}

// MeasureBranchDiversity computes the unique-branch ratio across batch targets
// and flags DiversityWarning when parallel slots collapse onto too few branches.
func MeasureBranchDiversity(batch []string, nodes map[string]AttemptNode, minRatio float64) DiversityReport {
	rep := DiversityReport{BatchSize: len(batch)}
	if len(batch) == 0 {
		return rep
	}
	branches := make(map[string]struct{}, len(batch))
	for _, id := range batch {
		n, ok := nodes[id]
		if ok && n.BranchID != "" {
			branches[n.BranchID] = struct{}{}
		} else {
			branches[id] = struct{}{}
		}
	}
	rep.UniqueBranches = len(branches)
	rep.BranchRatio = float64(rep.UniqueBranches) / float64(rep.BatchSize)
	if minRatio > 0 && rep.BatchSize > 1 && rep.BranchRatio < minRatio {
		rep.DiversityWarning = true
	}
	return rep
}
