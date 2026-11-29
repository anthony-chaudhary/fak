package rsiloop

import "testing"

func TestDreamRSIBranchDiversity(t *testing.T) {
	nodes := map[string]AttemptNode{
		"a1": {ID: "a1", BranchID: "b1"},
		"a2": {ID: "a2", BranchID: "b1"},
		"b1": {ID: "b1", BranchID: "b2"},
	}
	collapsed := MeasureBranchDiversity([]string{"a1", "a2"}, nodes, 0.75)
	if !collapsed.DiversityWarning || collapsed.UniqueBranches != 1 {
		t.Fatalf("expected diversity warning, got %+v", collapsed)
	}
	spread := MeasureBranchDiversity([]string{"a1", "b1"}, nodes, 0.75)
	if spread.DiversityWarning || spread.UniqueBranches != 2 {
		t.Fatalf("expected healthy diversity, got %+v", spread)
	}
}
