package rsiloop

import "testing"

func TestDreamRSIAttemptTree(t *testing.T) {
	rows := []AttemptNode{
		{ID: "b1-1", ParentID: "root", BranchID: "b1", Seq: 1, Score: 0.4, Valid: true, Outcome: OutcomeSuccess},
		{ID: "b1-2", ParentID: "b1-1", BranchID: "b1", Seq: 2, Score: 0.8, Valid: true, Outcome: OutcomeSuccess},
		{ID: "b2-1", ParentID: "root", BranchID: "b2", Seq: 2, Score: 0.2, Valid: true, Outcome: OutcomeSuccess},
	}
	tree, err := BuildAttemptTree("root", rows)
	if err != nil {
		t.Fatalf("BuildAttemptTree failed: %v", err)
	}
	legal := tree.LegalActions(map[string]bool{"root": true, "b1-1": true})
	if len(legal) != 2 || legal[0] != "root" || legal[1] != "b1-1" {
		t.Fatalf("unexpected legal actions: %v", legal)
	}

	if _, err := BuildAttemptTree("root", []AttemptNode{{ID: "orphan", ParentID: "missing"}}); err == nil {
		t.Fatal("expected error for missing parent")
	}
	if _, err := BuildAttemptTree("root", []AttemptNode{
		{ID: "a", ParentID: "b"},
		{ID: "b", ParentID: "a"},
	}); err == nil {
		t.Fatal("expected error for cycle")
	}
}
