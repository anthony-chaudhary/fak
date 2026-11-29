package rsiloop

import "testing"

func TestDreamRSIPortfolioBatch(t *testing.T) {
	cands := []PortfolioCandidate{
		{TargetID: "p1", Role: "exploit"},
		{TargetID: "c1", ParentID: "p1", Role: "explore"},
		{TargetID: "e1", Role: "explore"},
		{TargetID: "r1", Role: "recovery"},
		{TargetID: "r2", Role: "recovery"},
	}
	batch := ComposePortfolioBatch(cands, 3)
	if len(batch) != 3 {
		t.Fatalf("expected 3 items in batch, got %v", batch)
	}
	// Must contain p1, e1, r1 (never c1 alongside p1, and at most one recovery).
	if batch[0] != "p1" || batch[1] != "e1" || batch[2] != "r1" {
		t.Fatalf("unexpected portfolio batch: %v", batch)
	}
}
