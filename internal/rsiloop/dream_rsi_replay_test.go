package rsiloop

import "testing"

func TestDreamRSITreeReplayAndPrefixGuard(t *testing.T) {
	tree, err := BuildAttemptTree("root", []AttemptNode{
		{ID: "b1-1", ParentID: "root", Seq: 1, Score: 0.5, Cost: 1.0, Valid: true},
		{ID: "b1-2", ParentID: "b1-1", Seq: 2, Score: 0.9, Cost: 1.0, Valid: true},
		{ID: "b2-1", ParentID: "root", Seq: 2, Score: 0.3, Cost: 1.0, Valid: true},
	})
	if err != nil {
		t.Fatal(err)
	}

	res := RunTreeReplay(tree, 2, 3, func(snap RevealedSnapshot, width int) []string {
		// Unrevealed nodes must not be visible in snap.Nodes.
		if snap.Round == 1 {
			if _, ok := snap.Nodes["b1-2"]; ok {
				t.Fatal("prefix guard violated: unrevealed node visible in round 1")
			}
			// Include one out-of-support target alongside root.
			return []string{"root", "nonexistent"}
		}
		if len(snap.LegalActions) == 0 {
			return nil
		}
		return snap.LegalActions[:1]
	})

	if res.BestScore != 0.9 {
		t.Fatalf("expected best score 0.9, got %v", res.BestScore)
	}
	if res.OutOfSupportCount != 1 {
		t.Fatalf("expected 1 out-of-support action, got %d", res.OutOfSupportCount)
	}
	if EffectiveRounds(3, 2) != 2 {
		t.Fatalf("expected ceil(3/2)=2, got %d", EffectiveRounds(3, 2))
	}
}
