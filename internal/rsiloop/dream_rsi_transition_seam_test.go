package rsiloop

import "testing"

func TestDreamRSITransitionSeamOnlineVsReplay(t *testing.T) {
	tree, err := BuildAttemptTree("root", []AttemptNode{
		{ID: "n1", ParentID: "root", Seq: 1, Score: 0.6, Cost: 1.0, Valid: true},
		{ID: "n2", ParentID: "n1", Seq: 2, Score: 0.85, Cost: 2.0, Valid: true},
	})
	if err != nil {
		t.Fatal(err)
	}

	replayRes := RunWithTransition(NewReplayTransition(tree), []string{"root", "n1", "missing"})
	onlineRes := RunWithTransition(&OnlineTransition{
		Execute: func(targetID string) (AttemptNode, bool) {
			switch targetID {
			case "root":
				return tree.Nodes["n1"], true
			case "n1":
				return tree.Nodes["n2"], true
			default:
				return AttemptNode{}, false
			}
		},
	}, []string{"root", "n1", "missing"})

	if replayRes.BestScore != onlineRes.BestScore || replayRes.TotalCost != onlineRes.TotalCost || replayRes.Misses != onlineRes.Misses {
		t.Fatalf("online vs replay mismatch: replay=%+v online=%+v", replayRes, onlineRes)
	}
}
