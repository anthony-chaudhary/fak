package rsiloop

import "testing"

func TestDreamRSIRecoveryClassification(t *testing.T) {
	disp, out := ClassifyBranch([]AttemptNode{{Outcome: OutcomeRepairableImpl}}, 3, 0.5)
	if disp != BranchContinue || out != OutcomeRepairableImpl {
		t.Fatalf("single repairable failure should continue, got %s/%s", disp, out)
	}

	disp, out = ClassifyBranch([]AttemptNode{
		{Outcome: OutcomeRepairableImpl},
		{Valid: true, Score: 0.7, Outcome: OutcomeSuccess},
	}, 3, 0.5)
	if disp != BranchContinue || out != OutcomeSuccess {
		t.Fatalf("later success should reopen branch, got %s/%s", disp, out)
	}

	disp, out = ClassifyBranch([]AttemptNode{{Outcome: OutcomeHardUnrecoverable}}, 3, 0.5)
	if disp != BranchClose || out != OutcomeHardUnrecoverable {
		t.Fatalf("hard unrecoverable should close, got %s/%s", disp, out)
	}

	disp, out = ClassifyBranch([]AttemptNode{
		{Valid: true, Score: 0.1},
		{Valid: true, Score: 0.2},
		{Valid: true, Score: 0.3},
	}, 3, 0.5)
	if disp != BranchClose || out != OutcomeRepeatedUnpromising {
		t.Fatalf("repeatedly unpromising should close, got %s/%s", disp, out)
	}
}
