package agent

import "testing"

func TestUnrealResumeFoldSemantics(t *testing.T) {
	ops := []UnrealOpRecord{
		{CallID: "c1", Kind: "shell", Phase: "done", Status: UnrealOpSucceeded, CallSettled: true, Output: "ok"},
		{CallID: "c2", Kind: "read", Phase: "done", Status: UnrealOpSucceeded, CallSettled: false, Output: "data"},
		{CallID: "c3", Kind: "shell", Phase: "process", Status: UnrealOpRunning, CallSettled: false},
		{CallID: "c4", Kind: "read", Phase: "queued", Status: UnrealOpPending, CallSettled: false},
	}

	plan := FoldUnrealResumeOps(ops)

	if len(plan.Skipped) != 1 || plan.Skipped[0].CallID != "c1" {
		t.Fatalf("expected c1 skipped, got %+v", plan.Skipped)
	}
	if len(plan.Reconcile) != 1 || plan.Reconcile[0].CallID != "c2" {
		t.Fatalf("expected c2 reconciled, got %+v", plan.Reconcile)
	}
	if len(plan.Failed) != 1 || plan.Failed[0].CallID != "c3" || plan.Failed[0].FailureCause == "" {
		t.Fatalf("expected c3 failed as outcome unknown, got %+v", plan.Failed)
	}
	if len(plan.Redispatch) != 1 || plan.Redispatch[0].CallID != "c4" {
		t.Fatalf("expected c4 redispatched, got %+v", plan.Redispatch)
	}
}
