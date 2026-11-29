package agent

import "testing"

func TestUnrealForkAtTurnBoundaryStripsOpsAndAddsMarker(t *testing.T) {
	history := []UnrealSessionRecord{
		{Kind: UnrealRecordTurn, TurnIndex: 1, Data: "t1"},
		{Kind: UnrealRecordOperation, TurnIndex: 1, Data: "op1"},
		{Kind: UnrealRecordItem, TurnIndex: 1, Data: "msg1"},
		{Kind: UnrealRecordTurn, TurnIndex: 2, Data: "t2"},
		{Kind: UnrealRecordOperation, TurnIndex: 2, Data: "op2"},
		{Kind: UnrealRecordTurn, TurnIndex: 3, Data: "t3"},
	}

	forked := ForkUnrealSessionAtTurn(history, 2, "branch-a")
	if len(forked) != 4 {
		t.Fatalf("expected 4 records (t1, msg1, t2, fork), got %d: %+v", len(forked), forked)
	}
	for _, rec := range forked {
		if rec.Kind == UnrealRecordOperation {
			t.Fatalf("expected inherited operation records to be stripped, found %+v", rec)
		}
		if rec.TurnIndex > 2 {
			t.Fatalf("expected records after turn 2 to be excluded, found %+v", rec)
		}
	}
	last := forked[len(forked)-1]
	if last.Kind != UnrealRecordFork || last.TurnIndex != 2 || last.Data != "branch-a" {
		t.Fatalf("expected trailing fork marker, got %+v", last)
	}
}
