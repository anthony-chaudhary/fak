package guard

import "testing"

func TestDSHarnessSteerInboxClaimBeforeAssembly(t *testing.T) {
	in := &SteerInbox{}
	in.Enqueue(SteerNow, "interrupt-now")
	in.Enqueue(SteerNext, "next-turn")
	in.Enqueue(SteerNonQuerying, "ack")

	claimed, deferred := in.ClaimForAssembly()
	if len(claimed) != 2 || deferred != 1 {
		t.Fatalf("claimed=%d deferred=%d, want 2 and 1", len(claimed), deferred)
	}
	in.Enqueue(SteerNow, "arrived-during-assembly")
	claimed2, deferred2 := in.ClaimForAssembly()
	if len(claimed2) != 1 || deferred2 != 1 {
		t.Fatalf("second claim=%d deferred=%d, want 1 and 1", len(claimed2), deferred2)
	}
}

func TestDSHarnessCompactionProvenanceExactMatch(t *testing.T) {
	rep := CompactionReplacement{ReplacementSeq: 10, ShadowedSeqs: []uint64{4, 2, 3}, Summary: "ok"}
	if err := ValidateCompactionProvenance([]uint64{2, 3, 4}, rep); err != nil {
		t.Fatalf("exact set rejected: %v", err)
	}
	if err := ValidateCompactionProvenance([]uint64{2, 3, 5}, rep); err == nil {
		t.Fatal("mismatched sequence set accepted")
	}
	if err := ValidateCompactionProvenance([]uint64{2, 3, 3}, CompactionReplacement{ShadowedSeqs: []uint64{2, 3, 3}}); err == nil {
		t.Fatal("duplicate sequence accepted")
	}
}

func TestDSHarnessToolRepairAndOrderedCommit(t *testing.T) {
	if got := RepairToolCall(ToolCallRecord{CallID: "a", HasCallEvent: true, HasResult: true}); got != ToolOutcomeCompleted {
		t.Fatalf("completed = %s", got)
	}
	if got := RepairToolCall(ToolCallRecord{CallID: "b", HasCallEvent: true, HasResult: false}); got != ToolOutcomeUnknown {
		t.Fatalf("started without result = %s", got)
	}
	if got := RepairToolCall(ToolCallRecord{CallID: "c", HasCallEvent: false, HasResult: false}); got != ToolOutcomeNeverStarted {
		t.Fatalf("unstarted = %s", got)
	}

	slots := []OrderedToolSlot{
		{Index: 2, CallID: "c2", EffectSafe: true, Done: true, Result: "r2"},
		{Index: 0, CallID: "c0", EffectSafe: true, Done: true, Result: "r0"},
		{Index: 1, CallID: "c1", EffectSafe: true, Cancelled: true},
	}
	committed := CommitOrderedToolResults(slots)
	if len(committed) != 3 || committed[0].CallID != "c0" || committed[1].Result != string(ToolOutcomeNeverStarted) || committed[2].CallID != "c2" {
		t.Fatalf("committed = %+v", committed)
	}
}
