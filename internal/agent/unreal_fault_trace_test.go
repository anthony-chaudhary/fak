package agent

import "testing"

func TestUnrealFaultInjectorAndTraceInvariants(t *testing.T) {
	inj := &UnrealNthFaultInjector{TargetSite: "save", FailAt: 2}
	if err := inj.Hit("save"); err != nil {
		t.Fatalf("1st hit should succeed: %v", err)
	}
	if err := inj.Hit("other"); err != nil {
		t.Fatalf("other site should succeed: %v", err)
	}
	if err := inj.Hit("save"); err == nil {
		t.Fatalf("2nd hit at target site should fail")
	}

	valid := []UnrealTraceEvent{
		{Kind: "op_start", OpID: "op1"},
		{Kind: "op_cancel", OpID: "op1"},
		{Kind: "fatal_fail"},
	}
	if err := VerifyUnrealTraceInvariants(valid); err != nil {
		t.Fatalf("expected valid trace to pass, got %v", err)
	}

	badAfterFail := []UnrealTraceEvent{
		{Kind: "fatal_fail"},
		{Kind: "op_start", OpID: "op2"},
	}
	if err := VerifyUnrealTraceInvariants(badAfterFail); err == nil {
		t.Fatalf("expected start after fatal_fail to fail")
	}

	badCancel := []UnrealTraceEvent{
		{Kind: "op_cancel", OpID: "op3"},
	}
	if err := VerifyUnrealTraceInvariants(badCancel); err == nil {
		t.Fatalf("expected cancel before start to fail")
	}
}
