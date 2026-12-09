package sessionctl

import "testing"

func TestSubmitRedirectAndApply(t *testing.T) {
	trace := "ctl-action-redirect-1"
	defer ClearObjective(trace)

	rec, ref := SubmitRedirect(trace, Redirect{
		ObjectiveID: "obj-42",
		Goal:        "finish control plane",
		Witness:     "go test green",
	})
	if ref != nil {
		t.Fatalf("unexpected refusal: %v", ref)
	}
	if !rec.Redirected || rec.TraceID != trace || rec.Pending != 1 || rec.ObjectiveID != "obj-42" || rec.Goal != "finish control plane" {
		t.Fatalf("unexpected receipt: %+v", rec)
	}

	applied, refused := ApplyPendingRedirect(trace)
	if len(applied) != 1 || len(refused) != 0 {
		t.Fatalf("applied=%d refused=%d", len(applied), len(refused))
	}
	cur, ok := CurrentObjective(trace)
	if !ok || cur.Goal != "finish control plane" || cur.Status != ObjectiveActive {
		t.Fatalf("current objective = %+v ok=%v", cur, ok)
	}
}

func TestSubmitRedirectRefusals(t *testing.T) {
	trace := "ctl-action-redirect-refuse"
	defer ClearObjective(trace)

	if _, ref := SubmitRedirect(trace, Redirect{Goal: "   "}); ref == nil || ref.Reason != RedirectMalformed {
		t.Fatalf("empty goal refusal = %v, want %s", ref, RedirectMalformed)
	}

	SetObjective(trace, Objective{Goal: "done", Status: ObjectiveMet})
	if _, ref := SubmitRedirect(trace, Redirect{Goal: "reopen"}); ref == nil || ref.Reason != RedirectNoRedirectableState {
		t.Fatalf("terminal refusal = %v, want %s", ref, RedirectNoRedirectableState)
	}
}

func TestSubmitConstraintAndMonotoneTightening(t *testing.T) {
	trace := "ctl-action-constraint-1"
	defer ClearConstraints(trace)

	rec, ref := SubmitConstraint(trace, Constraint{
		Kind:   ConstraintForbidTool,
		Tool:   "bash",
		Reason: "lockdown",
	})
	if ref != nil {
		t.Fatalf("unexpected refusal: %v", ref)
	}
	if !rec.Constrained || rec.TraceID != trace || rec.Pending != 1 || rec.Tool != "bash" {
		t.Fatalf("unexpected receipt: %+v", rec)
	}

	if _, ref := SubmitConstraint(trace, Constraint{Kind: ConstraintNarrowLane, Lane: "internal/gateway"}); ref != nil {
		t.Fatalf("narrow-lane refused: %v", ref)
	}
	applied, refused := ApplyPendingConstraints(trace)
	if len(applied) != 2 || len(refused) != 0 {
		t.Fatalf("applied=%d refused=%d", len(applied), len(refused))
	}
	if deny := ConstraintDenies(trace, "bash", ""); deny == nil || deny.Reason != ConstraintToolForbidden {
		t.Fatalf("expected forbidden tool denial, got %v", deny)
	}
	if _, ref := SubmitConstraint(trace, Constraint{Kind: ConstraintNarrowLane, Lane: "internal"}); ref == nil || ref.Reason != ConstraintWidens {
		t.Fatalf("widening refusal = %v, want %s", ref, ConstraintWidens)
	}
	if _, ref := SubmitConstraint(trace, Constraint{Kind: "unknown"}); ref == nil || ref.Reason != ConstraintMalformed {
		t.Fatalf("unknown kind refusal = %v, want %s", ref, ConstraintMalformed)
	}
}

func TestCheckCapability(t *testing.T) {
	if ref := CheckCapability(OpRedirect, CapOperatorSend); ref != nil {
		t.Fatalf("expected allow for matching cap, got %v", ref)
	}
	if ref := CheckCapability(OpPause, CapOperatorControl); ref != nil {
		t.Fatalf("expected allow for matching control cap, got %v", ref)
	}
	if ref := CheckCapability(OpRedirect, ""); ref == nil || ref.Reason != ReasonControlCapabilityDenied || ref.Required != CapOperatorSend {
		t.Fatalf("expected cap denial for redirect, got %+v", ref)
	}
	if ref := CheckCapability(OpPause, CapOperatorSend); ref == nil || ref.Reason != ReasonControlCapabilityDenied || ref.Required != CapOperatorControl {
		t.Fatalf("expected cap denial for pause, got %+v", ref)
	}
}
