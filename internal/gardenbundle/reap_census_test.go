package gardenbundle

import (
	"reflect"
	"testing"
)

func reapCensusMember(t *testing.T) Member {
	t.Helper()
	for _, m := range Members {
		if m.Key == "reap_census" {
			return m
		}
	}
	t.Fatalf("reap_census not found in Members")
	return Member{}
}

func TestReapCensusMemberRegistration(t *testing.T) {
	m := reapCensusMember(t)
	if m.Label != "codebase reap census" {
		t.Fatalf("Label = %q, want %q", m.Label, "codebase reap census")
	}
	wantArgv := []string{"fak", "reap-census", "--json"}
	if !reflect.DeepEqual(m.Argv, wantArgv) {
		t.Fatalf("Argv = %v, want %v", m.Argv, wantArgv)
	}
	if m.Exec != "command" {
		t.Fatalf("Exec = %q, want %q", m.Exec, "command")
	}
	if m.Gates {
		t.Fatalf("Gates = true, want false")
	}
	if m.Kind != "envelope" {
		t.Fatalf("Kind = %q, want %q", m.Kind, "envelope")
	}
	if !m.ActOnVerdict {
		t.Fatalf("ActOnVerdict = false, want true")
	}
}

func TestPlanTickReapCensusActionAndDryRun(t *testing.T) {
	m := reapCensusMember(t)
	env := map[string]any{
		"ok":      true,
		"verdict": "ACTION",
		"reason":  "3 reapable candidate(s) found",
	}

	res := Interpret(m, env, 0, "")
	if res.State != "action" {
		t.Fatalf("State = %q, want %q", res.State, "action")
	}
	if !res.OK {
		t.Fatalf("OK = false, want true")
	}

	plan := PlanTick([]MemberResult{res}, false)
	d := decisionFor(plan, "reap_census")
	if d.Act != ActReapEmit {
		t.Fatalf("Act = %q, want %q", d.Act, ActReapEmit)
	}
	if !d.Perform {
		t.Fatalf("Perform = false, want true")
	}
	if d.Mode != "act" {
		t.Fatalf("Mode = %q, want %q", d.Mode, "act")
	}

	dryPlan := PlanTick([]MemberResult{res}, true)
	dry := decisionFor(dryPlan, "reap_census")
	if dry.Act != ActReapEmit {
		t.Fatalf("dry-run Act = %q, want %q", dry.Act, ActReapEmit)
	}
	if dry.Perform {
		t.Fatalf("dry-run Perform = true, want false")
	}
	if dry.Mode != "dry-run" {
		t.Fatalf("dry-run Mode = %q, want %q", dry.Mode, "dry-run")
	}
}

func TestPlanTickReapCensusOKLeavesUntouched(t *testing.T) {
	m := reapCensusMember(t)
	env := map[string]any{
		"ok":      true,
		"verdict": "OK",
		"reason":  "0 reapable candidates",
	}

	res := Interpret(m, env, 0, "")
	if res.State != "ok" {
		t.Fatalf("State = %q, want %q", res.State, "ok")
	}

	plan := PlanTick([]MemberResult{res}, false)
	d := decisionFor(plan, "reap_census")
	if d.Act != ActNone {
		t.Fatalf("Act = %q, want %q", d.Act, ActNone)
	}
	if d.Perform {
		t.Fatalf("Perform = true, want false")
	}
}
