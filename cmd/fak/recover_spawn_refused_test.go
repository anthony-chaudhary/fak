package main

import (
	"bytes"
	"encoding/json"
	"io"
	"reflect"
	"strings"
	"testing"
)

func TestSpawnRefusedLowercaseDryRunJSON(t *testing.T) {
	var out, errb bytes.Buffer
	if rc := runRecover(&out, &errb, []string{"spawn_refused", "--dry-run", "--json"}); rc != 0 {
		t.Fatalf("rc = %d, stderr=%s", rc, errb.String())
	}
	var res recoveryResult
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatalf("json decode failed: %v\n%s", err, out.String())
	}
	if res.Reason != "SPAWN_REFUSED" || res.Plan.Reason != "SPAWN_REFUSED" {
		t.Fatalf("unexpected reason: %+v", res)
	}
	if len(res.Plan.Steps) != 2 || len(res.Plan.Notes) == 0 {
		t.Fatalf("expected 2 steps and notes, got steps=%d notes=%d", len(res.Plan.Steps), len(res.Plan.Notes))
	}
}

func TestSpawnRefusedUppercaseDryRun(t *testing.T) {
	var out, errb bytes.Buffer
	if rc := runRecover(&out, &errb, []string{"SPAWN_REFUSED", "--dry-run"}); rc != 0 {
		t.Fatalf("rc = %d, stderr=%s", rc, errb.String())
	}
	got := out.String()
	for _, want := range []string{"recover SPAWN_REFUSED (dry-run)", "fak worktree worker list", "fak sync check"} {
		if !strings.Contains(got, want) {
			t.Fatalf("dry-run output missing %q:\n%s", want, got)
		}
	}
}

func TestSpawnRefusedListContainsReason(t *testing.T) {
	var out, errb bytes.Buffer
	if rc := runRecover(&out, &errb, []string{"--list"}); rc != 0 {
		t.Fatalf("rc = %d, stderr=%s", rc, errb.String())
	}
	if !strings.Contains(out.String(), "SPAWN_REFUSED") {
		t.Fatalf("list output missing SPAWN_REFUSED:\n%s", out.String())
	}
}

func TestSpawnRefusedExecuteRunsSafeSteps(t *testing.T) {
	old := recoverRunStep
	t.Cleanup(func() { recoverRunStep = old })
	var ran [][]string
	recoverRunStep = func(dir string, argv []string, stdout, stderr io.Writer) int {
		ran = append(ran, append([]string(nil), argv...))
		return 0
	}

	var out, errb bytes.Buffer
	if rc := runRecover(&out, &errb, []string{"SPAWN_REFUSED", "--execute"}); rc != 0 {
		t.Fatalf("rc = %d, stderr=%s stdout=%s", rc, errb.String(), out.String())
	}
	want := [][]string{
		{"fak", "worktree", "worker", "list"},
		{"fak", "sync", "check"},
	}
	if !reflect.DeepEqual(ran, want) {
		t.Fatalf("ran = %v, want %v", ran, want)
	}
}

func TestSpawnRefusedInCatalogs(t *testing.T) {
	found := false
	for _, r := range emittedRecoveryReasons {
		if r == "SPAWN_REFUSED" {
			found = true
			break
		}
	}
	if !found {
		t.Fatal("SPAWN_REFUSED missing from emittedRecoveryReasons")
	}
	plan, ok := treeRecoveryPlans("main")["SPAWN_REFUSED"]
	if !ok {
		t.Fatal("SPAWN_REFUSED missing from treeRecoveryPlans(main)")
	}
	if plan.Reason != "SPAWN_REFUSED" || !plan.Executable {
		t.Fatalf("unexpected plan: %+v", plan)
	}
	for _, step := range plan.Steps {
		if !step.Safe {
			t.Fatalf("non-safe step: %+v", step)
		}
	}
}
