package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/safecommit"
)

// withSkippedInfraBuildCheck drives the real runCommit through an infra-skipped build check
// (host cannot run the gate) via the existing commitBuildCheckGateWithTimeout seam.
func withSkippedInfraBuildCheck(t *testing.T, outcome safecommit.BuildCheckOutcome, detail string) {
	t.Helper()
	old := commitBuildCheckGateWithTimeout
	t.Cleanup(func() { commitBuildCheckGateWithTimeout = old })
	commitBuildCheckGateWithTimeout = func(_ io.Writer, _ string, _ []string, _ time.Duration) (safecommit.BuildCheckOutcome, string) {
		return outcome, detail
	}
}

// The commit path must put the UNCHECKED admission on stderr at decision time, not only in
// the render or JSON. A worker reading the tool's stderr must see the typed token.
func TestRunCommitWarnsOnStderrWhenBuildCheckSkippedInfra(t *testing.T) {
	withSkippedInfraBuildCheck(t, safecommit.BuildCheckSkippedInfra, "WSL_PREFLIGHT_DOWN: preflight")
	withCommitFn(t, func(_ context.Context, opts safecommit.Options) (safecommit.Result, error) {
		return safecommit.Result{Committed: true, SHA: "abc1234", Paths: opts.Paths}, nil
	})

	var out, errb bytes.Buffer
	code := runCommit(&out, &errb, []string{"--path", "a.go", "-m", "fix(test): warn on unrun build check admission (fak cmd)"})
	if code != 0 {
		t.Fatalf("runCommit exit = %d, stderr = %q", code, errb.String())
	}
	want := "WARNING BUILD_CHECK_UNRUN_FAILED_OPEN: commit admitted UNCHECKED (skipped-infra)"
	if !strings.Contains(errb.String(), want) {
		t.Fatalf("stderr = %q, want it to contain %q", errb.String(), want)
	}
}

// The same admission in --json must carry the top-level degraded flag and the typed warning,
// so a consumer can branch without parsing stderr.
func TestRunCommitJSONFlagsUncheckedAdmission(t *testing.T) {
	withSkippedInfraBuildCheck(t, safecommit.BuildCheckSkippedInfra, "WSL_PREFLIGHT_DOWN: preflight")
	withCommitFn(t, func(_ context.Context, opts safecommit.Options) (safecommit.Result, error) {
		return safecommit.Result{Committed: true, SHA: "abc1234", Paths: opts.Paths}, nil
	})

	var out, errb bytes.Buffer
	code := runCommit(&out, &errb, []string{"--json", "--path", "a.go", "-m", "fix(test): flag unrun admission in json (fak cmd)"})
	if code != 0 {
		t.Fatalf("runCommit exit = %d, stderr = %q", code, errb.String())
	}
	var res safecommit.Result
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatalf("unmarshal: %v; stdout = %q", err, out.String())
	}
	if !res.BuildCheckDegraded {
		t.Fatalf("build_check_degraded = false, want true; stdout = %s", out.String())
	}
	if res.BuildCheck == nil || res.BuildCheck.Warning != safecommit.BuildCheckUnrunWarning {
		t.Fatalf("build_check.warning = %+v, want %q", res.BuildCheck, safecommit.BuildCheckUnrunWarning)
	}
}

// A compiled pass is silent on stderr: the warning must not fire on a green admission.
func TestRunCommitSilentOnStderrWhenBuildCheckPassed(t *testing.T) {
	withSkippedInfraBuildCheck(t, safecommit.BuildCheckPassed, "")
	withCommitFn(t, func(_ context.Context, opts safecommit.Options) (safecommit.Result, error) {
		return safecommit.Result{Committed: true, Verified: true, SHA: "abc1234", Paths: opts.Paths}, nil
	})

	var out, errb bytes.Buffer
	code := runCommit(&out, &errb, []string{"--path", "a.go", "-m", "fix(test): keep green build check silent (fak cmd)"})
	if code != 0 {
		t.Fatalf("runCommit exit = %d, stderr = %q", code, errb.String())
	}
	if strings.Contains(errb.String(), "BUILD_CHECK_UNRUN_FAILED_OPEN") {
		t.Fatalf("green admission warned on stderr: %q", errb.String())
	}
}
