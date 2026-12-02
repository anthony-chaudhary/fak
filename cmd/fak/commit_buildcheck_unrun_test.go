package main

import (
	"bytes"
	"encoding/json"
	"io"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/safecommit"
)

// An unrun build check admitted fail-open must be loud on every channel: stderr at decision
// time, the human render, and a top-level JSON flag a worker can branch on.
func TestRenderCommitResultFlagsUncheckedAdmission(t *testing.T) {
	bc, admit, _ := safecommit.DecideBuildCheck(safecommit.BuildCheckSkippedInfra, "WSL_PREFLIGHT_DOWN: x", false)
	if !admit {
		t.Fatal("skipped-infra must admit")
	}
	res := safecommit.Result{Committed: true, SHA: "abc1234", Paths: []string{"a.go"}, BuildCheck: &bc}

	var out bytes.Buffer
	renderCommitResult(&out, res)
	for _, want := range []string{"WARNING", "BUILD_CHECK_UNRUN_FAILED_OPEN", "UNCHECKED"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("render missing %q; got:\n%s", want, out.String())
		}
	}

	var errb bytes.Buffer
	warnBuildCheckUnrun(&errb, bc)
	if want := "WARNING BUILD_CHECK_UNRUN_FAILED_OPEN: commit admitted UNCHECKED (skipped-infra)"; !strings.Contains(errb.String(), want) {
		t.Fatalf("stderr = %q, want it to contain %q", errb.String(), want)
	}

	var clean bytes.Buffer
	passed, _, _ := safecommit.DecideBuildCheck(safecommit.BuildCheckPassed, "", false)
	warnBuildCheckUnrun(&clean, passed)
	if clean.Len() != 0 {
		t.Fatalf("a compiled pass must not warn; got %q", clean.String())
	}
}

func TestFinalizeCommitEvidenceSetsBuildCheckDegradedJSONFlag(t *testing.T) {
	bc, _, _ := safecommit.DecideBuildCheck(safecommit.BuildCheckSkippedInfra, "WSL_PREFLIGHT_DOWN: x", false)
	res := finalizeCommitEvidence(&bytes.Buffer{}, "", safecommit.Result{Paths: []string{"a.go"}}, bc, safecommit.BuildCheckSkippedInfra, false, false)
	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"build_check_degraded":true`) {
		t.Fatalf("JSON missing build_check_degraded=true: %s", raw)
	}
}

// The validator's preflight refusal (exit 2) used to write nothing to stderr; the skip must now
// be named, and its detail must carry the typed WSL_PREFLIGHT_DOWN prefix.
func TestCommitValidateWSLPreflightRefusalIsNamed(t *testing.T) {
	old := commitRunValidate
	t.Cleanup(func() { commitRunValidate = old })
	commitRunValidate = func(stdout, _ io.Writer, _ []string) int {
		_, _ = stdout.Write([]byte(`{"ok":false,"reason":"WSL_CAPABILITY_PREFLIGHT_FAILED"}`))
		return 2
	}

	var errb bytes.Buffer
	outcome, detail := commitValidateOwnedPaths(&errb, t.TempDir(), []string{"a.go"}, time.Minute)
	if outcome != safecommit.BuildCheckSkippedInfra {
		t.Fatalf("outcome = %q, want skipped-infra", outcome)
	}
	if !strings.HasPrefix(detail, "WSL_PREFLIGHT_DOWN") {
		t.Fatalf("detail = %q, want WSL_PREFLIGHT_DOWN prefix", detail)
	}
	if !strings.Contains(errb.String(), "build-check skipped") {
		t.Fatalf("stderr = %q, want it to name the skipped build-check", errb.String())
	}
}
