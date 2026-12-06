package main

import (
	"bytes"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/safecommit"
)

func TestRunHooksPreCommitBuildCheckTimeoutValidation(t *testing.T) {
	for _, flagVal := range []string{"--build-check-timeout=0", "--build-check-timeout=0s", "--build-check-timeout=-1s", "--build-check-timeout=notaduration"} {
		var out, errb bytes.Buffer
		code := runHooks(&out, &errb, []string{"pre-commit", flagVal})
		if code != 2 {
			t.Fatalf("%s exit = %d, want 2; stderr=%s", flagVal, code, errb.String())
		}
	}
}

func TestRunHooksPreCommitBuildCheckTimeoutForwarding(t *testing.T) {
	repo := t.TempDir()
	runGit := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", repo}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	runGit("init", "-q")
	runGit("config", "user.email", "test@example.com")
	runGit("config", "user.name", "Test")
	if err := os.WriteFile(filepath.Join(repo, "go.mod"), []byte("module example.com/t\n\ngo 1.22\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "a.go"), []byte("package t\nfunc F() int { return 1 }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runGit("add", "go.mod", "a.go")

	oldWithTimeout := commitBuildCheckGateWithTimeout
	t.Cleanup(func() { commitBuildCheckGateWithTimeout = oldWithTimeout })

	var gotTimeout time.Duration
	commitBuildCheckGateWithTimeout = func(_ io.Writer, _ string, _ []string, timeout time.Duration) (safecommit.BuildCheckOutcome, string) {
		gotTimeout = timeout
		return safecommit.BuildCheckPassed, ""
	}

	var out, errb bytes.Buffer
	_ = runHooks(&out, &errb, []string{"pre-commit", "--root", repo})
	if gotTimeout != defaultValidateTimeout {
		t.Fatalf("default timeout = %v, want %v", gotTimeout, defaultValidateTimeout)
	}

	gotTimeout = 0
	out.Reset()
	errb.Reset()
	_ = runHooks(&out, &errb, []string{"pre-commit", "--root", repo, "--build-check-timeout", "9m"})
	if gotTimeout != 9*time.Minute {
		t.Fatalf("explicit timeout = %v, want 9m", gotTimeout)
	}

	commitBuildCheckGateWithTimeout = func(_ io.Writer, _ string, _ []string, _ time.Duration) (safecommit.BuildCheckOutcome, string) {
		return safecommit.BuildCheckSkippedTimeout, "timed out after 10ms"
	}
	out.Reset()
	errb.Reset()
	code := runHooks(&out, &errb, []string{"pre-commit", "--root", repo, "--build-check-timeout", "10ms"})
	if code != 1 || !strings.Contains(errb.String(), "COMMITTED_RED") {
		t.Fatalf("timeout should block with COMMITTED_RED (exit 1), got code=%d stderr=%s", code, errb.String())
	}
}
