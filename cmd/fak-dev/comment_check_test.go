package main

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/commentgate"
)

func TestRunCommentCheckUsageError(t *testing.T) {
	var out, errBuf bytes.Buffer
	if code := runCommentCheck(&out, &errBuf, nil); code != 2 {
		t.Fatalf("expected exit 2 without --staged, got %d", code)
	}
	out.Reset()
	errBuf.Reset()
	if code := runCommentCheck(&out, &errBuf, []string{"--staged", "extra"}); code != 2 {
		t.Fatalf("expected exit 2 with extra args, got %d", code)
	}
}

func TestRunCommentCheckStagedPassAndFail(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	dir := t.TempDir()
	runGit := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", args...)
		cmd.Dir = dir
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	runGit("init", "-q")
	runGit("config", "user.name", "test")
	runGit("config", "user.email", "test@example.invalid")
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module example.com/t\n\ngo 1.26\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runGit("add", "go.mod")
	runGit("commit", "-q", "--no-verify", "-m", "init")

	if err := os.WriteFile(filepath.Join(dir, "ok.go"), []byte("package t\n\nfunc Ok() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runGit("add", "ok.go")

	var out, errBuf bytes.Buffer
	if code := runCommentCheck(&out, &errBuf, []string{"--staged", "--root", dir, "--json"}); code != 0 {
		t.Fatalf("expected exit 0, got %d: %s", code, errBuf.String())
	}
	var rep commentgate.Report
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("decode json: %v", err)
	}
	if !rep.Passed || len(rep.Files) != 1 {
		t.Fatalf("unexpected report: %+v", rep)
	}

	if err := os.WriteFile(filepath.Join(dir, "bad_test.go"), []byte("package t\n\nimport \"testing\"\n\nfunc TestBad(t *testing.T) {\n\t// bad\n}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runGit("add", "bad_test.go")

	out.Reset()
	errBuf.Reset()
	if code := runCommentCheck(&out, &errBuf, []string{"--staged", "--root", dir}); code != 1 {
		t.Fatalf("expected exit 1, got %d (stderr=%s)", code, errBuf.String())
	}
}
