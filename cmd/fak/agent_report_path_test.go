package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func reportTestCheckout(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	return root
}

func reportDirsMatch(t *testing.T, a, b string) bool {
	t.Helper()
	return canonicalDir(a) == canonicalDir(b)
}

func canonicalDir(p string) string {
	if r, err := filepath.EvalSymlinks(p); err == nil {
		return filepath.Clean(r)
	}
	abs, err := filepath.Abs(p)
	if err != nil {
		return filepath.Clean(p)
	}
	return filepath.Clean(abs)
}

func TestDefaultAgentReportPathInsideCheckoutUsesStateDir(t *testing.T) {
	root := reportTestCheckout(t)
	sub := filepath.Join(root, "pkg", "deep")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Chdir(sub)

	got := defaultAgentReportPath()
	wantDir := filepath.Join(root, ".fak", "agent")
	if filepath.Base(got) != "agent-report.json" {
		t.Fatalf("default report name = %q, want agent-report.json", got)
	}
	if !reportDirsMatch(t, filepath.Dir(got), wantDir) {
		t.Fatalf("default report dir = %q, want the checkout state dir %q", filepath.Dir(got), wantDir)
	}
}

func TestDefaultAgentReportPathInsideLinkedWorktreeUsesItsOwnTop(t *testing.T) {
	lane := t.TempDir()
	if err := os.WriteFile(filepath.Join(lane, ".git"), []byte("gitdir: elsewhere\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Chdir(lane)

	got := defaultAgentReportPath()
	if !reportDirsMatch(t, filepath.Dir(got), filepath.Join(lane, ".fak", "agent")) {
		t.Fatalf("linked worktree default = %q, want under its own .fak/agent", got)
	}
}

func TestDefaultAgentReportPathOutsideCheckoutIsUnchanged(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("GIT_CEILING_DIRECTORIES", filepath.Dir(dir))
	if top, ok := gitCheckoutTop(dir); ok {
		t.Fatalf("GIT_CEILING_DIRECTORIES must stop the walk at %q, found checkout %q", dir, top)
	}
	t.Chdir(dir)
	if got := defaultAgentReportPath(); got != "agent-report.json" {
		t.Fatalf("outside a checkout the default must stay agent-report.json, got %q", got)
	}
}

func TestOneShotAgentDoesNotDropReportInCheckoutRoot(t *testing.T) {
	root := reportTestCheckout(t)
	t.Chdir(root)

	captureAgentStdio(t, func() { cmdAgentWithMock(nil) })

	if _, err := os.Stat(filepath.Join(root, ".fak", "agent", "agent-report.json")); err != nil {
		t.Fatalf("report must land in the checkout state dir: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "agent-report.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("report must not be written into the checkout root (stat err=%v)", err)
	}
}

func TestWriteAgentReportCreatesMissingParent(t *testing.T) {
	path := filepath.Join(t.TempDir(), "a", "b", "report.json")
	if err := writeAgentReport(path, []byte("{}\n"), 0o644); err != nil {
		t.Fatalf("writeAgentReport: %v", err)
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != "{}\n" {
		t.Fatalf("report not written: data=%q err=%v", data, err)
	}
}
