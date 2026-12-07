package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSelfReapLeavesWorktreeCwdBeforeReap(t *testing.T) {
	repo := t.TempDir()
	wt := filepath.Join(t.TempDir(), "fak-worker-wt-selfreap-cwd")
	if err := os.MkdirAll(wt, 0o755); err != nil {
		t.Fatal(err)
	}
	orig, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(orig) })
	if err := os.Chdir(wt); err != nil {
		t.Fatal(err)
	}

	leaveWorktreeCwd(repo, wt)

	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	cwdInfo, err := os.Stat(cwd)
	if err != nil {
		t.Fatal(err)
	}
	repoInfo, err := os.Stat(repo)
	if err != nil {
		t.Fatal(err)
	}
	if !os.SameFile(cwdInfo, repoInfo) {
		t.Fatalf("cwd = %q, want repo root %q (outside the worktree)", cwd, repo)
	}
}

func TestSelfReapLeaveWorktreeCwdNoopWhenOutside(t *testing.T) {
	repo := t.TempDir()
	wt := filepath.Join(t.TempDir(), "fak-worker-wt-selfreap-outside")
	if err := os.MkdirAll(wt, 0o755); err != nil {
		t.Fatal(err)
	}
	orig, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(orig) })
	if err := os.Chdir(repo); err != nil {
		t.Fatal(err)
	}

	leaveWorktreeCwd(repo, wt)

	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	cwdInfo, _ := os.Stat(cwd)
	repoInfo, _ := os.Stat(repo)
	if !os.SameFile(cwdInfo, repoInfo) {
		t.Fatalf("cwd moved to %q although it was already outside the worktree", cwd)
	}
}
