package main

import (
	"archive/zip"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/workerworktree"
)

func TestWorktreeWorkerReapArchiveStaleDirty(t *testing.T) {
	repo := t.TempDir()
	for _, args := range [][]string{
		{"init", "-b", "main"},
		{"config", "user.name", "Test"},
		{"config", "user.email", "test@example.com"},
	} {
		cmd := exec.Command("git", args...)
		cmd.Dir = repo
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	if err := os.WriteFile(filepath.Join(repo, "README.md"), []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{"add", "README.md"}, {"commit", "-m", "init"}} {
		cmd := exec.Command("git", args...)
		cmd.Dir = repo
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}

	wtRoot := t.TempDir()
	addDirty := func(lane, key, file, content string) string {
		p := workerworktree.Path(lane, key, wtRoot)
		cmd := exec.Command("git", "worktree", "add", "--detach", p, "HEAD")
		cmd.Dir = repo
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git worktree add %s: %v\n%s", p, err, out)
		}
		if err := os.WriteFile(filepath.Join(p, file), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}

	staleDirty := addDirty("lane-stale", "k1", "uncommitted.txt", "stale-edit\n")
	youngDirty := addDirty("lane-young", "k2", "young.txt", "young-edit\n")
	liveDirty := addDirty("lane-live", "k3", "live.txt", "live-edit\n")

	now := time.Now()
	setAge := func(p string, age time.Duration) {
		ts := now.Add(-age)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}
	setAge(staleDirty, 200*time.Hour)
	setAge(youngDirty, 2*time.Hour)
	setAge(liveDirty, 200*time.Hour)

	archiveDir := filepath.Join(t.TempDir(), "worktree-archive", now.Format("2006-01-02"), "stale-dirty")
	plan := workerworktree.ColdReapListWithOptions(
		repo, nil, now, 30*time.Minute,
		func(p string) bool { return filepath.Clean(p) == filepath.Clean(liveDirty) },
		workerworktree.ColdReapOptions{OwnerRoot: repo},
	)

	noProcs := func([]string) (map[string]bool, error) { return map[string]bool{}, nil }
	notLive := func(string) (bool, error) { return false, nil }
	reapFn := func(root, path string) workerworktree.Result {
		return workerworktree.ForceReap(root, path, nil)
	}

	dry := worktreeColdReapReportFromPlanWithArchive(
		repo, false, 30*time.Minute, 168*time.Hour, archiveDir, now, false,
		plan, noProcs, notLive, reapFn,
	)
	if dry.Reaped != 0 || dry.WouldReap != 1 {
		t.Fatalf("expected dry-run WouldReap=1 Reaped=0, got %+v", dry)
	}
	if _, err := os.Stat(archiveDir); !os.IsNotExist(err) {
		t.Fatalf("expected no archive dir created in dry-run, err=%v", err)
	}
	if _, err := os.Stat(staleDirty); err != nil {
		t.Fatalf("expected staleDirty preserved in dry-run, err=%v", err)
	}

	got := worktreeColdReapReportFromPlanWithArchive(
		repo, true, 30*time.Minute, 168*time.Hour, archiveDir, now, false,
		plan, noProcs, notLive, reapFn,
	)
	if got.Reaped != 1 || got.ArchivedStaleDirty != 1 || len(got.Failures) != 0 {
		t.Fatalf("expected Reaped=1 ArchivedStaleDirty=1 Failures=0, got %+v", got)
	}
	if _, err := os.Stat(staleDirty); !os.IsNotExist(err) {
		t.Fatalf("expected staleDirty removed after archive, err=%v", err)
	}
	if _, err := os.Stat(youngDirty); err != nil {
		t.Fatalf("expected youngDirty preserved, err=%v", err)
	}
	if _, err := os.Stat(liveDirty); err != nil {
		t.Fatalf("expected liveDirty preserved, err=%v", err)
	}

	zipFile := filepath.Join(archiveDir, filepath.Base(staleDirty)+".zip")
	r, err := zip.OpenReader(zipFile)
	if err != nil {
		t.Fatalf("open stale-dirty archive zip: %v", err)
	}
	defer r.Close()
	found := false
	for _, f := range r.File {
		if f.Name == "uncommitted.txt" {
			rc, err := f.Open()
			if err != nil {
				t.Fatal(err)
			}
			data, _ := io.ReadAll(rc)
			_ = rc.Close()
			if string(data) != "stale-edit\n" {
				t.Fatalf("unexpected archived content: %q", string(data))
			}
			found = true
		}
	}
	if !found {
		t.Fatalf("expected uncommitted.txt in %s", zipFile)
	}
}
