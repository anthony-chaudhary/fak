package workerworktree

import (
	"archive/zip"
	"context"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func initOpportunisticTestRepo(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	cmds := [][]string{
		{"init", "-b", "main"},
		{"config", "user.name", "Test"},
		{"config", "user.email", "test@example.com"},
	}
	for _, args := range cmds {
		cmd := exec.Command("git", args...)
		cmd.Dir = root
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "README.md"), []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{"add", "README.md"}, {"commit", "-m", "init"}} {
		cmd := exec.Command("git", args...)
		cmd.Dir = root
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	return root
}

func addTestWorkerWorktree(t *testing.T, root, wtRoot, lane, key string) string {
	t.Helper()
	wtPath := Path(lane, key, wtRoot)
	cmd := exec.Command("git", "worktree", "add", "--detach", wtPath, "HEAD")
	cmd.Dir = root
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git worktree add %s: %v\n%s", wtPath, err, out)
	}
	return wtPath
}

func TestOpportunisticBirthReapBoundedToTwoOldest(t *testing.T) {
	root := initOpportunisticTestRepo(t)
	wtRoot := t.TempDir()

	oldest := addTestWorkerWorktree(t, root, wtRoot, "lane-a", "k1")
	second := addTestWorkerWorktree(t, root, wtRoot, "lane-b", "k2")
	third := addTestWorkerWorktree(t, root, wtRoot, "lane-c", "k3")
	dirty := addTestWorkerWorktree(t, root, wtRoot, "lane-d", "k4")
	live := addTestWorkerWorktree(t, root, wtRoot, "lane-e", "k5")

	if err := os.WriteFile(filepath.Join(dirty, "untracked.txt"), []byte("wip"), 0o644); err != nil {
		t.Fatal(err)
	}

	now := time.Now()
	setAge := func(p string, age time.Duration) {
		ts := now.Add(-age)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}
	setAge(oldest, 5*time.Hour)
	setAge(second, 4*time.Hour)
	setAge(third, 2*time.Hour)
	setAge(dirty, 6*time.Hour)
	setAge(live, 7*time.Hour)

	reaped := opportunisticBirthReapWithConfig(
		context.Background(), root, "", nil,
		3, 2, 5*time.Second, now,
		func(p string) bool { return samePath(p, live) },
	)
	if reaped != 2 {
		t.Fatalf("expected 2 reaped, got %d", reaped)
	}
	if _, err := os.Stat(oldest); !os.IsNotExist(err) {
		t.Fatalf("expected oldest %s to be removed, err=%v", oldest, err)
	}
	if _, err := os.Stat(second); !os.IsNotExist(err) {
		t.Fatalf("expected second oldest %s to be removed, err=%v", second, err)
	}
	if _, err := os.Stat(third); err != nil {
		t.Fatalf("expected third %s to remain, err=%v", third, err)
	}
	if _, err := os.Stat(dirty); err != nil {
		t.Fatalf("expected dirty %s to remain, err=%v", dirty, err)
	}
	if _, err := os.Stat(live); err != nil {
		t.Fatalf("expected live %s to remain, err=%v", live, err)
	}
}

func TestOpportunisticBirthReapSkipsAtOrBelowSetpoint(t *testing.T) {
	root := initOpportunisticTestRepo(t)
	wtRoot := t.TempDir()

	wt1 := addTestWorkerWorktree(t, root, wtRoot, "lane-a", "k1")
	now := time.Now()
	ts := now.Add(-5 * time.Hour)
	if err := os.Chtimes(wt1, ts, ts); err != nil {
		t.Fatal(err)
	}

	reaped := opportunisticBirthReapWithConfig(
		context.Background(), root, "", nil,
		1, 2, 5*time.Second, now,
		func(string) bool { return false },
	)
	if reaped != 0 {
		t.Fatalf("expected 0 reaped at setpoint, got %d", reaped)
	}
	if _, err := os.Stat(wt1); err != nil {
		t.Fatalf("expected %s to remain, err=%v", wt1, err)
	}
}

func TestOpportunisticBirthReapSkipsLockedAndRespectsBudget(t *testing.T) {
	root := initOpportunisticTestRepo(t)
	wtRoot := t.TempDir()

	locked := addTestWorkerWorktree(t, root, wtRoot, "lane-a", "k1")
	unlocked := addTestWorkerWorktree(t, root, wtRoot, "lane-b", "k2")
	now := time.Now()
	for _, p := range []string{locked, unlocked} {
		ts := now.Add(-5 * time.Hour)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}

	var reaped int
	if err := withPrepareTargetLock(locked, time.Second, func() {
		reaped = opportunisticBirthReapWithConfig(
			context.Background(), root, "", nil,
			1, 2, 5*time.Second, now,
			func(string) bool { return false },
		)
	}); err != nil {
		t.Fatal(err)
	}
	if reaped != 1 {
		t.Fatalf("expected 1 reaped (unlocked), got %d", reaped)
	}
	if _, err := os.Stat(locked); err != nil {
		t.Fatalf("expected locked %s to remain, err=%v", locked, err)
	}
	if _, err := os.Stat(unlocked); !os.IsNotExist(err) {
		t.Fatalf("expected unlocked %s to be removed, err=%v", unlocked, err)
	}

	slowGit := func(dir string, args []string) (int, string) {
		time.Sleep(150 * time.Millisecond)
		return defaultGit(dir, args)
	}
	start := time.Now()
	budgetReaped := opportunisticBirthReapWithConfig(
		context.Background(), root, "", slowGit,
		0, 2, 40*time.Millisecond, now,
		func(string) bool { return false },
	)
	elapsed := time.Since(start)
	if budgetReaped != 0 {
		t.Fatalf("expected 0 reaped on expired budget, got %d", budgetReaped)
	}
	if elapsed > 2*time.Second {
		t.Fatalf("expected quick return on tight budget, took %s", elapsed)
	}

	res := PrepareWithOptions(root, "lane-new", "k-new", "HEAD", wtRoot, nil, PrepareOptions{NoSparse: true})
	if !res.OK {
		t.Fatalf("expected prepare to succeed even with no eligible reaps, got %+v", res)
	}
}

func TestOpportunisticBirthReapEmptyIndexInitializing(t *testing.T) {
	root := initOpportunisticTestRepo(t)
	wtRoot := t.TempDir()

	wtPath := Path("lane-init", "k-init", wtRoot)
	cmd := exec.Command("git", "worktree", "add", "--no-checkout", "--detach", wtPath, "HEAD")
	cmd.Dir = root
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git worktree add --no-checkout: %v\n%s", err, out)
	}
	rc, out := run(nil, wtPath, []string{"rev-parse", "--git-dir"})
	if rc != 0 {
		t.Fatalf("rev-parse --git-dir failed: %s", out)
	}
	gitDir := strings.TrimSpace(out)
	if !filepath.IsAbs(gitDir) {
		gitDir = filepath.Join(wtPath, gitDir)
	}
	if err := os.WriteFile(filepath.Join(gitDir, "locked"), []byte("initializing"), 0o644); err != nil {
		t.Fatal(err)
	}

	now := time.Now()
	ts := now.Add(-2 * time.Hour)
	if err := os.Chtimes(wtPath, ts, ts); err != nil {
		t.Fatal(err)
	}

	reaped := opportunisticBirthReapWithConfig(
		context.Background(), root, "", nil,
		0, 2, 5*time.Second, now,
		func(string) bool { return false },
	)
	if reaped != 1 {
		t.Fatalf("expected 1 empty-index initializing worktree reaped, got %d", reaped)
	}
	if _, err := os.Stat(wtPath); !os.IsNotExist(err) {
		t.Fatalf("expected %s to be removed, err=%v", wtPath, err)
	}
}

func TestArchiveStaleDirtyWorktreeCreatesVerifiedZip(t *testing.T) {
	wtDir := t.TempDir()
	archiveDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(wtDir, "dirty.txt"), []byte("unsaved-work\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	zipPath, err := ArchiveStaleDirtyWorktree(wtDir, archiveDir, time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC))
	if err != nil {
		t.Fatalf("ArchiveStaleDirtyWorktree: %v", err)
	}
	r, err := zip.OpenReader(filepath.FromSlash(zipPath))
	if err != nil {
		t.Fatalf("open archive zip: %v", err)
	}
	defer r.Close()
	found := false
	for _, f := range r.File {
		if f.Name == "dirty.txt" {
			rc, err := f.Open()
			if err != nil {
				t.Fatal(err)
			}
			data, _ := io.ReadAll(rc)
			_ = rc.Close()
			if string(data) != "unsaved-work\n" {
				t.Fatalf("unexpected archived content: %q", string(data))
			}
			found = true
		}
	}
	if !found {
		t.Fatalf("expected dirty.txt in archive zip %s", zipPath)
	}

	emptyDir := t.TempDir()
	if _, err := ArchiveStaleDirtyWorktree(emptyDir, archiveDir, time.Now()); err == nil {
		t.Fatalf("expected error archiving empty directory")
	}
}
