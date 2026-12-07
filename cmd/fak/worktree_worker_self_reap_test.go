package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/workerworktree"
)

func initSelfReapTestRepo(t *testing.T) (string, string) {
	t.Helper()
	root := t.TempDir()
	runGit := func(args ...string) string {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", root}, args...)...)
		cmd.Env = append(os.Environ(), "GIT_AUTHOR_NAME=Test", "GIT_AUTHOR_EMAIL=test@example.com", "GIT_COMMITTER_NAME=Test", "GIT_COMMITTER_EMAIL=test@example.com")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v failed: %v\n%s", args, err, string(out))
		}
		return strings.TrimSpace(string(out))
	}
	runGit("init", "-b", "main")
	runGit("config", "user.name", "Test")
	runGit("config", "user.email", "test@example.com")
	runGit("config", "commit.gpgsign", "false")
	runGit("config", "core.hooksPath", "")
	if err := os.WriteFile(filepath.Join(root, "file.txt"), []byte("v1\n"), 0o644); err != nil {
		t.Fatalf("write file.txt: %v", err)
	}
	runGit("add", "file.txt")
	runGit("commit", "-s", "-m", "chore: seed")
	return root, runGit("rev-parse", "HEAD")
}

func TestWorktreeWorkerLandSelfReapsByDefault(t *testing.T) {
	t.Setenv(workerworktree.PoolCapEnv, "0")
	repoRoot, baseSHA := initSelfReapTestRepo(t)
	wtRoot := filepath.Join(t.TempDir(), "workers")

	owner := workerworktree.OwnerStamp{PID: os.Getpid(), LeaseID: "lease-self-reap", CreatedAt: time.Now().UTC()}
	prep := workerworktree.PrepareOwnedBounded(repoRoot, "cmd", "self-reap-default", baseSHA, wtRoot, owner, 30*time.Second)
	if !prep.OK || prep.Path == "" {
		t.Fatalf("prepare failed: %+v", prep)
	}

	livePeer := workerworktree.PrepareOwnedBounded(repoRoot, "cmd", "live-peer", baseSHA, wtRoot, owner, 30*time.Second)
	if !livePeer.OK || livePeer.Path == "" {
		t.Fatalf("prepare live peer failed: %+v", livePeer)
	}
	t.Cleanup(func() { _ = workerworktree.ForceReap(repoRoot, livePeer.Path, nil) })

	orphanStamp := workerworktree.OwnerStampPath(filepath.Join(wtRoot, "fak-worker-wt-cmd-orphan123456"))
	if err := os.MkdirAll(filepath.Dir(orphanStamp), 0o700); err != nil {
		t.Fatalf("mkdir owners dir: %v", err)
	}
	if err := os.WriteFile(orphanStamp, []byte(`{"schema":"fak-worker-worktree-owner/1","pid":999999}`), 0o600); err != nil {
		t.Fatalf("write orphan stamp: %v", err)
	}

	if err := os.WriteFile(filepath.Join(prep.Path, "file.txt"), []byte("v2\n"), 0o644); err != nil {
		t.Fatalf("update file.txt: %v", err)
	}
	msgFile := filepath.Join(t.TempDir(), "msg.txt")
	if err := os.WriteFile(msgFile, []byte("chore: self reap default\n"), 0o600); err != nil {
		t.Fatalf("write msgFile: %v", err)
	}

	var stdout, stderr bytes.Buffer
	res, code := runWorktreeWorkerLand(&stdout, &stderr, []string{
		"--root", repoRoot,
		"--worktree", prep.Path,
		"--base-sha", baseSHA,
		"--msg-file", msgFile,
		"--paths", "file.txt",
		"--verify", "off",
	})
	if code != 0 || !res.OK || !res.Committed {
		t.Fatalf("land failed: code=%d res=%+v stderr=%q", code, res, stderr.String())
	}
	if !res.Removed {
		t.Fatalf("expected default land to self-reap worktree (res.Removed=true), got res=%+v stderr=%q", res, stderr.String())
	}
	if _, err := os.Stat(prep.Path); !os.IsNotExist(err) {
		t.Fatalf("expected landed worktree %s to be removed, stat err=%v", prep.Path, err)
	}
	if _, err := os.Stat(workerworktree.OwnerStampPath(prep.Path)); !os.IsNotExist(err) {
		t.Fatalf("expected landed worktree owner stamp to be removed, stat err=%v", err)
	}
	if _, err := os.Stat(orphanStamp); !os.IsNotExist(err) {
		t.Fatalf("expected orphan owner stamp %s to be pruned during land, stat err=%v", orphanStamp, err)
	}
	if _, err := os.Stat(workerworktree.OwnerStampPath(livePeer.Path)); err != nil {
		t.Fatalf("expected live peer owner stamp to be preserved, stat err=%v", err)
	}
}

func TestWorktreeWorkerLandRetainWorktreeFlagPreservesWorktree(t *testing.T) {
	t.Setenv(workerworktree.PoolCapEnv, "0")
	repoRoot, baseSHA := initSelfReapTestRepo(t)
	wtRoot := filepath.Join(t.TempDir(), "workers")

	owner := workerworktree.OwnerStamp{PID: os.Getpid(), LeaseID: "lease-retain", CreatedAt: time.Now().UTC()}
	prep := workerworktree.PrepareOwnedBounded(repoRoot, "cmd", "retain-worktree", baseSHA, wtRoot, owner, 30*time.Second)
	if !prep.OK || prep.Path == "" {
		t.Fatalf("prepare failed: %+v", prep)
	}
	t.Cleanup(func() { _ = workerworktree.ForceReap(repoRoot, prep.Path, nil) })

	if err := os.WriteFile(filepath.Join(prep.Path, "file.txt"), []byte("v3\n"), 0o644); err != nil {
		t.Fatalf("update file.txt: %v", err)
	}
	msgFile := filepath.Join(t.TempDir(), "msg.txt")
	if err := os.WriteFile(msgFile, []byte("chore: retain worktree\n"), 0o600); err != nil {
		t.Fatalf("write msgFile: %v", err)
	}

	var stdout, stderr bytes.Buffer
	res, code := runWorktreeWorkerLand(&stdout, &stderr, []string{
		"--root", repoRoot,
		"--worktree", prep.Path,
		"--base-sha", baseSHA,
		"--msg-file", msgFile,
		"--paths", "file.txt",
		"--verify", "off",
		"--retain-worktree",
	})
	if code != 0 || !res.OK || !res.Committed {
		t.Fatalf("land failed: code=%d res=%+v stderr=%q", code, res, stderr.String())
	}
	if res.Removed {
		t.Fatalf("expected --retain-worktree to preserve worktree (res.Removed=false), got res=%+v", res)
	}
	if _, err := os.Stat(prep.Path); err != nil {
		t.Fatalf("expected retained worktree %s to still exist, stat err=%v", prep.Path, err)
	}
}
