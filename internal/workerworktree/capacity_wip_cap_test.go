package workerworktree

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestActiveWorktreeWIPCapEnv(t *testing.T) {
	t.Setenv(ActiveWorktreeWIPCapEnv, "")
	if got := ActiveWorktreeWIPCap(); got != DefaultActiveWorktreeWIPCap {
		t.Fatalf("default ActiveWorktreeWIPCap = %d, want %d", got, DefaultActiveWorktreeWIPCap)
	}
	t.Setenv(ActiveWorktreeWIPCapEnv, "12")
	if got := ActiveWorktreeWIPCap(); got != 12 {
		t.Fatalf("env=12 ActiveWorktreeWIPCap = %d, want 12", got)
	}
	t.Setenv(ActiveWorktreeWIPCapEnv, "0")
	if got := ActiveWorktreeWIPCap(); got != 0 {
		t.Fatalf("env=0 ActiveWorktreeWIPCap = %d, want 0", got)
	}
}

func TestCheckAndEnforceWIPCapAutoReapsAndEnforces(t *testing.T) {
	root := t.TempDir()
	wtRoot := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, ".git", "worktrees"), 0o755); err != nil {
		t.Fatal(err)
	}

	wt1 := Path("cmd", "live1", wtRoot)
	wt2 := Path("cmd", "live2", wtRoot)
	for _, wt := range []string{wt1, wt2} {
		if err := os.MkdirAll(wt, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(wt, ".git"), []byte("gitdir: "+filepath.ToSlash(filepath.Join(root, ".git", "worktrees", filepath.Base(wt)))+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := writeOwnerStamp(wt, OwnerStamp{PID: os.Getpid(), LeaseID: "live", CreatedAt: time.Now().UTC()}); err != nil {
			t.Fatal(err)
		}
	}

	// Also plant a stale locked initializing registration that should be auto-reaped.
	staleWT := Path("cmd", "stale-init", wtRoot)
	staleAdmin := filepath.Join(root, ".git", "worktrees", filepath.Base(staleWT))
	if err := os.MkdirAll(staleAdmin, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(staleAdmin, "gitdir"), []byte(filepath.ToSlash(filepath.Join(staleWT, ".git"))+"\n"), 0o644)
	staleLock := filepath.Join(staleAdmin, "locked")
	_ = os.WriteFile(staleLock, []byte("initializing\n"), 0o644)
	oldTime := time.Now().Add(-2 * time.Hour)
	_ = os.Chtimes(staleLock, oldTime, oldTime)

	fakeGit := func(_ string, args []string) (int, string) {
		if len(args) >= 2 && args[0] == "worktree" && args[1] == "list" {
			return 0, "worktree " + filepath.ToSlash(root) + "\n\n" +
				"worktree " + filepath.ToSlash(wt1) + "\n\n" +
				"worktree " + filepath.ToSlash(wt2) + "\n"
		}
		return 0, ""
	}

	target := Path("cmd", "new3", wtRoot)
	_, reaped, refusal := CheckAndEnforceWIPCap(root, wtRoot, target, fakeGit, 2, 2*time.Second)
	if reaped < 1 {
		t.Fatalf("expected auto-reap to clean stale locked initializing entry, reaped=%d", reaped)
	}
	if _, err := os.Stat(staleAdmin); !os.IsNotExist(err) {
		t.Fatalf("expected stale locked initializing admin %s to be removed", staleAdmin)
	}
	if refusal == nil || refusal.Code != PrepareCodeWIPCapExceeded {
		t.Fatalf("expected %s refusal when live count=2 >= cap=2, got %+v", PrepareCodeWIPCapExceeded, refusal)
	}
	if !strings.Contains(refusal.Reason, "WIP cap 2") {
		t.Fatalf("unexpected refusal reason: %q", refusal.Reason)
	}

	// Reusing an already-registered target must be admitted even at cap.
	_, _, reuseRefusal := CheckAndEnforceWIPCap(root, wtRoot, wt1, fakeGit, 2, 2*time.Second)
	if reuseRefusal != nil {
		t.Fatalf("expected existing registered target to be admitted, got %+v", reuseRefusal)
	}
}
