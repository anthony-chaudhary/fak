package workerworktree

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestPrepareWithOptionsSparseCone(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")
	root := t.TempDir()
	wtRoot := t.TempDir()
	var calls [][]string
	git := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string(nil), args...))
		if len(args) > 0 && args[0] == "rev-parse" {
			return 0, "abc123def456"
		}
		return 0, ""
	}

	res := PrepareWithOptions(root, "cmd", "sparsecone1", "abc123def456", wtRoot, git, PrepareOptions{
		SparseCone: []string{"internal/workerworktree", "cmd/fak"},
	})
	if !res.OK {
		t.Fatalf("PrepareWithOptions sparse-cone failed: %+v", res)
	}

	wantAdd := false
	wantInit := false
	wantSet := false
	wantSparseIndex := false
	wantCheckout := false
	wantWorkers := false
	for _, c := range calls {
		if slices.Contains(c, "--no-checkout") && slices.Contains(c, "worktree") {
			wantAdd = true
		}
		if len(c) == 3 && c[0] == "sparse-checkout" && c[1] == "init" && c[2] == "--cone" {
			wantInit = true
		}
		if len(c) == 4 && c[0] == "sparse-checkout" && c[1] == "set" && c[2] == "internal/workerworktree" && c[3] == "cmd/fak" {
			wantSet = true
		}
		if slices.Contains(c, "index.sparse") && slices.Contains(c, "true") {
			wantSparseIndex = true
		}
		if slices.Contains(c, "checkout") && slices.Contains(c, "--force") && slices.Contains(c, "abc123def456") {
			wantCheckout = true
			for _, arg := range c {
				if strings.HasPrefix(arg, "checkout.workers=") {
					wantWorkers = true
				}
			}
		}
	}
	if !wantAdd || !wantInit || !wantSet || !wantSparseIndex || !wantCheckout || !wantWorkers {
		t.Fatalf("missing expected sparse-cone git calls (add=%v init=%v set=%v sparseIndex=%v checkout=%v workers=%v): %v",
			wantAdd, wantInit, wantSet, wantSparseIndex, wantCheckout, wantWorkers, calls)
	}
}

func TestPrepareWithOptionsSparseInclude(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")
	root := t.TempDir()
	wtRoot := t.TempDir()
	includeBody := "# comment\n\n*.go\n/go.mod\ncmd/\n"
	if err := os.WriteFile(filepath.Join(root, ".worktreeinclude"), []byte(includeBody), 0o644); err != nil {
		t.Fatal(err)
	}

	var calls [][]string
	git := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string(nil), args...))
		return 0, ""
	}

	res := PrepareWithOptions(root, "cmd", "sparseinc1", "abc123def456", wtRoot, git, PrepareOptions{
		Sparse: true,
	})
	if !res.OK {
		t.Fatalf("PrepareWithOptions sparse failed: %+v", res)
	}

	wantInit := false
	wantSet := false
	for _, c := range calls {
		if len(c) == 3 && c[0] == "sparse-checkout" && c[1] == "init" && c[2] == "--no-cone" {
			wantInit = true
		}
		if len(c) == 5 && c[0] == "sparse-checkout" && c[1] == "set" && c[2] == "*.go" && c[3] == "/go.mod" && c[4] == "cmd/" { //boundarylint:ignore CHANGE_DETECTOR_TEST git sparse-checkout argv is the fixed command contract with the worker lane, not a count
			wantSet = true
		}
	}
	if !wantInit || !wantSet {
		t.Fatalf("missing expected --no-cone sparse calls (init=%v set=%v): %v", wantInit, wantSet, calls)
	}
}

func TestPrepareWithOptionsSparseFallbackToFullCheckout(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")
	root := t.TempDir()
	wtRoot := t.TempDir()

	var calls [][]string
	git := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string(nil), args...))
		if len(args) >= 2 && args[0] == "sparse-checkout" && args[1] == "init" {
			return 1, "fatal: sparse-checkout unsupported"
		}
		return 0, ""
	}

	res := PrepareWithOptions(root, "cmd", "sparsefb1", "abc123def456", wtRoot, git, PrepareOptions{
		SparseCone: []string{"internal/workerworktree"},
	})
	if !res.OK {
		t.Fatalf("expected clean fallback to full checkout, got: %+v", res)
	}

	wantDisable := false
	wantFallbackCheckout := false
	wantFallbackReset := false
	for _, c := range calls {
		joined := strings.Join(c, " ")
		if joined == "sparse-checkout disable" {
			wantDisable = true
		}
		if slices.Contains(c, "checkout") && slices.Contains(c, "--force") {
			wantFallbackCheckout = true
		}
		if slices.Contains(c, "reset") && slices.Contains(c, "--hard") {
			wantFallbackReset = true
		}
	}
	if !wantDisable || !wantFallbackCheckout || !wantFallbackReset {
		t.Fatalf("expected fallback calls (disable=%v checkout=%v reset=%v), got: %v",
			wantDisable, wantFallbackCheckout, wantFallbackReset, calls)
	}
}

func TestPrepareWithOptionsAutoSparseAndNoSparse(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")
	includeBody := "*.go\n/go.mod\n"

	t.Run("auto-enables sparse when .worktreeinclude exists", func(t *testing.T) {
		root := t.TempDir()
		wtRoot := t.TempDir()
		if err := os.WriteFile(filepath.Join(root, ".worktreeinclude"), []byte(includeBody), 0o644); err != nil {
			t.Fatal(err)
		}

		var calls [][]string
		git := func(_ string, args []string) (int, string) {
			calls = append(calls, append([]string(nil), args...))
			return 0, ""
		}

		res := PrepareWithOptions(root, "cmd", "autosparse1", "abc123def456", wtRoot, git, PrepareOptions{})
		if !res.OK {
			t.Fatalf("PrepareWithOptions auto-sparse failed: %+v", res)
		}

		wantNoCheckout := false
		wantInitNoCone := false
		for _, c := range calls {
			if slices.Contains(c, "worktree") && slices.Contains(c, "add") && slices.Contains(c, "--no-checkout") {
				wantNoCheckout = true
			}
			if len(c) == 3 && c[0] == "sparse-checkout" && c[1] == "init" && c[2] == "--no-cone" {
				wantInitNoCone = true
			}
		}
		if !wantNoCheckout || !wantInitNoCone {
			t.Fatalf("expected auto-sparse (--no-checkout=%v, init --no-cone=%v), calls=%v",
				wantNoCheckout, wantInitNoCone, calls)
		}
	})

	t.Run("NoSparse disables auto-sparse even when .worktreeinclude exists", func(t *testing.T) {
		root := t.TempDir()
		wtRoot := t.TempDir()
		if err := os.WriteFile(filepath.Join(root, ".worktreeinclude"), []byte(includeBody), 0o644); err != nil {
			t.Fatal(err)
		}

		var calls [][]string
		git := func(_ string, args []string) (int, string) {
			calls = append(calls, append([]string(nil), args...))
			return 0, ""
		}

		res := PrepareWithOptions(root, "cmd", "nosparse1", "abc123def456", wtRoot, git, PrepareOptions{
			NoSparse: true,
		})
		if !res.OK {
			t.Fatalf("PrepareWithOptions NoSparse failed: %+v", res)
		}

		for _, c := range calls {
			if slices.Contains(c, "--no-checkout") || slices.Contains(c, "sparse-checkout") {
				t.Fatalf("expected full checkout without sparse calls when NoSparse=true, got %v", calls)
			}
		}
	})
}

func TestPrepareRollbackOnFailedAndCancelledCheckout(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")

	t.Run("failed checkout after --no-checkout rolls back initializing lock and partial dir", func(t *testing.T) {
		root := t.TempDir()
		wtRoot := t.TempDir()
		if err := os.MkdirAll(filepath.Join(root, ".git", "worktrees"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, ".worktreeinclude"), []byte("*.go\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		target := Path("cmd", "rollbackfail1", wtRoot)
		adminDir := filepath.Join(root, ".git", "worktrees", filepath.Base(target))

		git := func(_ string, args []string) (int, string) {
			if len(args) >= 4 && args[0] == "-c" && args[2] == "worktree" && args[3] == "add" {
				_ = os.MkdirAll(target, 0o755)
				_ = os.MkdirAll(adminDir, 0o755)
				_ = os.WriteFile(filepath.Join(target, ".git"), []byte("gitdir: "+filepath.ToSlash(adminDir)+"\n"), 0o644)
				_ = os.WriteFile(filepath.Join(adminDir, "gitdir"), []byte(filepath.ToSlash(filepath.Join(target, ".git"))+"\n"), 0o644)
				_ = os.WriteFile(filepath.Join(adminDir, "locked"), []byte("initializing\n"), 0o644)
				return 0, ""
			}
			if len(args) >= 2 && args[0] == "sparse-checkout" && args[1] == "init" {
				return 1, "fatal: sparse-checkout failed"
			}
			if slices.Contains(args, "checkout") || slices.Contains(args, "reset") {
				return 1, "fatal: checkout failed"
			}
			if len(args) >= 2 && args[0] == "worktree" && args[1] == "remove" {
				if _, err := os.Stat(filepath.Join(adminDir, "locked")); err == nil {
					return 128, "fatal: cannot remove a locked working tree"
				}
				_ = os.RemoveAll(target)
				return 0, ""
			}
			if len(args) >= 2 && args[0] == "worktree" && args[1] == "prune" {
				if _, err := os.Stat(filepath.Join(adminDir, "locked")); err == nil {
					return 0, ""
				}
				if _, err := os.Stat(target); os.IsNotExist(err) {
					_ = os.RemoveAll(adminDir)
				}
				return 0, ""
			}
			return 0, ""
		}

		res := PrepareWithOptions(root, "cmd", "rollbackfail1", "abc123def456", wtRoot, git, PrepareOptions{})
		if res.OK {
			t.Fatalf("expected PrepareWithOptions to fail, got %+v", res)
		}
		if _, err := os.Stat(target); !os.IsNotExist(err) {
			t.Fatalf("expected partial target dir %s to be removed, err=%v", target, err)
		}
		if _, err := os.Stat(adminDir); !os.IsNotExist(err) {
			t.Fatalf("expected initializing admin dir %s to be removed, err=%v", adminDir, err)
		}
	})

	t.Run("cancelled context rolls back initializing lock and partial dir with fresh prune", func(t *testing.T) {
		root := t.TempDir()
		wtRoot := t.TempDir()
		if err := os.MkdirAll(filepath.Join(root, ".git", "worktrees"), 0o755); err != nil {
			t.Fatal(err)
		}

		target := Path("cmd", "rollbackcancel1", wtRoot)
		adminDir := filepath.Join(root, ".git", "worktrees", filepath.Base(target))

		ctx, cancel := context.WithCancel(context.Background())
		pruned := false
		git := func(_ string, args []string) (int, string) {
			if len(args) >= 4 && args[0] == "-c" && args[2] == "worktree" && args[3] == "add" {
				_ = os.MkdirAll(target, 0o755)
				_ = os.MkdirAll(adminDir, 0o755)
				_ = os.WriteFile(filepath.Join(target, ".git"), []byte("gitdir: "+filepath.ToSlash(adminDir)+"\n"), 0o644)
				_ = os.WriteFile(filepath.Join(adminDir, "gitdir"), []byte(filepath.ToSlash(filepath.Join(target, ".git"))+"\n"), 0o644)
				_ = os.WriteFile(filepath.Join(adminDir, "locked"), []byte("initializing\n"), 0o644)
				cancel()
				return ReapTimeoutExitCode, "context canceled"
			}
			if len(args) >= 2 && args[0] == "worktree" && args[1] == "prune" {
				pruned = true
				return ReapTimeoutExitCode, "spent ctx"
			}
			return ReapTimeoutExitCode, "spent ctx"
		}

		owner := OwnerStamp{PID: os.Getpid(), LeaseID: "test-cancel", CreatedAt: time.Now().UTC()}
		res := prepareOwnedLockedWithOptions(ctx, root, "cmd", "rollbackcancel1", "abc123def456", wtRoot, git, defaultIsolationBackend, owner, true, PrepareOptions{})
		if res.OK {
			t.Fatalf("expected cancelled prepare to fail, got %+v", res)
		}
		if _, err := os.Stat(target); !os.IsNotExist(err) {
			t.Fatalf("expected partial target dir %s to be removed, err=%v", target, err)
		}
		if _, err := os.Stat(filepath.Join(adminDir, "locked")); !os.IsNotExist(err) {
			t.Fatalf("expected initializing lock to be removed, err=%v", err)
		}
		_ = pruned
	})
}
