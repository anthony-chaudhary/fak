package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// fak-test:runtime fast est=5s lane=default
func TestWorktreeWorkerLandDocsFastLane(t *testing.T) {
	setupRepo := func(t *testing.T, rel, initial, updated string) (string, string, string, string) {
		t.Helper()
		root := t.TempDir()
		runGit := func(dir string, args ...string) string {
			t.Helper()
			cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
			out, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("git %v in %s: %v\n%s", args, dir, err, string(out))
			}
			return strings.TrimSpace(string(out))
		}
		runGit(root, "init", "-b", "main")
		runGit(root, "config", "user.name", "Test")
		runGit(root, "config", "user.email", "test@example.com")
		full := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(initial), 0o644); err != nil {
			t.Fatal(err)
		}
		runGit(root, "add", rel)
		runGit(root, "commit", "-s", "-m", "chore: seed")
		baseSHA := runGit(root, "rev-parse", "HEAD")

		wt := filepath.Join(t.TempDir(), "wt")
		runGit(root, "worktree", "add", "--detach", wt, baseSHA)
		t.Cleanup(func() { _ = exec.Command("git", "-C", root, "worktree", "remove", "--force", wt).Run() })

		wtFile := filepath.Join(wt, filepath.FromSlash(rel))
		if err := os.WriteFile(wtFile, []byte(updated), 0o644); err != nil {
			t.Fatal(err)
		}
		msgFile := filepath.Join(t.TempDir(), "msg.txt")
		if err := os.WriteFile(msgFile, []byte("docs: update "+rel+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		return root, wt, baseSHA, msgFile
	}

	orig := worktreeWorkerLandGoBuildVerify
	t.Cleanup(func() { worktreeWorkerLandGoBuildVerify = orig })

	t.Run("docs_default_verify_skips_go_build", func(t *testing.T) {
		root, wt, baseSHA, msgFile := setupRepo(t, "docs/foo.md", "# v1\n", "# v2\n")
		calls := 0
		worktreeWorkerLandGoBuildVerify = func(string) (bool, string) {
			calls++
			return true, ""
		}
		var stdout, stderr bytes.Buffer
		res, code := runWorktreeWorkerLand(&stdout, &stderr, []string{
			"--root", root,
			"--worktree", wt,
			"--base-sha", baseSHA,
			"--msg-file", msgFile,
			"--paths", "docs/foo.md",
		})
		if code != 0 || !res.OK || !res.Committed {
			t.Fatalf("land failed: code=%d res=%+v stderr=%q", code, res, stderr.String())
		}
		if calls != 0 {
			t.Fatalf("docs-only default verify ran go build %d times, want 0", calls)
		}
	})

	t.Run("docs_explicit_verify_go_build_runs", func(t *testing.T) {
		root, wt, baseSHA, msgFile := setupRepo(t, "docs/foo.md", "# v1\n", "# v2\n")
		calls := 0
		worktreeWorkerLandGoBuildVerify = func(string) (bool, string) {
			calls++
			return true, ""
		}
		var stdout, stderr bytes.Buffer
		res, code := runWorktreeWorkerLand(&stdout, &stderr, []string{
			"--root", root,
			"--worktree", wt,
			"--base-sha", baseSHA,
			"--msg-file", msgFile,
			"--verify", "go-build",
			"--paths", "docs/foo.md",
		})
		if code != 0 || !res.OK || !res.Committed {
			t.Fatalf("land failed: code=%d res=%+v stderr=%q", code, res, stderr.String())
		}
		if calls != 1 {
			t.Fatalf("explicit --verify go-build ran %d times, want 1", calls)
		}
	})

	t.Run("go_file_default_verify_runs_go_build", func(t *testing.T) {
		root, wt, baseSHA, msgFile := setupRepo(t, "pkg/x/x.go", "package x\n", "package x\nvar V = 1\n")
		calls := 0
		worktreeWorkerLandGoBuildVerify = func(string) (bool, string) {
			calls++
			return true, ""
		}
		var stdout, stderr bytes.Buffer
		res, code := runWorktreeWorkerLand(&stdout, &stderr, []string{
			"--root", root,
			"--worktree", wt,
			"--base-sha", baseSHA,
			"--msg-file", msgFile,
			"--paths", "pkg/x/x.go",
		})
		if code != 0 || !res.OK || !res.Committed {
			t.Fatalf("land failed: code=%d res=%+v stderr=%q", code, res, stderr.String())
		}
		if calls != 1 {
			t.Fatalf(".go default verify ran %d times, want 1", calls)
		}
	})

	t.Run("go_mod_default_verify_runs_go_build", func(t *testing.T) {
		root, wt, baseSHA, msgFile := setupRepo(t, "go.mod", "module example.test/m\n\ngo 1.26\n", "module example.test/m\n\ngo 1.26.0\n")
		calls := 0
		worktreeWorkerLandGoBuildVerify = func(string) (bool, string) {
			calls++
			return true, ""
		}
		var stdout, stderr bytes.Buffer
		res, code := runWorktreeWorkerLand(&stdout, &stderr, []string{
			"--root", root,
			"--worktree", wt,
			"--base-sha", baseSHA,
			"--msg-file", msgFile,
			"--paths", "go.mod",
		})
		if code != 0 || !res.OK || !res.Committed {
			t.Fatalf("land failed: code=%d res=%+v stderr=%q", code, res, stderr.String())
		}
		if calls != 1 {
			t.Fatalf("go.mod default verify ran %d times, want 1", calls)
		}
	})
}
