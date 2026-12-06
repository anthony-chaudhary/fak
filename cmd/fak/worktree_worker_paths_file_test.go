package main

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// fak-test:runtime fast est=2s lane=default
func TestWorktreeWorkerLandPathsFileValidation(t *testing.T) {
	t.Run("missing_file", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		res, code := runWorktreeWorkerLand(&stdout, &stderr, []string{
			"--worktree", t.TempDir(),
			"--paths-file", filepath.Join(t.TempDir(), "does-not-exist.json"),
		})
		if code != 2 || res.OK || res.Code != "LAND_PATHS_FILE_INVALID" {
			t.Fatalf("got res=%+v code=%d, want code=2 LAND_PATHS_FILE_INVALID", res, code)
		}
	})

	t.Run("invalid_json", func(t *testing.T) {
		bad := filepath.Join(t.TempDir(), "bad.json")
		if err := os.WriteFile(bad, []byte(`{"not":"an-array"}`), 0o600); err != nil {
			t.Fatalf("write bad json: %v", err)
		}
		var stdout, stderr bytes.Buffer
		res, code := runWorktreeWorkerLand(&stdout, &stderr, []string{
			"--worktree", t.TempDir(),
			"--paths-file", bad,
		})
		if code != 2 || res.OK || res.Code != "LAND_PATHS_FILE_INVALID" {
			t.Fatalf("got res=%+v code=%d, want code=2 LAND_PATHS_FILE_INVALID", res, code)
		}
	})

	t.Run("valid_json_array", func(t *testing.T) {
		good := filepath.Join(t.TempDir(), "paths.json")
		want := []string{"a/b.go", "c/d.go"}
		raw, err := json.Marshal(want)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		if err := os.WriteFile(good, raw, 0o600); err != nil {
			t.Fatalf("write paths json: %v", err)
		}
		got, err := loadWorktreeWorkerPathsFile(good)
		if err != nil {
			t.Fatalf("loadWorktreeWorkerPathsFile: %v", err)
		}
		if len(got) != len(want) || got[0] != want[0] || got[1] != want[1] {
			t.Fatalf("got=%v want=%v", got, want)
		}
	})
}

// fak-test:runtime fast est=5s lane=default
func TestWorktreeWorkerLandPathsFileScopesCommit(t *testing.T) {
	root := t.TempDir()
	runGit := func(dir string, args ...string) string {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v in %s failed: %v\n%s", args, dir, err, string(out))
		}
		return strings.TrimSpace(string(out))
	}
	runGit(root, "init", "-b", "main")
	runGit(root, "config", "user.name", "Test")
	runGit(root, "config", "user.email", "test@example.com")
	if err := os.WriteFile(filepath.Join(root, "keep.txt"), []byte("v1\n"), 0o644); err != nil {
		t.Fatalf("write keep.txt: %v", err)
	}
	if err := os.WriteFile(filepath.Join(root, "skip.txt"), []byte("v1\n"), 0o644); err != nil {
		t.Fatalf("write skip.txt: %v", err)
	}
	runGit(root, "add", "keep.txt", "skip.txt")
	runGit(root, "commit", "-s", "-m", "chore: seed")
	baseSHA := runGit(root, "rev-parse", "HEAD")

	wt := filepath.Join(t.TempDir(), "wt")
	runGit(root, "worktree", "add", "--detach", wt, baseSHA)
	t.Cleanup(func() { _ = exec.Command("git", "-C", root, "worktree", "remove", "--force", wt).Run() })

	if err := os.WriteFile(filepath.Join(wt, "keep.txt"), []byte("v2\n"), 0o644); err != nil {
		t.Fatalf("update keep.txt: %v", err)
	}
	if err := os.WriteFile(filepath.Join(wt, "skip.txt"), []byte("v2\n"), 0o644); err != nil {
		t.Fatalf("update skip.txt: %v", err)
	}

	msgFile := filepath.Join(t.TempDir(), "msg.txt")
	if err := os.WriteFile(msgFile, []byte("chore: land keep only\n"), 0o600); err != nil {
		t.Fatalf("write msgFile: %v", err)
	}
	pathsFile := filepath.Join(t.TempDir(), "paths.json")
	if err := os.WriteFile(pathsFile, []byte(`["keep.txt"]`), 0o600); err != nil {
		t.Fatalf("write pathsFile: %v", err)
	}

	var stdout, stderr bytes.Buffer
	res, code := runWorktreeWorkerLand(&stdout, &stderr, []string{
		"--root", root,
		"--worktree", wt,
		"--base-sha", baseSHA,
		"--msg-file", msgFile,
		"--verify", "off",
		"--paths-file", pathsFile,
	})
	if code != 0 || !res.OK {
		t.Fatalf("land failed: code=%d res=%+v stdout=%q stderr=%q", code, res, stdout.String(), stderr.String())
	}
	changed := runGit(root, "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD")
	if changed != "keep.txt" {
		t.Fatalf("landed files = %q, want %q", changed, "keep.txt")
	}
}
