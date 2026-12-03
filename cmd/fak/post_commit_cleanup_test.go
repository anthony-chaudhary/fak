package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func initPostCommitCleanupTestRepo(t *testing.T) string {
	t.Helper()
	repo := t.TempDir()
	for _, args := range [][]string{
		{"init"},
		{"config", "user.email", "test@example.com"},
		{"config", "user.name", "Test User"},
	} {
		cmd := exec.Command("git", append([]string{"-C", repo}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	if err := os.WriteFile(filepath.Join(repo, ".gitignore"), []byte("*.exe\n.fak/\n"), 0o644); err != nil {
		t.Fatalf("write .gitignore: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(repo, "cmd", "stray"), 0o755); err != nil {
		t.Fatalf("mkdir cmd/stray: %v", err)
	}
	for _, args := range [][]string{
		{"add", ".gitignore"},
		{"commit", "-m", "init"},
	} {
		cmd := exec.Command("git", append([]string{"-C", repo}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	return repo
}

func TestPostCommitAutoCleanupCleansBinsAndThrottles(t *testing.T) {
	oldTD := postCommitTreeDoctorFn
	postCommitTreeDoctorFn = func(context.Context, string) ([]string, error) {
		return nil, nil
	}
	t.Cleanup(func() { postCommitTreeDoctorFn = oldTD })

	repo := initPostCommitCleanupTestRepo(t)
	stray := filepath.Join(repo, "stray.exe")
	if err := os.WriteFile(stray, []byte("MZ"), 0o755); err != nil {
		t.Fatalf("write stray.exe: %v", err)
	}

	var stderr bytes.Buffer
	postCommitAutoCleanup(context.Background(), repo, &stderr)

	if _, err := os.Stat(stray); !os.IsNotExist(err) {
		t.Fatalf("expected %s to be removed, err=%v", stray, err)
	}
	if !strings.Contains(stderr.String(), "auto-cleanup: clean_bins=1") {
		t.Fatalf("expected stderr summary, got %q", stderr.String())
	}

	raw, err := os.ReadFile(autoCleanupStatePath(repo))
	if err != nil {
		t.Fatalf("read state: %v", err)
	}
	var st autoCleanupState
	if err := json.Unmarshal(raw, &st); err != nil {
		t.Fatalf("unmarshal state: %v", err)
	}
	if st.CleanBinsRemoved != 1 {
		t.Fatalf("CleanBinsRemoved = %d, want 1", st.CleanBinsRemoved)
	}

	// Second immediate run should be throttled and leave stray2.exe untouched.
	stray2 := filepath.Join(repo, "stray.exe")
	if err := os.WriteFile(stray2, []byte("MZ"), 0o755); err != nil {
		t.Fatalf("write stray2: %v", err)
	}
	stderr.Reset()
	postCommitAutoCleanup(context.Background(), repo, &stderr)
	if _, err := os.Stat(stray2); err != nil {
		t.Fatalf("expected throttled run to preserve %s, err=%v", stray2, err)
	}
	if stderr.Len() != 0 {
		t.Fatalf("expected no stderr when throttled, got %q", stderr.String())
	}
}

func TestPostCommitAutoCleanupDisabledByEnv(t *testing.T) {
	oldTD := postCommitTreeDoctorFn
	postCommitTreeDoctorFn = func(context.Context, string) ([]string, error) {
		return nil, nil
	}
	t.Cleanup(func() { postCommitTreeDoctorFn = oldTD })

	for _, tc := range []struct {
		name string
		key  string
		val  string
	}{
		{name: "off", key: autoCleanupEnv, val: "off"},
		{name: "interval_zero", key: autoCleanupIntervalEnv, val: "0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(tc.key, tc.val)
			repo := initPostCommitCleanupTestRepo(t)
			stray := filepath.Join(repo, "stray.exe")
			if err := os.WriteFile(stray, []byte("MZ"), 0o755); err != nil {
				t.Fatalf("write stray.exe: %v", err)
			}
			var stderr bytes.Buffer
			postCommitAutoCleanup(context.Background(), repo, &stderr)
			if _, err := os.Stat(stray); err != nil {
				t.Fatalf("expected disabled cleanup to preserve %s, err=%v", stray, err)
			}
			if _, err := os.Stat(autoCleanupStatePath(repo)); !os.IsNotExist(err) {
				t.Fatalf("expected no state file when disabled, err=%v", err)
			}
		})
	}
}

func TestPostCommitAutoCleanupFailOpen(t *testing.T) {
	oldTD := postCommitTreeDoctorFn
	postCommitTreeDoctorFn = func(context.Context, string) ([]string, error) {
		return nil, errors.New("simulated treedoctor failure")
	}
	t.Cleanup(func() { postCommitTreeDoctorFn = oldTD })

	// Non-repo directory should no-op cleanly.
	var stderr bytes.Buffer
	postCommitAutoCleanup(context.Background(), t.TempDir(), &stderr)
	if stderr.Len() != 0 {
		t.Fatalf("expected no stderr for non-repo dir, got %q", stderr.String())
	}

	// Real repo with treedoctor error should still complete fail-open.
	repo := initPostCommitCleanupTestRepo(t)
	postCommitAutoCleanup(context.Background(), repo, &stderr)
	if _, err := os.Stat(autoCleanupStatePath(repo)); err != nil {
		t.Fatalf("expected state file even on treedoctor error: %v", err)
	}
}
