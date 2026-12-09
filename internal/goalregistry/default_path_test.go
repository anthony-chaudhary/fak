package goalregistry

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/runtimestate"
)

func TestDefaultPathFallbackUsesRuntimeState(t *testing.T) {
	t.Setenv("FAK_GOAL_REGISTRY", "")
	rtRoot := t.TempDir()
	t.Setenv(runtimestate.LedgerRootEnv, rtRoot)
	t.Setenv(runtimestate.WorkspaceRootEnv, "")
	t.Chdir(t.TempDir())
	origHome := userHomeDir
	userHomeDir = func() (string, error) { return "", errors.New("no home") }
	t.Cleanup(func() { userHomeDir = origHome })

	got := DefaultPath()
	want := filepath.Join(rtRoot, ".fak", "goals.json")
	if filepath.Clean(got) != filepath.Clean(want) {
		t.Fatalf("DefaultPath() = %q, want %q", got, want)
	}
}

func TestDefaultPathFallbackFailsClosedWithoutRuntimeRoot(t *testing.T) {
	t.Setenv("FAK_GOAL_REGISTRY", "")
	t.Setenv(runtimestate.LedgerRootEnv, "")
	t.Setenv(runtimestate.WorkspaceRootEnv, "")
	origHome := userHomeDir
	userHomeDir = func() (string, error) { return "", errors.New("no home") }
	t.Cleanup(func() { userHomeDir = origHome })

	t.Chdir(t.TempDir())

	if got := DefaultPath(); got != "" {
		t.Fatalf("DefaultPath() = %q, want empty string", got)
	}
}

func TestStoreEmptyPathFailsClosedWithoutCwdWrite(t *testing.T) {
	origWD, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	tmpWD := t.TempDir()
	if err := os.Chdir(tmpWD); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(origWD) })

	s := Store{Path: ""}
	if _, err := s.Load(); err == nil {
		t.Fatal("Load() with empty Path succeeded, want error")
	}
	if _, err := s.Create("t", "", Provenance{Actor: "a", Authority: "op"}, nil); err == nil {
		t.Fatal("Create() with empty Path succeeded, want error")
	}
	entries, err := os.ReadDir(tmpWD)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("unexpected cwd entries created: %v", entries)
	}
}
