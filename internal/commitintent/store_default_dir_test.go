package commitintent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/runtimestate"
)

func TestDefaultQueueDirUsesRuntimeStateWhenRepoRootEmpty(t *testing.T) {
	root := t.TempDir()
	t.Setenv(runtimestate.LedgerRootEnv, root)
	t.Setenv(runtimestate.WorkspaceRootEnv, "")

	got := DefaultQueueDir("")
	want := filepath.Join(root, ".fak", StoreDirName)
	if got != want {
		t.Fatalf("DefaultQueueDir(\"\") = %q, want %q", got, want)
	}
}

func TestDefaultQueueDirFailsClosedWithoutRuntimeRoot(t *testing.T) {
	cwd := t.TempDir()
	origWD, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	if err := os.Chdir(cwd); err != nil {
		t.Fatalf("chdir: %v", err)
	}
	t.Cleanup(func() { _ = os.Chdir(origWD) })

	t.Setenv(runtimestate.LedgerRootEnv, "")
	t.Setenv(runtimestate.WorkspaceRootEnv, "")

	if got := DefaultQueueDir(""); got != "" {
		t.Fatalf("DefaultQueueDir(\"\") = %q, want empty", got)
	}
	if _, err := os.Stat(filepath.Join(cwd, ".fak")); !os.IsNotExist(err) {
		t.Fatalf("unexpected .fak created in cwd: err=%v", err)
	}
}

func TestStoreEmptyDirFailsClosedWithoutCwdWrite(t *testing.T) {
	cwd := t.TempDir()
	origWD, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	if err := os.Chdir(cwd); err != nil {
		t.Fatalf("chdir: %v", err)
	}
	t.Cleanup(func() { _ = os.Chdir(origWD) })

	t.Setenv(runtimestate.LedgerRootEnv, "")
	t.Setenv(runtimestate.WorkspaceRootEnv, "")

	var s Store
	if _, err := s.Load(); err == nil || !strings.Contains(err.Error(), "queue directory is required") {
		t.Fatalf("Load() err = %v, want queue directory is required", err)
	}
	if _, _, err := s.Submit(Intent{}); err == nil || !strings.Contains(err.Error(), "queue directory is required") {
		t.Fatalf("Submit() err = %v, want queue directory is required", err)
	}
	if _, err := os.Stat(filepath.Join(cwd, ".fak")); !os.IsNotExist(err) {
		t.Fatalf("unexpected .fak created in cwd: err=%v", err)
	}
}
