package runtimestate

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestWriterRootRefusesCwdFallbackWithoutGoMod(t *testing.T) {
	t.Setenv(LedgerRootEnv, "")
	t.Setenv(WorkspaceRootEnv, "")
	dir := t.TempDir()
	t.Chdir(dir)

	if _, err := WriterRoot(); !errors.Is(err, ErrUnresolved) {
		t.Fatalf("WriterRoot in go.mod-less cwd: got err=%v, want ErrUnresolved", err)
	}
	if _, err := Join(".fak/nightrun/probe.jsonl"); !errors.Is(err, ErrUnresolved) {
		t.Fatalf("Join in go.mod-less cwd: got err=%v, want ErrUnresolved", err)
	}
	if _, err := os.Stat(filepath.Join(dir, ".fak")); !os.IsNotExist(err) {
		t.Fatalf("writer created runtime state inside cwd: err=%v", err)
	}
}

func TestWriterRootExplicitOverrideWins(t *testing.T) {
	override := t.TempDir()
	t.Setenv(LedgerRootEnv, override)
	t.Setenv(WorkspaceRootEnv, "")
	t.Chdir(t.TempDir())

	got, err := WriterRoot()
	if err != nil {
		t.Fatalf("WriterRoot with explicit override: %v", err)
	}
	if filepath.Clean(got) != filepath.Clean(override) {
		t.Fatalf("override ignored: got %q want %q", got, override)
	}
}

func TestPrimaryCheckoutMapsLinkedWorktree(t *testing.T) {
	primary := t.TempDir()
	if err := os.MkdirAll(filepath.Join(primary, ".git", "worktrees", "wt"), 0o755); err != nil {
		t.Fatal(err)
	}
	linked := t.TempDir()
	gitDir := filepath.Join(primary, ".git", "worktrees", "wt")
	if err := os.WriteFile(filepath.Join(linked, ".git"), []byte("gitdir: "+gitDir+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(gitDir, "commondir"), []byte("../..\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := PrimaryCheckout(linked); filepath.Clean(got) != filepath.Clean(primary) {
		t.Fatalf("linked worktree not mapped to primary: got %q want %q", got, primary)
	}
}
