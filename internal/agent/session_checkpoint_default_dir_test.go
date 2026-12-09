package agent

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSessionCheckpointDefaultDirRoundTrip(t *testing.T) {
	root := t.TempDir()
	t.Setenv("FAK_LEDGER_ROOT", root)

	cp := SessionCheckpoint{
		SessionID: "sess-default-dir",
		Task:      "task",
		Model:     "test-model",
	}
	if err := SaveSessionCheckpoint("", cp); err != nil {
		t.Fatalf("SaveSessionCheckpoint with empty dir failed: %v", err)
	}

	want := filepath.Join(root, ".fak", "sessions", "sess-default-dir.json")
	if _, err := os.Stat(want); err != nil {
		t.Fatalf("expected checkpoint at %s: %v", want, err)
	}

	loaded, err := LoadSessionCheckpoint("sess-default-dir", "")
	if err != nil {
		t.Fatalf("LoadSessionCheckpoint with empty defaultDir failed: %v", err)
	}
	if loaded.SessionID != cp.SessionID {
		t.Errorf("got SessionID %q, want %q", loaded.SessionID, cp.SessionID)
	}
	if loaded.Task != cp.Task {
		t.Errorf("got Task %q, want %q", loaded.Task, cp.Task)
	}
}

func TestSessionCheckpointDefaultDirFailsClosed(t *testing.T) {
	t.Setenv("FAK_LEDGER_ROOT", "")
	t.Setenv("FAK_WORKSPACE_ROOT", "")

	cwd := t.TempDir()
	oldWd, err := os.Getwd()
	if err != nil {
		t.Fatalf("Getwd: %v", err)
	}
	if err := os.Chdir(cwd); err != nil {
		t.Fatalf("Chdir: %v", err)
	}
	defer func() { _ = os.Chdir(oldWd) }()

	cp := SessionCheckpoint{SessionID: "sess-fail-closed", Task: "task"}
	if err := SaveSessionCheckpoint("", cp); err == nil {
		t.Fatal("SaveSessionCheckpoint with empty dir should fail closed")
	}
	if _, err := os.Stat(filepath.Join(cwd, ".fak")); !os.IsNotExist(err) {
		t.Errorf("expected no .fak in cwd, stat err = %v", err)
	}

	if _, err := LoadSessionCheckpoint("sess-fail-closed", ""); err == nil {
		t.Fatal("LoadSessionCheckpoint with empty defaultDir should fail closed")
	}
	if _, err := os.Stat(filepath.Join(cwd, ".fak")); !os.IsNotExist(err) {
		t.Errorf("expected no .fak in cwd, stat err = %v", err)
	}
}
