package agent

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestUnrealStoreRecoversIncompleteJSONLTailBeforeAppend(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "session.jsonl")

	store, lines, err := OpenUnrealSessionStore(path)
	if err != nil {
		t.Fatalf("open new store: %v", err)
	}
	if len(lines) != 0 {
		t.Fatalf("expected 0 initial lines, got %d", len(lines))
	}

	if err := store.AppendLine(map[string]any{"seq": 1, "kind": "turn"}); err != nil {
		t.Fatalf("append line 1: %v", err)
	}

	// Simulate crash leaving a torn tail without trailing newline.
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		t.Fatalf("open for torn write: %v", err)
	}
	if _, err := f.WriteString(`{"seq":2,"kind":"torn`); err != nil {
		_ = f.Close()
		t.Fatalf("write torn tail: %v", err)
	}
	_ = f.Close()

	reopened, lines, err := OpenUnrealSessionStore(path)
	if err != nil {
		t.Fatalf("reopen after torn tail: %v", err)
	}
	if len(lines) != 1 {
		t.Fatalf("expected 1 recovered line, got %d", len(lines))
	}

	if err := reopened.AppendLine(map[string]any{"seq": 2, "kind": "recovered"}); err != nil {
		t.Fatalf("append after recovery: %v", err)
	}

	_, finalLines, err := OpenUnrealSessionStore(path)
	if err != nil {
		t.Fatalf("final reopen: %v", err)
	}
	if len(finalLines) != 2 {
		t.Fatalf("expected 2 lines after recovery append, got %d", len(finalLines))
	}
}

func TestUnrealStoreFailsClosedOnCorruptCompleteLine(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "corrupt.jsonl")
	if err := os.WriteFile(path, []byte("{not-json}\n"), 0o600); err != nil {
		t.Fatalf("write corrupt file: %v", err)
	}
	if _, _, err := OpenUnrealSessionStore(path); !errors.Is(err, ErrCorruptSessionLine) {
		t.Fatalf("expected ErrCorruptSessionLine, got %v", err)
	}
}
