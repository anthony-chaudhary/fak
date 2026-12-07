package allinone

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/boundedlog"
)

// fak-test:runtime fast est=100ms lane=default
func TestMemoryJournalBoundsEntriesAndRotatesFile(t *testing.T) {
	if DefaultMaxEntries != 4096 {
		t.Fatalf("DefaultMaxEntries = %d, want 4096", DefaultMaxEntries)
	}
	if defaultJournalMaxBytes != 16<<20 {
		t.Fatalf("defaultJournalMaxBytes = %d, want %d", defaultJournalMaxBytes, 16<<20)
	}

	path := filepath.Join(t.TempDir(), "memory.jsonl")
	j, err := newMemoryJournal(path)
	if err != nil {
		t.Fatalf("newMemoryJournal: %v", err)
	}
	t.Cleanup(func() { _ = j.Close() })

	const maxRetained = 16
	j.maxEntries = maxRetained
	j.maxBytes = 512

	payload := json.RawMessage(`{"blob":"0123456789abcdef0123456789abcdef"}`)
	const total = 48
	for i := 0; i < total; i++ {
		if err := j.Append(MemoryEntry{
			Timestamp: time.Unix(int64(1700000000+i), 0).UTC(),
			Type:      "tool_call",
			SessionID: fmt.Sprintf("sess-%03d", i),
			Data:      payload,
		}); err != nil {
			t.Fatalf("Append %d: %v", i, err)
		}
	}

	entries := j.Entries()
	if len(entries) != maxRetained {
		t.Fatalf("len(Entries) = %d, want maxRetained = %d", len(entries), maxRetained)
	}
	if entries[0].SessionID != "sess-032" || entries[15].SessionID != "sess-047" {
		t.Fatalf("unexpected retained window: first=%s last=%s", entries[0].SessionID, entries[15].SessionID)
	}

	rotInfo, err := os.Stat(boundedlog.RotatedPath(path))
	if err != nil {
		t.Fatalf("expected rotated segment at %s: %v", boundedlog.RotatedPath(path), err)
	}
	if rotInfo.Size() == 0 {
		t.Fatalf("expected non-empty rotated segment")
	}
	activeInfo, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat active journal: %v", err)
	}
	if activeInfo.Size() > 1024 {
		t.Fatalf("active journal size %d exceeds bounded rotation ceiling", activeInfo.Size())
	}
}
