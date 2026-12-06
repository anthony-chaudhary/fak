package sessionjournal

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestIncrementalFolderCacheDeltaAndCompaction(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")

	writeEvent := func(f *os.File, ev Event) {
		t.Helper()
		b, err := json.Marshal(ev)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		if _, err := f.Write(append(b, '\n')); err != nil {
			t.Fatalf("write: %v", err)
		}
	}

	t0 := time.Date(2026, 12, 6, 10, 0, 0, 0, time.UTC)
	ev1 := Event{Schema: Schema, Kind: KindOpen, ID: "s1", PID: 101, TS: t0.Format(time.RFC3339Nano), Agent: "claude"}
	ev2 := Event{Schema: Schema, Kind: KindOpen, ID: "s2", PID: 102, TS: t0.Add(time.Minute).Format(time.RFC3339Nano), Agent: "codex"}
	ev3 := Event{Schema: Schema, Kind: KindClose, ID: "s1", PID: 101, TS: t0.Add(2 * time.Minute).Format(time.RFC3339Nano), Reason: "done"}

	fh, err := os.Create(path)
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	writeEvent(fh, ev1)
	writeEvent(fh, ev2)
	fh.Close()

	folder := NewIncrementalFolder(path)

	t.Run("initial_full_read_matches_fold_events", func(t *testing.T) {
		got, err := folder.Load()
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		want := FoldEvents(LoadFile(path))
		if len(got) != len(want) || len(got) != 2 {
			t.Fatalf("got %d sessions, want %d", len(got), len(want))
		}
		st := folder.Stats()
		if st.FullReads != 1 || st.DeltaReads != 0 || st.CacheHits != 0 {
			t.Fatalf("unexpected stats after initial load: %+v", st)
		}
	})

	t.Run("unchanged_file_hits_cache_with_zero_bytes_read", func(t *testing.T) {
		before := folder.Stats()
		got, err := folder.Load()
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		if len(got) != 2 {
			t.Fatalf("got %d sessions, want 2", len(got))
		}
		after := folder.Stats()
		if after.CacheHits != before.CacheHits+1 {
			t.Fatalf("CacheHits = %d, want %d", after.CacheHits, before.CacheHits+1)
		}
		if after.BytesRead != before.BytesRead {
			t.Fatalf("BytesRead grew on unchanged file: %d -> %d", before.BytesRead, after.BytesRead)
		}
	})

	t.Run("append_uses_delta_read_only", func(t *testing.T) {
		before := folder.Stats()
		af, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			t.Fatalf("open append: %v", err)
		}
		writeEvent(af, ev3)
		af.Close()

		got, err := folder.Load()
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		after := folder.Stats()
		if after.FullReads != before.FullReads {
			t.Fatalf("FullReads grew on append: %d -> %d", before.FullReads, after.FullReads)
		}
		if after.DeltaReads != before.DeltaReads+1 {
			t.Fatalf("DeltaReads = %d, want %d", after.DeltaReads, before.DeltaReads+1)
		}
		var s1Closed bool
		for _, s := range got {
			if s.ID == "s1" {
				s1Closed = s.Closed
			}
		}
		if !s1Closed {
			t.Fatalf("expected s1 to be closed after delta event")
		}
	})

	t.Run("compaction_triggers_full_reload", func(t *testing.T) {
		before := folder.Stats()
		cf, err := os.Create(path)
		if err != nil {
			t.Fatalf("recreate: %v", err)
		}
		writeEvent(cf, ev2)
		cf.Close()

		got, err := folder.Load()
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		if len(got) != 1 || got[0].ID != "s2" {
			t.Fatalf("got %+v, want single session s2", got)
		}
		after := folder.Stats()
		if after.FullReads != before.FullReads+1 {
			t.Fatalf("FullReads = %d, want %d", after.FullReads, before.FullReads+1)
		}
	})
}
