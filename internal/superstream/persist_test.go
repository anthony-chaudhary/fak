package superstream

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestStreamStateFilePath(t *testing.T) {
	got := StreamStateFilePath("/repo", "stream-1")
	want := filepath.Join("/repo", ".fak", "streams", "stream-1.json")
	if got != want {
		t.Fatalf("StreamStateFilePath = %q, want %q", got, want)
	}
}

func TestSaveLoadStreamStateRoundTrip(t *testing.T) {
	repo := t.TempDir()
	spec := StreamSpec{
		ID:     "stream-rt",
		Intent: "roundtrip",
		Queue: []WorkItem{
			{ID: "t1", Lane: "docs"},
			{ID: "t2", Lane: "gateway"},
		},
	}
	state := NewStreamState(spec.NormalizedSpec())
	state.Queue[0].Status = ItemCompleted
	state.Queue[0].CommitSHA = "sha1"
	state.ActiveIndex = 1

	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	if err := SaveStreamState(repo, state, now); err != nil {
		t.Fatalf("SaveStreamState: %v", err)
	}

	got, found := LoadStreamState(repo, spec)
	if !found {
		t.Fatal("LoadStreamState found = false, want true")
	}
	if got.CompletedCount != 1 || got.ActiveIndex != 1 {
		t.Fatalf("got CompletedCount=%d ActiveIndex=%d, want 1, 1", got.CompletedCount, got.ActiveIndex)
	}

	// Verify no temp files remain in destination directory.
	entries, err := os.ReadDir(filepath.Dir(StreamStateFilePath(repo, spec.ID)))
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp-") {
			t.Fatalf("temp file survived atomic write: %s", e.Name())
		}
	}
}

func TestLoadStreamStateFailOpen(t *testing.T) {
	spec := StreamSpec{
		ID:     "stream-fo",
		Intent: "fail-open",
		Queue:  []WorkItem{{ID: "t1", Lane: "docs"}},
	}

	t.Run("absent", func(t *testing.T) {
		repo := t.TempDir()
		got, found := LoadStreamState(repo, spec)
		if found {
			t.Fatal("found = true, want false")
		}
		if got.StreamID != spec.ID || len(got.Queue) != 1 || got.CompletedCount != 0 {
			t.Fatalf("unexpected fresh state: %+v", got)
		}
	})

	t.Run("corrupt json", func(t *testing.T) {
		repo := t.TempDir()
		p := StreamStateFilePath(repo, spec.ID)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("{corrupt"), 0o644); err != nil {
			t.Fatal(err)
		}
		got, found := LoadStreamState(repo, spec)
		if found {
			t.Fatal("found = true for corrupt json, want false")
		}
		if got.StreamID != spec.ID || len(got.Queue) != 1 {
			t.Fatalf("expected recomputed fresh state, got %+v", got)
		}
	})

	t.Run("mismatched id", func(t *testing.T) {
		repo := t.TempDir()
		other := NewStreamState(StreamSpec{ID: "other-stream", Queue: []WorkItem{{ID: "x", Lane: "docs"}}}.NormalizedSpec())
		if err := SaveStreamState(repo, other, time.Now()); err != nil {
			t.Fatal(err)
		}
		// Copy other-stream's file to stream-fo's path.
		raw, err := os.ReadFile(StreamStateFilePath(repo, "other-stream"))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(StreamStateFilePath(repo, spec.ID), raw, 0o644); err != nil {
			t.Fatal(err)
		}
		got, found := LoadStreamState(repo, spec)
		if found {
			t.Fatal("found = true for mismatched id, want false")
		}
		if got.StreamID != spec.ID {
			t.Fatalf("expected recomputed state for %s, got %s", spec.ID, got.StreamID)
		}
	})
}

func TestSweepStreamsWorstFirstRanking(t *testing.T) {
	repo := t.TempDir()
	specsDir := filepath.Join(repo, "specs")
	if err := os.MkdirAll(specsDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// 1. Corrupt spec -> error (rank -1)
	if err := os.WriteFile(filepath.Join(specsDir, "a-corrupt.json"), []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}

	// 2. Fresh spec -> in-flight (rank 2)
	freshSpec := StreamSpec{
		ID:     "b-fresh",
		Intent: "fresh",
		Queue:  []WorkItem{{ID: "t1", Lane: "docs"}},
	}
	writeSpecFile(t, specsDir, "b-fresh.json", freshSpec)

	// 3. Drained spec -> done (rank 3)
	drainedSpec := StreamSpec{
		ID:     "c-drained",
		Intent: "drained",
		Queue:  []WorkItem{{ID: "t1", Lane: "docs"}},
	}
	writeSpecFile(t, specsDir, "c-drained.json", drainedSpec)
	drainedState := NewStreamState(drainedSpec.NormalizedSpec())
	drainedState.Queue[0].Status = ItemCompleted
	drainedState.CompletedCount = 1
	drainedState.ActiveIndex = 1
	drainedState.Closed = true
	if err := SaveStreamState(repo, drainedState, time.Now()); err != nil {
		t.Fatal(err)
	}

	summaries, err := SweepStreams(specsDir, repo)
	if err != nil {
		t.Fatalf("SweepStreams: %v", err)
	}
	if len(summaries) != 3 {
		t.Fatalf("len(summaries) = %d, want 3", len(summaries))
	}

	want := []struct {
		id     string
		status StreamHealthStatus
		rank   int
	}{
		{"a-corrupt", StreamStatusError, -1},
		{"b-fresh", StreamStatusInFlight, 2},
		{"c-drained", StreamStatusDone, 3},
	}
	for i, w := range want {
		if summaries[i].StreamID != w.id || summaries[i].Status != w.status || summaries[i].Rank != w.rank {
			t.Fatalf("row %d = (%s, %s, %d), want (%s, %s, %d)",
				i, summaries[i].StreamID, summaries[i].Status, summaries[i].Rank, w.id, w.status, w.rank)
		}
	}
}
