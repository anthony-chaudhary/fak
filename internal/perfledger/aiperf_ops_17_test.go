package perfledger

import (
	"os"
	"path/filepath"
	"testing"
)

func TestAIPerfOps17CompressedIndexAndDiskFallback(t *testing.T) {
	dir := t.TempDir()
	indexPath := filepath.Join(dir, "runs_index.json")
	runsDir := filepath.Join(dir, "runs")

	idx := NewRunsIndex(indexPath, runsDir)

	err := idx.Upsert(RunSummary{
		RunID:         "run-1",
		CreatedUnixMS: 1000,
		Model:         "qwen3.8",
		Status:        "Succeeded",
		RequestCount:  100,
		ThroughputTPS: 95.5,
	}, []byte(`{"detail":"payload-1","tokens":1024}`))
	if err != nil {
		t.Fatalf("Upsert run-1 failed: %v", err)
	}

	err = idx.Upsert(RunSummary{
		RunID:         "run-2",
		CreatedUnixMS: 2000,
		Model:         "qwen3.8",
		Status:        "Failed",
		RequestCount:  50,
		ErrorCount:    5,
	}, []byte(`{"detail":"payload-2","error":"timeout"}`))
	if err != nil {
		t.Fatalf("Upsert run-2 failed: %v", err)
	}

	got, err := idx.Query(RunFilter{Model: "qwen3.8"})
	if err != nil {
		t.Fatalf("Query failed: %v", err)
	}
	if len(got) != 2 || got[0].RunID != "run-2" || got[1].RunID != "run-1" {
		t.Fatalf("unexpected query order/results: %+v", got)
	}
	if idx.FallbackCount() != 0 {
		t.Fatalf("expected 0 fallbacks on healthy index, got %d", idx.FallbackCount())
	}

	payload, err := idx.LoadPayload("run-1")
	if err != nil {
		t.Fatalf("LoadPayload failed: %v", err)
	}
	if string(payload) != `{"detail":"payload-1","tokens":1024}` {
		t.Fatalf("unexpected payload: %s", payload)
	}

	// Corrupt the index file to exercise disk-scan fallback.
	if err := os.WriteFile(indexPath, []byte("{corrupt-json"), 0o644); err != nil {
		t.Fatalf("corrupt index write failed: %v", err)
	}

	gotFallback, err := idx.Query(RunFilter{Status: "Succeeded"})
	if err != nil {
		t.Fatalf("Query fallback failed: %v", err)
	}
	if len(gotFallback) != 1 || gotFallback[0].RunID != "run-1" {
		t.Fatalf("unexpected fallback results: %+v", gotFallback)
	}
	if idx.FallbackCount() != 1 {
		t.Fatalf("expected fallback count 1, got %d", idx.FallbackCount())
	}

	rebuilt, err := idx.RebuildFromDisk()
	if err != nil {
		t.Fatalf("RebuildFromDisk failed: %v", err)
	}
	if rebuilt != 2 {
		t.Fatalf("expected 2 rebuilt runs, got %d", rebuilt)
	}

	if _, err := idx.Query(RunFilter{Limit: 1}); err != nil {
		t.Fatalf("Query after rebuild failed: %v", err)
	}
	if idx.FallbackCount() != 1 {
		t.Fatalf("expected fallback count to remain 1 after rebuild, got %d", idx.FallbackCount())
	}
}
