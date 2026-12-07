package committedbuildwitness

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestRecordPrunesExpiredAndExcessWitnesses(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	repo := t.TempDir()
	runGit(t, repo, "init")
	base := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)

	dir := filepath.Dir(witnessPath(repo, "head-000"))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	stalePath := filepath.Join(dir, "stale-head.json")
	if err := os.WriteFile(stalePath, []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	staleTime := base.Add(-48 * time.Hour)
	if err := os.Chtimes(stalePath, staleTime, staleTime); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 69; i++ {
		p := filepath.Join(dir, fmt.Sprintf("head-%03d.json", i))
		if err := os.WriteFile(p, []byte(`{}`), 0o644); err != nil {
			t.Fatal(err)
		}
		ts := base.Add(time.Duration(i) * time.Second)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}

	Record(repo, "head-069", "ci-preflight", base.Add(69*time.Second))

	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != maxWitnessFiles {
		t.Fatalf("witness file count = %d, want %d", len(entries), maxWitnessFiles)
	}
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Fatalf("stale witness should have been pruned")
	}
	if _, err := os.Stat(filepath.Join(dir, "head-000.json")); !os.IsNotExist(err) {
		t.Fatalf("oldest over-cap witness should have been pruned")
	}
	if !Fresh(repo, "head-069", base.Add(75*time.Second)) {
		t.Fatalf("newest witness should remain fresh")
	}
}
