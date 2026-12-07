package workerworktree

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPruneDisambiguationCacheEnforcesTTLAndCap(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	dir := t.TempDir()
	now := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)

	lockDir := filepath.Join(dir, "abc.lock")
	if err := os.MkdirAll(lockDir, 0o700); err != nil {
		t.Fatal(err)
	}
	expiredName := "expired.json"
	if err := os.WriteFile(filepath.Join(dir, expiredName), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	expiredTime := now.Add(-15 * 24 * time.Hour)
	if err := os.Chtimes(filepath.Join(dir, expiredName), expiredTime, expiredTime); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < 6; i++ {
		name := fmt.Sprintf("entry-%02d.json", i)
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(`{}`), 0o644); err != nil {
			t.Fatal(err)
		}
		ts := now.Add(-time.Duration(6-i) * time.Hour)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}

	removed := pruneDisambiguationCache(dir, "entry-05.json", now, disambiguationCacheTTL, 3)
	if removed != 4 {
		t.Fatalf("removed=%d, want 4 (1 expired + 3 over cap)", removed)
	}
	if _, err := os.Stat(lockDir); err != nil {
		t.Fatalf("lock directory should never be touched: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, expiredName)); !os.IsNotExist(err) {
		t.Fatalf("expired entry should be removed")
	}
	for _, gone := range []string{"entry-00.json", "entry-01.json", "entry-02.json"} {
		if _, err := os.Stat(filepath.Join(dir, gone)); !os.IsNotExist(err) {
			t.Fatalf("oldest over-cap entry %s should be removed", gone)
		}
	}
	for _, kept := range []string{"entry-03.json", "entry-04.json", "entry-05.json"} {
		if _, err := os.Stat(filepath.Join(dir, kept)); err != nil {
			t.Fatalf("newest entry %s should be kept: %v", kept, err)
		}
	}
}
