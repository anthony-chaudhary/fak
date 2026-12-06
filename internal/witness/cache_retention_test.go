package witness

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// fak-test:runtime fast est=50ms
func TestVerdictCachePutBoundsEntriesAndBytes(t *testing.T) {
	dir := t.TempDir()
	base := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	c := NewVerdictCache(dir)
	c.maxEntries = 3
	c.maxBytes = 1024 * 1024
	c.now = func() time.Time { return base.Add(10 * time.Minute) }

	for i := 0; i < 5; i++ {
		key := fmt.Sprintf("key-%d", i)
		if !c.Put(CachedVerdict{Key: key, Verb: cacheVerbVerify, Verdict: "confirmed"}) {
			t.Fatalf("Put(%s) failed", key)
		}
		mt := base.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(c.path(key), mt, mt); err != nil {
			t.Fatalf("chtimes %s: %v", key, err)
		}
	}

	c.Prune(base.Add(10 * time.Minute))

	for i := 0; i < 2; i++ {
		if _, hit := c.Get(fmt.Sprintf("key-%d", i)); hit {
			t.Fatalf("expected old key-%d to be evicted", i)
		}
	}
	for i := 2; i < 5; i++ {
		if _, hit := c.Get(fmt.Sprintf("key-%d", i)); !hit {
			t.Fatalf("expected recent key-%d to remain cached", i)
		}
	}
}

// fak-test:runtime fast est=50ms
func TestVerdictCachePruneRemovesStaleTempFilesOnly(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	c := NewVerdictCache(dir)
	c.tempGrace = time.Hour

	staleTmp := filepath.Join(dir, ".entry-stale.tmp")
	freshTmp := filepath.Join(dir, ".entry-fresh.tmp")
	for _, tc := range []struct {
		path string
		age  time.Duration
	}{
		{staleTmp, 2 * time.Hour},
		{freshTmp, 10 * time.Minute},
	} {
		if err := os.WriteFile(tc.path, []byte("partial"), 0o600); err != nil {
			t.Fatalf("write %s: %v", tc.path, err)
		}
		mt := now.Add(-tc.age)
		if err := os.Chtimes(tc.path, mt, mt); err != nil {
			t.Fatalf("chtimes %s: %v", tc.path, err)
		}
	}

	removed := c.Prune(now)
	if removed != 1 {
		t.Fatalf("Prune removed %d, want 1", removed)
	}
	if _, err := os.Stat(staleTmp); !os.IsNotExist(err) {
		t.Fatalf("expected stale temp %s removed", staleTmp)
	}
	if _, err := os.Stat(freshTmp); err != nil {
		t.Fatalf("expected fresh temp %s preserved: %v", freshTmp, err)
	}
}
