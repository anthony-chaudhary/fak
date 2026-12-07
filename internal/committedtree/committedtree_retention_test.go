package committedtree

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestCommittedTreePIDPrefixAndDeadPIDReap(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	parent := t.TempDir()
	origAlive := committedTreePIDAlive
	t.Cleanup(func() { committedTreePIDAlive = origAlive })

	const deadPID = 999991
	const livePID = 999992
	committedTreePIDAlive = func(pid int) bool {
		return pid == livePID || pid == os.Getpid()
	}

	deadDir := filepath.Join(parent, fmt.Sprintf("%s%d-abc", committedTreeTempPrefix, deadPID))
	liveDir := filepath.Join(parent, fmt.Sprintf("%s%d-def", committedTreeTempPrefix, livePID))
	legacyFresh := filepath.Join(parent, committedTreeTempPrefix+"legacyfresh")
	legacyStale := filepath.Join(parent, committedTreeTempPrefix+"legacystale")

	for _, d := range []string{deadDir, liveDir, legacyFresh, legacyStale} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(d, "blob.txt"), []byte("payload"), 0o444); err != nil {
			t.Fatal(err)
		}
	}

	oldTime := time.Now().Add(-3 * time.Hour)
	if err := os.Chtimes(filepath.Join(legacyStale, "blob.txt"), oldTime, oldTime); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(legacyStale, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}

	rep, err := SweepStale(parent, DefaultStaleTreeAge, true)
	if err != nil {
		t.Fatalf("SweepStale: %v", err)
	}
	if rep.Reaped != 2 {
		t.Fatalf("Reaped=%d, want 2 (candidates=%+v)", rep.Reaped, rep.Candidates)
	}
	if _, err := os.Stat(deadDir); !os.IsNotExist(err) {
		t.Fatalf("dead-PID dir %s should be reaped", deadDir)
	}
	if _, err := os.Stat(legacyStale); !os.IsNotExist(err) {
		t.Fatalf("stale legacy dir %s should be reaped", legacyStale)
	}
	if _, err := os.Stat(liveDir); err != nil {
		t.Fatalf("live-PID dir %s should be preserved: %v", liveDir, err)
	}
	if _, err := os.Stat(legacyFresh); err != nil {
		t.Fatalf("fresh legacy dir %s should be preserved: %v", legacyFresh, err)
	}
}

func TestMaybeOpportunisticReapSynchronousAndBounded(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	parent := t.TempDir()
	origAlive := committedTreePIDAlive
	t.Cleanup(func() { committedTreePIDAlive = origAlive })
	committedTreePIDAlive = func(int) bool { return false }

	for i := 0; i < 8; i++ {
		d := filepath.Join(parent, fmt.Sprintf("%s%d-run%d", committedTreeTempPrefix, 800000+i, i))
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(d, "f.txt"), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	reapMu.Lock()
	lastReapAt = time.Time{}
	reapMu.Unlock()

	maybeOpportunisticReap(parent)

	entries, err := os.ReadDir(parent)
	if err != nil {
		t.Fatal(err)
	}
	remaining := 0
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), committedTreeTempPrefix) {
			remaining++
		}
	}
	if remaining != 8-opportunisticReapMaxDirs {
		t.Fatalf("remaining=%d, want %d after bounded synchronous reap", remaining, 8-opportunisticReapMaxDirs)
	}
}

func TestCommittedTreeOwnerPIDParsing(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	if pid, ok := committedTreeOwnerPID("fak-committed-tree-12345-xyz"); !ok || pid != 12345 {
		t.Fatalf("got (%d, %v), want (12345, true)", pid, ok)
	}
	for _, legacy := range []string{"fak-committed-tree-12345", "fak-committed-tree-abc-def", "fak-committed-tree-0-xyz", "other-123-xyz"} {
		if pid, ok := committedTreeOwnerPID(legacy); ok {
			t.Fatalf("expected non-PID for %q, got %d", legacy, pid)
		}
	}
}
