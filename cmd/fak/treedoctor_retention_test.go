package main

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPruneLegacyGoTmpReclaimsStaleAndRemovesEmptyRoot(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	repo := t.TempDir()
	legacyRoot := filepath.Join(repo, "_scratch", "gotmp")
	if err := os.MkdirAll(legacyRoot, 0o755); err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)
	staleFile := filepath.Join(legacyRoot, "old.test.exe")
	if err := os.WriteFile(staleFile, []byte("stale-binary"), 0o644); err != nil {
		t.Fatal(err)
	}
	oldTime := now.Add(-2 * time.Hour)
	if err := os.Chtimes(staleFile, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}

	preview := pruneLegacyGoTmp(repo, 20*time.Minute, now, false)
	if !preview.Present || preview.Candidates != 1 || preview.Reaped != 0 {
		t.Fatalf("preview=%+v, want Present=true Candidates=1 Reaped=0", preview)
	}
	if _, err := os.Stat(staleFile); err != nil {
		t.Fatalf("preview must not delete %s", staleFile)
	}

	applied := pruneLegacyGoTmp(repo, 20*time.Minute, now, true)
	if applied.Reaped != 1 || !applied.RootRemoved {
		t.Fatalf("applied=%+v, want Reaped=1 RootRemoved=true", applied)
	}
	if _, err := os.Stat(legacyRoot); !os.IsNotExist(err) {
		t.Fatalf("legacy _scratch/gotmp should be removed once empty")
	}
}

func TestSweepRepoScratchGoCacheTrimsStaleAndExcessBytes(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	repo := t.TempDir()
	cacheRoot := filepath.Join(repo, "_scratch", "gocache")
	subA := filepath.Join(cacheRoot, "00")
	subB := filepath.Join(cacheRoot, "01")
	if err := os.MkdirAll(subA, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(subB, 0o755); err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)

	stalePath := filepath.Join(subA, "stale-entry")
	if err := os.WriteFile(stalePath, make([]byte, 100), 0o644); err != nil {
		t.Fatal(err)
	}
	staleTime := now.Add(-10 * 24 * time.Hour)
	if err := os.Chtimes(stalePath, staleTime, staleTime); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < 4; i++ {
		p := filepath.Join(subB, fmt.Sprintf("fresh-%02d", i))
		if err := os.WriteFile(p, make([]byte, 100), 0o644); err != nil {
			t.Fatal(err)
		}
		ts := now.Add(-time.Duration(4-i) * time.Hour)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}

	preview := sweepRepoScratchGoCache(repo, now, 7*24*time.Hour, 250, false)
	if preview.FilesBefore != 5 || preview.Candidates != 3 || preview.Reaped != 0 {
		t.Fatalf("preview=%+v, want FilesBefore=5 Candidates=3 Reaped=0", preview)
	}

	applied := sweepRepoScratchGoCache(repo, now, 7*24*time.Hour, 250, true)
	if applied.Reaped != 3 || applied.ReclaimedBytes != 300 {
		t.Fatalf("applied=%+v, want Reaped=3 ReclaimedBytes=300", applied)
	}
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Fatalf("stale cache entry should be removed")
	}
	if _, err := os.Stat(subA); !os.IsNotExist(err) {
		t.Fatalf("empty cache subdir %s should be removed", subA)
	}
	for _, kept := range []string{"fresh-02", "fresh-03"} {
		if _, err := os.Stat(filepath.Join(subB, kept)); err != nil {
			t.Fatalf("newest cache entry %s should be kept: %v", kept, err)
		}
	}
}
