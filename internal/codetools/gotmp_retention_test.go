package codetools

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestEnsureGoTmpDirUsesStandardHyphenatedPath(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	ts, root := newTestToolset(t)
	got := ts.ensureGoTmpDir()
	want := filepath.Join(root, "_scratch", "go-tmp")
	if filepath.Clean(got) != filepath.Clean(want) {
		t.Fatalf("ensureGoTmpDir() = %q, want %q", got, want)
	}
	if _, err := os.Stat(filepath.Join(root, "_scratch", "gotmp")); !os.IsNotExist(err) {
		t.Fatalf("legacy _scratch/gotmp should not be created")
	}
}

func TestPruneStaleTestBinariesRespectsAgeAndCap(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	dir := t.TempDir()
	now := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)

	stalePath := filepath.Join(dir, "old.test.exe")
	if err := os.WriteFile(stalePath, []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	staleTime := now.Add(-2 * time.Hour)
	if err := os.Chtimes(stalePath, staleTime, staleTime); err != nil {
		t.Fatal(err)
	}

	nonTestPath := filepath.Join(dir, "keep.txt")
	if err := os.WriteFile(nonTestPath, []byte("keep"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(nonTestPath, staleTime, staleTime); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < 5; i++ {
		p := filepath.Join(dir, fmt.Sprintf("pkg%02d.test", i))
		if err := os.WriteFile(p, []byte("bin"), 0o644); err != nil {
			t.Fatal(err)
		}
		ts := now.Add(-time.Duration(5-i) * time.Minute)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}

	removed := pruneStaleTestBinaries(dir, now, time.Hour, 3)
	if removed != 3 {
		t.Fatalf("removed=%d, want 3 (1 stale + 2 over cap)", removed)
	}
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Fatalf("stale test binary should be deleted")
	}
	if _, err := os.Stat(nonTestPath); err != nil {
		t.Fatalf("non-test file should be preserved: %v", err)
	}
	for _, gone := range []string{"pkg00.test", "pkg01.test"} {
		if _, err := os.Stat(filepath.Join(dir, gone)); !os.IsNotExist(err) {
			t.Fatalf("oldest over-cap binary %s should be deleted", gone)
		}
	}
	for _, kept := range []string{"pkg02.test", "pkg03.test", "pkg04.test"} {
		if _, err := os.Stat(filepath.Join(dir, kept)); err != nil {
			t.Fatalf("newest binary %s should be preserved: %v", kept, err)
		}
	}
}
