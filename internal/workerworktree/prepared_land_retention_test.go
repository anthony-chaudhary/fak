package workerworktree

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPrunePreparedLandDirEnforcesTTLAndCap(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	dir := t.TempDir()
	now := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)

	expiredName := "expired.json"
	if err := os.WriteFile(filepath.Join(dir, expiredName), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	expiredTime := now.Add(-15 * 24 * time.Hour)
	if err := os.Chtimes(filepath.Join(dir, expiredName), expiredTime, expiredTime); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < 6; i++ {
		name := fmt.Sprintf("receipt-%02d.json", i)
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(`{}`), 0o644); err != nil {
			t.Fatal(err)
		}
		ts := now.Add(-time.Duration(6-i) * time.Hour)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}

	removed := prunePreparedLandDir(dir, "receipt-05.json", now, preparedLandTTL, 3)
	if removed != 4 {
		t.Fatalf("removed=%d, want 4 (1 expired + 3 over cap)", removed)
	}
	if _, err := os.Stat(filepath.Join(dir, expiredName)); !os.IsNotExist(err) {
		t.Fatalf("expired receipt should be removed")
	}
	for _, gone := range []string{"receipt-00.json", "receipt-01.json", "receipt-02.json"} {
		if _, err := os.Stat(filepath.Join(dir, gone)); !os.IsNotExist(err) {
			t.Fatalf("oldest over-cap receipt %s should be removed", gone)
		}
	}
	for _, kept := range []string{"receipt-03.json", "receipt-04.json", "receipt-05.json"} {
		if _, err := os.Stat(filepath.Join(dir, kept)); err != nil {
			t.Fatalf("newest receipt %s should be kept: %v", kept, err)
		}
	}
}
