package model

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestParseRequestRecordPolicy(t *testing.T) {
	env := map[string]string{
		EnvHalogenRecordDir:  " /tmp/records ",
		EnvHalogenRecordText: "true",
		EnvHalogenRecordGiB:  "2",
		EnvHalogenRecordDays: "7",
	}
	p, err := ParseRequestRecordPolicy(func(k string) (string, bool) {
		v, ok := env[k]
		return v, ok
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if p.Dir != "/tmp/records" {
		t.Fatalf("Dir = %q, want /tmp/records", p.Dir)
	}
	if !p.RecordText {
		t.Fatal("RecordText = false, want true")
	}
	if p.MaxBytes != 2*bytesPerGiB {
		t.Fatalf("MaxBytes = %d, want %d", p.MaxBytes, 2*bytesPerGiB)
	}
	if p.Retention != 7*24*time.Hour {
		t.Fatalf("Retention = %v, want 168h", p.Retention)
	}
}

func TestParseRequestRecordPolicyInvalid(t *testing.T) {
	badCases := []map[string]string{
		{EnvHalogenRecordText: "maybe"},
		{EnvHalogenRecordGiB: "-1"},
		{EnvHalogenRecordDays: "not-int"},
	}
	for _, env := range badCases {
		_, err := ParseRequestRecordPolicy(func(k string) (string, bool) {
			v, ok := env[k]
			return v, ok
		})
		if err == nil {
			t.Fatalf("expected error for env %v", env)
		}
	}
}

func TestSweepRequestRecords(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)

	writeFileWithTime := func(name string, size int, mtime time.Time) {
		t.Helper()
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, make([]byte, size), 0o600); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
		if err := os.Chtimes(p, mtime, mtime); err != nil {
			t.Fatalf("chtimes %s: %v", name, err)
		}
	}

	// Expired by age (> 7 days)
	writeFileWithTime("expired.json", 50, now.Add(-10*24*time.Hour))
	// Within age, oldest of remaining -> should be evicted by size cap
	writeFileWithTime("old.json", 60, now.Add(-3*24*time.Hour))
	// Within age, newest -> should remain
	writeFileWithTime("new.json", 40, now.Add(-1*24*time.Hour))

	res, err := SweepRequestRecords(RequestRecordPolicy{
		Dir:       dir,
		MaxBytes:  50,
		Retention: 7 * 24 * time.Hour,
	}, now)
	if err != nil {
		t.Fatalf("SweepRequestRecords error: %v", err)
	}

	if res.RemovedByAge != 1 || res.RemovedBySize != 1 {
		t.Fatalf("unexpected removal counts: %+v", res)
	}
	if res.BytesFreed != 110 || res.RemainingBytes != 40 || res.RemainingFiles != 1 {
		t.Fatalf("unexpected byte/file counts: %+v", res)
	}
	if _, err := os.Stat(filepath.Join(dir, "new.json")); err != nil {
		t.Fatalf("expected new.json to remain: %v", err)
	}
}
