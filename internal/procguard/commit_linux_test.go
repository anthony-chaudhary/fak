//go:build linux

package procguard

import (
	"os"
	"path/filepath"
	"testing"
)

func TestParseLinuxStat(t *testing.T) {
	tests := []struct {
		name     string
		line     string
		wantPPID int
		wantName string
		wantOK   bool
	}{
		{
			name:     "standard process",
			line:     "123 (bash) S 1 123 123 0 -1 4194304 100 0 0 0 0 0 0 0 20 0 1 0",
			wantPPID: 1,
			wantName: "bash",
			wantOK:   true,
		},
		{
			name:     "process name with spaces and nested parentheses",
			line:     "456 (fak (worker) proc) R 123 456 123 0 -1 4194304 200 0 0 0",
			wantPPID: 123,
			wantName: "fak (worker) proc",
			wantOK:   true,
		},
		{
			name:   "missing opening paren",
			line:   "123 bash) S 1",
			wantOK: false,
		},
		{
			name:   "missing closing paren",
			line:   "123 (bash S 1",
			wantOK: false,
		},
		{
			name:   "truncated after comm",
			line:   "123 (bash)",
			wantOK: false,
		},
		{
			name:   "non-integer ppid",
			line:   "123 (bash) S notanumber",
			wantOK: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ppid, name, ok := parseLinuxStat(tc.line)
			if ok != tc.wantOK {
				t.Fatalf("parseLinuxStat(%q) ok = %v; want %v", tc.line, ok, tc.wantOK)
			}
			if ok {
				if ppid != tc.wantPPID {
					t.Errorf("ppid = %d; want %d", ppid, tc.wantPPID)
				}
				if name != tc.wantName {
					t.Errorf("name = %q; want %q", name, tc.wantName)
				}
			}
		})
	}
}

func TestCollectLinuxMemorySnapshotFrom(t *testing.T) {
	fakeProc := t.TempDir()

	// Setup fake /proc/100 (root)
	p100 := filepath.Join(fakeProc, "100")
	if err := os.MkdirAll(p100, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p100, "stat"), []byte("100 (fak-root) S 1 100 100 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// 250 resident pages
	if err := os.WriteFile(filepath.Join(p100, "statm"), []byte("1000 250 100 50 0 150 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p100, "cmdline"), []byte("fak-root\x00--serve\x00"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Setup fake /proc/101 (child of 100)
	p101 := filepath.Join(fakeProc, "101")
	if err := os.MkdirAll(p101, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p101, "stat"), []byte("101 (fak-child) S 100 101 100 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// 100 resident pages
	if err := os.WriteFile(filepath.Join(p101, "statm"), []byte("500 100 50 25 0 75 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p101, "cmdline"), []byte("fak-child\x00--worker\x00"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Setup fake /proc/999 (unrelated)
	p999 := filepath.Join(fakeProc, "999")
	if err := os.MkdirAll(p999, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p999, "stat"), []byte("999 (other) S 1 999 999 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p999, "statm"), []byte("200 50 10 0 0 0 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	pageSize := 4096
	snap, detail := collectLinuxMemorySnapshotFrom(fakeProc, 100, pageSize)
	if detail != "" {
		t.Fatalf("unexpected detail: %s", detail)
	}
	if snap.Metric != MemoryMetricRSS {
		t.Errorf("metric = %s; want %s", snap.Metric, MemoryMetricRSS)
	}
	if snap.RootPID != 100 {
		t.Errorf("RootPID = %d; want 100", snap.RootPID)
	}

	wantBytes := uint64((250 + 100) * pageSize)
	if snap.TreeBytes != wantBytes {
		t.Errorf("TreeBytes = %d; want %d", snap.TreeBytes, wantBytes)
	}
	if len(snap.Processes) != 2 {
		t.Fatalf("len(Processes) = %d; want 2", len(snap.Processes))
	}
	if snap.Processes[0].PID != 100 || snap.Processes[1].PID != 101 {
		t.Errorf("unexpected processes: %+v", snap.Processes)
	}
}

func TestCollectLinuxMemorySnapshotFromMissingOrExited(t *testing.T) {
	fakeProc := t.TempDir()
	p100 := filepath.Join(fakeProc, "100")
	if err := os.MkdirAll(p100, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p100, "stat"), []byte("100 (other) S 1 100 100 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p100, "statm"), []byte("100 20 0 0 0 0 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Root PID not in fake /proc -> exited marker RootPID == 0
	snap, detail := collectLinuxMemorySnapshotFrom(fakeProc, 555, 4096)
	if detail != "" {
		t.Errorf("unexpected detail for exited process: %s", detail)
	}
	if snap.RootPID != 0 {
		t.Errorf("RootPID for exited process = %d; want 0", snap.RootPID)
	}

	// Invalid root PID <= 0
	snapInvalid, detailInvalid := collectLinuxMemorySnapshotFrom(fakeProc, 0, 4096)
	if detailInvalid == "" {
		t.Error("expected error detail for root PID <= 0")
	}
	if snapInvalid.RootPID != 0 {
		t.Errorf("RootPID for invalid pid = %d; want 0", snapInvalid.RootPID)
	}
}
