package serverlifecycle

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/boundedlog"
)

// fak-test:runtime fast est=100ms lane=default
func TestServerLogAndUsageLedgerRotateWhenOverCap(t *testing.T) {
	if serverLogMaxBytes != 16<<20 {
		t.Fatalf("serverLogMaxBytes = %d, want %d", serverLogMaxBytes, 16<<20)
	}
	if usageLedgerMaxBytes != 8<<20 {
		t.Fatalf("usageLedgerMaxBytes = %d, want %d", usageLedgerMaxBytes, 8<<20)
	}

	origLogCap := serverLogMaxBytes
	origUsageCap := usageLedgerMaxBytes
	serverLogMaxBytes = 256
	usageLedgerMaxBytes = 256
	t.Cleanup(func() {
		serverLogMaxBytes = origLogCap
		usageLedgerMaxBytes = origUsageCap
	})

	dir := t.TempDir()
	logPath := filepath.Join(dir, LogFilename)
	if err := os.WriteFile(logPath, []byte(strings.Repeat("x", 300)), 0o600); err != nil {
		t.Fatalf("seed server.log: %v", err)
	}
	f, err := openServerLog(dir)
	if err != nil {
		t.Fatalf("openServerLog: %v", err)
	}
	if _, err := f.WriteString("fresh startup line\n"); err != nil {
		_ = f.Close()
		t.Fatalf("write server.log: %v", err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close server.log: %v", err)
	}
	if _, err := os.Stat(boundedlog.RotatedPath(logPath)); err != nil {
		t.Fatalf("expected rotated server.log.1: %v", err)
	}
	activeLog, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatalf("read active server.log: %v", err)
	}
	if string(activeLog) != "fresh startup line\n" {
		t.Fatalf("unexpected active server.log contents: %q", string(activeLog))
	}

	for i := 0; i < 10; i++ {
		if err := recordInvocation(dir, "status", Result{State: StateReady}, nil); err != nil {
			t.Fatalf("recordInvocation %d: %v", i, err)
		}
	}
	usagePath := usageLedgerPath(dir)
	if _, err := os.Stat(boundedlog.RotatedPath(usagePath)); err != nil {
		t.Fatalf("expected rotated usage ledger: %v", err)
	}
	activeUsageInfo, err := os.Stat(usagePath)
	if err != nil {
		t.Fatalf("stat active usage ledger: %v", err)
	}
	if activeUsageInfo.Size() > 512 {
		t.Fatalf("active usage ledger size %d exceeds bounded rotation ceiling", activeUsageInfo.Size())
	}
}
