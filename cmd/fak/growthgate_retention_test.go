package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/boundedlog"
)

// fak-test:runtime fast est=100ms lane=default
func TestGrowthgateLedgersRotateWhenOverCap(t *testing.T) {
	if growthgateLedgerMaxBytes != 8<<20 {
		t.Fatalf("growthgateLedgerMaxBytes = %d, want %d", growthgateLedgerMaxBytes, 8<<20)
	}

	origCap := growthgateLedgerMaxBytes
	growthgateLedgerMaxBytes = 256
	t.Cleanup(func() { growthgateLedgerMaxBytes = origCap })

	dir := t.TempDir()
	reapPath := filepath.Join(dir, "reap-decisions.jsonl")
	for i := 0; i < 8; i++ {
		if err := appendGrowthgateReapLedger(reapPath, []growthReapDecision{
			{Path: "logs/old.log", Class: "run_log", Size: 4096, Action: "would-reap"},
		}); err != nil {
			t.Fatalf("appendGrowthgateReapLedger %d: %v", i, err)
		}
	}
	if _, err := os.Stat(boundedlog.RotatedPath(reapPath)); err != nil {
		t.Fatalf("expected rotated reap ledger: %v", err)
	}

	hbPath := filepath.Join(dir, "census-heartbeat.jsonl")
	for i := 0; i < 8; i++ {
		if err := appendGrowthCensusHeartbeat(hbPath, []string{"c:/work/fak"}, 100, 2, "OK"); err != nil {
			t.Fatalf("appendGrowthCensusHeartbeat %d: %v", i, err)
		}
	}
	if _, err := os.Stat(boundedlog.RotatedPath(hbPath)); err != nil {
		t.Fatalf("expected rotated census heartbeat ledger: %v", err)
	}
}
