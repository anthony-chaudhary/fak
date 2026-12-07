package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestPruneRepoPulseLedgerPreservesCountsViaRollup(t *testing.T) {
	// fak-test:runtime fast est=100ms lane=default
	dir := t.TempDir()
	now := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)

	for i := 0; i < 8; i++ {
		name := fmt.Sprintf("repo-pulse-launch-%03d-%03d.json", i+1, 1000+i)
		body := fmt.Sprintf(`{"schema":"fleet-issue-resolve-dispatch/1","launch_id":"L%03d","spawned":{"issue":%d,"pid":%d},"repo_pulse_receipt":{"schema":"fak-dispatch-repo-pulse-receipt/1","saved_tokens":100,"tool_turns_skipped":2,"journal_rows":3}}`, i+1, i+1, 1000+i)
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		ts := now.Add(-time.Duration(8-i) * time.Hour)
		if i < 2 {
			ts = now.Add(-40 * 24 * time.Hour)
		}
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}

	if err := pruneRepoPulseLedger(dir, now, 30*24*time.Hour, 3); err != nil {
		t.Fatalf("pruneRepoPulseLedger: %v", err)
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	launchCount := 0
	hasRollup := false
	for _, e := range entries {
		if e.Name() == repoPulseRollupFilename {
			hasRollup = true
		}
		if strings.HasPrefix(e.Name(), repoPulseLaunchPrefix) {
			launchCount++
		}
	}
	if !hasRollup {
		t.Fatalf("expected %s to be written", repoPulseRollupFilename)
	}
	if launchCount != 3 {
		t.Fatalf("launch files remaining = %d, want 3", launchCount)
	}

	totals := foldDispatchRepoPulseReceipts(dir)
	if totals.Launches != 8 || totals.SavedTokens != 800 || totals.ToolTurnsSkipped != 16 || totals.JournalRows != 24 {
		t.Fatalf("totals after prune = %+v, want Launches=8 SavedTokens=800 ToolTurnsSkipped=16 JournalRows=24", totals)
	}

	totalsAgain := foldDispatchRepoPulseReceipts(dir)
	if totalsAgain != totals {
		t.Fatalf("second fold changed totals: got %+v, want %+v", totalsAgain, totals)
	}
}
