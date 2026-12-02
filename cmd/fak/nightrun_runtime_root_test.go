package main

import (
	"os"
	"path/filepath"
	"testing"
)

// TestNightrunLedgerPathRefusesCwdFallback is the no-cwd-writes witness: a writer
// launched from a directory with no go.mod ancestor must not resolve its ledger
// inside that directory. The helper returns "" so the append fails closed.
func TestNightrunLedgerPathRefusesCwdFallback(t *testing.T) {
	t.Setenv(ledgerRootEnv, "")
	t.Setenv("FAK_WORKSPACE_ROOT", "")
	dir := t.TempDir()
	t.Chdir(dir)

	if got := nightrunLedgerPath(".fak/nightrun/cwd-probe.jsonl"); got != "" {
		t.Fatalf("writer resolved a path from cwd fallback: %q", got)
	}
	if _, err := os.Stat(filepath.Join(dir, ".fak")); !os.IsNotExist(err) {
		t.Fatalf("writer created .fak inside cwd: err=%v", err)
	}
}
