package main

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/runtimestate"
)

const ledgerRootEnv = runtimestate.LedgerRootEnv

// nightrunLedgerPath anchors a repo-relative live-ledger constant to the primary
// checkout, even when fak is running from a linked worker worktree. Linked
// worktrees share the primary checkout's .git directory; resolving that common
// directory prevents each worker from forking an append-only ledger that would
// later collide at the land seam (#3208).
//
// Resolution lives in internal/runtimestate and has no cwd fallback. When the
// runtime-state root cannot be resolved this returns "" so the writer fails
// closed: os.OpenFile("") errors instead of appending to a cwd-relative file.
// Writers that need a typed refusal call runtimestate.Join directly.
func nightrunLedgerPath(rel string) string {
	p, err := runtimestate.Join(rel)
	if err != nil {
		return ""
	}
	return p
}

// nightrunLedgerRoot resolves the ledger root for an explicit local checkout.
// It honours FAK_LEDGER_ROOT and FAK_WORKSPACE_ROOT first, then maps a linked
// worktree to its primary checkout.
func nightrunLedgerRoot(localRoot string) string {
	if explicit := strings.TrimSpace(os.Getenv(ledgerRootEnv)); explicit != "" && filepath.IsAbs(explicit) {
		return filepath.Clean(explicit)
	}
	if ws := strings.TrimSpace(os.Getenv(runtimestate.WorkspaceRootEnv)); ws != "" && filepath.IsAbs(ws) {
		if _, err := os.Stat(filepath.Join(ws, "go.mod")); err == nil {
			return filepath.Clean(ws)
		}
	}
	return runtimestate.PrimaryCheckout(localRoot)
}
