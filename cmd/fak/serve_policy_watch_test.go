package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
)

func TestServePolicyWatchTightenAndRejectWiden(t *testing.T) {
	prior := adjudicator.Default.PolicySnapshot()
	t.Cleanup(func() { adjudicator.Default.SetPolicy(prior) })

	dir := t.TempDir()
	path := filepath.Join(dir, "floor.json")
	baseJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file"],
  "deny": {"delete_account": "POLICY_BLOCK"}
}`
	if err := os.WriteFile(path, []byte(baseJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	applyFloorWithProfile(path, "")

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stop := armServePolicyHotReload(ctx, nil, path, "", 10*time.Millisecond)
	defer stop()

	tightenJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file"],
  "deny": {"delete_account": "POLICY_BLOCK", "drop_table": "POLICY_BLOCK"}
}`
	if err := os.WriteFile(path, []byte(tightenJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if _, ok := adjudicator.Default.PolicySnapshot().Deny["drop_table"]; ok {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if _, ok := adjudicator.Default.PolicySnapshot().Deny["drop_table"]; !ok {
		t.Fatal("tightened policy was not hot-reloaded into adjudicator.Default")
	}

	widenJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file", "write_file"],
  "deny": {"delete_account": "POLICY_BLOCK"}
}`
	if err := os.WriteFile(path, []byte(widenJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	time.Sleep(80 * time.Millisecond)
	snap := adjudicator.Default.PolicySnapshot()
	if _, ok := snap.Deny["drop_table"]; !ok {
		t.Fatal("widened reload removed drop_table from deny")
	}
	if snap.Allow["write_file"] {
		t.Fatal("widened reload added write_file to allow")
	}
}

func TestServePolicyWatchEmptyPathIsNoop(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stop := armServePolicyHotReload(ctx, nil, "", "", 10*time.Millisecond)
	stop()
}
