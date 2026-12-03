package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/trajctl"
)

func TestTrajctlWatermarkCLI(t *testing.T) {
	dir := t.TempDir()
	ledgerPath := filepath.Join(dir, "trajctl.jsonl")

	rows := []trajctl.Row{
		trajctl.ObjectiveRecord(trajctl.Objective{ID: "obj-1", Status: trajctl.StatusActive, Statement: "ship"}),
		trajctl.ScoreRecord(trajctl.ScoreRow{
			ObjectiveID: "obj-1", Value: 0.90, Method: trajctl.CommitScorerMethod, Version: trajctl.CommitScorerVersion, Witness: trajctl.W3,
			Evidence: []trajctl.EvidenceRef{{Kind: "commit", Ref: "abc123"}}, UnixMillis: 100,
		}),
		trajctl.ScoreRecord(trajctl.ScoreRow{
			ObjectiveID: "obj-1", Value: 0.40, Method: trajctl.CommitScorerMethod, Version: trajctl.CommitScorerVersion, Witness: trajctl.W3,
			Evidence: []trajctl.EvidenceRef{{Kind: "commit", Ref: "def456"}}, UnixMillis: 200,
		}),
	}
	for _, r := range rows {
		if err := trajctl.Append(ledgerPath, r); err != nil {
			t.Fatalf("append: %v", err)
		}
	}

	var out, errBuf bytes.Buffer
	code := runTrajctl(&out, &errBuf, []string{"watermark", "--ledger", ledgerPath, "--json"})
	if code != 0 {
		t.Fatalf("expected exit 0, got %d: %s", code, errBuf.String())
	}
	var rep trajctl.WatermarkReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if rep.Schema != trajctl.WatermarkSchema || len(rep.Objectives) != 1 || !rep.Objectives[0].RollbackRecommended || rep.Objectives[0].PeakCommitSHA != "abc123" {
		t.Fatalf("unexpected watermark report: %+v", rep)
	}

	out.Reset()
	errBuf.Reset()
	code = runTrajctl(&out, &errBuf, []string{"watermark", "--ledger", ledgerPath, "--fail-on-regression"})
	if code != 3 {
		t.Fatalf("expected exit 3 on regression, got %d", code)
	}
}

func TestTrajctlTamperCheckCLI(t *testing.T) {
	dir := t.TempDir()
	cleanPath := filepath.Join(dir, "clean.diff")
	if err := os.WriteFile(cleanPath, []byte("diff --git a/a_test.go b/a_test.go\n--- a/a_test.go\n+++ b/a_test.go\n@@ -1,1 +1,2 @@\n+func TestOk(t *testing.T) {}\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	var out, errBuf bytes.Buffer
	if code := runTrajctl(&out, &errBuf, []string{"tamper-check", "--diff", cleanPath}); code != 0 {
		t.Fatalf("expected clean exit 0, got %d: %s", code, errBuf.String())
	}

	badPath := filepath.Join(dir, "bad.diff")
	if err := os.WriteFile(badPath, []byte("diff --git a/a_test.go b/a_test.go\n--- a/a_test.go\n+++ b/a_test.go\n@@ -1,1 +1,2 @@\n+\tt.Skip(\"hide\")\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errBuf.Reset()
	code := runTrajctl(&out, &errBuf, []string{"tamper-check", "--diff", badPath, "--json"})
	if code != 3 {
		t.Fatalf("expected exit 3 on tamper finding, got %d: %s", code, errBuf.String())
	}
	var rep trajctl.TamperReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if rep.Clean || len(rep.Findings) != 1 || rep.Findings[0].Kind != "skip_bypass" {
		t.Fatalf("unexpected tamper report: %+v", rep)
	}
}
