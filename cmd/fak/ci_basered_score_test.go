package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/releasestatus"
	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

func TestCIBaseRedDiagnosisScorecardCLI(t *testing.T) {
	var out, errBuf bytes.Buffer
	code := runCIBaseRedDiagnosisScore(&out, &errBuf, []string{"--json"})
	if code != 0 {
		t.Fatalf("code = %d, stderr = %s", code, errBuf.String())
	}
	if !strings.Contains(errBuf.String(), "cold corpus") {
		t.Fatalf("expected cold corpus notice on stderr, got %q", errBuf.String())
	}
	var payload scorecard.Payload
	if err := json.Unmarshal(out.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, out.String())
	}
	if payload.Schema != releasestatus.CIBaseRedScorecardSchema || !payload.OK || payload.Corpus["cold_corpus"] != true || payload.Corpus["samples"] != float64(0) {
		t.Fatalf("unexpected cold corpus payload: %+v", payload)
	}

	dir := t.TempDir()
	ledger := filepath.Join(dir, "ci.jsonl")
	line1 := `{"status":"diagnosed","action":"fix_ci_billing","run":{"database_id":10}}` + "\n"
	line2 := `{"status":"unavailable","run":{"database_id":11}}` + "\n"
	if err := os.WriteFile(ledger, []byte(line1+line2), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errBuf.Reset()
	code = runCIBaseRedDiagnosisScore(&out, &errBuf, []string{"--json", "--ledger", ledger})
	if code != 1 {
		t.Fatalf("degraded ledger code = %d, want 1", code)
	}
	var degraded scorecard.Payload
	if err := json.Unmarshal(out.Bytes(), &degraded); err != nil {
		t.Fatalf("unmarshal degraded json: %v", err)
	}
	if degraded.OK {
		t.Fatalf("expected OK=false for degraded ledger")
	}
}
