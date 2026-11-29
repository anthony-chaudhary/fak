package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/guardrsi"
)

func TestGuardVerdictRSIRunRequiresAfterAuditAndStructuredWitness(t *testing.T) {
	dir := t.TempDir()
	before := filepath.Join(dir, "before.jsonl")
	after := filepath.Join(dir, "after.jsonl")
	if err := os.WriteFile(before, []byte("{\"verdict\":\"ALLOW\",\"kind\":\"DECIDE\"}\n{\"verdict\":\"DENY\",\"kind\":\"DENY\"}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(after, []byte("{\"verdict\":\"ALLOW\",\"kind\":\"DECIDE\"}\n{\"verdict\":\"DENY\",\"kind\":\"DENY\",\"reason\":\"POLICY_BLOCK\",\"witness\":{\"policy\":\"workspace\"}}\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	// Without --after-audit, kept must be false (no in-memory gain fabrication).
	var out, errb bytes.Buffer
	code := runGuardVerdictRSI(&out, &errb, []string{
		"run", "--workspace", dir, "--audit", before,
		"--witness", `{"ok":true,"command":"go test ./internal/guardrsi","exit_code":0}`,
		"--json",
	})
	if code != 0 {
		t.Fatalf("code=%d stderr=%s", code, errb.String())
	}
	var noAfter guardrsi.Iteration
	if err := json.Unmarshal(out.Bytes(), &noAfter); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if noAfter.Kept || noAfter.MeasuredDelta != 0 {
		t.Fatalf("expected kept=false without --after-audit, got %+v", noAfter)
	}

	// With --after-audit and bare {"ok":true}, kept must be false.
	out.Reset()
	errb.Reset()
	code = runGuardVerdictRSI(&out, &errb, []string{
		"run", "--workspace", dir, "--audit", before, "--after-audit", after,
		"--witness", `{"ok":true}`,
		"--json",
	})
	if code != 0 {
		t.Fatalf("code=%d stderr=%s", code, errb.String())
	}
	var trivial guardrsi.Iteration
	if err := json.Unmarshal(out.Bytes(), &trivial); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if trivial.Kept {
		t.Fatalf("expected kept=false on trivial witness, got %+v", trivial)
	}

	// With --after-audit and structured witness, kept must be true and pass --check.
	out.Reset()
	errb.Reset()
	iterPath := filepath.Join(dir, "iter.json")
	code = runGuardVerdictRSI(&out, &errb, []string{
		"run", "--workspace", dir, "--audit", before, "--after-audit", after,
		"--witness", `{"ok":true,"command":"go test ./internal/guardrsi","exit_code":0}`,
		"--out", iterPath, "--json",
	})
	if code != 0 {
		t.Fatalf("code=%d stderr=%s", code, errb.String())
	}
	var kept guardrsi.Iteration
	if err := json.Unmarshal(out.Bytes(), &kept); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if !kept.Kept || kept.MeasuredDelta <= 0 {
		t.Fatalf("expected kept=true with --after-audit and structured witness, got %+v", kept)
	}

	out.Reset()
	errb.Reset()
	if code := runGuardVerdictRSI(&out, &errb, []string{"--check", iterPath}); code != 0 {
		t.Fatalf("--check failed: code=%d stdout=%s stderr=%s", code, out.String(), errb.String())
	}
}
