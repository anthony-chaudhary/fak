package main

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/verifierexposure"
)

func TestVerifierExposureScoreJSON(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := runVerifierExposureScore(&out, &errOut, []string{"--workspace", repoRoot(), "--json"}); code != 0 {
		t.Fatalf("code=%d stderr=%s", code, errOut.String())
	}
	var got verifierexposure.Report
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if got.Schema != verifierexposure.Schema || got.GateCount < 6 || len(got.Worklist) != got.GateCount {
		t.Fatalf("report=%+v", got)
	}
	if len(got.InventoryErrors) != 0 {
		t.Fatalf("unexpected inventory errors: %v", got.InventoryErrors)
	}
	// trajctl-judge is an unpinned LLMJudge (CheckerBytesPinned=false, exposure=0.75 >= 0.35),
	// so honest verifier exposure debt is 1 rather than a fabricated 0.
	if got.VerifierExposureDebt != 1 {
		t.Fatalf("verifier exposure debt=%d, want 1 (unpinned trajctl-judge); worklist=%+v", got.VerifierExposureDebt, got.Worklist)
	}
}
