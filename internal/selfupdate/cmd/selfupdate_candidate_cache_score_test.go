package selfupdatecmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/selfupdate"
	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

func TestRunSelfUpdateCandidateCacheScorecard(t *testing.T) {
	dir := t.TempDir()
	healthyPath := filepath.Join(dir, "healthy.jsonl")
	r1, _ := json.Marshal(selfupdate.Receipt{
		Schema:          selfupdate.ReceiptSchema,
		CorrelationID:   "cli-1",
		Status:          "installed",
		CandidateCache:  &selfupdate.CandidateCacheDisposition{State: selfupdate.CandidateCacheHit},
		BuildProvenance: &selfupdate.BuildProvenance{SourceCommit: "aaa111", Reused: true},
	})
	r2, _ := json.Marshal(selfupdate.Receipt{
		Schema:          selfupdate.ReceiptSchema,
		CorrelationID:   "cli-2",
		Status:          "installed",
		CandidateCache:  &selfupdate.CandidateCacheDisposition{State: selfupdate.CandidateCacheHit},
		BuildProvenance: &selfupdate.BuildProvenance{SourceCommit: "aaa111", Reused: true},
	})
	if err := os.WriteFile(healthyPath, append(append(r1, '\n'), append(r2, '\n')...), 0o644); err != nil {
		t.Fatal(err)
	}

	var stdout, stderr bytes.Buffer
	code := runSelfUpdateCandidateCacheScorecard(healthyPath, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("healthy code = %d, want 0; stderr=%s stdout=%s", code, stderr.String(), stdout.String())
	}
	var payload scorecard.Payload
	if err := json.Unmarshal(stdout.Bytes(), &payload); err != nil {
		t.Fatalf("decode payload: %v", err)
	}
	if !payload.OK || payload.Schema != selfupdate.CandidateCacheScorecardSchema {
		t.Fatalf("unexpected payload: %+v", payload)
	}

	degradedPath := filepath.Join(dir, "degraded.jsonl")
	r3, _ := json.Marshal(selfupdate.Receipt{
		Schema:          selfupdate.ReceiptSchema,
		CorrelationID:   "cli-3",
		Status:          "installed",
		CandidateCache:  &selfupdate.CandidateCacheDisposition{State: selfupdate.CandidateCacheRejected, Reason: "stale digest"},
		BuildProvenance: &selfupdate.BuildProvenance{SourceCommit: "bbb222", Reused: false},
	})
	if err := os.WriteFile(degradedPath, append(r3, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	if code := runSelfUpdateCandidateCacheScorecard(degradedPath, &stdout, &stderr); code != 1 {
		t.Fatalf("degraded code = %d, want 1; stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}
}
