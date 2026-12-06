package selfupdate

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestScoreCandidateCacheReceiptsHealthy(t *testing.T) {
	receipts := []Receipt{
		{
			Schema:          ReceiptSchema,
			CorrelationID:   "su-1",
			Status:          "installed",
			CandidateCache:  &CandidateCacheDisposition{State: CandidateCacheHit},
			BuildProvenance: &BuildProvenance{SourceCommit: "aaa111", Reused: true},
		},
		{
			Schema:          ReceiptSchema,
			CorrelationID:   "su-2",
			Status:          "installed",
			CandidateCache:  &CandidateCacheDisposition{State: CandidateCacheHit},
			BuildProvenance: &BuildProvenance{SourceCommit: "aaa111", Reused: true},
		},
		{
			Schema:          ReceiptSchema,
			CorrelationID:   "su-3",
			Status:          "installed",
			CandidateCache:  &CandidateCacheDisposition{State: CandidateCacheMiss},
			BuildProvenance: &BuildProvenance{SourceCommit: "bbb222", Reused: false},
		},
	}

	payload := ScoreCandidateCacheReceipts(receipts)
	if payload.Schema != CandidateCacheScorecardSchema {
		t.Fatalf("schema = %q, want %q", payload.Schema, CandidateCacheScorecardSchema)
	}
	if !payload.OK || payload.Verdict != "OK" {
		t.Fatalf("expected OK scorecard, got ok=%v verdict=%q kpis=%+v", payload.OK, payload.Verdict, payload.KPIs)
	}
	if payload.Corpus[CandidateCacheScorecardDebtKey] != 0 {
		t.Fatalf("debt = %v, want 0", payload.Corpus[CandidateCacheScorecardDebtKey])
	}
	if payload.Corpus["hits"] != 2 || payload.Corpus["misses"] != 1 || payload.Corpus["rejected"] != 0 {
		t.Fatalf("unexpected corpus counts: %+v", payload.Corpus)
	}
	if grade, _ := payload.Corpus["grade"].(string); grade != "A" && grade != "B" {
		t.Fatalf("grade = %q, want A or B", grade)
	}
}

func TestScoreCandidateCacheReceiptsRejectionAndDriftDebt(t *testing.T) {
	receipts := []Receipt{
		{
			Schema:          ReceiptSchema,
			CorrelationID:   "su-drift",
			Status:          "installed",
			CandidateCache:  &CandidateCacheDisposition{State: CandidateCacheHit},
			BuildProvenance: &BuildProvenance{SourceCommit: "ccc333", Reused: false},
		},
		{
			Schema:        ReceiptSchema,
			CorrelationID: "su-rej",
			Status:        "installed",
			CandidateCache: &CandidateCacheDisposition{
				State:  CandidateCacheRejected,
				Reason: "stale cache digest",
			},
		},
		{
			Schema:         ReceiptSchema,
			CorrelationID:  "su-off-1",
			Status:         "installed",
			CandidateCache: &CandidateCacheDisposition{State: CandidateCacheDisabled},
		},
		{
			Schema:         ReceiptSchema,
			CorrelationID:  "su-off-2",
			Status:         "installed",
			CandidateCache: &CandidateCacheDisposition{State: CandidateCacheDisabled},
		},
		{
			Schema:         ReceiptSchema,
			CorrelationID:  "su-off-3",
			Status:         "installed",
			CandidateCache: &CandidateCacheDisposition{State: CandidateCacheDisabled},
		},
	}

	payload := ScoreCandidateCacheReceipts(receipts)
	if payload.OK || payload.Verdict != "ACTION" {
		t.Fatalf("expected ACTION scorecard, got ok=%v verdict=%q", payload.OK, payload.Verdict)
	}
	if payload.Corpus["provenance_drift"] != 1 || payload.Corpus["rejected"] != 1 || payload.Corpus["disabled"] != 3 {
		t.Fatalf("unexpected corpus counts: %+v", payload.Corpus)
	}
	debt, _ := payload.Corpus[CandidateCacheScorecardDebtKey].(int)
	if debt < 3 {
		t.Fatalf("debt = %d, want >= 3 (adoption + rejected + drift)", debt)
	}
}

func TestScoreCandidateCacheJSONL(t *testing.T) {
	rec1, _ := json.Marshal(Receipt{
		Schema:          ReceiptSchema,
		CorrelationID:   "j-1",
		Status:          "installed",
		CandidateCache:  &CandidateCacheDisposition{State: CandidateCacheHit},
		BuildProvenance: &BuildProvenance{Reused: true},
	})
	rec2, _ := json.Marshal(Receipt{
		Schema:          ReceiptSchema,
		CorrelationID:   "j-2",
		Status:          "installed",
		CandidateCache:  &CandidateCacheDisposition{State: CandidateCacheHit},
		BuildProvenance: &BuildProvenance{Reused: true},
	})
	payload, err := ScoreCandidateCacheJSONL(strings.NewReader(string(rec1) + "\n\n" + string(rec2) + "\n"))
	if err != nil {
		t.Fatalf("ScoreCandidateCacheJSONL: %v", err)
	}
	if !payload.OK || payload.Corpus["hits"] != 2 || payload.Corpus["receipts_total"] != 2 {
		t.Fatalf("unexpected JSONL payload: ok=%v corpus=%+v", payload.OK, payload.Corpus)
	}
}
