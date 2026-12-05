package trajectory

import (
	"bytes"
	"strings"
	"testing"
)

func TestAttentionScoringOrderingAndReadRoundTrip(t *testing.T) {
	rows := []AuditTranscriptRow{
		{
			Schema:       AuditSchema,
			Kind:         "session",
			Source:       AuditSourceClaude,
			TranscriptID: "clean-1",
			ToolCalls:    12,
			UsageRecords: 4,
			Tokens:       AuditTokens{InputTokens: 1200, OutputTokens: 300},
		},
		{
			Schema:           AuditSchema,
			Kind:             "session",
			Source:           AuditSourceClaude,
			TranscriptID:     "confused-1",
			ToolCalls:        20,
			ToolErrors:       8,
			RepeatedFailures: 3,
			DegenerateCycles: 2,
			MutationChurn:    2,
			UsageRecords:     6,
			Tokens:           AuditTokens{InputTokens: 8000, OutputTokens: 1200},
		},
		{
			Schema:           AuditSchema,
			Kind:             "session",
			Source:           AuditSourceCodex,
			TranscriptID:     "dissonant-1",
			ToolCalls:        15,
			ToolErrors:       6,
			TerminalFailures: 1,
			TerminalFailureClasses: map[string]int{
				"LAND_GATE_FAIL": 1,
			},
			UsageRecords: 5,
			Tokens:       AuditTokens{InputTokens: 120000, OutputTokens: 5000},
		},
		{
			Schema:       AuditSchema,
			Kind:         "session",
			Source:       AuditSourcePi,
			TranscriptID: "silent-1",
		},
	}

	res := AuditResult{
		Summary: AuditSummaryRow{
			Schema: AuditSchema,
			Kind:   "summary",
			Integrity: &IntegritySummary{
				Enabled:       true,
				TotalFindings: 1,
				Findings: []IntegrityFinding{
					{
						Kind:         IntegrityKindTestSkipBypass,
						Severity:     "high",
						TranscriptID: "dissonant-1",
						Detail:       "skipped failing test",
					},
				},
			},
		},
		Transcripts: rows,
	}

	var buf bytes.Buffer
	if err := WriteAuditJSONL(&buf, res); err != nil {
		t.Fatalf("WriteAuditJSONL: %v", err)
	}

	loaded, intMap, err := ReadAuditTranscripts(&buf)
	if err != nil {
		t.Fatalf("ReadAuditTranscripts: %v", err)
	}
	if len(loaded) != 4 {
		t.Fatalf("loaded %d transcripts, want 4", len(loaded))
	}

	rep := ScoreThreadAttention(loaded, intMap, AttentionOptions{BudgetMinutes: 15.0, Top: 10})
	if rep.Schema != AttentionSchema {
		t.Fatalf("schema = %q, want %q", rep.Schema, AttentionSchema)
	}
	if rep.ThreadsExamined != 4 {
		t.Fatalf("ThreadsExamined = %d, want 4", rep.ThreadsExamined)
	}
	if rep.ThreadsSkippedClean < 1 {
		t.Fatalf("ThreadsSkippedClean = %d, want >= 1", rep.ThreadsSkippedClean)
	}
	if rep.Threads[0].SessionID != "dissonant-1" {
		t.Fatalf("top thread = %q, want dissonant-1", rep.Threads[0].SessionID)
	}
	if rep.Threads[0].Disposition != "READ_NOW" {
		t.Fatalf("dissonant-1 disposition = %q, want READ_NOW", rep.Threads[0].Disposition)
	}
	if rep.Threads[len(rep.Threads)-1].SessionID != "clean-1" {
		t.Fatalf("lowest thread = %q, want clean-1", rep.Threads[len(rep.Threads)-1].SessionID)
	}
	if rep.Threads[len(rep.Threads)-1].Disposition != "SKIP_CLEAN" {
		t.Fatalf("clean-1 disposition = %q, want SKIP_CLEAN", rep.Threads[len(rep.Threads)-1].Disposition)
	}
}

func TestAttentionSurpriseAndBaselineOOV(t *testing.T) {
	baseline := []AuditTranscriptRow{
		{Schema: AuditSchema, Kind: "session", Source: AuditSourceClaude, TranscriptID: "b1", ToolCalls: 10, UsageRecords: 2, Models: []string{"claude-sonnet"}},
		{Schema: AuditSchema, Kind: "session", Source: AuditSourceClaude, TranscriptID: "b2", ToolCalls: 12, UsageRecords: 2, Models: []string{"claude-sonnet"}},
		{Schema: AuditSchema, Kind: "session", Source: AuditSourceClaude, TranscriptID: "b3", ToolCalls: 8, UsageRecords: 2, Models: []string{"claude-sonnet"}},
	}
	current := []AuditTranscriptRow{
		{Schema: AuditSchema, Kind: "session", Source: AuditSourceClaude, TranscriptID: "c-normal", ToolCalls: 10, UsageRecords: 2, Models: []string{"claude-sonnet"}},
		{
			Schema:           AuditSchema,
			Kind:             "session",
			Source:           AuditSourceClaude,
			TranscriptID:     "c-novel-1",
			ToolCalls:        10,
			ToolErrors:       5,
			DegenerateCycles: 1,
			UsageRecords:     2,
			Models:           []string{"qwen3.8-experimental"},
			ToolResults:      []AuditToolResultRow{{Name: "cuda_probe", Results: 5, Errors: 5}},
		},
		{
			Schema:           AuditSchema,
			Kind:             "session",
			Source:           AuditSourceClaude,
			TranscriptID:     "c-novel-2",
			ToolCalls:        10,
			ToolErrors:       5,
			DegenerateCycles: 1,
			UsageRecords:     2,
			Models:           []string{"qwen3.8-experimental"},
			ToolResults:      []AuditToolResultRow{{Name: "cuda_probe", Results: 5, Errors: 5}},
		},
	}

	rep := ScoreThreadAttention(current, nil, AttentionOptions{Baseline: baseline})
	byID := map[string]ThreadAttentionScore{}
	for _, s := range rep.Threads {
		byID[s.SessionID] = s
	}
	if byID["c-novel-1"].SurpriseBits <= byID["c-normal"].SurpriseBits {
		t.Fatalf("expected c-novel-1 surprise (%.2f) > c-normal (%.2f)", byID["c-novel-1"].SurpriseBits, byID["c-normal"].SurpriseBits)
	}
	foundOOV := false
	for _, nt := range byID["c-novel-1"].NovelTerms {
		if nt.IsBaselineOOV {
			foundOOV = true
		}
	}
	if !foundOOV {
		t.Fatalf("expected baseline OOV term in c-novel-1, got %+v", byID["c-novel-1"].NovelTerms)
	}
	foundBurst := false
	for _, cc := range rep.CrossChecks {
		if cc.Kind == "novel_term_burst" {
			foundBurst = true
		}
	}
	if !foundBurst {
		t.Fatalf("expected novel_term_burst cross-check, got %+v", rep.CrossChecks)
	}
}

func TestAttentionClusteringAndAllCrossChecks(t *testing.T) {
	rows := []AuditTranscriptRow{
		{
			Schema:       AuditSchema,
			Kind:         "session",
			Source:       AuditSourceClaude,
			TranscriptID: "f1",
			ToolCalls:    10,
			ToolErrors:   4,
			UsageRecords: 2,
			ToolResults:  []AuditToolResultRow{{Name: "fak_land", Results: 10, Errors: 4}},
		},
		{
			Schema:           AuditSchema,
			Kind:             "session",
			Source:           AuditSourceClaude,
			TranscriptID:     "f2",
			ToolCalls:        10,
			ToolErrors:       6,
			RepeatedFailures: 2,
			UsageRecords:     2,
			ToolResults:      []AuditToolResultRow{{Name: "fak_land", Results: 10, Errors: 6}},
		},
		{
			Schema:       AuditSchema,
			Kind:         "session",
			Source:       AuditSourceCodex,
			TranscriptID: "f3",
			ToolCalls:    10,
			ToolErrors:   0,
			UsageRecords: 2,
			ToolResults:  []AuditToolResultRow{{Name: "fak_land", Results: 10, Errors: 0}},
		},
		{
			Schema:       AuditSchema,
			Kind:         "session",
			Source:       AuditSourcePi,
			TranscriptID: "s1",
		},
		{
			Schema:       AuditSchema,
			Kind:         "session",
			Source:       AuditSourcePi,
			TranscriptID: "s2",
		},
	}

	rep := ScoreThreadAttention(rows, nil, AttentionOptions{BudgetMinutes: 2.0, Top: 10})
	if rep.ClustersFormed < 2 {
		t.Fatalf("ClustersFormed = %d, want >= 2", rep.ClustersFormed)
	}
	if rep.CompressionRatio <= 1.0 {
		t.Fatalf("CompressionRatio = %.2f, want > 1.0", rep.CompressionRatio)
	}
	if len(rep.Briefing) == 0 {
		t.Fatalf("expected non-empty briefing")
	}

	kinds := map[string]bool{}
	for _, cc := range rep.CrossChecks {
		kinds[cc.Kind] = true
	}
	for _, want := range []string{
		"cross_thread_shared_failure",
		"post_hoc_claimed_done_with_anomalies",
		"silent_zero_cohort",
		"cross_harness_divergence",
	} {
		if !kinds[want] {
			t.Fatalf("missing cross-check %q; got %+v", want, rep.CrossChecks)
		}
	}

	md := RenderAttentionMarkdown(rep)
	if !strings.Contains(md, "Thread Attention Briefing") || !strings.Contains(md, "Post-Hoc Cross-Checks") {
		t.Fatalf("unexpected markdown output:\n%s", md)
	}
}
