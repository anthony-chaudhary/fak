package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/trajectory"
)

func TestTrajectoryAttentionCLIJSONAndMarkdown(t *testing.T) {
	dir := t.TempDir()
	auditPath := filepath.Join(dir, "audit.jsonl")
	basePath := filepath.Join(dir, "baseline.jsonl")
	mdPath := filepath.Join(dir, "briefing.md")

	baseRes := trajectory.AuditResult{
		Summary: trajectory.AuditSummaryRow{Schema: trajectory.AuditSchema, Kind: "summary"},
		Transcripts: []trajectory.AuditTranscriptRow{
			{Schema: trajectory.AuditSchema, Kind: "session", Source: trajectory.AuditSourceClaude, TranscriptID: "b1", ToolCalls: 8, UsageRecords: 2, Models: []string{"claude-sonnet"}},
		},
	}
	var baseBuf bytes.Buffer
	if err := trajectory.WriteAuditJSONL(&baseBuf, baseRes); err != nil {
		t.Fatalf("WriteAuditJSONL baseline: %v", err)
	}
	if err := os.WriteFile(basePath, baseBuf.Bytes(), 0o644); err != nil {
		t.Fatalf("WriteFile baseline: %v", err)
	}

	curRes := trajectory.AuditResult{
		Summary: trajectory.AuditSummaryRow{
			Schema: trajectory.AuditSchema,
			Kind:   "summary",
			Integrity: &trajectory.IntegritySummary{
				Enabled:       true,
				TotalFindings: 1,
				Findings: []trajectory.IntegrityFinding{
					{Kind: trajectory.IntegrityKindTestSkipBypass, Severity: "high", TranscriptID: "t1", Detail: "skip"},
				},
			},
		},
		Transcripts: []trajectory.AuditTranscriptRow{
			{Schema: trajectory.AuditSchema, Kind: "session", Source: trajectory.AuditSourceClaude, TranscriptID: "t1", ToolCalls: 12, ToolErrors: 4, UsageRecords: 3, Models: []string{"qwen3.8-new"}},
			{Schema: trajectory.AuditSchema, Kind: "session", Source: trajectory.AuditSourceClaude, TranscriptID: "t2", ToolCalls: 10, UsageRecords: 2, Models: []string{"claude-sonnet"}},
		},
	}
	var curBuf bytes.Buffer
	if err := trajectory.WriteAuditJSONL(&curBuf, curRes); err != nil {
		t.Fatalf("WriteAuditJSONL current: %v", err)
	}
	if err := os.WriteFile(auditPath, curBuf.Bytes(), 0o644); err != nil {
		t.Fatalf("WriteFile current: %v", err)
	}

	var stdout, stderr bytes.Buffer
	code := runTrajectory(&stdout, &stderr, []string{
		"attention",
		"--audit-jsonl", auditPath,
		"--baseline-jsonl", basePath,
		"--budget-minutes", "10",
		"--md", mdPath,
		"--json",
	})
	if code != 0 {
		t.Fatalf("runTrajectory attention exit=%d stderr=%s", code, stderr.String())
	}

	var rep trajectory.AttentionReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("decode AttentionReport: %v\nout=%s", err, stdout.String())
	}
	if rep.Schema != trajectory.AttentionSchema {
		t.Fatalf("schema = %q, want %q", rep.Schema, trajectory.AttentionSchema)
	}
	if rep.ThreadsExamined != 2 {
		t.Fatalf("ThreadsExamined = %d, want 2", rep.ThreadsExamined)
	}
	if len(rep.Briefing) == 0 || rep.Briefing[0].ExemplarSessionID != "t1" {
		t.Fatalf("unexpected briefing: %+v", rep.Briefing)
	}
	mdBytes, err := os.ReadFile(mdPath)
	if err != nil {
		t.Fatalf("ReadFile md: %v", err)
	}
	if !strings.Contains(string(mdBytes), "Thread Attention Briefing") {
		t.Fatalf("unexpected markdown:\n%s", string(mdBytes))
	}

	var mdOut, mdErr bytes.Buffer
	code = runTrajectory(&mdOut, &mdErr, []string{"attention", "--audit-jsonl", auditPath})
	if code != 0 {
		t.Fatalf("runTrajectory attention markdown exit=%d stderr=%s", code, mdErr.String())
	}
	if !strings.Contains(mdOut.String(), "Budgeted Triage Queue") {
		t.Fatalf("expected markdown table on stdout, got:\n%s", mdOut.String())
	}
}
