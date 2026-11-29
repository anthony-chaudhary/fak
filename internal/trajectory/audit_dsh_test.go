package trajectory

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const dshFixtureJSONL = `{"type":"session/header","version":3,"sessionId":"dsh-sess-001","isSeeded":false,"timestamp":"2026-11-06T10:00:00Z"}
{"type":"turn/start","turnId":"t1","timestamp":"2026-11-06T10:00:01Z"}
{"type":"user/message","id":"u1","turnId":"t1","content":"check status","timestamp":"2026-11-06T10:00:01Z"}
{"type":"step/start","stepId":"s1","turnId":"t1","timestamp":"2026-11-06T10:00:02Z"}
{"type":"assistant/message","id":"a1","turnId":"t1","stepId":"s1","model":"deepseek-v3.2","llmMs":420,"ttftMs":85,"decodeMs":300,"usage":{"inputTokens":120,"outputTokens":45,"cacheCreationInputTokens":30,"cacheReadInputTokens":15},"timestamp":"2026-11-06T10:00:03Z"}
{"type":"tool/call","id":"tc1","callId":"c1","toolName":"read_file","turnId":"t1","stepId":"s1","timestamp":"2026-11-06T10:00:04Z"}
{"type":"tool/result","id":"tr1","callId":"c1","toolName":"read_file","toolMs":18,"status":"ok","timestamp":"2026-11-06T10:00:05Z"}
{"type":"subagent/call","id":"sc1","callId":"sub1","toolName":"delegate","depth":1,"turnId":"t1","stepId":"s1","timestamp":"2026-11-06T10:00:06Z"}
{"type":"subagent/result","id":"sr1","callId":"sub1","toolName":"delegate","status":"ok","timestamp":"2026-11-06T10:00:07Z"}
{"type":"step/end","stepId":"s1","turnId":"t1","status":"completed","timestamp":"2026-11-06T10:00:08Z"}
{"type":"turn/end","turnId":"t1","timestamp":"2026-11-06T10:00:09Z"}
`

func TestDSHSessionLogAdapterExactAccountingAndStats(t *testing.T) {
	adapter := DSHSessionLogAdapter{}
	events1, receipt1, err := adapter.Ingest([]byte(dshFixtureJSONL))
	if err != nil {
		t.Fatalf("Ingest() unexpected error: %v", err)
	}
	if receipt1.InputRecords != 11 || receipt1.EmittedEvents != 11 || receipt1.MalformedRecord != 0 {
		t.Fatalf("unexpected receipt counts: %+v", receipt1)
	}

	// Re-parsing must be idempotent.
	events2, receipt2, err := adapter.Ingest([]byte(dshFixtureJSONL))
	if err != nil {
		t.Fatalf("second Ingest() unexpected error: %v", err)
	}
	if receipt1.SourceDigest != receipt2.SourceDigest || len(events1) != len(events2) {
		t.Fatalf("idempotency mismatch: receipt1=%+v receipt2=%+v", receipt1, receipt2)
	}
	for i := range events1 {
		if events1[i].ID != events2[i].ID || events1[i].Source.RawDigest != events2[i].Source.RawDigest {
			t.Fatalf("event %d not idempotent: %+v vs %+v", i, events1[i], events2[i])
		}
	}

	stats, tokens, models, err := ComputeDSHSessionStats([]byte(dshFixtureJSONL))
	if err != nil {
		t.Fatalf("ComputeDSHSessionStats() error: %v", err)
	}
	if stats.Turns != 1 || stats.Steps != 1 || stats.LLMMs != 420 || stats.ToolMs != 18 ||
		stats.TTFTMs != 85 || stats.TTFTSteps != 1 || stats.DecodeMs != 300 ||
		stats.DecodeTokens != 45 || stats.SubCalls != 1 || stats.MaxSubDepth != 1 {
		t.Fatalf("unexpected DSHSessionStats: %+v", stats)
	}
	if tokens.InputTokens != 120 || tokens.OutputTokens != 45 ||
		tokens.CacheCreateTokens != 30 || tokens.CacheReadTokens != 15 {
		t.Fatalf("unexpected disjoint tokens: %+v", tokens)
	}
	if len(models) != 1 || models[0] != "deepseek-v3.2" {
		t.Fatalf("unexpected models: %v", models)
	}
}

func TestDSHSessionLogAdapterRefusesUnknownVersionAndShape(t *testing.T) {
	adapter := DSHSessionLogAdapter{}

	unknownVer := `{"type":"session/header","version":99,"sessionId":"s-bad"}`
	_, _, err := adapter.Ingest([]byte(unknownVer))
	if !errors.Is(err, ErrTrajectorySchemaRefused) {
		t.Fatalf("expected ErrTrajectorySchemaRefused for unknown version, got: %v", err)
	}

	unknownType := `{"type":"session/header","version":3,"sessionId":"s-ok"}` + "\n" +
		`{"type":"future/unknown_event","sessionId":"s-ok"}`
	_, receipt, err := adapter.Ingest([]byte(unknownType))
	if !errors.Is(err, ErrTrajectorySchemaRefused) {
		t.Fatalf("expected ErrTrajectorySchemaRefused for unknown event type, got: %v", err)
	}
	if receipt.UnknownKinds["future/unknown_event"] != 1 {
		t.Fatalf("expected unknown kind count=1, got: %+v", receipt.UnknownKinds)
	}
}

func TestDSHSessionLogAdapterCountsMalformedRows(t *testing.T) {
	adapter := DSHSessionLogAdapter{}
	withMalformed := `{"type":"session/header","version":3,"sessionId":"s-mal"}` + "\n" +
		`{not-valid-json` + "\n" +
		`{"type":"turn/end","turnId":"t1","timestamp":"2026-11-06T10:00:09Z"}`

	events, receipt, err := adapter.Ingest([]byte(withMalformed))
	if err != nil {
		t.Fatalf("Ingest() unexpected error on malformed row: %v", err)
	}
	if receipt.InputRecords != 3 || receipt.MalformedRecord != 1 || receipt.EmittedEvents != 2 {
		t.Fatalf("unexpected receipt for malformed row: %+v", receipt)
	}
	if len(events) != 2 {
		t.Fatalf("expected 2 valid events, got %d", len(events))
	}
}

func TestDSHSessionLogDiscoveryDefaultSourcesAndEnv(t *testing.T) {
	customRoot := filepath.Join(t.TempDir(), "custom-dsh-sessions")
	t.Setenv("DSH_SESSION_ROOT", customRoot)

	sources := DefaultAuditSources()
	var found *AuditSource
	for i := range sources {
		if sources[i].Name == AuditSourceDSH {
			found = &sources[i]
			break
		}
	}
	if found == nil {
		t.Fatalf("DefaultAuditSources() missing %q source", AuditSourceDSH)
	}
	if found.Root != customRoot || found.RootLabel != "dsh/sessions" {
		t.Fatalf("unexpected DSH source: %+v", *found)
	}
}

func TestDSHSessionLogDiscoverySeededAndAbsentRoots(t *testing.T) {
	tmp := t.TempDir()
	dshRoot := filepath.Join(tmp, "dsh-sessions")
	sessionDir := filepath.Join(dshRoot, "--work-fak--", "dsh-sess-001")
	if err := os.MkdirAll(sessionDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sessionDir, "session.v3.jsonl"), []byte(dshFixtureJSONL), 0o644); err != nil {
		t.Fatal(err)
	}

	// Also seed an absent Claude root to verify missing root is data, not error, and buckets stay disjoint.
	absentClaude := filepath.Join(tmp, "absent-claude")
	res, err := RunAudit(AuditOptions{
		Sources: []AuditSource{
			{Name: AuditSourceClaude, Root: absentClaude, RootLabel: "claude/projects"},
			{Name: AuditSourceDSH, Root: dshRoot, RootLabel: "dsh/sessions"},
		},
	})
	if err != nil {
		t.Fatalf("RunAudit() error: %v", err)
	}

	var claudeDenom, dshDenom *AuditDenominatorRow
	for i := range res.Denominators {
		switch res.Denominators[i].Source {
		case AuditSourceClaude:
			claudeDenom = &res.Denominators[i]
		case AuditSourceDSH:
			dshDenom = &res.Denominators[i]
		}
	}
	if claudeDenom == nil || claudeDenom.RootPresent {
		t.Fatalf("expected absent claude root, got %+v", claudeDenom)
	}
	if dshDenom == nil || !dshDenom.RootPresent || dshDenom.FilesDiscovered != 1 || dshDenom.FilesScanned != 1 {
		t.Fatalf("unexpected dsh denominator: %+v", dshDenom)
	}
	if dshDenom.RefusedRecords != 0 || dshDenom.UsageRecordsApplied != 1 {
		t.Fatalf("unexpected dsh usage/refusal counts: %+v", dshDenom)
	}
	if len(res.Transcripts) != 1 {
		t.Fatalf("expected 1 transcript, got %d", len(res.Transcripts))
	}
	row := res.Transcripts[0]
	if row.Source != AuditSourceDSH || row.TranscriptID != "dsh-sess-001" {
		t.Fatalf("unexpected transcript identity: %+v", row)
	}
	if row.Tokens.InputTokens != 120 || row.Tokens.OutputTokens != 45 ||
		row.Tokens.CacheCreateTokens != 30 || row.Tokens.CacheReadTokens != 15 {
		t.Fatalf("unexpected transcript tokens: %+v", row.Tokens)
	}
	if row.ToolCalls != 2 || row.ToolErrors != 0 {
		t.Fatalf("unexpected tool counts: calls=%d errors=%d", row.ToolCalls, row.ToolErrors)
	}

	// Verify unknown shape in DSH root records refusal without crashing audit.
	badDir := filepath.Join(dshRoot, "--work-fak--", "dsh-sess-bad")
	if err := os.MkdirAll(badDir, 0o755); err != nil {
		t.Fatal(err)
	}
	badFile := filepath.Join(badDir, "session.v99.jsonl")
	if err := os.WriteFile(badFile, []byte(`{"type":"session/header","version":99,"sessionId":"bad"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	resBad, err := RunAudit(AuditOptions{
		Sources: []AuditSource{{Name: AuditSourceDSH, Root: dshRoot, RootLabel: "dsh/sessions"}},
	})
	if err != nil {
		t.Fatalf("RunAudit() with bad DSH file returned error: %v", err)
	}
	foundRefusal := false
	for _, r := range resBad.Refusals {
		if strings.Contains(r.Code, "TRAJECTORY_SCHEMA_REFUSED") {
			foundRefusal = true
			break
		}
	}
	if !foundRefusal {
		t.Fatalf("expected TRAJECTORY_SCHEMA_REFUSED refusal, got %+v", resBad.Refusals)
	}
}
