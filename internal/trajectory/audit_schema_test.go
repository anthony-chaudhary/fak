package trajectory

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAuditSchemaDriftGolden(t *testing.T) {
	root := filepath.Join("testdata", "audit", "issue-9564", "current")
	result, err := RunAudit(AuditOptions{Sources: []AuditSource{
		{Name: AuditSourceClaude, Root: filepath.Join(root, "claude", "projects"), RootLabel: "claude/projects"},
		{Name: AuditSourceCodex, Root: filepath.Join(root, "codex", "sessions"), RootLabel: "codex/sessions"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Refusals) != 0 {
		t.Fatalf("schema drift fixture must remain parseable: %+v", result.Refusals)
	}
	if result.ConclusionStatus.SchemaDriftCount != 5 || result.ConclusionStatus.BreakingSchemaDrift != 4 {
		t.Fatalf("schema drift status = %+v, want 5 changes / 4 breaking", result.ConclusionStatus)
	}
	assertAuditBuildIdentity(t, result, AuditSourceClaude, AuditBuildIdentity{
		Provider: "anthropic", ProviderBuild: "messages-v2", Harness: "claude", HarnessBuild: "2.0.0-fixture",
	})
	assertAuditBuildIdentity(t, result, AuditSourceCodex, AuditBuildIdentity{
		Provider: "openai", ProviderBuild: "responses-v2", Harness: "codex", HarnessBuild: "2.0.0-fixture",
	})

	var jsonl bytes.Buffer
	if err := WriteAuditJSONL(&jsonl, result); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		`"kind":"event_schema"`, `"kind":"schema_drift"`, `"provider_build":"responses-v2"`,
		`"compatibility":"additive"`, `"compatibility":"breaking"`,
		`"parser_surface":"internal/trajectory/audit_parse.go:parseCodexAuditRecord"`,
		`"fixture_surface":"internal/trajectory/testdata/audit/claude/projects"`,
	} {
		if !strings.Contains(jsonl.String(), want) {
			t.Fatalf("schema audit JSONL missing %s:\n%s", want, jsonl.String())
		}
	}

	var markdown bytes.Buffer
	if err := WriteAuditMarkdown(&markdown, result); err != nil {
		t.Fatal(err)
	}
	got := auditMarkdownSection(t, markdown.String(), "## Transcript schema drift", "## Transcript storage and telemetry overhead")
	want, err := os.ReadFile(filepath.Join("testdata", "audit", "issue-9564", "schema-drift.golden.md"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(got) != strings.TrimSpace(string(want)) {
		t.Fatalf("schema drift report changed\n--- got ---\n%s\n--- want ---\n%s", got, want)
	}
}

func TestAuditSchemaBaselineRejectsUnknownVersion(t *testing.T) {
	_, err := DecodeAuditSchemaBaseline(strings.NewReader(`{"schema":"fak-trajectory-schema-baseline/2","events":[]}`))
	if err == nil || !strings.Contains(err.Error(), "has no reader") {
		t.Fatalf("unknown baseline version error = %v", err)
	}
}

func TestAuditClaudePerToolErrorsMatchProtocolEnvelope(t *testing.T) {
	const sessionID = "per-tool-envelope"
	lines := []string{
		`{"sessionId":"` + sessionID + `","type":"assistant","message":{"content":[` +
			`{"type":"tool_use","id":"bash-explicit-ok","name":"Bash","input":{}},` +
			`{"type":"tool_use","id":"bash-implicit-ok","name":"Bash","input":{}},` +
			`{"type":"tool_use","id":"bash-failure","name":"Bash","input":{}},` +
			`{"type":"tool_use","id":"bash-timeout","name":"Bash","input":{}},` +
			`{"type":"tool_use","id":"read-explicit-ok","name":"Read","input":{}},` +
			`{"type":"tool_use","id":"read-implicit-ok","name":"Read","input":{}},` +
			`{"type":"tool_use","id":"wait-poll","name":"wait_agent","input":{}}]}}`,
		`{"sessionId":"` + sessionID + `","type":"user","message":{"content":[` +
			`{"type":"tool_result","tool_use_id":"bash-explicit-ok","is_error":false,"content":{"nested":{"exit_code":1}}},` +
			`{"type":"tool_result","tool_use_id":"bash-implicit-ok","content":"{\"is_error\":true}"},` +
			`{"type":"tool_result","tool_use_id":"read-explicit-ok","is_error":false,"content":{"nested":{"status":"failed"}}},` +
			`{"type":"tool_result","tool_use_id":"read-implicit-ok","content":"{\"exit_code\":1}"},` +
			`{"type":"tool_result","tool_use_id":"bash-failure","is_error":true,"content":"ordinary bash failure"},` +
			`{"type":"tool_result","tool_use_id":"bash-timeout","is_error":true,"content":{"status":"timed_out"}},` +
			`{"type":"tool_result","tool_use_id":"read-failure","is_error":true,"content":"missing file"},` +
			`{"type":"tool_result","tool_use_id":"wait-poll","is_error":true,"content":{"status":"timed_out"}}]}}`,
		`{"sessionId":"` + sessionID + `","type":"assistant","message":{"content":[` +
			`{"type":"tool_use","id":"read-failure","name":"Read","input":{}}]}}`,
	}
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "session.jsonl"), []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	result, err := RunAudit(AuditOptions{Sources: []AuditSource{{
		Name: AuditSourceClaude, Root: root, RootLabel: "claude/projects",
	}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Refusals) != 0 {
		t.Fatalf("protocol-envelope fixture must remain parseable: %+v", result.Refusals)
	}

	rows := make(map[string]AuditToolResultRow, 3)
	summedErrors := 0
	for _, row := range result.Summary.ToolResults {
		summedErrors += row.Errors
		if _, duplicate := rows[row.Name]; duplicate {
			t.Fatalf("duplicate per-tool outcome row for %q: %+v", row.Name, result.Summary.ToolResults)
		}
		rows[row.Name] = row
	}
	if summedErrors != result.Summary.ToolErrors || result.Summary.ToolErrors != 3 {
		t.Fatalf("per-tool errors = %d, summary tool errors = %d, want 3/3: %+v", summedErrors, result.Summary.ToolErrors, result.Summary.ToolResults)
	}
	want := map[string]AuditToolResultRow{
		"Bash":       {Results: 4, Success: 2, Errors: 2, Timeouts: 1},
		"Read":       {Results: 3, Success: 2, Errors: 1},
		"wait_agent": {Results: 1, Timeouts: 1},
	}
	if len(rows) != len(want) {
		t.Fatalf("per-tool outcome rows = %+v, want exactly Bash, Read, and wait_agent", result.Summary.ToolResults)
	}
	for name, expected := range want {
		got, ok := rows[name]
		if !ok || got.Results != expected.Results || got.Success != expected.Success || got.Errors != expected.Errors || got.Timeouts != expected.Timeouts {
			t.Errorf("%s outcomes = %+v, want results=%d success=%d errors=%d timeouts=%d", name, got, expected.Results, expected.Success, expected.Errors, expected.Timeouts)
		}
	}
	if result.Summary.ExpectedWaitTimeouts != 1 {
		t.Fatalf("expected wait timeouts = %d, want 1", result.Summary.ExpectedWaitTimeouts)
	}
}

func assertAuditBuildIdentity(t *testing.T, result AuditResult, source string, want AuditBuildIdentity) {
	t.Helper()
	row := auditSession(t, result, source)
	for _, identity := range row.BuildIdentities {
		if identity == want {
			return
		}
	}
	t.Fatalf("%s build identities = %+v, want %+v", source, row.BuildIdentities, want)
}

func auditMarkdownSection(t *testing.T, markdown, start, end string) string {
	t.Helper()
	startIndex := strings.Index(markdown, start)
	if startIndex < 0 {
		t.Fatalf("markdown missing %q:\n%s", start, markdown)
	}
	endIndex := strings.Index(markdown[startIndex:], end)
	if endIndex < 0 {
		return markdown[startIndex:]
	}
	return strings.TrimSpace(markdown[startIndex : startIndex+endIndex])
}
