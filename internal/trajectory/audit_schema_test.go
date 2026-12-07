package trajectory

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestAuditSchemaDriftGolden(t *testing.T) {
	root := filepath.Join("testdata", "audit", "issue-9564", "current")
	baseline := auditSchemaFixtureBaselineV1(t)
	result, err := RunAudit(AuditOptions{
		SchemaBaseline: &baseline,
		Sources: []AuditSource{
			{Name: AuditSourceClaude, Root: filepath.Join(root, "claude", "projects"), RootLabel: "claude/projects"},
			{Name: AuditSourceCodex, Root: filepath.Join(root, "codex", "sessions"), RootLabel: "codex/sessions"},
		},
	})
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
	wantStr := strings.ReplaceAll(string(want), "\r\n", "\n")
	if strings.TrimSpace(got) != strings.TrimSpace(wantStr) {
		t.Fatalf("schema drift report changed\n--- got ---\n%s\n--- want ---\n%s", got, wantStr)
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

func TestAuditSchemaDefaultBaselineClaude21335AndCodex01592(t *testing.T) {
	claudeRoot := t.TempDir()
	claudeLines := []string{
		`{"type":"launched"}`,
		`{"type":"started","agentId":"a1","key":"k1","label":"worker","phase":"run"}`,
		`{"type":"session-owner","sessionId":"s-21335","accountUuid":"acct","organizationUuid":"org"}`,
		`{"type":"agent-name","sessionId":"s-21335","agentName":"worker"}`,
		`{"type":"mode","sessionId":"s-21335","mode":"auto"}`,
		`{"type":"atis-latch","sessionId":"s-21335","atis":"on"}`,
		`{"type":"custom-title","sessionId":"s-21335","customTitle":"audit"}`,
		`{"type":"tools-used","sessionId":"s-21335","tools":["Read"]}`,
		`{"type":"queue-operation","sessionId":"s-21335","operation":"enqueue","timestamp":"2026-12-06T00:00:00Z"}`,
		`{"type":"api-request-shape","sessionId":"s-21335","shapeHash":"h1","shape":{"system":[],"tools":[]},"timestamp":"2026-12-06T00:00:01Z","version":"2.1.335"}`,
		`{"type":"api-request-blob","sessionId":"s-21335","hash":"b1","message":{"role":"user","content":"hi"}}`,
		`{"type":"api-request","sessionId":"s-21335","id":"r1","shapeHash":"h1","params":{"model":"claude-opus-5-5","max_tokens":1024},"timestamp":"2026-12-06T00:00:01Z","version":"2.1.335"}`,
		`{"type":"user","sessionId":"s-21335","timestamp":"2026-12-06T00:00:02Z","version":"2.1.335","cwd":"c:/work/fak","uuid":"u1","parentUuid":null,"message":{"role":"user","content":"hi"},"toolUseResult":{"stdout":"ok","customDynamicKey":123}}`,
		`{"type":"assistant","sessionId":"s-21335","timestamp":"2026-12-06T00:00:03Z","version":"2.1.335","uuid":"a1","parentUuid":"u1","requestId":"req-1","wireIngestContext":{"toolu_01ABC":{"cwd":"c:/work/fak"}},"message":{"id":"m1","type":"message","role":"assistant","model":"claude-opus-5-5","stop_reason":"end_turn","stop_sequence":null,"content":[{"type":"text","text":"done"}],"usage":{"input_tokens":10,"output_tokens":5,"cache_read_input_tokens":100,"cache_creation_input_tokens":20,"service_tier":"standard"}}}`,
		`{"type":"attachment","sessionId":"s-21335","timestamp":"2026-12-06T00:00:04Z","version":"2.1.335","attachment":{"type":"hook_success","hookEvent":"PostToolUse","durationMs":12,"data":{"arbitrary_user_key":"value"}}}`,
		`{"type":"file-history-snapshot","messageId":"m1","isSnapshotUpdate":false,"snapshot":{"messageId":"m1","timestamp":"2026-12-06T00:00:04Z","trackedFileBackups":{"C:\\Users\\secret\\private.txt":{"version":1}}}}`,
		`{"type":"file-history-delta","messageId":"m1","snapshotMessageId":"m1","trackingPath":"a.go","timestamp":"2026-12-06T00:00:04Z","backup":{"backupFileName":null,"backupTime":"2026-12-06T00:00:04Z","realParentDir":"c:/work/fak","version":1}}`,
		`{"type":"system","sessionId":"s-21335","timestamp":"2026-12-06T00:00:05Z","version":"2.1.335","subtype":"turn_duration","level":"info"}`,
		`{"type":"cost-state","sessionId":"s-21335","totalCostUSD":0.01,"modelUsage":{"claude-opus-5-5":{"inputTokens":10}}}`,
		`{"type":"last-prompt","sessionId":"s-21335","lastPrompt":"hi","leafUuid":"a1"}`,
		`{"type":"result","sessionId":"s-21335","agentId":"a1","key":"k1","result":{"ok":true},"toolsUsed":["Read"]}`,
	}
	if err := os.WriteFile(filepath.Join(claudeRoot, "s-21335.jsonl"), []byte(strings.Join(claudeLines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	codexRoot := t.TempDir()
	codexLines := []string{
		`{"timestamp":"2026-12-06T00:01:00Z","type":"session_meta","ordinal":0,"payload":{"id":"cx-01592","session_id":"cx-01592","cli_version":"0.159.2","model_provider":"fak","cwd":"c:/work/fak","originator":"codex_exec","source":"exec"}}`,
		`{"timestamp":"2026-12-06T00:01:01Z","type":"world_state","ordinal":1,"payload":{"full":true,"state":{"model":"gpt-6-astra","git_attribution":true}}}`,
		`{"timestamp":"2026-12-06T00:01:02Z","type":"turn_context","ordinal":2,"payload":{"model":"gpt-6-astra","turn_id":"t1","cwd":"c:/work/fak","effort":"medium","approval_policy":"never"}}`,
		`{"timestamp":"2026-12-06T00:01:03Z","type":"event_msg","ordinal":3,"payload":{"type":"task_started","turn_id":"t1","started_at":1796515263}}`,
		`{"timestamp":"2026-12-06T00:01:04Z","type":"response_item","ordinal":4,"payload":{"type":"message","role":"user","id":"m1","content":[{"type":"input_text","text":"ping"}]}}`,
		`{"timestamp":"2026-12-06T00:01:05Z","type":"event_msg","ordinal":5,"payload":{"type":"item_completed","turn_id":"t1","thread_id":"cx-01592","item":{"id":"m1","type":"UserMessage","content":[]}}}`,
		`{"timestamp":"2026-12-06T00:01:06Z","type":"event_msg","ordinal":6,"payload":{"type":"task_complete","turn_id":"t1","last_agent_message":null,"error":{"message":"Missing environment variable: OPENAI_API_KEY","codex_error_info":"other"}}}`,
	}
	if err := os.WriteFile(filepath.Join(codexRoot, "cx-01592.jsonl"), []byte(strings.Join(codexLines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	result, err := RunAudit(AuditOptions{Sources: []AuditSource{
		{Name: AuditSourceClaude, Root: claudeRoot, RootLabel: "claude/projects"},
		{Name: AuditSourceCodex, Root: codexRoot, RootLabel: "codex/sessions"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Refusals) != 0 {
		t.Fatalf("refusals = %+v, want 0", result.Refusals)
	}
	if result.ConclusionStatus.BreakingSchemaDrift != 0 || result.ConclusionStatus.SchemaDriftCount != 0 {
		t.Fatalf("schema drift = %+v (rows=%+v), want 0/0", result.ConclusionStatus, result.SchemaDrift)
	}
	for _, ev := range result.EventSchemas {
		for _, f := range ev.Fields {
			for _, forbidden := range []string{"toolu_01ABC", "private.txt", "arbitrary_user_key", "customDynamicKey"} {
				if strings.Contains(f.Path, forbidden) {
					t.Fatalf("opaque field leaked dynamic key %q in %s/%s: %s", forbidden, ev.Source, ev.EventType, f.Path)
				}
			}
		}
	}
}

func TestAuditSchemaDefaultBaselineDetectsBreakingDrift(t *testing.T) {
	claudeRoot := t.TempDir()
	claudeLines := []string{
		`{"type":"user","sessionId":"s-drift","timestamp":"2026-12-06T00:00:00Z","message":{"content":"hi"}}`,
		`{"type":"assistant","sessionId":"s-drift","timestamp":1796515201,"message":{"id":"m1","model":"claude-opus-5-5","usage":{"input_tokens":1,"output_tokens":1,"cache_read_input_tokens":0,"cache_creation_input_tokens":0},"content":[]}}`,
		`{"type":"brand-new-unmapped-event","sessionId":"s-drift","timestamp":"2026-12-06T00:00:02Z"}`,
	}
	if err := os.WriteFile(filepath.Join(claudeRoot, "s-drift.jsonl"), []byte(strings.Join(claudeLines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	result, err := RunAudit(AuditOptions{Sources: []AuditSource{
		{Name: AuditSourceClaude, Root: claudeRoot, RootLabel: "claude/projects"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if result.ConclusionStatus.BreakingSchemaDrift != 2 {
		t.Fatalf("breaking schema drift = %d (rows=%+v), want 2 (timestamp type mismatch + brand-new-unmapped-event)", result.ConclusionStatus.BreakingSchemaDrift, result.SchemaDrift)
	}
}

func TestAuditSchemaLive24HReadOnly(t *testing.T) {
	if os.Getenv("FAK_VERIFY_LIVE_24H_SCHEMA") != "1" {
		t.Skip("set FAK_VERIFY_LIVE_24H_SCHEMA=1 to verify against local 24h transcripts")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	result, err := RunAudit(AuditOptions{
		Since: 24 * time.Hour,
		Sources: []AuditSource{
			{Name: AuditSourceClaude, Root: filepath.Join(home, ".claude", "projects"), RootLabel: "claude/projects"},
			{Name: AuditSourceCodex, Root: filepath.Join(home, ".codex", "sessions"), RootLabel: "codex/sessions"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("live 24h: files=%d records=%d refusals=%d drift=%d breaking=%d",
		result.Summary.FilesScanned, result.Summary.Records, len(result.Refusals),
		result.ConclusionStatus.SchemaDriftCount, result.ConclusionStatus.BreakingSchemaDrift)
	for _, d := range result.SchemaDrift {
		t.Logf("drift: %s/%s change=%s compat=%s breaking=%v additive=%v",
			d.Source, d.EventType, d.Change, d.Compatibility, d.BreakingChanges, d.AdditiveFields)
	}
	if result.ConclusionStatus.BreakingSchemaDrift != 0 {
		t.Fatalf("live 24h breaking schema drift = %d, want 0", result.ConclusionStatus.BreakingSchemaDrift)
	}
}

func auditSchemaFixtureBaselineV1(t *testing.T) AuditSchemaBaseline {
	t.Helper()
	const raw = `{
  "schema": "fak-trajectory-schema-baseline/1",
  "events": [
    {
      "source": "claude",
      "event_type": "assistant",
      "builds": [{"provider": "anthropic", "provider_build": "messages-v1", "harness": "claude", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.message", "types": ["object"]},
        {"path": "$.message.content", "types": ["array"]},
        {"path": "$.message.id", "types": ["string"]},
        {"path": "$.message.model", "types": ["string"]},
        {"path": "$.message.usage", "types": ["object"]},
        {"path": "$.message.usage.cache_creation_input_tokens", "types": ["number"]},
        {"path": "$.message.usage.cache_read_input_tokens", "types": ["number"]},
        {"path": "$.message.usage.input_tokens", "types": ["number"]},
        {"path": "$.message.usage.output_tokens", "types": ["number"]},
        {"path": "$.provider", "types": ["string"]},
        {"path": "$.provider_version", "types": ["string"]},
        {"path": "$.sessionId", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]},
        {"path": "$.version", "types": ["string"]}
      ]
    },
    {
      "source": "claude",
      "event_type": "attachment",
      "builds": [{"provider": "anthropic", "provider_build": "messages-v1", "harness": "claude", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.attachment", "types": ["object"]},
        {"path": "$.attachment.durationMs", "types": ["number"]},
        {"path": "$.attachment.hookEvent", "types": ["string"]},
        {"path": "$.attachment.type", "types": ["string"]},
        {"path": "$.provider", "types": ["string"]},
        {"path": "$.provider_version", "types": ["string"]},
        {"path": "$.sessionId", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]},
        {"path": "$.version", "types": ["string"]}
      ]
    },
    {
      "source": "claude",
      "event_type": "user",
      "builds": [{"provider": "anthropic", "provider_build": "messages-v1", "harness": "claude", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.message", "types": ["object"]},
        {"path": "$.message.content", "types": ["array", "string"]},
        {"path": "$.provider", "types": ["string"]},
        {"path": "$.provider_version", "types": ["string"]},
        {"path": "$.sessionId", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]},
        {"path": "$.version", "types": ["string"]}
      ]
    },
    {
      "source": "codex",
      "event_type": "event_msg:token_count",
      "builds": [{"provider": "openai", "provider_build": "responses-v1", "harness": "codex", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.payload", "types": ["object"]},
        {"path": "$.payload.info", "types": ["object"]},
        {"path": "$.payload.info.last_token_usage", "types": ["object"]},
        {"path": "$.payload.info.last_token_usage.cache_write_input_tokens", "types": ["number"]},
        {"path": "$.payload.info.last_token_usage.cached_input_tokens", "types": ["number"]},
        {"path": "$.payload.info.last_token_usage.input_tokens", "types": ["number"]},
        {"path": "$.payload.info.last_token_usage.output_tokens", "types": ["number"]},
        {"path": "$.payload.info.last_token_usage.reasoning_output_tokens", "types": ["number"]},
        {"path": "$.payload.info.last_token_usage.total_tokens", "types": ["number"]},
        {"path": "$.payload.info.total_token_usage", "types": ["object"]},
        {"path": "$.payload.info.total_token_usage.cache_write_input_tokens", "types": ["number"]},
        {"path": "$.payload.info.total_token_usage.cached_input_tokens", "types": ["number"]},
        {"path": "$.payload.info.total_token_usage.input_tokens", "types": ["number"]},
        {"path": "$.payload.info.total_token_usage.output_tokens", "types": ["number"]},
        {"path": "$.payload.info.total_token_usage.reasoning_output_tokens", "types": ["number"]},
        {"path": "$.payload.info.total_token_usage.total_tokens", "types": ["number"]},
        {"path": "$.payload.type", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]}
      ]
    },
    {
      "source": "codex",
      "event_type": "response_item:custom_tool_call",
      "builds": [{"provider": "openai", "provider_build": "responses-v1", "harness": "codex", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.payload", "types": ["object"]},
        {"path": "$.payload.call_id", "types": ["string"]},
        {"path": "$.payload.input", "types": ["string"]},
        {"path": "$.payload.name", "types": ["string"]},
        {"path": "$.payload.status", "types": ["string"]},
        {"path": "$.payload.type", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]}
      ]
    },
    {
      "source": "codex",
      "event_type": "response_item:custom_tool_call_output",
      "builds": [{"provider": "openai", "provider_build": "responses-v1", "harness": "codex", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.payload", "types": ["object"]},
        {"path": "$.payload.call_id", "types": ["string"]},
        {"path": "$.payload.output", "types": ["array"]},
        {"path": "$.payload.type", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]}
      ]
    },
    {
      "source": "codex",
      "event_type": "response_item:function_call",
      "builds": [{"provider": "openai", "provider_build": "responses-v1", "harness": "codex", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.payload", "types": ["object"]},
        {"path": "$.payload.arguments", "types": ["string"]},
        {"path": "$.payload.call_id", "types": ["string"]},
        {"path": "$.payload.name", "types": ["string"]},
        {"path": "$.payload.type", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]}
      ]
    },
    {
      "source": "codex",
      "event_type": "response_item:function_call_output",
      "builds": [{"provider": "openai", "provider_build": "responses-v1", "harness": "codex", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.payload", "types": ["object"]},
        {"path": "$.payload.call_id", "types": ["string"]},
        {"path": "$.payload.output", "types": ["string"]},
        {"path": "$.payload.type", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]}
      ]
    },
    {
      "source": "codex",
      "event_type": "session_meta",
      "builds": [{"provider": "openai", "provider_build": "responses-v1", "harness": "codex", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.payload", "types": ["object"]},
        {"path": "$.payload.cli_version", "types": ["string"]},
        {"path": "$.payload.id", "types": ["string"]},
        {"path": "$.payload.model_provider", "types": ["string"]},
        {"path": "$.payload.provider_version", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]}
      ]
    },
    {
      "source": "codex",
      "event_type": "turn_context",
      "builds": [{"provider": "openai", "provider_build": "responses-v1", "harness": "codex", "harness_build": "1.0.0-fixture"}],
      "fields": [
        {"path": "$", "types": ["object"]},
        {"path": "$.payload", "types": ["object"]},
        {"path": "$.payload.model", "types": ["string"]},
        {"path": "$.payload.turn_id", "types": ["string"]},
        {"path": "$.timestamp", "types": ["string"]},
        {"path": "$.type", "types": ["string"]}
      ]
    }
  ]
}`
	baseline, err := DecodeAuditSchemaBaseline(strings.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	return baseline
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
