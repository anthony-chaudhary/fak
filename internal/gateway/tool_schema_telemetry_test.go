package gateway

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestToolSchemaTelemetryWitness(t *testing.T) {

	schemas := []ToolSchemaDeclaration{
		{
			Name: "search_kb",
			ParamTypes: map[string]string{
				"query": "string",
				"limit": "number",
			},
			Required: []string{"query"},
		},
	}

	tracker := NewToolSchemaTelemetryTracker(schemas)

	secretQuery := "SECRET_PROMPT_PAYLOAD_ACCOUNT_NUMBER_98765"
	secretMalformed := "SECRET_BROKEN_SYNTAX_KEY_4321"

	_, _ = tracker.AuditToolCall("search_kb", "{query: '"+secretMalformed+"'}") // unquoted JSON key -> invalid JSON

	_, _ = tracker.AuditToolCall("super_secret_tool", `{"action":"execute"}`)

	_, _ = tracker.AuditToolCall("search_kb", `{"limit": 10}`)

	_, _ = tracker.AuditToolCall("search_kb", `{"query":"`+secretQuery+`", "limit": "not_a_number"}`)

	_, _ = tracker.AuditToolCall("search_kb", `{"query":"`+secretQuery+`", "limit": 5}`)

	counts := tracker.Counts()
	if counts[ToolConformanceInvalidJSON] != 1 {
		t.Fatalf("expected 1 invalid_json, got %d", counts[ToolConformanceInvalidJSON])
	}
	if counts[ToolConformanceUnknownTool] != 1 {
		t.Fatalf("expected 1 unknown_tool, got %d", counts[ToolConformanceUnknownTool])
	}
	if counts[ToolConformanceSchemaMismatch] != 2 {
		t.Fatalf("expected 2 schema_mismatch, got %d", counts[ToolConformanceSchemaMismatch])
	}
	if counts[ToolConformanceValid] != 1 {
		t.Fatalf("expected 1 valid, got %d", counts[ToolConformanceValid])
	}

	events := tracker.Events()
	eventsJSON, err := json.Marshal(events)
	if err != nil {
		t.Fatal(err)
	}

	logStr := string(eventsJSON)
	if strings.Contains(logStr, secretQuery) {
		t.Fatalf("privacy violation: telemetry logs contain secret query value %q", secretQuery)
	}
	if strings.Contains(logStr, secretMalformed) {
		t.Fatalf("privacy violation: telemetry logs contain malformed secret %q", secretMalformed)
	}
	if strings.Contains(logStr, "not_a_number") {
		t.Fatalf("privacy violation: telemetry logs contain supplied parameter value %q", "not_a_number")
	}

	if !strings.Contains(logStr, "search_kb") {
		t.Fatal("expected log to contain tool name search_kb")
	}
	if !strings.Contains(logStr, "type_mismatch:limit") {
		t.Fatal("expected log to contain structural violation code type_mismatch:limit")
	}
}
