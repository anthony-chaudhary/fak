package gateway

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestStripSchemaKeywordsJSON(t *testing.T) {
	raw := json.RawMessage(`{
		"$schema": "http://json-schema.org/draft-07/schema#",
		"type": "object",
		"properties": {
			"name": {"type": "string"},
			"additionalProperties": {"type": "boolean"},
			"nested": {
				"type": "object",
				"properties": {"count": {"type": "integer"}},
				"additionalProperties": false
			}
		},
		"required": ["name"],
		"additionalProperties": false
	}`)

	stripped := StripSchemaKeywordsJSON(raw, true)
	var doc map[string]any
	if err := json.Unmarshal(stripped, &doc); err != nil {
		t.Fatalf("unmarshal stripped: %v", err)
	}
	if _, ok := doc["$schema"]; ok {
		t.Fatalf("root $schema should be stripped: %s", stripped)
	}
	if _, ok := doc["additionalProperties"]; ok {
		t.Fatalf("root additionalProperties should be stripped: %s", stripped)
	}
	props := doc["properties"].(map[string]any)
	if _, ok := props["additionalProperties"]; !ok {
		t.Fatalf("property literally named additionalProperties inside properties map must be preserved: %s", stripped)
	}
	nested := props["nested"].(map[string]any)
	if _, ok := nested["additionalProperties"]; ok {
		t.Fatalf("nested additionalProperties should be stripped: %s", stripped)
	}

	// Strict mode preserves additionalProperties while still stripping $schema.
	strictOut := StripSchemaKeywordsJSON(raw, false)
	var strictDoc map[string]any
	if err := json.Unmarshal(strictOut, &strictDoc); err != nil {
		t.Fatalf("unmarshal strictOut: %v", err)
	}
	if _, ok := strictDoc["$schema"]; ok {
		t.Fatalf("strictOut $schema should be stripped: %s", strictOut)
	}
	if ap, ok := strictDoc["additionalProperties"].(bool); !ok || ap {
		t.Fatalf("strictOut additionalProperties should be preserved as false, got %v", strictDoc["additionalProperties"])
	}
}

func TestStripToolDescriptorSchemasAndSizeReduction(t *testing.T) {
	raw := []map[string]any{
		{
			"name":        "sample_tool",
			"inputSchema": json.RawMessage(`{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"path":{"type":"string"},"opts":{"type":"object","properties":{"recursive":{"type":"boolean"}},"additionalProperties":false}},"additionalProperties":false}`),
		},
	}
	beforeBytes, _ := json.Marshal(raw)
	stripped := StripToolDescriptorSchemas(raw)
	afterBytes, _ := json.Marshal(stripped)

	if strings.Contains(string(afterBytes), "$schema") || strings.Contains(string(afterBytes), "additionalProperties") {
		t.Fatalf("stripped descriptor still contains forbidden keywords: %s", afterBytes)
	}
	savedPct := float64(len(beforeBytes)-len(afterBytes)) * 100.0 / float64(len(beforeBytes))
	if savedPct < 15.0 {
		t.Fatalf("expected >=15%% schema byte reduction, got %.2f%% (before=%d after=%d)", savedPct, len(beforeBytes), len(afterBytes))
	}
}

func TestHandleMCPToolsListStripsSchemaKeywordsByDefault(t *testing.T) {
	srv := &Server{}
	res, rerr := srv.handleMCPToolsList(context.Background(), nil)
	if rerr != nil {
		t.Fatalf("handleMCPToolsList: %v", rerr)
	}
	b, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("marshal result: %v", err)
	}
	if strings.Contains(string(b), `"$schema"`) {
		t.Fatalf("tools/list response unexpectedly contains $schema")
	}
	if strings.Contains(string(b), `"additionalProperties"`) {
		t.Fatalf("tools/list response unexpectedly contains additionalProperties")
	}
}

func TestCanonicalizeToolDefsStripsNonStrictSchemas(t *testing.T) {
	strictTrue := true
	defs := []agent.ToolDef{
		{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:       "alpha",
				Parameters: json.RawMessage(`{"$schema":"http://json-schema.org/draft-07/schema#","type":"object","properties":{"x":{"type":"string"}},"additionalProperties":false}`),
			},
		},
		{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:       "beta_strict",
				Strict:     &strictTrue,
				Parameters: json.RawMessage(`{"$schema":"http://json-schema.org/draft-07/schema#","type":"object","properties":{"y":{"type":"string"}},"additionalProperties":false}`),
			},
		},
	}
	got := CanonicalizeToolDefs(defs)
	if strings.Contains(string(got[0].Function.Parameters), "$schema") || strings.Contains(string(got[0].Function.Parameters), "additionalProperties") {
		t.Fatalf("non-strict tool parameters still contain $schema/additionalProperties: %s", got[0].Function.Parameters)
	}
	if strings.Contains(string(got[1].Function.Parameters), "$schema") {
		t.Fatalf("strict tool parameters still contain $schema: %s", got[1].Function.Parameters)
	}
	if !strings.Contains(string(got[1].Function.Parameters), `"additionalProperties":false`) {
		t.Fatalf("strict tool parameters should preserve additionalProperties:false: %s", got[1].Function.Parameters)
	}
}
