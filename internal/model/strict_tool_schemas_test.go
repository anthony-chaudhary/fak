package model

import "testing"

func TestIsStrictToolsEnabled(t *testing.T) {
	for _, v := range []string{"1", "true", "TRUE", "yes", "on"} {
		if !IsStrictToolsEnabled(func(string) string { return v }) {
			t.Fatalf("expected %q to enable strict tools", v)
		}
	}
	for _, v := range []string{"", "0", "false", "off"} {
		if IsStrictToolsEnabled(func(string) string { return v }) {
			t.Fatalf("expected %q to disable strict tools", v)
		}
	}
}

func TestValidateAndNormalizeToolSchemas(t *testing.T) {
	tools := []ToolDefinition{
		{
			Name:        "search_kb",
			Description: "Search knowledge base",
			Parameters: map[string]any{
				"$schema": "https://json-schema.org/draft/2020-12/schema",
				"properties": map[string]any{
					"query": map[string]any{"type": "string"},
					"tags": map[string]any{
						"type":  "array",
						"items": map[string]any{"type": "string"},
					},
				},
				"required": []any{"query"},
			},
		},
		{
			Name: "ping",
		},
	}

	norm, issues, err := ValidateAndNormalizeToolSchemas(tools, true)
	if err != nil || len(issues) != 0 {
		t.Fatalf("unexpected error/issues: err=%v issues=%+v", err, issues)
	}
	if _, hasSchema := norm[0].Parameters["$schema"]; hasSchema {
		t.Fatal("expected $schema to be stripped in strict mode")
	}
	if norm[0].Parameters["type"] != "object" {
		t.Fatalf("expected inferred type=object, got %v", norm[0].Parameters["type"])
	}
	if norm[0].Parameters["additionalProperties"] != false {
		t.Fatalf("expected additionalProperties=false, got %v", norm[0].Parameters["additionalProperties"])
	}
	if norm[1].Parameters["additionalProperties"] != false {
		t.Fatalf("expected nil parameters to normalize to strict empty object")
	}
}

func TestValidateAndNormalizeToolSchemasRejectsViolations(t *testing.T) {
	tools := []ToolDefinition{
		{
			Name: "bad name!",
			Parameters: map[string]any{
				"type":                 "object",
				"additionalProperties": true,
				"properties": map[string]any{
					"items": map[string]any{"type": "array"},
				},
				"required": []string{"missing_key"},
			},
		},
	}

	_, issues, err := ValidateAndNormalizeToolSchemas(tools, true)
	if err == nil {
		t.Fatal("expected validation error")
	}
	if len(issues) != 4 {
		t.Fatalf("expected 4 issues, got %d: %+v", len(issues), issues)
	}
}
