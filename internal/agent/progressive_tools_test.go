package agent

import (
	"encoding/json"
	"strings"
	"testing"
)

func makeProgressiveTestDef(name, desc, schema string) ToolDef {
	return ToolDef{
		Type: "function",
		Function: ToolDefFunction{
			Name:        name,
			Description: desc,
			Parameters:  json.RawMessage(schema),
		},
	}
}

func TestProgressiveToolsSchemaByteReduction(t *testing.T) {
	hot := []ToolEntry{
		{
			Def:      makeProgressiveTestDef("fak_tool_load", "Load tools.", `{"type":"object","properties":{"tools":{"type":"array","items":{"type":"string"}}}}`),
			Category: "meta",
			Tier:     TierHot,
		},
		{
			Def:      makeProgressiveTestDef("get_user_details", "Get user.", `{"type":"object","properties":{"user_id":{"type":"string"}}}`),
			Category: "core",
			Tier:     TierHot,
		},
	}
	heavySchema := `{"type":"object","properties":{"query":{"type":"string","description":"` + strings.Repeat("detailed-parameter-documentation-", 16) + `"}}}`
	var entries []ToolEntry
	entries = append(entries, hot...)
	for i := 0; i < 10; i++ {
		name := "cold_tool_" + string(rune('a'+i))
		entries = append(entries, ToolEntry{
			Def:      makeProgressiveTestDef(name, "Cold tool "+strings.Repeat("description-", 8), heavySchema),
			Category: "cold",
			Tier:     TierCold,
		})
	}
	surface := NewProgressiveToolSurface(entries, map[string]bool{"fak_tool_load": true, "get_user_details": true})
	stats := surface.Stats()
	if stats.TotalUniverse != 12 || stats.ActiveCount != 2 || stats.DeferredCount != 10 {
		t.Fatalf("unexpected counts: %+v", stats)
	}
	if stats.UniverseSchemaBytes <= 0 || stats.SavedSchemaBytes <= 0 {
		t.Fatalf("expected positive schema bytes, got %+v", stats)
	}
	reduction := float64(stats.SavedSchemaBytes) / float64(stats.UniverseSchemaBytes)
	if reduction < 0.65 {
		t.Fatalf("expected >= 65%% schema byte reduction, got %.2f%% (%+v)", reduction*100, stats)
	}
}

func TestProgressiveToolsAppendOnlyPrefixAndDemote(t *testing.T) {
	entries := []ToolEntry{
		{Def: makeProgressiveTestDef("hot_a", "Hot A", `{"type":"object"}`), Category: "core"},
		{Def: makeProgressiveTestDef("hot_b", "Hot B", `{"type":"object"}`), Category: "core"},
		{Def: makeProgressiveTestDef("cold_x", "Cold X", `{"type":"object"}`), Category: "math", Tier: TierCold},
		{Def: makeProgressiveTestDef("cold_y", "Cold Y", `{"type":"object"}`), Category: "math", Tier: TierCold},
		{Def: makeProgressiveTestDef("cold_z", "Cold Z", `{"type":"object"}`), Category: "docs", Tier: TierCold},
	}
	surface := NewProgressiveToolSurface(entries, map[string]bool{"hot_a": true, "hot_b": true})

	turn0 := surface.ActiveTools()
	turn0JSON, _ := json.Marshal(turn0)

	promoted, unknown := surface.Promote("cold_y", "missing_tool")
	if len(promoted) != 1 || promoted[0] != "cold_y" {
		t.Fatalf("expected [cold_y] promoted, got %v", promoted)
	}
	if len(unknown) != 1 || unknown[0] != "missing_tool" {
		t.Fatalf("expected [missing_tool] unknown, got %v", unknown)
	}

	turn1 := surface.ActiveTools()
	if len(turn1) != 3 {
		t.Fatalf("expected 3 active tools, got %d", len(turn1))
	}
	prefix1JSON, _ := json.Marshal(turn1[:2])
	if string(prefix1JSON) != string(turn0JSON) {
		t.Fatalf("hot prefix mutated after promotion:\nwant: %s\ngot:  %s", turn0JSON, prefix1JSON)
	}
	if turn1[2].Function.Name != "cold_y" {
		t.Fatalf("expected cold_y appended at index 2, got %s", turn1[2].Function.Name)
	}

	catPromoted := surface.PromoteCategory("math")
	if len(catPromoted) != 1 || catPromoted[0] != "cold_x" {
		t.Fatalf("expected [cold_x] promoted by category, got %v", catPromoted)
	}
	turn2 := surface.ActiveTools()
	prefix2JSON, _ := json.Marshal(turn2[:3])
	turn1JSON, _ := json.Marshal(turn1)
	if string(prefix2JSON) != string(turn1JSON) {
		t.Fatalf("append-only prefix mutated after category promotion:\nwant: %s\ngot:  %s", turn1JSON, prefix2JSON)
	}

	demoted := surface.Demote("hot_a", "cold_y")
	if len(demoted) != 1 || demoted[0] != "cold_y" {
		t.Fatalf("expected only [cold_y] demoted (never hot core), got %v", demoted)
	}
	if !surface.IsActive("hot_a") || surface.IsActive("cold_y") || !surface.IsActive("cold_x") {
		t.Fatalf("unexpected active state after demote")
	}
}
