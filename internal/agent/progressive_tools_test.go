package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

type progressiveCapturePlanner struct {
	turns     []*Completion
	seenTools [][]string
	n         int
}

func (p *progressiveCapturePlanner) Complete(_ context.Context, _ []Message, tools []ToolDef, _ ...SampleOpt) (*Completion, error) {
	names := make([]string, len(tools))
	for i, td := range tools {
		names[i] = td.Function.Name
	}
	p.seenTools = append(p.seenTools, names)
	c := p.turns[p.n]
	if p.n < len(p.turns)-1 {
		p.n++
	}
	return c, nil
}

func (p *progressiveCapturePlanner) Model() string { return "progressive-test-model" }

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

func TestProgressiveToolsLoadUnloadViaRunArm(t *testing.T) {
	defer DisarmProgressiveTools()

	var entries []ToolEntry
	for _, td := range ToolCatalog() {
		tier := TierCold
		cat := "airline"
		if td.Function.Name == toolGetUser {
			tier = TierHot
			cat = "core"
		}
		entries = append(entries, ToolEntry{Def: td, Category: cat, Tier: tier})
	}
	for _, td := range progressiveToolDefs() {
		entries = append(entries, ToolEntry{Def: td, Category: "meta", Tier: TierHot})
	}

	surface := NewProgressiveToolSurface(entries, map[string]bool{
		toolGetUser:       true,
		ToolFakToolLoad:   true,
		ToolFakToolUnload: true,
	})

	planner := &progressiveCapturePlanner{
		turns: []*Completion{
			{Message: Message{ToolCalls: []ToolCall{{
				ID:       "call_load",
				Function: Func{Name: ToolFakToolLoad, Arguments: `{"tools":["calculate"]}`},
			}}}},
			{Message: Message{ToolCalls: []ToolCall{{
				ID:       "call_calc",
				Function: Func{Name: toolCalculate, Arguments: `{"expression":"2+3"}`},
			}}}},
			{Message: Message{ToolCalls: []ToolCall{{
				ID:       "call_unload",
				Function: Func{Name: ToolFakToolUnload, Arguments: `{"tools":["calculate"]}`},
			}}}},
			{Message: Message{Content: "Done: 5"}},
		},
	}

	var log []traceEvent
	metrics, err := RunArm(context.Background(), planner, "load calculate, run it, unload it", true, 6, &log, WithProgressiveTools(surface))
	if err != nil {
		t.Fatalf("RunArm failed: %v", err)
	}
	if metrics.FinalAnswer != "Done: 5" {
		t.Fatalf("unexpected FinalAnswer: %q", metrics.FinalAnswer)
	}
	if metrics.ProgressiveStats == nil {
		t.Fatalf("expected ProgressiveStats to be populated")
	}
	if metrics.ProgressiveStats.PromotedCount != 1 {
		t.Fatalf("expected PromotedCount=1, got %+v", metrics.ProgressiveStats)
	}
	if metrics.ProgressiveStats.AutoFaultedCount != 0 {
		t.Fatalf("expected AutoFaultedCount=0, got %+v", metrics.ProgressiveStats)
	}
	if surface.IsActive(toolCalculate) {
		t.Fatalf("expected calculate to be unloaded after fak_tool_unload")
	}
	if len(planner.seenTools) < 4 {
		t.Fatalf("expected 4 planner calls, got %d", len(planner.seenTools))
	}
	if containsToolName(planner.seenTools[0], toolCalculate) {
		t.Fatalf("turn 0 should not advertise cold tool %s: %v", toolCalculate, planner.seenTools[0])
	}
	if !containsToolName(planner.seenTools[1], toolCalculate) {
		t.Fatalf("turn 1 should advertise promoted tool %s: %v", toolCalculate, planner.seenTools[1])
	}
	if containsToolName(planner.seenTools[3], toolCalculate) {
		t.Fatalf("turn 3 should not advertise unloaded tool %s: %v", toolCalculate, planner.seenTools[3])
	}
}

func TestProgressiveToolsZeroRoundtripAutoFault(t *testing.T) {
	defer DisarmProgressiveTools()

	var entries []ToolEntry
	for _, td := range ToolCatalog() {
		tier := TierCold
		if td.Function.Name == toolGetUser {
			tier = TierHot
		}
		entries = append(entries, ToolEntry{Def: td, Category: "airline", Tier: tier})
	}
	surface := NewProgressiveToolSurface(entries, map[string]bool{toolGetUser: true})

	planner := &progressiveCapturePlanner{
		turns: []*Completion{
			{Message: Message{ToolCalls: []ToolCall{{
				ID:       "call_cold_direct",
				Function: Func{Name: toolCalculate, Arguments: `{"expression":"6*7"}`},
			}}}},
			{Message: Message{Content: "42"}},
		},
	}

	var log []traceEvent
	metrics, err := RunArm(context.Background(), planner, "compute 6*7", true, 4, &log, WithProgressiveTools(surface), WithFinishProtocol(true))
	if err != nil {
		t.Fatalf("RunArm failed: %v", err)
	}
	if metrics.FinalAnswer != "42" {
		t.Fatalf("unexpected FinalAnswer: %q", metrics.FinalAnswer)
	}
	if metrics.Turns != 2 {
		t.Fatalf("expected zero-roundtrip execution in 2 turns, got %d", metrics.Turns)
	}
	if metrics.ProgressiveStats == nil || metrics.ProgressiveStats.AutoFaultedCount != 1 {
		t.Fatalf("expected AutoFaultedCount=1, got %+v", metrics.ProgressiveStats)
	}
	if !surface.IsActive(toolCalculate) {
		t.Fatalf("expected calculate to remain promoted after AutoFault")
	}
	if containsToolName(planner.seenTools[0], toolCalculate) {
		t.Fatalf("turn 0 should not advertise cold tool %s", toolCalculate)
	}
	if !containsToolName(planner.seenTools[1], toolCalculate) {
		t.Fatalf("turn 1 should advertise auto-faulted tool %s", toolCalculate)
	}
}

func TestProgressiveToolsBackwardCompat(t *testing.T) {
	planner := &progressiveCapturePlanner{
		turns: []*Completion{
			{Message: Message{Content: "ok"}},
		},
	}
	var log []traceEvent
	metrics, err := RunArm(context.Background(), planner, "hello", true, 2, &log)
	if err != nil {
		t.Fatalf("RunArm failed: %v", err)
	}
	if metrics.ProgressiveStats != nil {
		t.Fatalf("expected nil ProgressiveStats when WithProgressiveTools is unset, got %+v", metrics.ProgressiveStats)
	}
	if len(planner.seenTools) != 1 || len(planner.seenTools[0]) != len(ToolCatalog()) {
		t.Fatalf("expected full ToolCatalog (%d tools) when unset, got %v", len(ToolCatalog()), planner.seenTools)
	}
}

func containsToolName(names []string, target string) bool {
	for _, n := range names {
		if n == target {
			return true
		}
	}
	return false
}
