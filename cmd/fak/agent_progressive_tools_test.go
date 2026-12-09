package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/systools"
)

type progressiveE2EPlanner struct {
	turns        []*agent.Completion
	seenTools    [][]string
	seenToolDefs [][]agent.ToolDef
	seenMessages [][]agent.Message
	n            int
}

func (p *progressiveE2EPlanner) Complete(_ context.Context, msgs []agent.Message, tools []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	names := make([]string, len(tools))
	for i, td := range tools {
		names[i] = td.Function.Name
	}
	p.seenTools = append(p.seenTools, names)
	p.seenToolDefs = append(p.seenToolDefs, append([]agent.ToolDef(nil), tools...))
	p.seenMessages = append(p.seenMessages, append([]agent.Message(nil), msgs...))
	c := p.turns[p.n]
	if p.n < len(p.turns)-1 {
		p.n++
	}
	return c, nil
}

func (p *progressiveE2EPlanner) Model() string { return "progressive-e2e-model" }

func buildFullTestAgentCatalog(t *testing.T, root string) []agent.ToolDef {
	t.Helper()
	var catalog []agent.ToolDef

	codeCat, err := agent.ArmCodeTools(root)
	if err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	t.Cleanup(agent.DisarmCodeTools)
	catalog = append(catalog, codeCat...)

	sysCat, err := agent.ArmSysTools(systools.Config{})
	if err != nil {
		t.Fatalf("ArmSysTools: %v", err)
	}
	t.Cleanup(agent.DisarmSysTools)
	catalog = append(catalog, sysCat...)

	mcpCat, err := agent.ArmMCPTools()
	if err != nil {
		t.Fatalf("ArmMCPTools: %v", err)
	}
	t.Cleanup(agent.DisarmMCPTools)
	catalog = append(catalog, mcpCat...)

	memCat, err := agent.ArmMemoryTools(root, "")
	if err != nil {
		t.Fatalf("ArmMemoryTools: %v", err)
	}
	t.Cleanup(agent.DisarmMemoryTools)
	catalog = append(catalog, memCat...)

	sessionCat, err := agent.ArmSessionTools()
	if err != nil {
		t.Fatalf("ArmSessionTools: %v", err)
	}
	t.Cleanup(agent.DisarmSessionTools)
	catalog = append(catalog, sessionCat...)

	progCat, err := agent.ArmProgressiveTools()
	if err != nil {
		t.Fatalf("ArmProgressiveTools: %v", err)
	}
	t.Cleanup(agent.DisarmProgressiveTools)
	catalog = append(catalog, progCat...)

	taskCat, err := agent.ArmTaskTools()
	if err != nil {
		t.Fatalf("ArmTaskTools: %v", err)
	}
	t.Cleanup(agent.DisarmTaskTools)
	catalog = append(catalog, taskCat...)

	todoCat, err := agent.ArmTodoTools()
	if err != nil {
		t.Fatalf("ArmTodoTools: %v", err)
	}
	t.Cleanup(agent.DisarmTodoTools)
	catalog = append(catalog, todoCat...)

	procCat, err := agent.ArmProcTools(agent.ProcToolsOptions{WorkspaceRoot: root})
	if err != nil {
		t.Fatalf("ArmProcTools: %v", err)
	}
	t.Cleanup(agent.DisarmProcTools)
	catalog = append(catalog, procCat...)

	return catalog
}

func TestAgentProgressiveToolsTurn0Savings(t *testing.T) {
	root := t.TempDir()
	catalog := buildFullTestAgentCatalog(t, root)

	surface := buildAgentProgressiveSurface(catalog)
	stats := surface.Stats()
	if stats.TotalUniverse != len(catalog) {
		t.Fatalf("expected TotalUniverse=%d, got %d", len(catalog), stats.TotalUniverse)
	}
	if stats.ActiveCount == 0 || stats.ActiveCount > len(agentHotCoreToolNames) {
		t.Fatalf("expected active count within hot core (%d), got %d", len(agentHotCoreToolNames), stats.ActiveCount)
	}
	for _, td := range surface.ActiveTools() {
		if !agentHotCoreToolNames[td.Function.Name] {
			t.Fatalf("non-hot-core tool %q active at turn 0", td.Function.Name)
		}
	}
	reduction := float64(stats.SavedSchemaBytes) / float64(stats.UniverseSchemaBytes)
	t.Logf("default_universe: total=%d active=%d deferred=%d universe_bytes=%d active_bytes=%d saved_bytes=%d reduction=%.2f%%",
		stats.TotalUniverse, stats.ActiveCount, stats.DeferredCount, stats.UniverseSchemaBytes, stats.ActiveSchemaBytes, stats.SavedSchemaBytes, reduction*100)
	if reduction < 0.65 {
		t.Fatalf("expected >= 65%% turn-0 schema bytes reduction on default universe, got %.2f%% (%+v)", reduction*100, stats)
	}

	mcp100 := append([]agent.ToolDef(nil), catalog...)
	heavySchema := json.RawMessage(`{"type":"object","properties":{"query":{"type":"string","description":"` + strings.Repeat("mcp-parameter-doc-", 12) + `"},"limit":{"type":"integer"}}}`)
	for i := 0; i < 100; i++ {
		mcp100 = append(mcp100, agent.ToolDef{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:        fmt.Sprintf("mcp__custom__tool_%02d", i),
				Description: fmt.Sprintf("Custom MCP tool %02d for external integration %s", i, strings.Repeat("detail ", 6)),
				Parameters:  heavySchema,
			},
		})
	}
	surface100 := buildAgentProgressiveSurface(mcp100)
	stats100 := surface100.Stats()
	reduction100 := float64(stats100.SavedSchemaBytes) / float64(stats100.UniverseSchemaBytes)
	t.Logf("mcp_100_universe: total=%d active=%d deferred=%d universe_bytes=%d active_bytes=%d saved_bytes=%d reduction=%.2f%%",
		stats100.TotalUniverse, stats100.ActiveCount, stats100.DeferredCount, stats100.UniverseSchemaBytes, stats100.ActiveSchemaBytes, stats100.SavedSchemaBytes, reduction100*100)
	if reduction100 < 0.90 {
		t.Fatalf("expected >= 90%% turn-0 schema bytes reduction on 100-tool MCP universe, got %.2f%% (%+v)", reduction100*100, stats100)
	}
}

func TestAgentProgressiveToolsE2ELoop(t *testing.T) {
	root := t.TempDir()
	memFile := filepath.Join(root, "MEMORY.md")
	if err := os.WriteFile(memFile, []byte("# Workspace Memory\n\n- alpha-secret-token: progressive-e2e-ok\n"), 0o644); err != nil {
		t.Fatalf("write MEMORY.md: %v", err)
	}

	catalog := buildFullTestAgentCatalog(t, root)
	if _, err := agent.ArmMemoryTools(root, memFile); err != nil {
		t.Fatalf("ArmMemoryTools(memFile): %v", err)
	}
	surface := buildAgentProgressiveSurface(catalog)

	planner := &progressiveE2EPlanner{
		turns: []*agent.Completion{
			{Message: agent.Message{ToolCalls: []agent.ToolCall{{
				ID:       "call_search_mem",
				Function: agent.Func{Name: "fak_tools_search", Arguments: `{"query":"memory","detail_level":"stub","limit":3,"promote":true}`},
			}}}},
			{Message: agent.Message{ToolCalls: []agent.ToolCall{
				{
					ID:       "call_mem_search",
					Function: agent.Func{Name: "memory_search", Arguments: `{"query":"alpha-secret-token"}`},
				},
				{
					ID:       "call_agent_inspect",
					Function: agent.Func{Name: "agent_inspect", Arguments: `{"section":"tools"}`},
				},
			}}},
			{Message: agent.Message{Content: "progressive-e2e-complete"}},
		},
	}

	var traceLog agent.TraceLog
	metrics, err := agent.RunArm(
		context.Background(),
		planner,
		"search memory and inspect",
		true,
		6,
		traceLog.Events(),
		agent.WithToolCatalog(catalog),
		agent.WithProgressiveTools(surface),
		agent.WithMemoryDigest(agentProgressiveMemoryPointer),
	)
	if err != nil {
		t.Fatalf("RunArm failed: %v", err)
	}
	if metrics.FinalAnswer != "progressive-e2e-complete" {
		t.Fatalf("unexpected FinalAnswer: %q", metrics.FinalAnswer)
	}
	if len(planner.seenTools) < 2 {
		t.Fatalf("expected >= 2 planner turns, got %d", len(planner.seenTools))
	}

	for _, name := range planner.seenTools[0] {
		if !agentHotCoreToolNames[name] {
			t.Fatalf("turn 0 leaked cold tool %q", name)
		}
		if name == "memory_search" || name == "agent_inspect" {
			t.Fatalf("turn 0 unexpectedly included %q", name)
		}
	}

	turn0JSON, err := json.Marshal(planner.seenToolDefs[0])
	if err != nil {
		t.Fatalf("marshal turn 0 tools: %v", err)
	}
	if len(planner.seenToolDefs[1]) <= len(planner.seenToolDefs[0]) {
		t.Fatalf("expected turn 1 tools to grow after promote:true, got %d <= %d", len(planner.seenToolDefs[1]), len(planner.seenToolDefs[0]))
	}
	turn1PrefixJSON, err := json.Marshal(planner.seenToolDefs[1][:len(planner.seenToolDefs[0])])
	if err != nil {
		t.Fatalf("marshal turn 1 prefix: %v", err)
	}
	if string(turn1PrefixJSON) != string(turn0JSON) {
		t.Fatalf("hot-core prefix mutated between turn 0 and turn 1:\nwant: %s\ngot:  %s", turn0JSON, turn1PrefixJSON)
	}

	foundMemorySearch := false
	for _, name := range planner.seenTools[1] {
		if name == "memory_search" {
			foundMemorySearch = true
			break
		}
	}
	if !foundMemorySearch {
		t.Fatalf("expected memory_search to be promoted into turn 1, got %v", planner.seenTools[1])
	}

	if metrics.ProgressiveStats == nil {
		t.Fatalf("expected ProgressiveStats to be populated")
	}
	if metrics.ProgressiveStats.PromotedCount < 1 {
		t.Fatalf("expected PromotedCount >= 1, got %+v", metrics.ProgressiveStats)
	}
	if metrics.ProgressiveStats.AutoFaultedCount < 1 {
		t.Fatalf("expected AutoFaultedCount >= 1 from zero-roundtrip agent_inspect, got %+v", metrics.ProgressiveStats)
	}

	var sawMemResult, sawInspectResult bool
	for _, m := range planner.seenMessages[len(planner.seenMessages)-1] {
		if m.Role != agent.RoleTool {
			continue
		}
		if strings.Contains(m.Content, "alpha-secret-token") {
			sawMemResult = true
		}
		if strings.Contains(m.Content, "progressive_enabled") {
			sawInspectResult = true
		}
	}
	if !sawMemResult {
		t.Fatalf("expected memory_search tool result to contain alpha-secret-token")
	}
	if !sawInspectResult {
		t.Fatalf("expected agent_inspect tool result to contain progressive_enabled")
	}
}

func TestAgentProgressiveToolsOptOut(t *testing.T) {
	fs, af := newAgentFlagSet()
	if f := fs.Lookup("progressive-tools"); f == nil || f.DefValue != "true" {
		t.Fatalf("expected --progressive-tools default true, got %v", f)
	}
	if !*af.progressiveTools {
		t.Fatalf("expected *af.progressiveTools default true")
	}
	if err := fs.Parse([]string{"--progressive-tools=false"}); err != nil {
		t.Fatalf("Parse(--progressive-tools=false): %v", err)
	}
	if *af.progressiveTools {
		t.Fatalf("expected *af.progressiveTools false after opt-out")
	}

	root := t.TempDir()
	memFile := filepath.Join(root, "MEMORY.md")
	if err := os.WriteFile(memFile, []byte("# Workspace Note\n\nLegacy digest token: opt-out-witness\n"), 0o644); err != nil {
		t.Fatalf("write MEMORY.md: %v", err)
	}

	optOn, _ := resolveAgentProgressiveMemoryOption(true, true, memFile, root)
	optOff, _ := resolveAgentProgressiveMemoryOption(false, true, memFile, root)
	if optOn == nil || optOff == nil {
		t.Fatalf("expected non-nil memory RunOptions for both progressive=true and progressive=false")
	}

	catalog := buildFullTestAgentCatalog(t, root)
	planner := &progressiveE2EPlanner{
		turns: []*agent.Completion{
			{Message: agent.Message{Content: "opt-out-done"}},
		},
	}

	var traceLog agent.TraceLog
	metrics, err := agent.RunArm(
		context.Background(),
		planner,
		"check opt-out",
		true,
		3,
		traceLog.Events(),
		agent.WithToolCatalog(catalog),
		optOff,
	)
	if err != nil {
		t.Fatalf("RunArm opt-out failed: %v", err)
	}
	if metrics.ProgressiveStats != nil {
		t.Fatalf("expected nil ProgressiveStats when --progressive-tools=false, got %+v", metrics.ProgressiveStats)
	}
	if len(planner.seenTools) != 1 || len(planner.seenTools[0]) != len(catalog) {
		t.Fatalf("expected full eager catalog (%d tools) at turn 0, got %d", len(catalog), len(planner.seenTools[0]))
	}
	var sawLegacyDigest bool
	for _, m := range planner.seenMessages[0] {
		if m.Role == agent.RoleSystem && strings.Contains(m.Content, "opt-out-witness") {
			sawLegacyDigest = true
			break
		}
	}
	if !sawLegacyDigest {
		t.Fatalf("expected legacy memory digest in system messages when --progressive-tools=false")
	}

	plannerOn := &progressiveE2EPlanner{
		turns: []*agent.Completion{
			{Message: agent.Message{Content: "opt-in-done"}},
		},
	}
	_, err = agent.RunArm(
		context.Background(),
		plannerOn,
		"check opt-in",
		true,
		3,
		nil,
		agent.WithToolCatalog(catalog),
		agent.WithProgressiveTools(buildAgentProgressiveSurface(catalog)),
		optOn,
	)
	if err != nil {
		t.Fatalf("RunArm opt-in failed: %v", err)
	}
	var sawPointer bool
	for _, m := range plannerOn.seenMessages[0] {
		if m.Role == agent.RoleSystem {
			if strings.Contains(m.Content, agentProgressiveMemoryPointer) {
				sawPointer = true
			}
			if strings.Contains(m.Content, "opt-out-witness") {
				t.Fatalf("unexpected legacy memory dump in system message when --progressive-tools=true")
			}
		}
	}
	if !sawPointer {
		t.Fatalf("expected slim memory pointer in system messages when --progressive-tools=true")
	}
}
