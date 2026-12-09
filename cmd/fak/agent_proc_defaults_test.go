package main

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestAgentAndChatFlagsProcAndToolBoundDefaults(t *testing.T) {
	afs, af := newAgentFlagSet()
	if err := afs.Parse(nil); err != nil {
		t.Fatalf("agent flags parse: %v", err)
	}
	if !*af.procTools {
		t.Fatalf("agent --proc-tools default = false, want true")
	}
	if !*af.toolOutputBound {
		t.Fatalf("agent --tool-output-bound default = false, want true")
	}
	if *af.toolOutputMaxBytes != 32768 {
		t.Fatalf("agent --tool-output-max-bytes = %d, want 32768", *af.toolOutputMaxBytes)
	}
	if *af.toolOutputMaxLines != 250 {
		t.Fatalf("agent --tool-output-max-lines = %d, want 250", *af.toolOutputMaxLines)
	}

	cfs, cf := newChatFlagSet()
	if err := cfs.Parse(nil); err != nil {
		t.Fatalf("chat flags parse: %v", err)
	}
	if !*cf.procTools {
		t.Fatalf("chat --proc-tools default = false, want true")
	}
	if !*cf.toolOutputBound {
		t.Fatalf("chat --tool-output-bound default = false, want true")
	}
	if *cf.toolOutputMaxBytes != 32768 {
		t.Fatalf("chat --tool-output-max-bytes = %d, want 32768", *cf.toolOutputMaxBytes)
	}
	if *cf.toolOutputMaxLines != 250 {
		t.Fatalf("chat --tool-output-max-lines = %d, want 250", *cf.toolOutputMaxLines)
	}
}

func TestArmAgentAndChatToolCatalogIncludeProcToolsByDefault(t *testing.T) {
	root := t.TempDir()

	afs, af := newAgentFlagSet()
	if err := afs.Parse([]string{"--code-tools=false", "--sys-tools=false", "--mcp-tools=false", "--progressive-tools=false"}); err != nil {
		t.Fatalf("agent parse: %v", err)
	}
	catalog, cleanup := armAgentToolCatalog(af, root)
	t.Cleanup(cleanup)

	has := map[string]bool{}
	for _, td := range catalog {
		has[td.Function.Name] = true
	}
	if !has[agent.ToolFakProcTriage] || !has[agent.ToolFakProcReap] {
		t.Fatalf("agent catalog missing proc tools by default: %v", has)
	}
	cleanup()

	cfs, cf := newChatFlagSet()
	if err := cfs.Parse([]string{"--code-tools=false", "--sys-tools=false", "--mcp-tools=false"}); err != nil {
		t.Fatalf("chat parse: %v", err)
	}
	_, receiptTools, _, chatCleanup := armChatToolCatalog(cf, false)
	t.Cleanup(chatCleanup)
	if !receiptTools.Process {
		t.Fatalf("chat receiptTools.Process = false, want true")
	}
	if cat := agent.ProcToolCatalog(); len(cat) != 2 {
		t.Fatalf("expected 2 armed proc tools in chat, got %d", len(cat))
	}
	chatCleanup()

	cfsOff, cfOff := newChatFlagSet()
	if err := cfsOff.Parse([]string{"--proc-tools=false"}); err != nil {
		t.Fatalf("chat parse off: %v", err)
	}
	_, receiptOff, _, chatCleanupOff := armChatToolCatalog(cfOff, false)
	t.Cleanup(chatCleanupOff)
	if receiptOff.Process {
		t.Fatalf("chat receiptTools.Process = true with --proc-tools=false")
	}
	if cat := agent.ProcToolCatalog(); len(cat) != 0 {
		t.Fatalf("expected 0 armed proc tools with --proc-tools=false, got %d", len(cat))
	}
}

func TestClassifyAgentToolProcTools(t *testing.T) {
	cat, ro, tags := classifyAgentTool(agent.ToolFakProcTriage)
	if cat != "process" || !ro || len(tags) == 0 {
		t.Fatalf("fak_proc_triage classify = (%q, %v, %v)", cat, ro, tags)
	}
	cat, ro, tags = classifyAgentTool(agent.ToolFakProcReap)
	if cat != "process" || ro || len(tags) == 0 {
		t.Fatalf("fak_proc_reap classify = (%q, %v, %v)", cat, ro, tags)
	}

	surface := buildAgentProgressiveSurface([]agent.ToolDef{
		{Type: "function", Function: agent.ToolDefFunction{Name: "Bash"}},
		{Type: "function", Function: agent.ToolDefFunction{Name: agent.ToolFakProcTriage}},
		{Type: "function", Function: agent.ToolDefFunction{Name: agent.ToolFakProcReap}},
	})
	for _, td := range surface.ActiveTools() {
		if td.Function.Name == agent.ToolFakProcTriage || td.Function.Name == agent.ToolFakProcReap {
			t.Fatalf("proc tool %q should be TierCold at turn 0", td.Function.Name)
		}
	}
}
