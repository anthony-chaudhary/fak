package main

import (
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const agentProgressiveMemoryPointer = "Workspace memory available via memory_list / memory_search / memory_read."

var agentHotCoreToolNames = map[string]bool{
	"Read":             true,
	"Edit":             true,
	"Write":            true,
	"Grep":             true,
	"Glob":             true,
	"Bash":             true,
	"read":             true,
	"edit":             true,
	"write":            true,
	"grep":             true,
	"glob":             true,
	"bash":             true,
	"fak_tools_search": true,
	"fak_tool_load":    true,
}

func resolveAgentProgressiveMemoryOption(progressive, enabled bool, storeFlag, root string) (agent.RunOption, string) {
	memOpt, store := resolveAgentMemoryOption(enabled, storeFlag, root)
	if memOpt == nil {
		return nil, store
	}
	if progressive {
		return agent.WithMemoryDigest(agentProgressiveMemoryPointer), store
	}
	return memOpt, store
}

func classifyAgentTool(name string) (category string, readOnly bool, tags []string) {
	norm := strings.TrimSpace(name)
	if strings.HasPrefix(norm, "mcp__fak__") {
		norm = strings.TrimPrefix(norm, "mcp__fak__")
	} else if strings.HasPrefix(norm, "mcp__fak_guard__") {
		norm = strings.TrimPrefix(norm, "mcp__fak_guard__")
	}

	switch norm {
	case "Read", "read", "Grep", "grep", "Glob", "glob", "ask_user_question":
		return "code", true, []string{"code", "read"}
	case "Edit", "edit", "Write", "write", "Bash", "bash", "ApplyPatch", "apply_patch", "context_control":
		return "code", false, []string{"code"}
	case "get_time", "fetch_web", "web_search":
		return "sys", true, []string{"sys", "utility"}
	case "fak_read", "fak_tools_search", "fak_adjudicate", "fak_capabilities", "fak_self_query", "sandbox_read":
		return "mcp", true, []string{"mcp", "kernel"}
	case "fak_syscall", "sandbox_exec", "sandbox_write", "sandbox_reset":
		return "mcp", false, []string{"mcp", "kernel"}
	case "fak_tool_load":
		return "progressive", true, []string{"progressive", "tools"}
	case "fak_tool_unload":
		return "progressive", false, []string{"progressive", "tools"}
	case "memory_list", "memory_search", "memory_read":
		return "memory", true, []string{"memory", "notes"}
	case "agent_inspect":
		return "session", true, []string{"session", "inspect"}
	case "fak_proc_triage":
		return "process", true, []string{"process", "pid", "stale", "hung", "orphan", "zombie", "subtool", "triage", "suspects", "runaway"}
	case "fak_proc_reap":
		return "process", false, []string{"process", "pid", "reap", "kill", "stop", "freeze", "thaw", "stale", "hung", "orphan", "subtool"}
	case "task_status", "task_wait":
		return "task", true, []string{"task", "subagent"}
	case "task_spawn", "task_cancel", "swarm":
		return "task", false, []string{"task", "subagent"}
	case "todoread":
		return "todo", true, []string{"todo", "plan"}
	case "todowrite":
		return "todo", false, []string{"todo", "plan"}
	case "skill":
		return "skill", true, []string{"skill"}
	}

	switch {
	case strings.HasPrefix(norm, "memory_"):
		ro := strings.HasSuffix(norm, "_list") || strings.HasSuffix(norm, "_search") || strings.HasSuffix(norm, "_read")
		return "memory", ro, []string{"memory"}
	case strings.HasPrefix(norm, "task_"):
		return "task", false, []string{"task"}
	case strings.HasPrefix(norm, "sandbox_"):
		return "mcp", norm == "sandbox_read", []string{"mcp", "sandbox"}
	case strings.HasPrefix(norm, "mcp__"):
		return "custom", false, []string{"mcp", "custom"}
	default:
		return "custom", false, []string{"custom"}
	}
}

func firstSentenceSummary(desc string) string {
	desc = strings.TrimSpace(desc)
	if desc == "" {
		return ""
	}
	if idx := strings.Index(desc, ". "); idx > 0 {
		return desc[:idx+1]
	}
	if len(desc) > 160 {
		return desc[:160]
	}
	return desc
}

func buildAgentProgressiveSurface(catalog []agent.ToolDef) *agent.ProgressiveToolSurface {
	entries := make([]agent.ToolEntry, 0, len(catalog))
	for _, td := range catalog {
		name := strings.TrimSpace(td.Function.Name)
		if name == "" {
			continue
		}
		cat, readOnly, tags := classifyAgentTool(name)
		tier := agent.TierCold
		if agentHotCoreToolNames[name] {
			tier = agent.TierHot
		}
		entries = append(entries, agent.ToolEntry{
			Def:      td,
			Category: cat,
			Tier:     tier,
			Tags:     tags,
			Summary:  firstSentenceSummary(td.Function.Description),
			ReadOnly: readOnly,
		})
	}
	return agent.NewProgressiveToolSurface(entries, agentHotCoreToolNames)
}
