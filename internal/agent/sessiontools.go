package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/memoryread"
)

const (
	ToolAgentInspect = "agent_inspect"

	EngineSession   = "agent.session"
	RungNameSession = "sessiontools"

	sessionToolRank = 25
)

var (
	sessionInspectToolsHook func(context.Context) map[string]any

	armedSessionTools   atomic.Bool
	sessionGateOnce     sync.Once
	sessionEngineOnce   sync.Once
	activeSessionEngine *sessionEngine
)

type sessionEngine struct{}

func (*sessionEngine) Caps() []abi.Capability { return nil }
func (*sessionEngine) WeightBearing() bool    { return false }

func (e *sessionEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	body, m := decodeCallArgs(ctx, c.Args)
	if !armedSessionTools.Load() {
		out, _ := json.Marshal(map[string]any{"error": "session tools are unarmed"})
		return engineResult(ctx, c, body, out, true, EngineSession), nil
	}
	if c.Tool == ToolAgentStatus {
		sessionID, argErr := ValidateAgentStatusToolArgs(m)
		if argErr != nil {
			out, _ := json.Marshal(map[string]any{"error": argErr.Error()})
			return engineResult(ctx, c, body, out, true, EngineSession), nil
		}
		rep, err := InspectAgentStatus(AgentStatusOptions{SessionID: sessionID})
		if err != nil {
			out, _ := json.Marshal(map[string]any{"error": err.Error()})
			return engineResult(ctx, c, body, out, true, EngineSession), nil
		}
		out, _ := json.Marshal(rep)
		return engineResult(ctx, c, body, out, false, EngineSession), nil
	}
	if c.Tool != ToolAgentInspect {
		out, _ := json.Marshal(map[string]any{"error": fmt.Sprintf("unknown session tool %q", c.Tool)})
		return engineResult(ctx, c, body, out, true, EngineSession), nil
	}

	section, _ := m["section"].(string)
	section = strings.ToLower(strings.TrimSpace(section))
	if section == "" {
		section = "all"
	}

	switch section {
	case "all", "tools", "goal", "budget", "memory":
	default:
		out, _ := json.Marshal(map[string]any{
			"error": fmt.Sprintf("invalid section %q (allowed: all, tools, goal, budget, memory)", section),
		})
		return engineResult(ctx, c, body, out, true, EngineSession), nil
	}

	resp := map[string]any{
		"section": section,
		"posture": fmt.Sprint(ConfiguredPosture()),
	}

	if section == "all" || section == "tools" {
		resp["tools"] = inspectToolsSection(ctx)
	}
	if section == "all" || section == "goal" {
		resp["goal"] = inspectGoalSection()
	}
	if section == "all" || section == "budget" {
		resp["budget"] = inspectBudgetSection()
	}
	if section == "all" || section == "memory" {
		resp["memory"] = inspectMemorySection()
	}

	out, _ := json.Marshal(resp)
	return engineResult(ctx, c, body, out, false, EngineSession), nil
}

func inspectToolsSection(ctx context.Context) map[string]any {
	skillsCount := 0
	var skillNames []string
	if reg := ActiveSkills(); reg != nil {
		skillsCount = reg.Len()
		skillNames = reg.ListNames()
	}

	info := map[string]any{
		"active_skills_count": skillsCount,
		"active_skills":       skillNames,
		"memory_tools_armed":  armedMemoryTools.Load() != nil,
		"session_tools_armed": armedSessionTools.Load(),
		"todo_tools_armed":    GetActiveTodoState() != nil,
		"posture":             fmt.Sprint(ConfiguredPosture()),
	}
	if sessionInspectToolsHook != nil {
		if extra := sessionInspectToolsHook(ctx); len(extra) > 0 {
			info["progressive_surface"] = extra
		}
	}
	return info
}

func inspectGoalSection() map[string]any {
	info := map[string]any{
		"todo_armed": false,
		"total":      0,
	}
	if st := GetActiveTodoState(); st != nil {
		todos := st.GetTodos()
		info["todo_armed"] = true
		info["total"] = len(todos)
		for _, item := range todos {
			if item.Status == StatusInProgress {
				info["in_progress"] = item
				break
			}
		}
	}
	return info
}

func inspectBudgetSection() map[string]any {
	return map[string]any{
		"posture": fmt.Sprint(ConfiguredPosture()),
		"status":  "configured",
	}
}

func inspectMemorySection() map[string]any {
	if st := armedMemoryTools.Load(); st != nil {
		return map[string]any{
			"armed": true,
			"root":  filepath.ToSlash(st.root),
			"store": filepath.ToSlash(st.store),
		}
	}
	discovered := memoryread.DiscoverStore(".")
	return map[string]any{
		"armed":            false,
		"discovered_store": filepath.ToSlash(discovered),
	}
}

type sessionToolGate struct{}

func (sessionToolGate) Caps() []abi.Capability { return nil }

func (sessionToolGate) Adjudicate(_ context.Context, c *abi.ToolCall) abi.Verdict {
	if !armedSessionTools.Load() {
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameSession}
	}
	if c.Tool == ToolAgentInspect || c.Tool == ToolAgentStatus {
		c.Engine = EngineSession
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameSession}
	}
	return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameSession}
}

func ArmSessionTools() ([]ToolDef, error) {
	armedSessionTools.Store(true)

	sessionEngineOnce.Do(func() {
		activeSessionEngine = &sessionEngine{}
		abi.RegisterEngine(EngineSession, activeSessionEngine)
	})

	sessionGateOnce.Do(func() {
		abi.RegisterAdjudicator(sessionToolRank, sessionToolGate{})
	})

	return SessionToolCatalog(), nil
}

func DisarmSessionTools() {
	armedSessionTools.Store(false)
}

func SessionToolCatalog() []ToolDef {
	if !armedSessionTools.Load() {
		return nil
	}
	return []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolAgentInspect,
				Description: "Inspect current agent session state including tools, active skills, goal progress, budget, and memory store status.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "section": {
      "type": "string",
      "enum": ["all", "tools", "goal", "budget", "memory"],
      "description": "Section of session state to inspect (default: all)"
    }
  }
}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolAgentStatus,
				Description: "Read authoritative, public-safe lifecycle, liveness, budget, tool-handle, and monotonic witness facts for self-monitoring.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "session_id": {
      "type": "string",
      "description": "Optional logical session ID to query (defaults to current session)"
    }
  }
}`),
			},
		},
	}
}

func sessionToolAllow() []string {
	if !armedSessionTools.Load() {
		return nil
	}
	return []string{ToolAgentInspect, ToolAgentStatus}
}

func sessionToolMeta(tool string) (map[string]string, bool) {
	if !armedSessionTools.Load() {
		return nil, false
	}
	if tool == ToolAgentInspect || tool == ToolAgentStatus {
		return map[string]string{
			"readOnlyHint":   "true",
			"idempotentHint": "false",
			"consistency":    "BEST_EFFORT",
		}, true
	}
	return nil, false
}
