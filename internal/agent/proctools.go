package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/pkg/procctl"
)

const (
	ToolFakProcTriage = "fak_proc_triage"
	ToolFakProcReap   = "fak_proc_reap"

	EngineProc   = "agent.proc"
	RungNameProc = "proctools"

	procToolRank = 22
)

// ProcToolsOptions configures the armed process-control toolset.
type ProcToolsOptions struct {
	WorkspaceRoot string
	Ops           *procctl.Ops
	TriageFn      func(procctl.TriageOptions) (procctl.TriageReport, error)
	TreeFn        func(procctl.TreeOptions) (procctl.TreeReport, error)
}

type armedProcState struct {
	opts     ProcToolsOptions
	ops      procctl.Ops
	triageFn func(procctl.TriageOptions) (procctl.TriageReport, error)
	treeFn   func(procctl.TreeOptions) (procctl.TreeReport, error)
}

var (
	armedProcTools   atomic.Pointer[armedProcState]
	procGateOnce     sync.Once
	procEngineOnce   sync.Once
	activeProcEngine *procEngine
)

type procEngine struct{}

func (*procEngine) Caps() []abi.Capability { return nil }
func (*procEngine) WeightBearing() bool    { return false }

func (e *procEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	body, m := decodeCallArgs(ctx, c.Args)
	st := armedProcTools.Load()
	if st == nil {
		return procErrorResult(ctx, c, body, "process tools are unarmed"), nil
	}
	switch c.Tool {
	case ToolFakProcTriage:
		out, isErr := st.execTriage(m)
		return engineResult(ctx, c, body, out, isErr, EngineProc), nil
	case ToolFakProcReap:
		out, isErr := st.execReap(m)
		return engineResult(ctx, c, body, out, isErr, EngineProc), nil
	default:
		return procErrorResult(ctx, c, body, fmt.Sprintf("unknown process tool %q", c.Tool)), nil
	}
}

func procErrorResult(ctx context.Context, c *abi.ToolCall, body []byte, msg string) *abi.Result {
	out, _ := json.Marshal(map[string]any{"error": msg})
	return engineResult(ctx, c, body, out, true, EngineProc)
}

func (st *armedProcState) execTriage(m map[string]any) ([]byte, bool) {
	mode := strings.ToLower(strings.TrimSpace(argString(m, "mode")))
	if mode == "" {
		mode = "suspects"
	}
	switch mode {
	case "suspects", "triage", "tree":
	default:
		out, _ := json.Marshal(map[string]any{
			"error": fmt.Sprintf("invalid mode %q (allowed: suspects, triage, tree)", mode),
		})
		return out, true
	}

	if mode == "tree" {
		pid := argInt(m, "pid", 0)
		rep, err := st.treeFn(procctl.TreeOptions{RootPID: pid})
		if err != nil {
			out, _ := json.Marshal(map[string]any{"error": err.Error()})
			return out, true
		}
		out, _ := json.Marshal(rep)
		return out, false
	}

	top := argInt(m, "top", 0)
	match := strings.TrimSpace(argString(m, "match"))
	probeMS := argInt(m, "probe_ms", 0)
	minAgeSec, hasMinAge := argIntOK(m, "min_age_sec")

	opts := procctl.TriageOptions{
		TopN:          top,
		Match:         match,
		ProbeInterval: time.Duration(max(0, probeMS)) * time.Millisecond,
		Classify: procctl.ClassifyOptions{
			MinAgeSec:    minAgeSec,
			HasMinAgeSec: hasMinAge,
		},
	}
	rep, err := st.triageFn(opts)
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return out, true
	}
	if mode == "suspects" {
		suspects := rep.Suspects
		if suspects == nil {
			suspects = []procctl.Suspect{}
		}
		actions := rep.SuggestedActions
		if actions == nil {
			actions = []procctl.SuggestedAction{}
		}
		out, _ := json.Marshal(map[string]any{
			"schema":            rep.Schema,
			"timestamp":         rep.Timestamp,
			"caller_pid":        rep.CallerPID,
			"host":              rep.Host,
			"total_processes":   rep.TotalProcesses,
			"suspects":          suspects,
			"suggested_actions": actions,
		})
		return out, false
	}
	out, _ := json.Marshal(rep)
	return out, false
}

func (st *armedProcState) execReap(m map[string]any) ([]byte, bool) {
	action := strings.ToLower(strings.TrimSpace(argString(m, "action")))
	if action == "" {
		action = "reap"
	}
	switch action {
	case "reap", "stop", "freeze", "thaw":
	default:
		out, _ := json.Marshal(map[string]any{
			"error": fmt.Sprintf("invalid action %q (allowed: reap, stop, freeze, thaw)", action),
		})
		return out, true
	}

	apply := argBool(m, "apply", false)
	dryRun := !apply
	allowHostUI := argBool(m, "allow_host_ui", false)

	if action == "reap" {
		minAge := time.Duration(0)
		if sec, ok := argIntOK(m, "min_age_sec"); ok {
			if sec <= 0 {
				minAge = -1
			} else {
				minAge = time.Duration(sec) * time.Second
			}
		}
		grace := time.Duration(0)
		if ms, ok := argIntOK(m, "grace_ms"); ok {
			if ms <= 0 {
				grace = -1
			} else {
				grace = time.Duration(ms) * time.Millisecond
			}
		}
		probeMS := argInt(m, "probe_ms", 0)
		rep, err := st.ops.Reap(procctl.ReapOptions{
			Classes:       argStringSlice(m, "classes"),
			Budget:        argInt(m, "budget", 0),
			MinAge:        minAge,
			Apply:         apply,
			DryRun:        dryRun,
			AllowHostUI:   allowHostUI,
			Grace:         grace,
			Match:         strings.TrimSpace(argString(m, "match")),
			ProbeInterval: time.Duration(max(0, probeMS)) * time.Millisecond,
		})
		if err != nil {
			out, _ := json.Marshal(map[string]any{"error": err.Error()})
			return out, true
		}
		out, _ := json.Marshal(rep)
		return out, false
	}

	targets := extractProcTargets(m)
	if len(targets) == 0 {
		out, _ := json.Marshal(map[string]any{
			"error": fmt.Sprintf("pids or targets required for action %q", action),
		})
		return out, true
	}

	var (
		rep procctl.ActionReport
		err error
	)
	switch action {
	case "stop":
		grace := procctl.DefaultGrace
		if ms, ok := argIntOK(m, "grace_ms"); ok {
			grace = time.Duration(max(0, ms)) * time.Millisecond
		}
		rep, err = st.ops.Stop(targets, procctl.StopOptions{
			Tree:        true,
			Grace:       grace,
			DryRun:      dryRun,
			AllowHostUI: allowHostUI,
		})
	case "freeze":
		rep, err = st.ops.Freeze(targets, procctl.FreezeOptions{
			Tree:        true,
			Yield:       true,
			DryRun:      dryRun,
			AllowHostUI: allowHostUI,
		})
	case "thaw":
		rep, err = st.ops.Thaw(targets, procctl.ThawOptions{
			Tree:   true,
			DryRun: dryRun,
		})
	}
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return out, true
	}
	out, _ := json.Marshal(rep)
	return out, false
}

func extractProcTargets(m map[string]any) []procctl.TargetSpec {
	var targets []procctl.TargetSpec
	seen := make(map[int]bool)

	if rawTargets, ok := m["targets"].([]any); ok {
		for _, item := range rawTargets {
			obj, ok := item.(map[string]any)
			if !ok {
				continue
			}
			pid := argInt(obj, "pid", 0)
			if pid <= 0 || seen[pid] {
				continue
			}
			seen[pid] = true
			targets = append(targets, procctl.TargetSpec{
				PID:           pid,
				ExpectedStart: strings.TrimSpace(argString(obj, "expected_start")),
				Name:          strings.TrimSpace(argString(obj, "name")),
			})
		}
	}
	if rawPIDs, ok := m["pids"].([]any); ok {
		for _, item := range rawPIDs {
			pid := anyToInt(item, 0)
			if pid <= 0 || seen[pid] {
				continue
			}
			seen[pid] = true
			targets = append(targets, procctl.TargetSpec{PID: pid})
		}
	}
	return targets
}

func argString(m map[string]any, key string) string {
	v, _ := m[key].(string)
	return v
}

func argBool(m map[string]any, key string, def bool) bool {
	if v, ok := m[key].(bool); ok {
		return v
	}
	return def
}

func argInt(m map[string]any, key string, def int) int {
	if v, ok := argIntOK(m, key); ok {
		return v
	}
	return def
}

func argIntOK(m map[string]any, key string) (int, bool) {
	raw, exists := m[key]
	if !exists || raw == nil {
		return 0, false
	}
	switch v := raw.(type) {
	case float64:
		return int(v), true
	case int:
		return v, true
	case int64:
		return int(v), true
	case json.Number:
		if n, err := v.Int64(); err == nil {
			return int(n), true
		}
	}
	return 0, false
}

func anyToInt(raw any, def int) int {
	switch v := raw.(type) {
	case float64:
		return int(v)
	case int:
		return v
	case int64:
		return int(v)
	case json.Number:
		if n, err := v.Int64(); err == nil {
			return int(n)
		}
	}
	return def
}

func argStringSlice(m map[string]any, key string) []string {
	raw, ok := m[key].([]any)
	if !ok || len(raw) == 0 {
		return nil
	}
	out := make([]string, 0, len(raw))
	for _, item := range raw {
		if s, ok := item.(string); ok {
			s = strings.TrimSpace(s)
			if s != "" {
				out = append(out, s)
			}
		}
	}
	return out
}

type procToolGate struct{}

func (procToolGate) Caps() []abi.Capability { return nil }

func (procToolGate) Adjudicate(_ context.Context, c *abi.ToolCall) abi.Verdict {
	if armedProcTools.Load() == nil {
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameProc}
	}
	if c.Tool == ToolFakProcTriage || c.Tool == ToolFakProcReap {
		c.Engine = EngineProc
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameProc}
	}
	return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameProc}
}

// ArmProcTools arms the process triage and reap tools, registers the engine and
// adjudicator gate once, and returns the planner-facing tool catalog.
func ArmProcTools(opts ProcToolsOptions) ([]ToolDef, error) {
	ops := procctl.DefaultOps()
	if opts.Ops != nil {
		ops = *opts.Ops
	}
	triageFn := opts.TriageFn
	if triageFn == nil {
		triageFn = procctl.Triage
	}
	treeFn := opts.TreeFn
	if treeFn == nil {
		treeFn = procctl.Tree
	}

	armedProcTools.Store(&armedProcState{
		opts:     opts,
		ops:      ops,
		triageFn: triageFn,
		treeFn:   treeFn,
	})

	procEngineOnce.Do(func() {
		activeProcEngine = &procEngine{}
		abi.RegisterEngine(EngineProc, activeProcEngine)
	})

	procGateOnce.Do(func() {
		abi.RegisterAdjudicator(procToolRank, procToolGate{})
	})

	return ProcToolCatalog(), nil
}

// DisarmProcTools drops the armed process-control toolset.
func DisarmProcTools() {
	armedProcTools.Store(nil)
}

// ProcToolCatalog renders the process-control tools as loop ToolDefs, or nil when unarmed.
func ProcToolCatalog() []ToolDef {
	if armedProcTools.Load() == nil {
		return nil
	}
	return []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolFakProcTriage,
				Description: "Inspect host pressure, ranked suspect processes, full process triage, or start-time-fenced process trees.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "mode": {
      "type": "string",
      "enum": ["suspects", "triage", "tree"],
      "description": "Inspection mode: suspects (default), triage, or tree"
    },
    "pid": {
      "type": "integer",
      "description": "Root PID for tree mode (0 for all roots)"
    },
    "match": {
      "type": "string",
      "description": "Optional case-insensitive substring filter on process name or command line"
    },
    "min_age_sec": {
      "type": "integer",
      "description": "Minimum process age in seconds for suspect classification"
    },
    "probe_ms": {
      "type": "integer",
      "description": "Optional CPU stall probe interval in milliseconds (max 2000)"
    },
    "top": {
      "type": "integer",
      "description": "Maximum number of ranked entries to return"
    }
  }
}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolFakProcReap,
				Description: "Safely dry-run or apply bounded process reap, stop, freeze, or thaw actions with start-time and protected-ancestor fences.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "action": {
      "type": "string",
      "enum": ["reap", "stop", "freeze", "thaw"],
      "description": "Process-control action (default: reap)"
    },
    "classes": {
      "type": "array",
      "items": {"type": "string"},
      "description": "Reap classes: orphans, runaways, descendants, idle-shells, builds-tests, all-safe"
    },
    "pids": {
      "type": "array",
      "items": {"type": "integer"},
      "description": "Target PIDs for stop, freeze, or thaw"
    },
    "targets": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "pid": {"type": "integer"},
          "expected_start": {"type": "string"},
          "name": {"type": "string"}
        },
        "required": ["pid"]
      },
      "description": "Start-time-fenced targets for stop, freeze, or thaw"
    },
    "match": {
      "type": "string",
      "description": "Optional case-insensitive substring filter for reap"
    },
    "budget": {
      "type": "integer",
      "description": "Maximum processes to reap (default: 16)"
    },
    "min_age_sec": {
      "type": "integer",
      "description": "Minimum process age in seconds before reaping"
    },
    "grace_ms": {
      "type": "integer",
      "description": "Graceful interrupt wait in milliseconds before terminate"
    },
    "probe_ms": {
      "type": "integer",
      "description": "Optional CPU stall probe interval in milliseconds (max 2000)"
    },
    "apply": {
      "type": "boolean",
      "description": "Enact live process signaling; defaults to false (dry-run)"
    },
    "allow_host_ui": {
      "type": "boolean",
      "description": "Allow targeting PROTECTED_HOST_UI processes"
    }
  }
}`),
			},
		},
	}
}

func procToolAllow() []string {
	if armedProcTools.Load() == nil {
		return nil
	}
	return []string{ToolFakProcTriage, ToolFakProcReap}
}

func procToolMeta(tool string) (map[string]string, bool) {
	if armedProcTools.Load() == nil {
		return nil, false
	}
	switch tool {
	case ToolFakProcTriage:
		return map[string]string{
			"readOnlyHint":   "true",
			"idempotentHint": "false",
			"consistency":    "BEST_EFFORT",
		}, true
	case ToolFakProcReap:
		return map[string]string{
			"readOnlyHint":   "false",
			"idempotentHint": "false",
			"destructive":    "true",
		}, true
	default:
		return nil, false
	}
}
