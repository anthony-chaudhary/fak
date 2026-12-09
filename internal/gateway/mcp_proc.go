package gateway

import (
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/procctl"
)

const (
	defaultProcTriageTop    = 10
	maxProcTriageTop        = 50
	defaultProcMinAgeSec    = 300
	defaultProcReapBudget   = 16
	maxProcReapBudget       = 64
	defaultProcGraceMS      = 2000
	maxProcProbeMS          = 2000
	procSuspectsSchemaBrief = "fak.procctl.suspects/1"
)

type procServerHooks struct {
	ops    func() procctl.Ops
	triage func(procctl.TriageOptions) (procctl.TriageReport, error)
	tree   func(procctl.TreeOptions) (procctl.TreeReport, error)
}

var procHooksRegistry sync.Map // *Server -> procServerHooks

func (s *Server) setProcHooksForTest(
	ops func() procctl.Ops,
	triage func(procctl.TriageOptions) (procctl.TriageReport, error),
	tree func(procctl.TreeOptions) (procctl.TreeReport, error),
) {
	if s == nil {
		return
	}
	procHooksRegistry.Store(s, procServerHooks{ops: ops, triage: triage, tree: tree})
}

func (s *Server) clearProcHooksForTest() {
	if s != nil {
		procHooksRegistry.Delete(s)
	}
}

func (s *Server) procctlOps() procctl.Ops {
	if s != nil {
		if v, ok := procHooksRegistry.Load(s); ok {
			if h, ok := v.(procServerHooks); ok && h.ops != nil {
				return h.ops()
			}
		}
	}
	return procctl.DefaultOps()
}

func (s *Server) procTriage(opts procctl.TriageOptions) (procctl.TriageReport, error) {
	if s != nil {
		if v, ok := procHooksRegistry.Load(s); ok {
			if h, ok := v.(procServerHooks); ok && h.triage != nil {
				return h.triage(opts)
			}
		}
	}
	return procctl.Triage(opts)
}

func (s *Server) procTree(opts procctl.TreeOptions) (procctl.TreeReport, error) {
	if s != nil {
		if v, ok := procHooksRegistry.Load(s); ok {
			if h, ok := v.(procServerHooks); ok && h.tree != nil {
				return h.tree(opts)
			}
		}
	}
	return procctl.Tree(opts)
}

type ProcTriageRequest struct {
	Mode      string `json:"mode,omitempty"`
	PID       int    `json:"pid,omitempty"`
	Match     string `json:"match,omitempty"`
	MinAgeSec *int   `json:"min_age_sec,omitempty"`
	ProbeMS   int    `json:"probe_ms,omitempty"`
	Top       int    `json:"top,omitempty"`
}

type ProcSuspectsResponse struct {
	Schema           string                    `json:"schema"`
	Timestamp        string                    `json:"timestamp"`
	CallerPID        int                       `json:"caller_pid"`
	Host             procctl.HostPressure      `json:"host"`
	SuspectCount     int                       `json:"suspect_count"`
	Suspects         []procctl.Suspect         `json:"suspects"`
	SuggestedActions []procctl.SuggestedAction `json:"suggested_actions"`
}

type ProcTargetInput struct {
	PID           int    `json:"pid"`
	ExpectedStart string `json:"expected_start,omitempty"`
}

type ProcReapRequest struct {
	Action      string            `json:"action,omitempty"`
	Classes     []string          `json:"classes,omitempty"`
	PIDs        []int             `json:"pids,omitempty"`
	Targets     []ProcTargetInput `json:"targets,omitempty"`
	Match       string            `json:"match,omitempty"`
	Budget      int               `json:"budget,omitempty"`
	MinAgeSec   *int              `json:"min_age_sec,omitempty"`
	GraceMS     *int              `json:"grace_ms,omitempty"`
	ProbeMS     int               `json:"probe_ms,omitempty"`
	Apply       bool              `json:"apply,omitempty"`
	AllowHostUI bool              `json:"allow_host_ui,omitempty"`
}

func (s *Server) callProcTriage(req ProcTriageRequest) (any, error) {
	mode := strings.ToLower(strings.TrimSpace(req.Mode))
	if mode == "" {
		mode = "suspects"
	}
	if req.ProbeMS < 0 {
		return nil, fmt.Errorf("fak_proc_triage: probe_ms must be >= 0")
	}
	probeMS := min(req.ProbeMS, maxProcProbeMS)

	topN := req.Top
	if topN <= 0 {
		topN = defaultProcTriageTop
	}
	if topN > maxProcTriageTop {
		topN = maxProcTriageTop
	}

	minAgeSec := defaultProcMinAgeSec
	if req.MinAgeSec != nil {
		if *req.MinAgeSec < 0 {
			return nil, fmt.Errorf("fak_proc_triage: min_age_sec must be >= 0")
		}
		minAgeSec = *req.MinAgeSec
	}

	switch mode {
	case "tree":
		if req.PID < 0 {
			return nil, fmt.Errorf("fak_proc_triage: pid must be >= 1")
		}
		return s.procTree(procctl.TreeOptions{RootPID: req.PID})
	case "suspects", "triage":
		rep, err := s.procTriage(procctl.TriageOptions{
			TopN:          topN,
			ProbeInterval: time.Duration(probeMS) * time.Millisecond,
			Match:         req.Match,
			MatchOnly:     strings.TrimSpace(req.Match) != "",
			Classify: procctl.ClassifyOptions{
				MinAgeSec:    minAgeSec,
				HasMinAgeSec: true,
			},
		})
		if err != nil {
			return nil, err
		}
		if mode == "triage" {
			return rep, nil
		}
		suspects := rep.Suspects
		if suspects == nil {
			suspects = []procctl.Suspect{}
		}
		actions := rep.SuggestedActions
		if actions == nil {
			actions = []procctl.SuggestedAction{}
		}
		return ProcSuspectsResponse{
			Schema:           procSuspectsSchemaBrief,
			Timestamp:        rep.Timestamp,
			CallerPID:        rep.CallerPID,
			Host:             rep.Host,
			SuspectCount:     len(suspects),
			Suspects:         suspects,
			SuggestedActions: actions,
		}, nil
	default:
		return nil, fmt.Errorf("fak_proc_triage: invalid mode %q (want suspects|triage|tree)", mode)
	}
}

func (s *Server) callProcReap(req ProcReapRequest) (any, error) {
	action := strings.ToLower(strings.TrimSpace(req.Action))
	if action == "" {
		action = "reap"
	}
	if req.ProbeMS < 0 {
		return nil, fmt.Errorf("fak_proc_reap: probe_ms must be >= 0")
	}
	probeMS := min(req.ProbeMS, maxProcProbeMS)

	grace := time.Duration(defaultProcGraceMS) * time.Millisecond
	if req.GraceMS != nil {
		if *req.GraceMS < 0 {
			return nil, fmt.Errorf("fak_proc_reap: grace_ms must be >= 0")
		}
		if *req.GraceMS == 0 {
			grace = -1
		} else {
			grace = time.Duration(*req.GraceMS) * time.Millisecond
		}
	}

	dryRun := !req.Apply
	ops := s.procctlOps()

	switch action {
	case "reap":
		budget := req.Budget
		if budget <= 0 {
			budget = defaultProcReapBudget
		}
		if budget > maxProcReapBudget {
			budget = maxProcReapBudget
		}
		minAge := time.Duration(defaultProcMinAgeSec) * time.Second
		if req.MinAgeSec != nil {
			if *req.MinAgeSec < 0 {
				return nil, fmt.Errorf("fak_proc_reap: min_age_sec must be >= 0")
			}
			if *req.MinAgeSec == 0 {
				minAge = -1
			} else {
				minAge = time.Duration(*req.MinAgeSec) * time.Second
			}
		}
		return ops.Reap(procctl.ReapOptions{
			Classes:       req.Classes,
			Budget:        budget,
			MinAge:        minAge,
			Grace:         grace,
			Match:         req.Match,
			ProbeInterval: time.Duration(probeMS) * time.Millisecond,
			Apply:         req.Apply,
			DryRun:        dryRun,
			AllowHostUI:   req.AllowHostUI,
		})
	case "stop", "freeze", "thaw":
		targets, err := collectProcMCPTargets(req.PIDs, req.Targets)
		if err != nil {
			return nil, err
		}
		switch action {
		case "stop":
			return ops.Stop(targets, procctl.StopOptions{
				Tree:        true,
				Grace:       max(0, grace),
				DryRun:      dryRun,
				AllowHostUI: req.AllowHostUI,
			})
		case "freeze":
			return ops.Freeze(targets, procctl.FreezeOptions{
				Tree:        true,
				Yield:       true,
				AllowHostUI: req.AllowHostUI,
				DryRun:      dryRun,
			})
		case "thaw":
			return ops.Thaw(targets, procctl.ThawOptions{
				Tree:   true,
				DryRun: dryRun,
			})
		}
	}
	return nil, fmt.Errorf("fak_proc_reap: invalid action %q (want reap|stop|freeze|thaw)", action)
}

func collectProcMCPTargets(pids []int, inputs []ProcTargetInput) ([]procctl.TargetSpec, error) {
	seen := make(map[int]int, len(pids)+len(inputs))
	targets := make([]procctl.TargetSpec, 0, len(pids)+len(inputs))
	for _, t := range inputs {
		if t.PID <= 0 {
			return nil, fmt.Errorf("fak_proc_reap: target pid must be >= 1")
		}
		if idx, exists := seen[t.PID]; exists {
			if t.ExpectedStart != "" && targets[idx].ExpectedStart == "" {
				targets[idx].ExpectedStart = t.ExpectedStart
			}
			continue
		}
		seen[t.PID] = len(targets)
		targets = append(targets, procctl.TargetSpec{
			PID:           t.PID,
			ExpectedStart: t.ExpectedStart,
		})
	}
	for _, pid := range pids {
		if pid <= 0 {
			return nil, fmt.Errorf("fak_proc_reap: pid must be >= 1")
		}
		if _, exists := seen[pid]; exists {
			continue
		}
		seen[pid] = len(targets)
		targets = append(targets, procctl.TargetSpec{PID: pid})
	}
	if len(targets) == 0 {
		return nil, fmt.Errorf("fak_proc_reap: pids or targets required for stop/freeze/thaw")
	}
	return targets, nil
}

var procTriageInputSchema = json.RawMessage(`{
  "type": "object",
  "properties": {
    "mode": {
      "type": "string",
      "enum": ["suspects", "triage", "tree"],
      "description": "inspection mode: suspects (default, ranked compact view), triage (full report), or tree (process hierarchy)"
    },
    "pid": {
      "type": "integer",
      "minimum": 1,
      "description": "optional root pid for tree mode"
    },
    "match": {
      "type": "string",
      "description": "case-insensitive substring to filter or prioritize processes by name or cmdline"
    },
    "min_age_sec": {
      "type": "integer",
      "minimum": 0,
      "description": "minimum process age in seconds before flagging idle/stale/stalled (default 300)"
    },
    "probe_ms": {
      "type": "integer",
      "minimum": 0,
      "maximum": 2000,
      "description": "optional CPU stall probe interval in milliseconds (0..2000)"
    },
    "top": {
      "type": "integer",
      "minimum": 1,
      "maximum": 50,
      "description": "maximum entries to return (default 10, max 50)"
    }
  },
  "additionalProperties": false
}`)

var procReapInputSchema = json.RawMessage(`{
  "type": "object",
  "properties": {
    "action": {
      "type": "string",
      "enum": ["reap", "stop", "freeze", "thaw"],
      "description": "process control action: reap (default), stop, freeze, or thaw"
    },
    "classes": {
      "type": "array",
      "items": {"type": "string"},
      "description": "reap classes: orphans, runaways, descendants, idle-shells, builds-tests, stale-subtools, stalled, all-safe"
    },
    "pids": {
      "type": "array",
      "items": {"type": "integer", "minimum": 1},
      "description": "target pids for stop, freeze, or thaw"
    },
    "targets": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "pid": {"type": "integer", "minimum": 1},
          "expected_start": {"type": "string"}
        },
        "required": ["pid"],
        "additionalProperties": false
      },
      "description": "start-time-fenced targets for stop, freeze, or thaw"
    },
    "match": {
      "type": "string",
      "description": "case-insensitive substring to scope reap candidates by name or cmdline"
    },
    "budget": {
      "type": "integer",
      "minimum": 1,
      "maximum": 64,
      "description": "maximum processes to reap (default 16, max 64)"
    },
    "min_age_sec": {
      "type": "integer",
      "minimum": 0,
      "description": "minimum process age in seconds before reaping (default 300)"
    },
    "grace_ms": {
      "type": "integer",
      "minimum": 0,
      "description": "graceful interrupt wait in milliseconds before terminate (default 2000)"
    },
    "probe_ms": {
      "type": "integer",
      "minimum": 0,
      "maximum": 2000,
      "description": "optional CPU stall probe interval in milliseconds (0..2000)"
    },
    "apply": {
      "type": "boolean",
      "description": "when true, enact the action; default false performs a dry-run preview for all actions"
    },
    "allow_host_ui": {
      "type": "boolean",
      "description": "allow targeting PROTECTED_HOST_UI processes"
    }
  },
  "additionalProperties": false
}`)

func procToolDescriptors() []map[string]any {
	triageAnn := readOnlyToolAnnotations().toMap()
	triageAnn["openWorldHint"] = false

	reapAnn := destructiveToolAnnotations().toMap()
	reapAnn["readOnlyHint"] = false
	reapAnn["idempotentHint"] = false
	reapAnn["openWorldHint"] = false

	return []map[string]any{
		{
			"name":        "fak_proc_triage",
			"description": "Inspect host process tree and triage stale, hung, orphan, zombie, subtool, or runaway processes by pid. Supports suspects (ranked compact view, default), triage (full report), and tree (process hierarchy).",
			"inputSchema": procTriageInputSchema,
			"annotations": triageAnn,
		},
		{
			"name":        "fak_proc_reap",
			"description": "Dry-run or enact bounded process control actions (reap, stop, freeze, thaw) on stale, hung, orphan, subtool, or runaway processes. Defaults to apply=false (dry-run preview) for all actions.",
			"inputSchema": procReapInputSchema,
			"annotations": reapAnn,
		},
	}
}
