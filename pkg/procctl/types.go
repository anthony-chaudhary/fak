package procctl

import (
	"strings"
	"time"
	"unicode/utf8"
)

const (
	SchemaTriage = "fak.procctl.triage/1"
	SchemaAction = "fak.procctl.action/1"
	SchemaTree   = "fak.procctl.tree/1"
)

const (
	RefusalProtectedAncestor = "PROTECTED_ANCESTOR"
	RefusalProtectedSystem   = "PROTECTED_SYSTEM"
	RefusalProtectedHostUI   = "PROTECTED_HOST_UI"
	RefusalStartTimeMismatch = "START_TIME_MISMATCH"
	RefusalNotFound          = "NOT_FOUND"
	RefusalStillAlive        = "STILL_ALIVE"
	RefusalBudgetExceeded    = "BUDGET_EXCEEDED"
)

const (
	RelationSelf       = "self"
	RelationAncestor   = "ancestor"
	RelationDescendant = "descendant"
	RelationAgent      = "agent"
	RelationOrphan     = "orphan"
	RelationRunaway    = "runaway"
	RelationOther      = "other"
)

const (
	FlagHighRAM         = "HIGH_RAM"
	FlagHighThreads     = "HIGH_THREADS"
	FlagHighHandles     = "HIGH_HANDLES"
	FlagOrphan          = "ORPHAN"
	FlagIdleShell       = "IDLE_SHELL"
	FlagHungBuildOrTest = "HUNG_BUILD_OR_TEST"
	FlagAgentProcess    = "AGENT_PROCESS"
	FlagStaleSubtool    = "STALE_SUBTOOL"
	FlagStalledCPU      = "STALLED_CPU"
)

const (
	PressureOK       = "ok"
	PressureWarning  = "warning"
	PressureCritical = "critical"
	PressureUnknown  = "unknown"
)

const (
	MaxCmdlineLen      = 512
	DefaultTopN        = 15
	DefaultHighRAMMB   = 4096
	DefaultHighThreads = 2000
	DefaultHighHandles = 10000
	DefaultReapBudget  = 16
	DefaultMinAge      = 5 * time.Minute
	DefaultGrace       = 2 * time.Second
	MaxProbeInterval   = 2 * time.Second
)

// HostPressure summarizes physical and commit memory headroom.
type HostPressure struct {
	TotalPhysicalMB int     `json:"total_physical_mb"`
	AvailPhysicalMB int     `json:"avail_physical_mb"`
	UsedPct         float64 `json:"used_pct"`
	CommitTotalMB   int     `json:"commit_total_mb"`
	CommitLimitMB   int     `json:"commit_limit_mb"`
	Level           string  `json:"level"`
}

// ProcessInfo represents one process snapshot and classification row.
type ProcessInfo struct {
	PID             int      `json:"pid"`
	PPID            int      `json:"ppid"`
	Name            string   `json:"name"`
	Cmdline         string   `json:"cmdline"`
	Start           string   `json:"start"`
	AgeSec          int      `json:"age_sec"`
	CPUSec          float64  `json:"cpu_sec"`
	WSMB            int      `json:"ws_mb"`
	CommitMB        int      `json:"commit_mb"`
	Threads         int      `json:"threads"`
	Handles         int      `json:"handles"`
	Relation        string   `json:"relation"`
	Protected       bool     `json:"protected"`
	ProtectedReason string   `json:"protected_reason,omitempty"`
	Flags           []string `json:"flags"`
	ChildCount      int      `json:"child_count"`
}

// SnapshotOptions configures platform process collection.
type SnapshotOptions struct {
	IncludeCmdline bool
}

// ClassifyOptions configures process protection, relation, and flag classification.
type ClassifyOptions struct {
	CallerPID    int
	HighRAMMB    int
	HighThreads  int
	HighHandles  int
	MinAgeSec    int
	HasMinAgeSec bool
	Platform     string
}

// TriageOptions configures Triage and BuildTriage.
type TriageOptions struct {
	TopN           int
	IncludeCmdline bool
	SkipCmdline    bool
	ProbeInterval  time.Duration
	Match          string
	MatchOnly      bool
	Classify       ClassifyOptions
}

// TreeOptions configures Tree and BuildTree.
type TreeOptions struct {
	RootPID        int
	CallerPID      int
	IncludeCmdline bool
	SkipCmdline    bool
}

// TargetSpec identifies one target process with an optional start-time fence.
type TargetSpec struct {
	PID           int    `json:"pid"`
	ExpectedStart string `json:"expected_start,omitempty"`
	Name          string `json:"name,omitempty"`
}

// SuggestedAction proposes a concrete CLI or API action from triage findings.
type SuggestedAction struct {
	Verb       string `json:"verb"`
	Command    string `json:"command"`
	TargetPIDs []int  `json:"target_pids"`
	Class      string `json:"class,omitempty"`
	Reason     string `json:"reason"`
}

// Suspect represents a ranked non-protected process tree root eligible for review or reap.
type Suspect struct {
	Process      ProcessInfo `json:"process"`
	Score        int         `json:"score"`
	Severity     string      `json:"severity"`
	Class        string      `json:"class"`
	Reasons      []string    `json:"reasons"`
	TreeCount    int         `json:"tree_count"`
	TreeWSMB     int         `json:"tree_ws_mb"`
	SafeToReap   bool        `json:"safe_to_reap"`
	ScopeMatched bool        `json:"scope_matched,omitempty"`
	ReapCommand  string      `json:"reap_command"`
	ReapTarget   TargetSpec  `json:"reap_target"`
}

// TriageReport is the schema-versioned triage payload.
type TriageReport struct {
	Schema           string            `json:"schema"`
	Timestamp        string            `json:"timestamp"`
	CallerPID        int               `json:"caller_pid"`
	Host             HostPressure      `json:"host"`
	TotalProcesses   int               `json:"total_processes"`
	ProtectedPIDs    []int             `json:"protected_pids"`
	TopByRAM         []ProcessInfo     `json:"top_by_ram"`
	TopByThreads     []ProcessInfo     `json:"top_by_threads"`
	Descendants      []ProcessInfo     `json:"descendants"`
	Orphans          []ProcessInfo     `json:"orphans"`
	Runaways         []ProcessInfo     `json:"runaways"`
	Suspects         []Suspect         `json:"suspects"`
	SuggestedActions []SuggestedAction `json:"suggested_actions"`
}

// TreeNode represents a process and its start-time-fenced children.
type TreeNode struct {
	Process  ProcessInfo `json:"process"`
	Children []TreeNode  `json:"children"`
}

// TreeReport is the schema-versioned process tree payload.
type TreeReport struct {
	Schema        string     `json:"schema"`
	Timestamp     string     `json:"timestamp"`
	CallerPID     int        `json:"caller_pid"`
	RootPID       int        `json:"root_pid"`
	ProtectedPIDs []int      `json:"protected_pids"`
	Roots         []TreeNode `json:"roots"`
	TotalNodes    int        `json:"total_nodes"`
}

// ActionOutcome records the per-target result of stop, freeze, thaw, or reap.
type ActionOutcome struct {
	PID           int    `json:"pid"`
	Name          string `json:"name,omitempty"`
	Action        string `json:"action"`
	OK            bool   `json:"ok"`
	DryRun        bool   `json:"dry_run,omitempty"`
	Skipped       bool   `json:"skipped,omitempty"`
	Refusal       string `json:"refusal,omitempty"`
	Detail        string `json:"detail,omitempty"`
	AffectedPIDs  []int  `json:"affected_pids"`
	VerifiedDead  bool   `json:"verified_dead,omitempty"`
	ReclaimedWSMB int    `json:"reclaimed_ws_mb,omitempty"`
}

// ActionReport is the schema-versioned action payload.
type ActionReport struct {
	Schema             string          `json:"schema"`
	Timestamp          string          `json:"timestamp"`
	Action             string          `json:"action"`
	DryRun             bool            `json:"dry_run"`
	OK                 bool            `json:"ok"`
	HostBefore         HostPressure    `json:"host_before"`
	HostAfter          HostPressure    `json:"host_after"`
	Outcomes           []ActionOutcome `json:"outcomes"`
	TotalReclaimedWSMB int             `json:"total_reclaimed_ws_mb"`
}

// TruncateCmdline trims whitespace and caps s at MaxCmdlineLen bytes on a valid UTF-8 boundary.
func TruncateCmdline(s string) string {
	s = strings.TrimSpace(s)
	if len(s) <= MaxCmdlineLen {
		return s
	}
	cut := MaxCmdlineLen
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}

// EvaluateHostPressure classifies physical memory pressure from MB counts.
func EvaluateHostPressure(totalMB, availMB, commitTotalMB, commitLimitMB int) HostPressure {
	hp := HostPressure{
		TotalPhysicalMB: totalMB,
		AvailPhysicalMB: availMB,
		CommitTotalMB:   commitTotalMB,
		CommitLimitMB:   commitLimitMB,
		Level:           PressureUnknown,
	}
	if totalMB <= 0 {
		return hp
	}
	if availMB < 0 {
		availMB = 0
		hp.AvailPhysicalMB = 0
	}
	if availMB > totalMB {
		availMB = totalMB
		hp.AvailPhysicalMB = totalMB
	}
	hp.UsedPct = float64(totalMB-availMB) / float64(totalMB) * 100.0
	switch {
	case availMB < 16*1024 || hp.UsedPct > 90.0:
		hp.Level = PressureCritical
	case availMB < 32*1024 || hp.UsedPct > 80.0:
		hp.Level = PressureWarning
	default:
		hp.Level = PressureOK
	}
	return hp
}

func normalizeProcessInfo(p ProcessInfo) ProcessInfo {
	p.Name = strings.TrimSpace(p.Name)
	p.Cmdline = TruncateCmdline(p.Cmdline)
	if p.Flags == nil {
		p.Flags = []string{}
	}
	return p
}

func normalizeProcessSlice(in []ProcessInfo) []ProcessInfo {
	if in == nil {
		return []ProcessInfo{}
	}
	out := make([]ProcessInfo, len(in))
	for i, p := range in {
		out[i] = normalizeProcessInfo(p)
	}
	return out
}

func stripExeSuffix(name string) string {
	name = strings.TrimSpace(name)
	if len(name) >= 4 && strings.EqualFold(name[len(name)-4:], ".exe") {
		return name[:len(name)-4]
	}
	return name
}
