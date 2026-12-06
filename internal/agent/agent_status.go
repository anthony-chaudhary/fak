package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/processalive"
)

const (
	AgentStatusSchema           = "fak.agent_status.v1"
	ToolAgentStatus             = "agent_status"
	DefaultStatusHeartbeatStale = 30 * time.Second
	statusSidecarSuffix         = ".status.json"
	statusFilePerm              = 0o644
	statusDirPerm               = 0o755
	msPerSecond                 = 1000
)

type AgentLifecycleState string

const (
	AgentStateStarting     AgentLifecycleState = "starting"
	AgentStateRunning      AgentLifecycleState = "running"
	AgentStateWaitingTool  AgentLifecycleState = "waiting_tool"
	AgentStateWaitingModel AgentLifecycleState = "waiting_model"
	AgentStateIdle         AgentLifecycleState = "idle"
	AgentStateCompleted    AgentLifecycleState = "completed"
	AgentStateStopped      AgentLifecycleState = "stopped"
	AgentStateFailed       AgentLifecycleState = "failed"
	AgentStateLost         AgentLifecycleState = "lost"
)

type AgentGoalState string

const (
	GoalStateNone      AgentGoalState = "none"
	GoalStateActive    AgentGoalState = "active"
	GoalStateCompleted AgentGoalState = "completed"
	GoalStateBlocked   AgentGoalState = "blocked"
)

const (
	EvidenceAuthoritative = "authoritative"
	EvidenceCorroborated  = "corroborated"
	EvidenceInferred      = "inferred"

	TerminalSucceeded   = "succeeded"
	TerminalStopped     = "stopped"
	TerminalFailed      = "failed"
	TerminalUnknownLoss = "unknown_terminal_loss"

	ActionNone           = "none"
	ActionContinue       = "continue"
	ActionWaitTool       = "wait_tool"
	ActionResume         = "resume"
	ActionInspectFailure = "inspect_failure"
)

type AgentStatusBudget struct {
	MaxTurns        int   `json:"max_turns,omitempty"`
	TurnsUsed       int   `json:"turns_used"`
	TurnsRemaining  int   `json:"turns_remaining,omitempty"`
	MaxTokens       int64 `json:"max_tokens,omitempty"`
	TokensUsed      int64 `json:"tokens_used,omitempty"`
	TokensRemaining int64 `json:"tokens_remaining,omitempty"`
	MaxDurationMS   int64 `json:"max_duration_ms,omitempty"`
	ElapsedMS       int64 `json:"elapsed_ms,omitempty"`
	RemainingMS     int64 `json:"remaining_ms,omitempty"`
}

type AgentStatusReport struct {
	Schema            string              `json:"schema"`
	SessionID         string              `json:"session_id"`
	AttemptID         string              `json:"attempt_id,omitempty"`
	State             AgentLifecycleState `json:"state"`
	GoalState         AgentGoalState      `json:"goal_state"`
	LastHeartbeatMS   int64               `json:"last_heartbeat_unix_ms,omitempty"`
	HeartbeatAgeMS    int64               `json:"heartbeat_age_ms,omitempty"`
	HeartbeatStale    bool                `json:"heartbeat_stale"`
	LastEvent         string              `json:"last_event"`
	CurrentTool       string              `json:"current_tool,omitempty"`
	ToolHandle        string              `json:"tool_handle,omitempty"`
	ToolLive          bool                `json:"tool_live,omitempty"`
	RuntimePresent    bool                `json:"runtime_present"`
	ProcessLive       bool                `json:"process_live"`
	GuardLive         bool                `json:"guard_live"`
	LauncherLive      bool                `json:"launcher_live"`
	TerminalOutcome   string              `json:"terminal_outcome,omitempty"`
	EvidenceStrength  string              `json:"evidence_strength"`
	Evidence          []string            `json:"evidence"`
	Budget            AgentStatusBudget   `json:"budget"`
	Resumable         bool                `json:"resumable"`
	RecommendedAction string              `json:"recommended_action"`
	ParentSessionID   string              `json:"parent_session_id,omitempty"`
	ChildSessionIDs   []string            `json:"child_session_ids,omitempty"`
	Revision          uint64              `json:"revision"`
	Witness           string              `json:"witness"`
}

type StatusRuntimeRecord struct {
	SessionID       string              `json:"session_id"`
	AttemptID       string              `json:"attempt_id,omitempty"`
	PID             int                 `json:"pid,omitempty"`
	GuardPID        int                 `json:"guard_pid,omitempty"`
	LauncherPID     int                 `json:"launcher_pid,omitempty"`
	State           AgentLifecycleState `json:"state"`
	GoalState       AgentGoalState      `json:"goal_state"`
	StartedAtMS     int64               `json:"started_at_unix_ms,omitempty"`
	LastHeartbeatMS int64               `json:"last_heartbeat_unix_ms,omitempty"`
	LastEvent       string              `json:"last_event,omitempty"`
	CurrentTool     string              `json:"current_tool,omitempty"`
	ToolHandle      string              `json:"tool_handle,omitempty"`
	ToolPID         int                 `json:"tool_pid,omitempty"`
	ToolLive        bool                `json:"tool_live,omitempty"`
	TerminalOutcome string              `json:"terminal_outcome,omitempty"`
	Budget          AgentStatusBudget   `json:"budget"`
	ParentSessionID string              `json:"parent_session_id,omitempty"`
	ChildSessionIDs []string            `json:"child_session_ids,omitempty"`
	Revision        uint64              `json:"revision"`
}

type AgentStatusOptions struct {
	SessionID      string
	SessionDir     string
	StaleThreshold time.Duration
	Now            time.Time
	ProcessProbe   func(int) bool
}

var (
	statusTrackersMu     sync.RWMutex
	activeStatusTrackers = map[string]*StatusTracker{}
	defaultStatusSession atomic.Value
	globalStatusRevision atomic.Uint64
)

type StatusTracker struct {
	mu         sync.Mutex
	sessionDir string
	rec        StatusRuntimeRecord
}

func NewStatusTracker(sessionID, attemptID, sessionDir string) *StatusTracker {
	cleanID := sanitizeStatusToken(sessionID)
	if cleanID == "" {
		cleanID = "ephemeral-session"
	}
	cleanAttempt := sanitizeStatusToken(attemptID)
	if cleanAttempt == "" {
		cleanAttempt = "attempt-1"
	}
	nowMS := time.Now().UTC().UnixMilli()
	pid := os.Getpid()
	rev := globalStatusRevision.Add(1)
	t := &StatusTracker{
		sessionDir: sessionDir,
		rec: StatusRuntimeRecord{
			SessionID:       cleanID,
			AttemptID:       cleanAttempt,
			PID:             pid,
			GuardPID:        pid,
			LauncherPID:     os.Getppid(),
			State:           AgentStateStarting,
			GoalState:       GoalStateNone,
			StartedAtMS:     nowMS,
			LastHeartbeatMS: nowMS,
			LastEvent:       "session_start",
			Revision:        rev,
		},
	}
	statusTrackersMu.Lock()
	activeStatusTrackers[cleanID] = t
	statusTrackersMu.Unlock()
	defaultStatusSession.Store(cleanID)
	_ = t.persistLocked()
	return t
}

func UnregisterStatusTracker(sessionID string) {
	cleanID := sanitizeStatusToken(sessionID)
	statusTrackersMu.Lock()
	delete(activeStatusTrackers, cleanID)
	statusTrackersMu.Unlock()
}

func (t *StatusTracker) Update(mut func(*StatusRuntimeRecord)) StatusRuntimeRecord {
	t.mu.Lock()
	defer t.mu.Unlock()
	if mut != nil {
		mut(&t.rec)
	}
	t.rec.SessionID = sanitizeStatusToken(t.rec.SessionID)
	t.rec.AttemptID = sanitizeStatusToken(t.rec.AttemptID)
	t.rec.CurrentTool = sanitizeStatusToken(t.rec.CurrentTool)
	t.rec.ToolHandle = sanitizeStatusToken(t.rec.ToolHandle)
	t.rec.ParentSessionID = sanitizeStatusToken(t.rec.ParentSessionID)
	if len(t.rec.ChildSessionIDs) > 0 {
		cleanChildren := make([]string, 0, len(t.rec.ChildSessionIDs))
		for _, ch := range t.rec.ChildSessionIDs {
			if c := sanitizeStatusToken(ch); c != "" {
				cleanChildren = append(cleanChildren, c)
			}
		}
		sort.Strings(cleanChildren)
		t.rec.ChildSessionIDs = cleanChildren
	}
	nextRev := globalStatusRevision.Add(1)
	if nextRev <= t.rec.Revision {
		nextRev = t.rec.Revision + 1
	}
	t.rec.Revision = nextRev
	_ = t.persistLocked()
	return t.rec
}

func (t *StatusTracker) Heartbeat(at time.Time, event string) StatusRuntimeRecord {
	if at.IsZero() {
		at = time.Now().UTC()
	}
	return t.Update(func(r *StatusRuntimeRecord) {
		r.LastHeartbeatMS = at.UTC().UnixMilli()
		if ev := sanitizeStatusEvent(event); ev != "" {
			r.LastEvent = ev
		}
	})
}

func (t *StatusTracker) BeginTool(toolName, handle string, toolPID int, at time.Time) StatusRuntimeRecord {
	if at.IsZero() {
		at = time.Now().UTC()
	}
	return t.Update(func(r *StatusRuntimeRecord) {
		r.State = AgentStateWaitingTool
		r.CurrentTool = sanitizeStatusToken(toolName)
		r.ToolHandle = sanitizeStatusToken(handle)
		r.ToolPID = toolPID
		r.ToolLive = true
		r.LastHeartbeatMS = at.UTC().UnixMilli()
		r.LastEvent = "tool_call"
	})
}

func (t *StatusTracker) EndTool(at time.Time) StatusRuntimeRecord {
	if at.IsZero() {
		at = time.Now().UTC()
	}
	return t.Update(func(r *StatusRuntimeRecord) {
		r.State = AgentStateRunning
		r.CurrentTool = ""
		r.ToolHandle = ""
		r.ToolPID = 0
		r.ToolLive = false
		r.LastHeartbeatMS = at.UTC().UnixMilli()
		r.LastEvent = "tool_result"
	})
}

func (t *StatusTracker) Finish(state AgentLifecycleState, outcome string, goalState AgentGoalState, at time.Time) StatusRuntimeRecord {
	if at.IsZero() {
		at = time.Now().UTC()
	}
	return t.Update(func(r *StatusRuntimeRecord) {
		r.State = state
		r.TerminalOutcome = sanitizeStatusEvent(outcome)
		if goalState != "" {
			r.GoalState = goalState
		}
		r.CurrentTool = ""
		r.ToolHandle = ""
		r.ToolPID = 0
		r.ToolLive = false
		r.LastHeartbeatMS = at.UTC().UnixMilli()
		r.LastEvent = "terminal"
	})
}

func (t *StatusTracker) Snapshot() StatusRuntimeRecord {
	t.mu.Lock()
	defer t.mu.Unlock()
	cp := t.rec
	cp.ChildSessionIDs = append([]string(nil), t.rec.ChildSessionIDs...)
	return cp
}

func (t *StatusTracker) persistLocked() error {
	if strings.TrimSpace(t.sessionDir) == "" || t.rec.SessionID == "" {
		return nil
	}
	return SaveStatusRuntimeRecord(t.sessionDir, t.rec)
}

func SaveStatusRuntimeRecord(dir string, rec StatusRuntimeRecord) error {
	cleanID := sanitizeStatusToken(rec.SessionID)
	if cleanID == "" {
		return errors.New("agent status: session_id is required")
	}
	if strings.TrimSpace(dir) == "" {
		dir = DefaultSessionCheckpointDir
	}
	if err := os.MkdirAll(dir, statusDirPerm); err != nil {
		return err
	}
	rec.SessionID = cleanID
	data, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return err
	}
	target := filepath.Join(dir, cleanID+statusSidecarSuffix)
	return publishSessionCheckpoint(target, data)
}

func LoadStatusRuntimeRecord(sessionID, dir string) (*StatusRuntimeRecord, error) {
	cleanID := sanitizeStatusToken(sessionID)
	if cleanID == "" {
		return nil, errors.New("agent status: session_id is required")
	}
	if strings.TrimSpace(dir) == "" {
		dir = DefaultSessionCheckpointDir
	}
	target := filepath.Join(dir, cleanID+statusSidecarSuffix)
	data, err := os.ReadFile(target)
	if err != nil {
		return nil, err
	}
	var rec StatusRuntimeRecord
	if err := json.Unmarshal(data, &rec); err != nil {
		return nil, err
	}
	rec.SessionID = cleanID
	return &rec, nil
}

func ValidateAgentStatusToolArgs(args map[string]any) (string, error) {
	if len(args) == 0 {
		return "", nil
	}
	var sessionID string
	for k, v := range args {
		switch k {
		case "session_id":
			s, ok := v.(string)
			if !ok {
				return "", errors.New("agent_status: session_id must be a string")
			}
			sessionID = sanitizeStatusToken(s)
		default:
			return "", fmt.Errorf("agent_status: read-only status surface refuses caller field %q", k)
		}
	}
	return sessionID, nil
}

func InspectAgentStatus(opts AgentStatusOptions) (AgentStatusReport, error) {
	now := opts.Now
	if now.IsZero() {
		now = time.Now().UTC()
	}
	nowMS := now.UTC().UnixMilli()
	staleAfter := opts.StaleThreshold
	if staleAfter <= 0 {
		staleAfter = DefaultStatusHeartbeatStale
	}
	probe := opts.ProcessProbe
	if probe == nil {
		probe = processalive.Check
	}
	dir := strings.TrimSpace(opts.SessionDir)
	if dir == "" {
		dir = DefaultSessionCheckpointDir
	}

	sessionID := sanitizeStatusToken(opts.SessionID)
	if sessionID == "" {
		if v, ok := defaultStatusSession.Load().(string); ok && v != "" {
			sessionID = v
		}
	}
	if sessionID == "" {
		sessionID = discoverLatestSessionID(dir)
	}

	var rec *StatusRuntimeRecord
	inMemory := false
	if sessionID != "" {
		statusTrackersMu.RLock()
		tr := activeStatusTrackers[sessionID]
		statusTrackersMu.RUnlock()
		if tr != nil {
			snap := tr.Snapshot()
			rec = &snap
			inMemory = true
		}
	}
	if rec == nil && sessionID != "" {
		if loaded, err := LoadStatusRuntimeRecord(sessionID, dir); err == nil {
			rec = loaded
		}
	}

	var cp *SessionCheckpoint
	if sessionID != "" {
		if loadedCP, err := LoadSessionCheckpoint(sessionID, dir); err == nil {
			cp = loadedCP
		}
	}

	if rec == nil && cp == nil {
		if opts.SessionID != "" {
			return AgentStatusReport{}, fmt.Errorf("agent status: session %q not found", sessionID)
		}
		rev := globalStatusRevision.Add(1)
		rep := AgentStatusReport{
			Schema:            AgentStatusSchema,
			SessionID:         "local-process",
			State:             AgentStateIdle,
			GoalState:         deriveTodoGoalState(),
			LastHeartbeatMS:   nowMS,
			HeartbeatStale:    false,
			LastEvent:         "none",
			RuntimePresent:    true,
			ProcessLive:       probe(os.Getpid()),
			GuardLive:         armedSessionTools.Load(),
			LauncherLive:      probe(os.Getppid()),
			EvidenceStrength:  EvidenceAuthoritative,
			Evidence:          []string{"process_live"},
			Resumable:         false,
			RecommendedAction: ActionContinue,
			Revision:          rev,
		}
		if rep.GoalState == GoalStateCompleted {
			rep.Evidence = append(rep.Evidence, "goal_completed")
		}
		rep.Witness = computeStatusWitness(rep)
		return rep, nil
	}

	return buildReconciledStatusReport(sessionID, rec, inMemory, cp, nowMS, staleAfter.Milliseconds(), probe), nil
}

func buildReconciledStatusReport(
	sessionID string,
	rec *StatusRuntimeRecord,
	inMemory bool,
	cp *SessionCheckpoint,
	nowMS int64,
	staleLimitMS int64,
	probe func(int) bool,
) AgentStatusReport {
	var base StatusRuntimeRecord
	if rec != nil {
		base = *rec
	} else {
		base.SessionID = sessionID
	}
	if base.SessionID == "" && cp != nil {
		base.SessionID = sanitizeStatusToken(cp.SessionID)
	}

	cpEvent, cpUnfinished := checkpointEventFacts(cp)
	if base.LastEvent == "" {
		base.LastEvent = cpEvent
	}
	if base.LastHeartbeatMS == 0 && cp != nil && !cp.UpdatedAt.IsZero() {
		base.LastHeartbeatMS = cp.UpdatedAt.UTC().UnixMilli()
	}
	if base.StartedAtMS == 0 && cp != nil && !cp.CreatedAt.IsZero() {
		base.StartedAtMS = cp.CreatedAt.UTC().UnixMilli()
	}
	if cp != nil && cp.Turn > base.Budget.TurnsUsed {
		base.Budget.TurnsUsed = cp.Turn
	}
	if base.GoalState == "" || base.GoalState == GoalStateNone {
		if todoGoal := deriveTodoGoalState(); todoGoal != GoalStateNone && inMemory {
			base.GoalState = todoGoal
		} else if cp != nil {
			switch strings.ToLower(strings.TrimSpace(cp.Status)) {
			case "completed", "done", "succeeded":
				base.GoalState = GoalStateCompleted
			case "active", "running":
				base.GoalState = GoalStateActive
			default:
				base.GoalState = GoalStateNone
			}
		} else {
			base.GoalState = GoalStateNone
		}
	}
	if base.State == "" && cp != nil {
		switch strings.ToLower(strings.TrimSpace(cp.Status)) {
		case "completed", "done", "succeeded":
			base.State = AgentStateCompleted
			base.TerminalOutcome = TerminalSucceeded
		case "failed", "error":
			base.State = AgentStateFailed
			base.TerminalOutcome = TerminalFailed
		case "stopped", "cancelled", "canceled":
			base.State = AgentStateStopped
			base.TerminalOutcome = TerminalStopped
		default:
			base.State = AgentStateRunning
		}
	}

	procLive := false
	hasPID := base.PID > 0
	if hasPID {
		procLive = probe(base.PID)
	}
	guardLive := false
	if base.GuardPID > 0 {
		guardLive = probe(base.GuardPID)
	} else if inMemory {
		guardLive = armedSessionTools.Load()
	}
	launcherLive := false
	if base.LauncherPID > 0 {
		launcherLive = probe(base.LauncherPID)
	}
	toolLive := false
	if base.ToolHandle != "" {
		if base.ToolPID > 0 {
			toolLive = probe(base.ToolPID)
		} else {
			toolLive = base.ToolLive && procLive
		}
	}

	ageMS := int64(0)
	stale := false
	if base.LastHeartbeatMS > 0 {
		if nowMS > base.LastHeartbeatMS {
			ageMS = nowMS - base.LastHeartbeatMS
		}
		stale = ageMS > staleLimitMS
	}

	budget := finalizeBudget(base.Budget, base.StartedAtMS, nowMS)

	var evidence []string
	strength := EvidenceAuthoritative
	state := base.State
	terminal := base.TerminalOutcome
	runtimePresent := procLive
	resumable := false
	recAction := ActionContinue

	isTerminal := state == AgentStateCompleted || state == AgentStateStopped || state == AgentStateFailed

	switch {
	case state == AgentStateCompleted:
		runtimePresent = procLive
		if terminal == "" {
			terminal = TerminalSucceeded
		}
		base.GoalState = GoalStateCompleted
		evidence = append(evidence, "goal_completed")
		if cp != nil && strings.EqualFold(cp.Status, "completed") {
			evidence = append(evidence, "checkpoint_completed")
		}
		resumable = false
		recAction = ActionNone

	case state == AgentStateFailed:
		if terminal == "" {
			terminal = TerminalFailed
		}
		evidence = append(evidence, "session_failed")
		resumable = cp != nil
		recAction = ActionInspectFailure

	case state == AgentStateStopped:
		if terminal == "" {
			terminal = TerminalStopped
		}
		evidence = append(evidence, "session_stopped")
		resumable = cp != nil
		if resumable {
			recAction = ActionResume
		} else {
			recAction = ActionNone
		}

	case !isTerminal && !procLive:
		state = AgentStateLost
		runtimePresent = false
		terminal = TerminalUnknownLoss
		if cpUnfinished || base.LastEvent == "tool_call" || base.LastEvent == "tool_result" || base.LastEvent == "model_request" {
			evidence = append(evidence, "transcript_unfinished")
		}
		evidence = append(evidence, "process_missing")
		if stale {
			evidence = append(evidence, "heartbeat_stale")
		}
		if hasPID {
			strength = EvidenceAuthoritative
		} else {
			strength = EvidenceCorroborated
		}
		resumable = true
		recAction = ActionResume

	case toolLive:
		state = AgentStateWaitingTool
		runtimePresent = true
		evidence = append(evidence, "process_live", "tool_handle_live")
		if stale {
			evidence = append(evidence, "heartbeat_stale")
		} else {
			evidence = append(evidence, "heartbeat_fresh")
		}
		resumable = false
		recAction = ActionWaitTool

	case stale:
		runtimePresent = procLive
		evidence = append(evidence, "process_live", "heartbeat_stale")
		strength = EvidenceCorroborated
		resumable = cp != nil
		recAction = ActionInspectFailure

	default:
		runtimePresent = true
		evidence = append(evidence, "process_live", "heartbeat_fresh")
		if state == AgentStateIdle {
			recAction = ActionContinue
		} else {
			recAction = ActionContinue
		}
	}

	rev := base.Revision
	if rev == 0 {
		if cp != nil {
			rev = uint64(cp.Turn) + 1
		} else {
			rev = 1
		}
	}

	rep := AgentStatusReport{
		Schema:            AgentStatusSchema,
		SessionID:         base.SessionID,
		AttemptID:         base.AttemptID,
		State:             state,
		GoalState:         base.GoalState,
		LastHeartbeatMS:   base.LastHeartbeatMS,
		HeartbeatAgeMS:    ageMS,
		HeartbeatStale:    stale,
		LastEvent:         sanitizeStatusEvent(base.LastEvent),
		CurrentTool:       sanitizeStatusToken(base.CurrentTool),
		ToolHandle:        sanitizeStatusToken(base.ToolHandle),
		ToolLive:          toolLive,
		RuntimePresent:    runtimePresent,
		ProcessLive:       procLive,
		GuardLive:         guardLive,
		LauncherLive:      launcherLive,
		TerminalOutcome:   terminal,
		EvidenceStrength:  strength,
		Evidence:          evidence,
		Budget:            budget,
		Resumable:         resumable,
		RecommendedAction: recAction,
		ParentSessionID:   sanitizeStatusToken(base.ParentSessionID),
		ChildSessionIDs:   append([]string(nil), base.ChildSessionIDs...),
		Revision:          rev,
	}
	if !toolLive && state != AgentStateWaitingTool {
		rep.CurrentTool = ""
		rep.ToolHandle = ""
	}
	if rep.LastEvent == "" {
		rep.LastEvent = "none"
	}
	rep.Witness = computeStatusWitness(rep)
	return rep
}

func finalizeBudget(b AgentStatusBudget, startedAtMS, nowMS int64) AgentStatusBudget {
	if b.MaxTurns > 0 {
		rem := b.MaxTurns - b.TurnsUsed
		if rem < 0 {
			rem = 0
		}
		b.TurnsRemaining = rem
	}
	if b.MaxTokens > 0 {
		rem := b.MaxTokens - b.TokensUsed
		if rem < 0 {
			rem = 0
		}
		b.TokensRemaining = rem
	}
	if startedAtMS > 0 && nowMS >= startedAtMS && b.ElapsedMS == 0 {
		b.ElapsedMS = nowMS - startedAtMS
	}
	if b.MaxDurationMS > 0 {
		rem := b.MaxDurationMS - b.ElapsedMS
		if rem < 0 {
			rem = 0
		}
		b.RemainingMS = rem
	}
	return b
}

func checkpointEventFacts(cp *SessionCheckpoint) (string, bool) {
	if cp == nil || len(cp.Messages) == 0 {
		return "none", false
	}
	last := cp.Messages[len(cp.Messages)-1]
	switch last.Role {
	case RoleTool:
		return "tool_result", true
	case RoleAssistant:
		if len(last.ToolCalls) > 0 {
			return "tool_call", true
		}
		return "turn_complete", !strings.EqualFold(cp.Status, "completed")
	case RoleUser:
		return "user_turn", true
	default:
		return "message", true
	}
}

func deriveTodoGoalState() AgentGoalState {
	st := GetActiveTodoState()
	if st == nil {
		return GoalStateNone
	}
	todos := st.GetTodos()
	if len(todos) == 0 {
		return GoalStateNone
	}
	allDone := true
	for _, item := range todos {
		if item.Status != StatusCompleted {
			allDone = false
			break
		}
	}
	if allDone {
		return GoalStateCompleted
	}
	return GoalStateActive
}

func discoverLatestSessionID(dir string) string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	var bestID string
	var bestMod int64
	for _, ent := range entries {
		if ent.IsDir() {
			continue
		}
		name := ent.Name()
		var id string
		switch {
		case strings.HasSuffix(name, statusSidecarSuffix):
			id = strings.TrimSuffix(name, statusSidecarSuffix)
		case strings.HasSuffix(name, ".json"):
			id = strings.TrimSuffix(name, ".json")
		default:
			continue
		}
		fi, err := ent.Info()
		if err != nil {
			continue
		}
		if mod := fi.ModTime().UnixNano(); mod >= bestMod {
			bestMod = mod
			bestID = sanitizeStatusToken(id)
		}
	}
	return bestID
}

func sanitizeStatusToken(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	s = filepath.Base(strings.ReplaceAll(s, "\\", "/"))
	s = strings.TrimSuffix(s, statusSidecarSuffix)
	s = strings.TrimSuffix(s, ".json")
	var b strings.Builder
	for i := 0; i < len(s) && b.Len() < 96; i++ {
		ch := s[i]
		if (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_' || ch == '.' || ch == ':' {
			b.WriteByte(ch)
		}
	}
	return b.String()
}

func sanitizeStatusEvent(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	var b strings.Builder
	for i := 0; i < len(s) && b.Len() < 64; i++ {
		ch := s[i]
		if (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' {
			b.WriteByte(ch)
		}
	}
	return b.String()
}

func computeStatusWitness(rep AgentStatusReport) string {
	h := sha256.New()
	_, _ = fmt.Fprintf(
		h,
		"%s\x00%s\x00%s\x00%d\x00%s\x00%s\x00%s\x00%t\x00%t\x00%s",
		rep.Schema,
		rep.SessionID,
		rep.AttemptID,
		rep.Revision,
		rep.State,
		rep.GoalState,
		rep.LastEvent,
		rep.RuntimePresent,
		rep.ToolLive,
		rep.TerminalOutcome,
	)
	sum := h.Sum(nil)
	return hex.EncodeToString(sum[:16])
}
