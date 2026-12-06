package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/orchestration"
)

const (
	ToolSwarm     = "swarm"
	EngineSwarm   = "agent.swarm"
	RungNameSwarm = "swarmtools"
	swarmToolRank = 24

	defaultSwarmWaitTimeout = 30 * time.Second
	maxSwarmWaitTimeout     = 2 * time.Minute
)

type SwarmRunConfig struct {
	ID           string
	Dir          string
	DefaultModel string
	MaxActive    int
	Runner       ChildTaskRunner
}

type SwarmRuntime struct {
	mu          sync.Mutex
	state       *orchestration.SwarmState
	dir         string
	maxActive   int
	runner      ChildTaskRunner
	rootCtx     context.Context
	rootCancel  context.CancelFunc
	executions  sync.WaitGroup
	preamble    *ChildPreamble
	activeTasks map[string]context.CancelFunc
	memberDone  map[string]chan struct{}
	closed      bool
	wakes       int
	completions int
}

type swarmRuntimeContextKey struct{}
type swarmActorContextKey struct{}

func withSwarmRuntime(ctx context.Context, rt *SwarmRuntime) context.Context {
	if rt == nil {
		return ctx
	}
	return context.WithValue(ctx, swarmRuntimeContextKey{}, rt)
}

func swarmRuntimeFromContext(ctx context.Context) *SwarmRuntime {
	if ctx == nil {
		return nil
	}
	rt, _ := ctx.Value(swarmRuntimeContextKey{}).(*SwarmRuntime)
	return rt
}

func WithSwarmActor(ctx context.Context, actor string) context.Context {
	trimmed := strings.TrimSpace(actor)
	if trimmed == "" {
		return ctx
	}
	return context.WithValue(ctx, swarmActorContextKey{}, trimmed)
}

func SwarmActorFromContext(ctx context.Context) string {
	if ctx == nil {
		return orchestration.SwarmCoordinatorName
	}
	if actor, ok := ctx.Value(swarmActorContextKey{}).(string); ok && strings.TrimSpace(actor) != "" {
		return actor
	}
	return orchestration.SwarmCoordinatorName
}

func WithSwarmRuntime(cfg SwarmRunConfig) RunOption {
	return func(c *runConfig) {
		cp := cfg
		c.swarmConfig = &cp
		c.swarmTools = true
	}
}

func (c *runConfig) bindSwarmRuntime(ctx context.Context) context.Context {
	if c == nil || c.swarmConfig == nil {
		return ctx
	}
	rt := newSwarmRuntime(ctx, *c.swarmConfig)
	c.swarmRuntime = rt
	registerSwarmToolRuntime()
	return withSwarmRuntime(ctx, rt)
}

func (c *runConfig) closeSwarmRuntime() {
	if c == nil || c.swarmRuntime == nil {
		return
	}
	c.swarmRuntime.closeAndWait()
	c.swarmRuntime = nil
}

func newSwarmRuntime(parent context.Context, cfg SwarmRunConfig) *SwarmRuntime {
	if parent == nil {
		parent = context.Background()
	}
	id := strings.TrimSpace(cfg.ID)
	if id == "" {
		id = "agent-swarm"
	}
	model := strings.TrimSpace(cfg.DefaultModel)
	if model == "" {
		model = orchestration.SwarmDefaultModelFallback
	}
	maxActive := cfg.MaxActive
	if maxActive <= 0 {
		maxActive = DefaultMaxActiveTasks
	}
	rootCtx, rootCancel := context.WithCancel(parent)
	var st *orchestration.SwarmState
	dir := strings.TrimSpace(cfg.Dir)
	if dir != "" {
		if loaded, err := orchestration.LoadSwarmState(dir); err == nil && loaded != nil {
			st = loaded
		}
	}
	if st == nil {
		st = orchestration.NewSwarm(id, model, time.Now().UTC())
	}
	rt := &SwarmRuntime{
		state:       st,
		dir:         dir,
		maxActive:   maxActive,
		runner:      cfg.Runner,
		rootCtx:     rootCtx,
		rootCancel:  rootCancel,
		activeTasks: make(map[string]context.CancelFunc),
		memberDone:  make(map[string]chan struct{}),
	}
	_ = rt.persistLocked()
	return rt
}

func (rt *SwarmRuntime) setChildPreamble(messages []Message, tools []ToolDef) {
	if rt == nil || len(messages) == 0 || messages[0].Role != RoleSystem || messages[0].Content == "" {
		return
	}
	p := &ChildPreamble{System: messages[0].Content, Tools: append([]ToolDef(nil), tools...)}
	rt.mu.Lock()
	rt.preamble = p
	rt.mu.Unlock()
}

func (rt *SwarmRuntime) Preamble() *ChildPreamble {
	if rt == nil {
		return nil
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.preamble
}

func (rt *SwarmRuntime) Dir() string {
	if rt == nil {
		return ""
	}
	return rt.dir
}

func (rt *SwarmRuntime) Wakes() int {
	if rt == nil {
		return 0
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.wakes
}

func (rt *SwarmRuntime) Completions() int {
	if rt == nil {
		return 0
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.completions
}

func (rt *SwarmRuntime) StateSnapshot() *orchestration.SwarmState {
	if rt == nil {
		return nil
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	raw, err := json.Marshal(rt.state)
	if err != nil {
		return nil
	}
	var cp orchestration.SwarmState
	if err := json.Unmarshal(raw, &cp); err != nil {
		return nil
	}
	return &cp
}

func (rt *SwarmRuntime) closeAndWait() {
	if rt == nil {
		return
	}
	rt.mu.Lock()
	if rt.closed {
		rt.mu.Unlock()
		return
	}
	rt.closed = true
	cancelRoot := rt.rootCancel
	cancels := make([]context.CancelFunc, 0, len(rt.activeTasks))
	for _, c := range rt.activeTasks {
		if c != nil {
			cancels = append(cancels, c)
		}
	}
	rt.mu.Unlock()
	if cancelRoot != nil {
		cancelRoot()
	}
	for _, c := range cancels {
		c()
	}
	rt.executions.Wait()
}

func (rt *SwarmRuntime) persistLocked() error {
	if rt.dir == "" || rt.state == nil {
		return nil
	}
	if err := orchestration.SaveSwarmState(rt.dir, rt.state); err != nil {
		return err
	}
	return syncSwarmBoardMirror(rt.dir, rt.state)
}

func syncSwarmBoardMirror(dir string, state *orchestration.SwarmState) error {
	if strings.TrimSpace(dir) == "" || state == nil {
		return nil
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}

	var boardBuf bytes.Buffer
	for _, p := range state.Board {
		row := map[string]any{
			"seq":   p.Seq,
			"agent": p.Author,
			"text":  p.Body,
			"time":  p.CreatedAt.UTC().Format(time.RFC3339Nano),
		}
		if p.Channel != "" {
			row["channel"] = p.Channel
		}
		b, err := json.Marshal(row)
		if err != nil {
			return err
		}
		boardBuf.Write(b)
		boardBuf.WriteByte('\n')
	}
	if err := atomicWriteFile(filepath.Join(dir, "board.jsonl"), boardBuf.Bytes()); err != nil {
		return err
	}

	members := make(map[string]map[string]any, len(state.Members))
	for _, m := range state.Members {
		wake := m.WakeMode
		if wake == "" {
			wake = orchestration.SwarmWakeMentions
		}
		members[m.Name] = map[string]any{
			"conversation_id":       m.Name,
			"model":                 m.Model,
			"role":                  string(orchestration.EffectiveRole(m.Name, m.Role)),
			"wake_mode":             string(wake),
			"wait_since":            m.WaitSince,
			"last_read_seq":         m.LastReadSeq,
			"last_nudged_seq":       m.LastNudgedSeq,
			"last_park_blocked_seq": m.LastParkBlockedSeq,
			"killed":                m.State == orchestration.SwarmStateKilled,
		}
	}
	membersPayload, err := json.MarshalIndent(map[string]any{
		"title":   state.Title,
		"members": members,
	}, "", "  ")
	if err != nil {
		return err
	}
	membersPayload = append(membersPayload, '\n')
	return atomicWriteFile(filepath.Join(dir, "members.json"), membersPayload)
}

func atomicWriteFile(target string, data []byte) error {
	dir := filepath.Dir(target)
	tmp, err := os.CreateTemp(dir, ".swarm-mirror-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	_ = os.Chmod(tmpPath, 0o600)
	if err := os.Rename(tmpPath, target); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func (rt *SwarmRuntime) dispatchMemberLocked(member orchestration.SwarmMember, prompt string) error {
	if rt.runner == nil || rt.closed {
		return nil
	}
	if member.Name == orchestration.SwarmCoordinatorName || member.State == orchestration.SwarmStateKilled {
		return nil
	}
	if _, active := rt.activeTasks[member.Name]; active {
		return nil
	}
	if len(rt.activeTasks) >= rt.maxActive {
		return fmt.Errorf("swarm active worker limit reached (%d)", rt.maxActive)
	}
	now := time.Now().UTC()
	for i := range rt.state.Members {
		if rt.state.Members[i].Name == member.Name {
			rt.state.Members[i].State = orchestration.SwarmStateWorking
			rt.state.Members[i].UpdatedAt = now
			break
		}
	}

	workerCtx, cancel := context.WithCancel(rt.rootCtx)
	done := make(chan struct{})
	rt.activeTasks[member.Name] = cancel
	rt.memberDone[member.Name] = done
	rt.wakes++
	rt.executions.Add(1)

	pre := rt.preamble
	runner := rt.runner
	owner := member.Owner
	if owner == "" {
		owner = orchestration.SwarmCoordinatorName
	}
	role := string(orchestration.EffectiveRole(member.Name, member.Role))

	go func(name, ownerName, roleName, briefText string, childPre *ChildPreamble, doneCh chan struct{}, cancelFn context.CancelFunc, ctx context.Context) {
		defer rt.executions.Done()
		defer cancelFn()
		defer func() {
			rt.mu.Lock()
			if cur, ok := rt.memberDone[name]; ok && cur == doneCh {
				delete(rt.activeTasks, name)
			}
			close(doneCh)
			rt.mu.Unlock()
		}()

		childCtx := WithSwarmActor(withSwarmRuntime(ctx, rt), name)
		res, err := runner(childCtx, ChildTaskRunRequest{
			TaskID:       name,
			Prompt:       briefText,
			Description:  fmt.Sprintf("swarm %s %s", roleName, name),
			SubagentType: roleName,
			ReadOnly:     false,
			Preamble:     childPre,
		})

		rt.mu.Lock()
		defer rt.mu.Unlock()
		if rt.closed {
			return
		}
		var reply string
		if err != nil {
			reply = fmt.Sprintf("@%s [%s error] %v", ownerName, name, err)
		} else {
			replyText := strings.TrimSpace(fmt.Sprint(res))
			if replyText == "" {
				replyText = "done"
			}
			reply = fmt.Sprintf("@%s %s", ownerName, replyText)
		}
		ts := time.Now().UTC()
		for i := range rt.state.Members {
			if rt.state.Members[i].Name == name {
				if rt.state.Members[i].State != orchestration.SwarmStateKilled {
					rt.state.Members[i].State = orchestration.SwarmStateWaiting
					rt.state.Members[i].UpdatedAt = ts
				}
				break
			}
		}
		_, _, _ = rt.state.Post(name, reply, ts)
		_, _ = rt.state.MarkRead(name, rt.state.NextSeq, ts)
		rt.completions++
		_ = rt.persistLocked()
	}(member.Name, owner, role, prompt, pre, done, cancel, workerCtx)

	return nil
}

func (rt *SwarmRuntime) waitMembers(ctx context.Context, names []string, timeoutMs int) (map[string]any, error) {
	timeout := defaultSwarmWaitTimeout
	if timeoutMs > 0 {
		timeout = time.Duration(timeoutMs) * time.Millisecond
		if timeout > maxSwarmWaitTimeout {
			timeout = maxSwarmWaitTimeout
		}
	}

	rt.mu.Lock()
	targets := append([]string(nil), names...)
	if len(targets) == 0 {
		for name := range rt.activeTasks {
			targets = append(targets, name)
		}
		sort.Strings(targets)
	}
	chans := make([]chan struct{}, 0, len(targets))
	for _, name := range targets {
		if ch, ok := rt.memberDone[name]; ok {
			chans = append(chans, ch)
		}
	}
	rt.mu.Unlock()

	timedOut := false
	if len(chans) > 0 {
		timer := time.NewTimer(timeout)
		defer timer.Stop()
		for _, ch := range chans {
			select {
			case <-ch:
			case <-timer.C:
				timedOut = true
			case <-ctx.Done():
				return nil, ctx.Err()
			}
			if timedOut {
				break
			}
		}
	}

	rt.mu.Lock()
	defer rt.mu.Unlock()
	status := "completed"
	if timedOut {
		status = "timed_out"
	}
	memberStates := make(map[string]string, len(targets))
	for _, name := range targets {
		for _, m := range rt.state.Members {
			if m.Name == name {
				memberStates[name] = string(m.State)
				break
			}
		}
	}
	return map[string]any{
		"status":       status,
		"members":      memberStates,
		"board_posts":  len(rt.state.Board),
		"next_seq":     rt.state.NextSeq,
		"wakes":        rt.wakes,
		"completions":  rt.completions,
		"recent_posts": rt.state.BoardSince(0, 10),
	}, nil
}

type swarmToolRequest struct {
	Action    string                       `json:"action"`
	Title     string                       `json:"title,omitempty"`
	Name      string                       `json:"name,omitempty"`
	Brief     string                       `json:"brief,omitempty"`
	Role      string                       `json:"role,omitempty"`
	Model     string                       `json:"model,omitempty"`
	N         int                          `json:"n,omitempty"`
	Tasks     []string                     `json:"tasks,omitempty"`
	Fork      string                       `json:"fork,omitempty"`
	Workspace string                       `json:"workspace,omitempty"`
	Channels  []string                     `json:"channels,omitempty"`
	Body      string                       `json:"body,omitempty"`
	Channel   string                       `json:"channel,omitempty"`
	Op        string                       `json:"op,omitempty"`
	Topic     string                       `json:"topic,omitempty"`
	Members   []string                     `json:"members,omitempty"`
	SinceSeq  uint64                       `json:"since_seq,omitempty"`
	Limit     int                          `json:"limit,omitempty"`
	TimeoutMs int                          `json:"timeout_ms,omitempty"`
	Reason    string                       `json:"reason,omitempty"`
	Landed    bool                         `json:"landed,omitempty"`
	Overview  *orchestration.SwarmOverview `json:"overview,omitempty"`
}

func (rt *SwarmRuntime) Execute(ctx context.Context, req swarmToolRequest) (any, error) {
	if rt == nil {
		return nil, fmt.Errorf("swarm runtime is not initialized")
	}
	actor := SwarmActorFromContext(ctx)
	action := strings.ToLower(strings.TrimSpace(req.Action))
	now := time.Now().UTC()

	switch action {
	case "wait":
		return rt.waitMembers(ctx, req.Members, req.TimeoutMs)
	case "models":
		return map[string]any{
			"default_model": rt.StateSnapshot().DefaultModel,
			"models":        []string{"gemini-3.8-flash", "qwen3.8", "fak-pro", "fak-flash"},
		}, nil
	}

	rt.mu.Lock()
	defer rt.mu.Unlock()

	switch action {
	case "title":
		if err := rt.state.SetTitle(actor, req.Title, now); err != nil {
			return nil, err
		}
		if err := rt.persistLocked(); err != nil {
			return nil, err
		}
		return map[string]any{"ok": true, "title": rt.state.Title}, nil
	case "add":
		return rt.executeAddLocked(actor, req, now)
	case "post":
		return rt.executePostLocked(actor, req, now)
	case "board":
		return rt.executeBoardLocked(actor, req, now)
	case "status":
		return rt.executeStatusLocked(now)
	case "channel":
		return rt.executeChannelLocked(actor, req, now)
	case "model":
		m, err := rt.state.SwitchModel(actor, req.Name, req.Model, req.Reason, now)
		if err != nil {
			return nil, err
		}
		if err := rt.persistLocked(); err != nil {
			return nil, err
		}
		return map[string]any{"ok": true, "member": m}, nil
	case "overview":
		return rt.executeOverviewLocked(req)
	case "kill":
		return rt.executeKillLocked(actor, req, now)
	default:
		return nil, fmt.Errorf("unknown swarm action %q", req.Action)
	}
}

func (rt *SwarmRuntime) executeAddLocked(actor string, req swarmToolRequest, now time.Time) (any, error) {
	added, err := rt.state.Add(orchestration.SwarmAddRequest{
		Actor:     actor,
		Name:      req.Name,
		Brief:     req.Brief,
		Role:      orchestration.SwarmRole(strings.TrimSpace(req.Role)),
		Model:     req.Model,
		N:         req.N,
		Tasks:     req.Tasks,
		ForkFrom:  req.Fork,
		Workspace: orchestration.SwarmWorkspaceMode(strings.TrimSpace(req.Workspace)),
		Channels:  req.Channels,
	}, now)
	if err != nil {
		return nil, err
	}
	for _, m := range added {
		if err := rt.dispatchMemberLocked(m, m.Brief); err != nil {
			return nil, err
		}
	}
	if err := rt.persistLocked(); err != nil {
		return nil, err
	}
	return map[string]any{
		"ok":         true,
		"added":      added,
		"dispatched": rt.runner != nil,
	}, nil
}

func (rt *SwarmRuntime) executePostLocked(actor string, req swarmToolRequest, now time.Time) (any, error) {
	var post orchestration.SwarmPost
	var woken []string
	var err error
	if strings.TrimSpace(req.Channel) != "" {
		post, woken, err = rt.state.PostInChannel(actor, req.Channel, req.Body, now)
	} else {
		post, woken, err = rt.state.Post(actor, req.Body, now)
	}
	if err != nil {
		return nil, err
	}
	if rt.runner != nil {
		for _, name := range woken {
			if name == orchestration.SwarmCoordinatorName {
				continue
			}
			for _, m := range rt.state.Members {
				if m.Name == name && m.State != orchestration.SwarmStateKilled {
					followUp := fmt.Sprintf("Board update #%d from @%s:\n%s", post.Seq, post.Author, post.Body)
					_ = rt.dispatchMemberLocked(m, followUp)
					break
				}
			}
		}
	}
	if err := rt.persistLocked(); err != nil {
		return nil, err
	}
	return map[string]any{
		"ok":    true,
		"post":  post,
		"woken": woken,
	}, nil
}

func (rt *SwarmRuntime) executeBoardLocked(actor string, req swarmToolRequest, now time.Time) (any, error) {
	posts := rt.state.BoardSince(req.SinceSeq, req.Limit)
	if ch := strings.TrimSpace(req.Channel); ch != "" {
		filtered := make([]orchestration.SwarmPost, 0, len(posts))
		for _, p := range posts {
			if orchestration.ChannelOf(p) == ch {
				filtered = append(filtered, p)
			}
		}
		posts = filtered
	}
	_, _ = rt.state.MarkRead(actor, rt.state.NextSeq, now)
	_ = rt.persistLocked()
	return map[string]any{
		"posts":    posts,
		"next_seq": rt.state.NextSeq,
	}, nil
}

func (rt *SwarmRuntime) executeStatusLocked(now time.Time) (any, error) {
	st := rt.state.StatusSnapshot()
	stall := orchestration.EvaluateSwarmStall(rt.state, nil, now)
	analytics := orchestration.ComputeSwarmAnalytics(rt.state, nil, now)
	return map[string]any{
		"status":      st,
		"stall":       stall,
		"analytics":   analytics,
		"wakes":       rt.wakes,
		"completions": rt.completions,
	}, nil
}

func (rt *SwarmRuntime) executeChannelLocked(actor string, req swarmToolRequest, now time.Time) (any, error) {
	op := strings.ToLower(strings.TrimSpace(req.Op))
	switch op {
	case "create":
		ch, post, err := rt.state.CreateChannel(actor, req.Channel, req.Topic, now)
		if err != nil {
			return nil, err
		}
		_ = rt.persistLocked()
		return map[string]any{"ok": true, "channel": ch, "post": post}, nil
	case "archive":
		ch, post, err := rt.state.ArchiveChannel(actor, req.Channel, now)
		if err != nil {
			return nil, err
		}
		_ = rt.persistLocked()
		return map[string]any{"ok": true, "channel": ch, "post": post}, nil
	case "subscribe":
		post, err := rt.state.SubscribeChannel(actor, req.Channel, req.Members, now)
		if err != nil {
			return nil, err
		}
		_ = rt.persistLocked()
		return map[string]any{"ok": true, "post": post}, nil
	case "unsubscribe":
		post, err := rt.state.UnsubscribeChannel(actor, req.Channel, req.Members, now)
		if err != nil {
			return nil, err
		}
		_ = rt.persistLocked()
		return map[string]any{"ok": true, "post": post}, nil
	default:
		return nil, fmt.Errorf("unknown channel op %q (want create|archive|subscribe|unsubscribe)", req.Op)
	}
}

func (rt *SwarmRuntime) executeOverviewLocked(req swarmToolRequest) (any, error) {
	if req.Overview == nil {
		return nil, fmt.Errorf("overview payload is required")
	}
	sanitized := orchestration.SanitizeSwarmOverview(*req.Overview, rt.state)
	if rt.dir != "" {
		if encoded, err := json.MarshalIndent(sanitized, "", "  "); err == nil {
			encoded = append(encoded, '\n')
			if err := atomicWriteFile(filepath.Join(rt.dir, "view.json"), encoded); err != nil {
				return nil, err
			}
		}
	}
	return map[string]any{"ok": true, "overview": sanitized}, nil
}

func (rt *SwarmRuntime) executeKillLocked(actor string, req swarmToolRequest, now time.Time) (any, error) {
	if cancel, ok := rt.activeTasks[req.Name]; ok && cancel != nil {
		cancel()
	}
	m, err := rt.state.Kill(actor, req.Name, req.Landed, now)
	if err != nil {
		return nil, err
	}
	if err := rt.persistLocked(); err != nil {
		return nil, err
	}
	return map[string]any{"ok": true, "member": m}, nil
}

type swarmEngine struct{}

func (e *swarmEngine) Caps() []abi.Capability { return nil }
func (e *swarmEngine) WeightBearing() bool    { return false }

func (e *swarmEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	body, _ := decodeCallArgs(ctx, c.Args)
	rt := swarmRuntimeFromContext(ctx)
	if rt == nil {
		errResp, _ := json.Marshal(map[string]any{"status": "error", "error": "swarm tool is unarmed"})
		return engineResult(ctx, c, body, errResp, true, RungNameSwarm), nil
	}
	var req swarmToolRequest
	if len(body) > 0 {
		if err := json.Unmarshal(body, &req); err != nil {
			errResp, _ := json.Marshal(map[string]any{"status": "error", "error": fmt.Sprintf("invalid arguments JSON: %v", err)})
			return engineResult(ctx, c, body, errResp, true, EngineSwarm), nil
		}
	}
	res, err := rt.Execute(ctx, req)
	if err != nil {
		errResp, _ := json.Marshal(map[string]any{"status": "error", "error": err.Error()})
		return engineResult(ctx, c, body, errResp, true, EngineSwarm), nil
	}
	respBytes, _ := json.Marshal(res)
	return engineResult(ctx, c, body, respBytes, false, EngineSwarm), nil
}

type swarmToolGate struct{}

func (swarmToolGate) Caps() []abi.Capability { return nil }

func (swarmToolGate) Adjudicate(ctx context.Context, c *abi.ToolCall) abi.Verdict {
	if c == nil || c.Tool != ToolSwarm || swarmRuntimeFromContext(ctx) == nil {
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameSwarm}
	}
	c.Engine = EngineSwarm
	return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameSwarm}
}

var (
	swarmGateOnce   sync.Once
	swarmEngineOnce sync.Once
)

func registerSwarmToolRuntime() {
	swarmEngineOnce.Do(func() {
		abi.RegisterEngine(EngineSwarm, &swarmEngine{})
	})
	swarmGateOnce.Do(func() {
		abi.RegisterAdjudicator(swarmToolRank, swarmToolGate{})
	})
}

func SwarmToolDefs() []ToolDef {
	return swarmToolDefs()
}

func swarmToolDefs() []ToolDef {
	return []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolSwarm,
				Description: "Coordinate a board-backed multi-agent swarm (title, add, post, board, wait, status, channel, model, models, overview, kill).",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "action": {
      "type": "string",
      "enum": ["title", "add", "post", "board", "wait", "status", "channel", "model", "models", "overview", "kill"],
      "description": "Swarm operation to execute"
    },
    "title": {"type": "string", "description": "Swarm title (for action=title)"},
    "name": {"type": "string", "description": "Worker roster name (for add, model, kill)"},
    "brief": {"type": "string", "description": "Worker assignment brief (for add)"},
    "role": {"type": "string", "description": "Worker role: worker, monitor, or narrator"},
    "model": {"type": "string", "description": "Model id (for add or model)"},
    "n": {"type": "integer", "description": "Spawn N homogeneous worker copies (for add)"},
    "tasks": {"type": "array", "items": {"type": "string"}, "description": "Sharded slice targets (for add)"},
    "fork": {"type": "string", "description": "Optional source member to fork from (for add)"},
    "workspace": {"type": "string", "description": "Workspace isolation: inherit, share, or branch"},
    "channels": {"type": "array", "items": {"type": "string"}, "description": "Initial channel subscriptions"},
    "body": {"type": "string", "description": "Board post text with optional @mentions (for post)"},
    "channel": {"type": "string", "description": "Channel name (for post, board, channel)"},
    "op": {"type": "string", "description": "Channel operation: create, archive, subscribe, unsubscribe"},
    "topic": {"type": "string", "description": "Channel topic (for channel op=create)"},
    "members": {"type": "array", "items": {"type": "string"}, "description": "Target member names (for wait, channel subscribe/unsubscribe)"},
    "since_seq": {"type": "integer", "description": "Read board posts after this sequence number"},
    "limit": {"type": "integer", "description": "Maximum number of board posts to return"},
    "timeout_ms": {"type": "integer", "description": "Wait timeout in milliseconds (for wait)"},
    "reason": {"type": "string", "description": "Model switch reason (for model)"},
    "landed": {"type": "boolean", "description": "Confirm share/branch workspace was landed (for kill)"}
  },
  "required": ["action"]
}`),
			},
		},
	}
}
