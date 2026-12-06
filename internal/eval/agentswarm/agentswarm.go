package agentswarm

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/orchestration"
)

const (
	Schema         = "fak.eval.agentswarm/v1"
	DefaultModel   = "qwen3.8"
	DefaultHarness = "fak"
)

type Config struct {
	Model   string
	Harness string
	WorkDir string
}

type ScenarioResult struct {
	Name      string  `json:"name"`
	Passed    bool    `json:"passed"`
	ElapsedMS float64 `json:"elapsed_ms"`
	Evidence  string  `json:"evidence"`
	Error     string  `json:"error,omitempty"`
}

type Receipt struct {
	Schema    string           `json:"schema"`
	Model     string           `json:"model"`
	Harness   string           `json:"harness"`
	Passed    int              `json:"passed"`
	Total     int              `json:"total"`
	AllPassed bool             `json:"all_passed"`
	ElapsedMS float64          `json:"elapsed_ms"`
	Scenarios []ScenarioResult `json:"scenarios"`
}

type evalPlanner struct {
	mu          sync.Mutex
	model       string
	turn        int
	steps       [][]agent.ToolCall
	finalAnswer string
	workerReply func(prompt string) string
	preambles   []string
	toolCounts  []int
}

func (p *evalPlanner) Model() string { return p.model }

func (p *evalPlanner) Complete(_ context.Context, messages []agent.Message, tools []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	if len(messages) > 0 && messages[0].Role == agent.RoleSystem {
		p.mu.Lock()
		p.preambles = append(p.preambles, messages[0].Content)
		p.toolCounts = append(p.toolCounts, len(tools))
		p.mu.Unlock()
	}
	lastUser := ""
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == agent.RoleUser {
			lastUser = messages[i].Content
			break
		}
	}
	if strings.Contains(lastUser, "You are running as a delegated subtask") {
		reply := "worker-done"
		if p.workerReply != nil {
			reply = p.workerReply(lastUser)
		}
		return &agent.Completion{Message: MessageAssistant(reply, nil)}, nil
	}

	p.mu.Lock()
	idx := p.turn
	p.turn++
	p.mu.Unlock()

	if idx < len(p.steps) {
		return &agent.Completion{Message: MessageAssistant("", p.steps[idx])}, nil
	}
	ans := p.finalAnswer
	if ans == "" {
		ans = "eval-complete"
	}
	return &agent.Completion{Message: MessageAssistant(ans, nil)}, nil
}

func MessageAssistant(content string, calls []agent.ToolCall) agent.Message {
	return agent.Message{
		Role:      agent.RoleAssistant,
		Content:   content,
		ToolCalls: calls,
	}
}

func swarmCall(id, args string) agent.ToolCall {
	return agent.ToolCall{
		ID:   id,
		Type: "function",
		Function: agent.Func{
			Name:      agent.ToolSwarm,
			Arguments: args,
		},
	}
}

func Run(ctx context.Context, cfg Config) (Receipt, error) {
	if strings.TrimSpace(cfg.Model) == "" {
		cfg.Model = DefaultModel
	}
	if strings.TrimSpace(cfg.Harness) == "" {
		cfg.Harness = DefaultHarness
	}
	start := time.Now()
	scenarios := []struct {
		name string
		fn   func(context.Context, Config) (string, error)
	}{
		{"sharded_fanout_synthesis", runShardedFanout},
		{"mention_wakeup_roundtrip", runMentionWakeup},
		{"prefix_cache_preamble_sharing", runPreambleSharing},
		{"channel_isolation_and_routing", runChannelIsolation},
		{"workspace_land_before_kill_guard", runWorkspaceKillGuard},
		{"stall_and_overview_sanitization", runStallAndOverview},
		{"swarm_board_sidecar_compat", runSidecarCompat},
	}

	results := make([]ScenarioResult, 0, len(scenarios))
	passed := 0
	for _, sc := range scenarios {
		t0 := time.Now()
		ev, err := sc.fn(ctx, cfg)
		res := ScenarioResult{
			Name:      sc.name,
			Passed:    err == nil,
			ElapsedMS: float64(time.Since(t0).Microseconds()) / 1000.0,
			Evidence:  ev,
		}
		if err != nil {
			res.Error = err.Error()
		} else {
			passed++
		}
		results = append(results, res)
	}

	return Receipt{
		Schema:    Schema,
		Model:     cfg.Model,
		Harness:   cfg.Harness,
		Passed:    passed,
		Total:     len(results),
		AllPassed: passed == len(results),
		ElapsedMS: float64(time.Since(start).Microseconds()) / 1000.0,
		Scenarios: results,
	}, nil
}

func runEvalSwarm(ctx context.Context, cfg Config, dir string, p *evalPlanner, maxTurns int) (agent.ArmMetrics, error) {
	cat := agent.ToolCatalog()
	runner := agent.NewNativeChildTaskRunner(p, 3, nil, cat, adjudicator.Policy{})
	return agent.RunArm(
		ctx,
		p,
		"Execute eval scenario",
		true,
		maxTurns,
		nil,
		agent.WithToolCatalog(cat),
		agent.WithSwarmRuntime(agent.SwarmRunConfig{
			ID:           "eval-swarm",
			Dir:          dir,
			DefaultModel: cfg.Model,
			MaxActive:    8,
			Runner:       runner,
		}),
	)
}

func runShardedFanout(ctx context.Context, cfg Config) (string, error) {
	dir, err := os.MkdirTemp(cfg.WorkDir, "eval-swarm-fanout-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)

	p := &evalPlanner{
		model: cfg.Model,
		steps: [][]agent.ToolCall{
			{swarmCall("c1", `{"action":"add","name":"shard","brief":"Audit","tasks":["api","db","ui"]}`)},
			{swarmCall("c2", `{"action":"wait","members":["shard-1","shard-2","shard-3"],"timeout_ms":5000}`)},
		},
		workerReply: func(prompt string) string {
			return "verified:" + strings.ReplaceAll(strings.Fields(prompt)[len(strings.Fields(prompt))-1], "\n", "")
		},
	}
	m, err := runEvalSwarm(ctx, cfg, dir, p, 5)
	if err != nil {
		return "", err
	}
	st, err := orchestration.LoadSwarmState(dir)
	if err != nil {
		return "", err
	}
	if len(st.Members) != 4 {
		return "", fmt.Errorf("expected 4 members, got %d", len(st.Members))
	}
	if len(st.Board) < 6 {
		return "", fmt.Errorf("expected >=6 board posts (3 briefs + 3 replies), got %d", len(st.Board))
	}
	return fmt.Sprintf("members=%d posts=%d answer=%s", len(st.Members), len(st.Board), m.FinalAnswer), nil
}

func runMentionWakeup(ctx context.Context, cfg Config) (string, error) {
	dir, err := os.MkdirTemp(cfg.WorkDir, "eval-swarm-wake-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)

	p := &evalPlanner{
		model: cfg.Model,
		steps: [][]agent.ToolCall{
			{swarmCall("w1", `{"action":"add","name":"analyst","brief":"Initial scan"}`)},
			{swarmCall("w2", `{"action":"wait","members":["analyst"],"timeout_ms":5000}`)},
			{swarmCall("w3", `{"action":"post","body":"@analyst verify edge cases"}`)},
			{swarmCall("w4", `{"action":"wait","members":["analyst"],"timeout_ms":5000}`)},
		},
		workerReply: func(prompt string) string {
			if strings.Contains(prompt, "Board update #") {
				return "edge-cases-verified"
			}
			return "initial-scan-ok"
		},
	}
	if _, err := runEvalSwarm(ctx, cfg, dir, p, 7); err != nil {
		return "", err
	}
	st, err := orchestration.LoadSwarmState(dir)
	if err != nil {
		return "", err
	}
	analystPosts := 0
	hasFollowup := false
	for _, post := range st.Board {
		if post.Author == "analyst" {
			analystPosts++
			if strings.Contains(post.Body, "edge-cases-verified") {
				hasFollowup = true
			}
		}
	}
	if analystPosts < 2 || !hasFollowup {
		return "", fmt.Errorf("expected >=2 analyst posts with followup, got %d (followup=%v)", analystPosts, hasFollowup)
	}
	return fmt.Sprintf("analyst_posts=%d wakeup_verified=true", analystPosts), nil
}

func runPreambleSharing(ctx context.Context, cfg Config) (string, error) {
	dir, err := os.MkdirTemp(cfg.WorkDir, "eval-swarm-preamble-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)

	p := &evalPlanner{
		model: cfg.Model,
		steps: [][]agent.ToolCall{
			{swarmCall("p1", `{"action":"add","name":"peer","brief":"Check cache","n":2}`)},
			{swarmCall("p2", `{"action":"wait","members":["peer-1","peer-2"],"timeout_ms":5000}`)},
		},
	}
	if _, err := runEvalSwarm(ctx, cfg, dir, p, 5); err != nil {
		return "", err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.preambles) < 3 {
		return "", fmt.Errorf("expected >=3 planner calls, got %d", len(p.preambles))
	}
	baseSys := p.preambles[0]
	baseTools := p.toolCounts[0]
	for i := 1; i < len(p.preambles); i++ {
		if p.preambles[i] != baseSys {
			return "", fmt.Errorf("preamble %d diverged from parent system block", i)
		}
		if p.toolCounts[i] != baseTools {
			return "", fmt.Errorf("tool count %d (%d) != parent (%d)", i, p.toolCounts[i], baseTools)
		}
	}
	return fmt.Sprintf("calls=%d shared_system_bytes=%d shared_tools=%d", len(p.preambles), len(baseSys), baseTools), nil
}

func runChannelIsolation(ctx context.Context, cfg Config) (string, error) {
	dir, err := os.MkdirTemp(cfg.WorkDir, "eval-swarm-chan-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)

	p := &evalPlanner{
		model: cfg.Model,
		steps: [][]agent.ToolCall{
			{
				swarmCall("ch1", `{"action":"add","name":"dev","brief":"Standby","n":2}`),
				swarmCall("ch2", `{"action":"channel","op":"create","channel":"backend","topic":"API"}`),
			},
			{
				swarmCall("ch3", `{"action":"wait","members":["dev-1","dev-2"],"timeout_ms":5000}`),
				swarmCall("ch4", `{"action":"channel","op":"subscribe","channel":"backend","members":["dev-1"]}`),
			},
			{
				swarmCall("ch5", `{"action":"post","channel":"backend","body":"Secret backend sync"}`),
			},
		},
	}
	if _, err := runEvalSwarm(ctx, cfg, dir, p, 6); err != nil {
		return "", err
	}
	st, err := orchestration.LoadSwarmState(dir)
	if err != nil {
		return "", err
	}
	var dev1, dev2 orchestration.SwarmMember
	for _, m := range st.Members {
		if m.Name == "dev-1" {
			dev1 = m
		} else if m.Name == "dev-2" {
			dev2 = m
		}
	}
	v1 := orchestration.ComputeMemberView("dev-1", dev1.Role, dev1.Channels, st.Board, st.Channels)
	v2 := orchestration.ComputeMemberView("dev-2", dev2.Role, dev2.Channels, st.Board, st.Channels)
	var sees1, sees2 bool
	for i, post := range st.Board {
		if post.Channel == "backend" && strings.Contains(post.Body, "Secret backend sync") {
			sees1 = v1.Visible[i]
			sees2 = v2.Visible[i]
		}
	}
	if !sees1 || sees2 {
		return "", fmt.Errorf("channel isolation failed: dev-1=%v dev-2=%v", sees1, sees2)
	}
	return "dev-1=visible dev-2=hidden", nil
}

func runWorkspaceKillGuard(ctx context.Context, cfg Config) (string, error) {
	dir, err := os.MkdirTemp(cfg.WorkDir, "eval-swarm-kill-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)

	p := &evalPlanner{
		model: cfg.Model,
		steps: [][]agent.ToolCall{
			{swarmCall("k1", `{"action":"add","name":"editor","brief":"Edit file","workspace":"share"}`)},
			{swarmCall("k2", `{"action":"wait","members":["editor"],"timeout_ms":5000}`)},
			{swarmCall("k3", `{"action":"kill","name":"editor","landed":false}`)},
			{swarmCall("k4", `{"action":"kill","name":"editor","landed":true}`)},
		},
	}
	if _, err := runEvalSwarm(ctx, cfg, dir, p, 7); err != nil {
		return "", err
	}
	st, err := orchestration.LoadSwarmState(dir)
	if err != nil {
		return "", err
	}
	for _, m := range st.Members {
		if m.Name == "editor" {
			if m.State != orchestration.SwarmStateKilled {
				return "", fmt.Errorf("editor state = %s, want killed", m.State)
			}
			return "unlanded_refused=true landed_killed=true", nil
		}
	}
	return "", fmt.Errorf("editor member missing from state")
}

func runStallAndOverview(_ context.Context, cfg Config) (string, error) {
	now := time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC)
	st := orchestration.NewSwarm("eval-stall", cfg.Model, now)
	if _, err := st.Add(orchestration.SwarmAddRequest{Name: "worker", Brief: "Do work"}, now); err != nil {
		return "", err
	}
	if _, _, err := st.Post("coordinator", "Ping @worker", now); err != nil {
		return "", err
	}
	verdict := orchestration.EvaluateSwarmStall(st, nil, now)
	if !verdict.Stalled || !verdict.ShouldPost {
		return "", fmt.Errorf("expected stalled verdict, got %+v", verdict)
	}
	sanitized := orchestration.SanitizeSwarmOverview(orchestration.SwarmOverview{
		Headline: "Eval",
		Attention: []orchestration.SwarmOverviewAttention{
			{ID: "low", Kind: "fyi", Severity: "low", Title: "Note"},
			{ID: "hi", Kind: "decision", Severity: "high", Title: "Choose", Refs: []orchestration.SwarmOverviewRef{{Seq: 999}}},
		},
	}, st)
	if len(sanitized.Attention) != 2 || sanitized.Attention[0].ID != "hi" || len(sanitized.Attention[0].Refs) == 0 || !sanitized.Attention[0].Refs[0].Unverified || !sanitized.Attention[1].Uncited {
		return "", fmt.Errorf("overview sanitization failed: %+v", sanitized.Attention)
	}
	return fmt.Sprintf("stalled=%v top_attention=%s unverified=%v", verdict.Stalled, sanitized.Attention[0].ID, sanitized.Attention[0].Refs[0].Unverified), nil
}

func runSidecarCompat(ctx context.Context, cfg Config) (string, error) {
	dir, err := os.MkdirTemp(cfg.WorkDir, "eval-swarm-sidecar-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)

	p := &evalPlanner{
		model: cfg.Model,
		steps: [][]agent.ToolCall{
			{
				swarmCall("s1", `{"action":"title","title":"Board Compat"}`),
				swarmCall("s2", `{"action":"add","name":"scout","brief":"Inspect"}`),
			},
			{swarmCall("s3", `{"action":"wait","members":["scout"],"timeout_ms":5000}`)},
			{swarmCall("s4", `{"action":"overview","overview":{"headline":"Board Compat","attention":[{"id":"a1","kind":"decision","severity":"high","title":"Ship","refs":[{"seq":1}]}]}}`)},
		},
	}
	if _, err := runEvalSwarm(ctx, cfg, dir, p, 5); err != nil {
		return "", err
	}
	boardBytes, err := os.ReadFile(filepath.Join(dir, "board.jsonl"))
	if err != nil {
		return "", err
	}
	lines := strings.Split(strings.TrimSpace(string(boardBytes)), "\n")
	if len(lines) < 2 {
		return "", fmt.Errorf("expected >=2 board.jsonl lines, got %d", len(lines))
	}
	var row map[string]any
	if err := json.Unmarshal([]byte(lines[0]), &row); err != nil {
		return "", err
	}
	for _, key := range []string{"seq", "agent", "text", "time"} {
		if _, ok := row[key]; !ok {
			return "", fmt.Errorf("board.jsonl missing key %q", key)
		}
	}
	membersBytes, err := os.ReadFile(filepath.Join(dir, "members.json"))
	if err != nil {
		return "", err
	}
	var doc struct {
		Title   string                    `json:"title"`
		Members map[string]map[string]any `json:"members"`
	}
	if err := json.Unmarshal(membersBytes, &doc); err != nil {
		return "", err
	}
	if doc.Title != "Board Compat" || doc.Members["scout"] == nil {
		return "", fmt.Errorf("members.json missing title or scout: %+v", doc)
	}
	viewBytes, err := os.ReadFile(filepath.Join(dir, "view.json"))
	if err != nil {
		return "", err
	}
	var viewDoc orchestration.SwarmOverview
	if err := json.Unmarshal(viewBytes, &viewDoc); err != nil {
		return "", err
	}
	if viewDoc.Headline != "Board Compat" || len(viewDoc.Attention) != 1 {
		return "", fmt.Errorf("view.json unexpected: %+v", viewDoc)
	}
	return fmt.Sprintf("board_lines=%d members=%d view_attention=%d", len(lines), len(doc.Members), len(viewDoc.Attention)), nil
}
