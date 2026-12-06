package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/orchestration"
)

const ultracodeSwarmUsage = `usage: fak ultracode swarm <subcommand> [flags]

Manage a board-coordinated fak-native swarm roster under ultracode.

Subcommands:
  title     Set the swarm title (coordinator only)
  add       Spawn a worker, N copies (--n), or sharded slices (--task ...)
  status    Show swarm roster and board summary
  post      Post a message to the shared board (wakes @mentioned members)
  board     Read messages from the shared board
  model     Switch a waiting member's model in place, preserving history
  models    List available models for swarm workers
  state     Transition a member between waiting, working, and stopped
  channel   Create, archive, subscribe, or unsubscribe a coordination channel
  read      Advance a member's read cursor (#seq)
  wait      Park a member in waiting mode with unread-guard
  monitor   Evaluate stall-monitor rules and optionally post a stall alert
  analytics Compute communication graph, member metrics, and tail projection
  plan      Get or set the declarative swarm plan (goal, tasks, threads)
  overview  Sanitize an untrusted narrator overview against the live board
  eval      Run deterministic agent-swarm evaluation suite
  kill      Permanently terminate a worker (--landed required for share/branch)
  --selfcheck  Run deterministic offline swarm lifecycle verification`

type stringSliceFlag []string

func (s *stringSliceFlag) String() string {
	return strings.Join(*s, ",")
}

func (s *stringSliceFlag) Set(val string) error {
	*s = append(*s, val)
	return nil
}

func runUltracodeSwarm(stdout, stderr io.Writer, args []string) int {
	if len(args) == 0 || args[0] == "help" || args[0] == "-h" || args[0] == "--help" {
		fmt.Fprintln(stdout, ultracodeSwarmUsage)
		return 0
	}
	if args[0] == "--selfcheck" {
		return runUltracodeSwarmSelfcheck(stdout, stderr)
	}
	switch args[0] {
	case "title":
		return runUltracodeSwarmTitle(stdout, stderr, args[1:])
	case "add":
		return runUltracodeSwarmAdd(stdout, stderr, args[1:])
	case "status":
		return runUltracodeSwarmStatus(stdout, stderr, args[1:])
	case "post":
		return runUltracodeSwarmPost(stdout, stderr, args[1:])
	case "board":
		return runUltracodeSwarmBoard(stdout, stderr, args[1:])
	case "model":
		return runUltracodeSwarmModel(stdout, stderr, args[1:])
	case "models":
		return runUltracodeSwarmModels(stdout, stderr, args[1:])
	case "state":
		return runUltracodeSwarmState(stdout, stderr, args[1:])
	case "channel":
		return runUltracodeSwarmChannel(stdout, stderr, args[1:])
	case "read":
		return runUltracodeSwarmRead(stdout, stderr, args[1:])
	case "wait":
		return runUltracodeSwarmWait(stdout, stderr, args[1:])
	case "monitor":
		return runUltracodeSwarmMonitor(stdout, stderr, args[1:])
	case "analytics":
		return runUltracodeSwarmAnalytics(stdout, stderr, args[1:])
	case "plan":
		return runUltracodeSwarmPlan(stdout, stderr, args[1:])
	case "overview":
		return runUltracodeSwarmOverview(stdout, stderr, args[1:])
	case "eval":
		return runEvalAgentSwarm(stdout, stderr, args[1:])
	case "kill":
		return runUltracodeSwarmKill(stdout, stderr, args[1:])
	default:
		fmt.Fprintf(stderr, "fak ultracode swarm: unknown subcommand %q\n", args[0])
		fmt.Fprintln(stderr, ultracodeSwarmUsage)
		return 2
	}
}

func runUltracodeSwarmSelfcheck(stdout, stderr io.Writer) int {
	now := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
	s := orchestration.NewSwarm("selfcheck", "fak-pro", now)
	if err := s.SetTitle("coordinator", "Swarm selfcheck", now); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: title: %v\n", err)
		return 1
	}
	if _, err := s.Add(orchestration.SwarmAddRequest{
		Name:      "worker",
		Brief:     "Run slice",
		Tasks:     []string{"slice-a", "slice-b"},
		Workspace: orchestration.SwarmWorkspaceShare,
	}, now); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: add: %v\n", err)
		return 1
	}
	if _, err := s.Add(orchestration.SwarmAddRequest{
		Actor:    "worker-1",
		Name:     "helper",
		Brief:    "Assist slice-a",
		ForkFrom: "worker-1",
	}, now); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: helper: %v\n", err)
		return 1
	}
	if _, woken, err := s.Post("coordinator", "Sync @worker-1 @helper", now); err != nil || len(woken) != 2 {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: post: err=%v woken=%v\n", err, woken)
		return 1
	}
	if _, err := s.SwitchModel("coordinator", "worker-1", "fak-flash", "selfcheck", now); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: model: %v\n", err)
		return 1
	}
	if _, err := s.Kill("coordinator", "worker-1", true, now); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: kill: %v\n", err)
		return 1
	}
	if _, _, err := s.CreateChannel("coordinator", "backend", "Backend API", now); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: channel create: %v\n", err)
		return 1
	}
	if _, err := s.SubscribeChannel("coordinator", "backend", []string{"worker-2"}, now); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: channel subscribe: %v\n", err)
		return 1
	}
	if _, _, err := s.PostInChannel("coordinator", "backend", "Check @#backend", now); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: channel post: %v\n", err)
		return 1
	}
	if _, parked, err := s.ParkWait("worker-2", 0, orchestration.SwarmWakeMentions, now); err != nil || parked {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: park guard: parked=%v err=%v\n", parked, err)
		return 1
	}
	if _, err := s.MarkRead("worker-2", s.NextSeq, now); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: mark read: %v\n", err)
		return 1
	}
	tr := orchestration.SummarizeTranscriptLines([]string{
		`{"step_index":0,"type":"PLANNER_RESPONSE","tool_calls":[{"name":"swarm_wait"}]}`,
		`{"step_index":1,"type":"GENERIC","status":"DONE"}`,
	}, now)
	if !tr.Idle || tr.Steps != 2 {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: transcript summary: %+v\n", tr)
		return 1
	}
	stall := orchestration.EvaluateSwarmStall(s, nil, now)
	if !stall.Stalled || !stall.ShouldPost {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: stall eval: %+v\n", stall)
		return 1
	}
	analytics := orchestration.ComputeSwarmAnalytics(s, nil, now)
	if analytics.Schema != orchestration.SwarmAnalyticsSchema || analytics.TaskWorkerCount == 0 {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: analytics: %+v\n", analytics)
		return 1
	}
	sanitized := orchestration.SanitizeSwarmOverview(orchestration.SwarmOverview{
		Headline: "Selfcheck",
		Attention: []orchestration.SwarmOverviewAttention{
			{ID: "a1", Kind: "fyi", Severity: "low", Title: "Info"},
			{ID: "a2", Kind: "decision", Severity: "high", Title: "Decide", Refs: []orchestration.SwarmOverviewRef{{Seq: 1}}},
		},
	}, s)
	if len(sanitized.Attention) != 2 || sanitized.Attention[0].ID != "a2" {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: overview sanitize: %+v\n", sanitized)
		return 1
	}
	raw, err := json.Marshal(s)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: encode: %v\n", err)
		return 1
	}
	var roundTrip orchestration.SwarmState
	if err := json.Unmarshal(raw, &roundTrip); err != nil || roundTrip.Schema != orchestration.SwarmSchemaVersion {
		fmt.Fprintf(stderr, "fak ultracode swarm selfcheck: roundtrip failed: %v\n", err)
		return 1
	}
	fmt.Fprintf(stderr, "SELFCHECK PASS schema=%s offline=true members=%d posts=%d\n",
		roundTrip.Schema, len(roundTrip.Members), len(roundTrip.Board))
	return 0
}

func resolveSwarmDir(flagDir string) (string, error) {
	if trimmed := strings.TrimSpace(flagDir); trimmed != "" {
		return trimmed, nil
	}
	wd, err := os.Getwd()
	if err != nil {
		return "", err
	}
	return filepath.Join(wd, ".fak", "ultracode", "swarm", "default"), nil
}

func loadOrInitSwarm(dir string) (*orchestration.SwarmState, error) {
	state, err := orchestration.LoadSwarmState(dir)
	if err == nil {
		return state, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	id := filepath.Base(dir)
	return orchestration.NewSwarm(id, orchestration.SwarmDefaultModelFallback, time.Now().UTC()), nil
}

func writeSwarmJSON(stdout, stderr io.Writer, v any) int {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm: encode JSON: %v\n", err)
		return 1
	}
	return 0
}

func runUltracodeSwarmTitle(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm title", flag.ContinueOnError)
	fs.SetOutput(stderr)
	title := fs.String("title", "", "swarm title")
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "acting member")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm title: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm title: %v\n", err)
		return 1
	}
	if err := state.SetTitle(*actor, *title, time.Now().UTC()); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm title: %v\n", err)
		return 2
	}
	if err := orchestration.SaveSwarmState(dir, state); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm title: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, state.StatusSnapshot())
	}
	fmt.Fprintf(stdout, "swarm %s title: %s\n", state.ID, state.Title)
	return 0
}

func runUltracodeSwarmAdd(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm add", flag.ContinueOnError)
	fs.SetOutput(stderr)
	name := fs.String("name", "", "worker name (or base name when --n or --task is set)")
	brief := fs.String("brief", "", "worker assignment brief")
	model := fs.String("model", "", "model override for spawned worker(s)")
	role := fs.String("role", "", "member role: worker|monitor|narrator")
	var channels stringSliceFlag
	fs.Var(&channels, "channel", "initial channel subscription (repeatable)")
	n := fs.Int("n", 1, "number of homogeneous worker copies")
	var tasks stringSliceFlag
	fs.Var(&tasks, "task", "sharded task slice (repeatable)")
	forkFrom := fs.String("fork", "", "existing member to fork history from")
	workspace := fs.String("workspace", string(orchestration.SwarmWorkspaceInherit), "workspace mode: inherit|share|branch")
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "acting member")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm add: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm add: %v\n", err)
		return 1
	}
	added, err := state.Add(orchestration.SwarmAddRequest{
		Actor:     *actor,
		Name:      *name,
		Brief:     *brief,
		Role:      orchestration.SwarmRole(*role),
		Model:     *model,
		N:         *n,
		Tasks:     tasks,
		ForkFrom:  *forkFrom,
		Workspace: orchestration.SwarmWorkspaceMode(*workspace),
		Channels:  channels,
	}, time.Now().UTC())
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm add: %v\n", err)
		return 2
	}
	if err := orchestration.SaveSwarmState(dir, state); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm add: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, added)
	}
	for _, m := range added {
		fmt.Fprintf(stdout, "added @%s owner=%s model=%s workspace=%s state=%s\n", m.Name, m.Owner, m.Model, m.Workspace, m.State)
	}
	return 0
}

func runUltracodeSwarmStatus(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm status", flag.ContinueOnError)
	fs.SetOutput(stderr)
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm status: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm status: %v\n", err)
		return 1
	}
	snap := state.StatusSnapshot()
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, snap)
	}
	fmt.Fprintf(stdout, "Swarm %s (%s) posts=%d\n", snap.ID, snap.Title, snap.BoardPosts)
	for _, m := range snap.Members {
		fmt.Fprintf(stdout, "  %-24s state=%-8s model=%-12s owner=%-16s ws=%s\n",
			m.Name, m.State, m.Model, m.Owner, m.Workspace)
	}
	return 0
}

func runUltracodeSwarmPost(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm post", flag.ContinueOnError)
	fs.SetOutput(stderr)
	body := fs.String("body", "", "message body")
	channel := fs.String("channel", orchestration.SwarmChannelMain, "target channel")
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "posting member")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm post: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm post: %v\n", err)
		return 1
	}
	post, woken, err := state.PostInChannel(*actor, *channel, *body, time.Now().UTC())
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm post: %v\n", err)
		return 2
	}
	if err := orchestration.SaveSwarmState(dir, state); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm post: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, struct {
			Post  orchestration.SwarmPost `json:"post"`
			Woken []string                `json:"woken"`
		}{Post: post, Woken: woken})
	}
	fmt.Fprintf(stdout, "post #%d by %s woken=%s\n", post.Seq, post.Author, strings.Join(woken, ","))
	return 0
}

func runUltracodeSwarmBoard(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm board", flag.ContinueOnError)
	fs.SetOutput(stderr)
	sinceSeq := fs.Uint64("since-seq", 0, "return posts with seq > since-seq")
	limit := fs.Int("limit", 0, "max posts to return (0 = all)")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm board: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm board: %v\n", err)
		return 1
	}
	posts := state.BoardSince(*sinceSeq, *limit)
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, posts)
	}
	for _, post := range posts {
		fmt.Fprintf(stdout, "#%d [%s] %s: %s\n", post.Seq, post.Kind, post.Author, post.Body)
	}
	return 0
}

func runUltracodeSwarmModel(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm model", flag.ContinueOnError)
	fs.SetOutput(stderr)
	name := fs.String("name", "", "target member name (default: actor)")
	model := fs.String("model", "", "new model name")
	reason := fs.String("reason", "", "reason for switching models")
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "acting member")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm model: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm model: %v\n", err)
		return 1
	}
	updated, err := state.SwitchModel(*actor, *name, *model, *reason, time.Now().UTC())
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm model: %v\n", err)
		return 2
	}
	if err := orchestration.SaveSwarmState(dir, state); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm model: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, updated)
	}
	fmt.Fprintf(stdout, "switched @%s model=%s epoch=%d\n", updated.Name, updated.Model, updated.HistoryEpoch)
	return 0
}

func runUltracodeSwarmModels(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm models", flag.ContinueOnError)
	fs.SetOutput(stderr)
	showAll := fs.Bool("all", false, "include all supported orchestration models")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	suggested := []string{
		"fak-native",
		"qwen3.8",
		"claude-sonnet-4",
		"gpt-5.4",
	}
	all := append([]string(nil), suggested...)
	if *showAll {
		all = append(all, "qwen3.8-mini", "claude-opus-4", "gpt-5.4-mini")
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, map[string]any{"models": all})
	}
	for _, m := range all {
		fmt.Fprintln(stdout, m)
	}
	return 0
}

func runUltracodeSwarmState(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm state", flag.ContinueOnError)
	fs.SetOutput(stderr)
	name := fs.String("name", "", "target member name")
	nextState := fs.String("state", "", "next state: waiting|working|stopped")
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "acting member")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm state: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm state: %v\n", err)
		return 1
	}
	updated, err := state.SetState(*actor, *name, orchestration.SwarmMemberState(*nextState), time.Now().UTC())
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm state: %v\n", err)
		return 2
	}
	if err := orchestration.SaveSwarmState(dir, state); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm state: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, updated)
	}
	fmt.Fprintf(stdout, "@%s state=%s\n", updated.Name, updated.State)
	return 0
}

func runUltracodeSwarmKill(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm kill", flag.ContinueOnError)
	fs.SetOutput(stderr)
	name := fs.String("name", "", "target worker name")
	landed := fs.Bool("landed", false, "confirm share/branch workspace was landed before kill")
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "acting member")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm kill: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm kill: %v\n", err)
		return 1
	}
	killed, err := state.Kill(*actor, *name, *landed, time.Now().UTC())
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm kill: %v\n", err)
		return 2
	}
	if err := orchestration.SaveSwarmState(dir, state); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm kill: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, killed)
	}
	fmt.Fprintf(stdout, "killed @%s\n", killed.Name)
	return 0
}

func loadSwarmTranscripts(state *orchestration.SwarmState) map[string]*orchestration.SwarmTranscriptSummary {
	out := make(map[string]*orchestration.SwarmTranscriptSummary)
	for _, m := range state.Members {
		if strings.TrimSpace(m.TranscriptPath) == "" {
			continue
		}
		if tr, err := orchestration.SummarizeTranscriptFile(m.TranscriptPath); err == nil {
			trCopy := tr
			out[m.Name] = &trCopy
		}
	}
	return out
}

func runUltracodeSwarmChannel(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm channel", flag.ContinueOnError)
	fs.SetOutput(stderr)
	op := fs.String("op", "", "operation: create|archive|subscribe|unsubscribe")
	channel := fs.String("channel", "", "channel name")
	topic := fs.String("topic", "", "channel topic (create)")
	membersCSV := fs.String("members", "", "comma-separated member names (subscribe/unsubscribe)")
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "acting member")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm channel: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm channel: %v\n", err)
		return 1
	}
	now := time.Now().UTC()
	var post orchestration.SwarmPost
	switch strings.ToLower(strings.TrimSpace(*op)) {
	case "create":
		_, post, err = state.CreateChannel(*actor, *channel, *topic, now)
	case "archive":
		_, post, err = state.ArchiveChannel(*actor, *channel, now)
	case "subscribe":
		post, err = state.SubscribeChannel(*actor, *channel, strings.Split(*membersCSV, ","), now)
	case "unsubscribe":
		post, err = state.UnsubscribeChannel(*actor, *channel, strings.Split(*membersCSV, ","), now)
	default:
		fmt.Fprintf(stderr, "fak ultracode swarm channel: unknown --op %q\n", *op)
		return 2
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm channel: %v\n", err)
		return 2
	}
	if err := orchestration.SaveSwarmState(dir, state); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm channel: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, post)
	}
	fmt.Fprintf(stdout, "channel #%s %s (#%d)\n", *channel, *op, post.Seq)
	return 0
}

func runUltracodeSwarmRead(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm read", flag.ContinueOnError)
	fs.SetOutput(stderr)
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "acting member")
	seq := fs.Uint64("seq", 0, "highest #seq read")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm read: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm read: %v\n", err)
		return 1
	}
	m, err := state.MarkRead(*actor, *seq, time.Now().UTC())
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm read: %v\n", err)
		return 2
	}
	if err := orchestration.SaveSwarmState(dir, state); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm read: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, m)
	}
	fmt.Fprintf(stdout, "@%s last_read_seq=%d\n", m.Name, m.LastReadSeq)
	return 0
}

func runUltracodeSwarmWait(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm wait", flag.ContinueOnError)
	fs.SetOutput(stderr)
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "acting member")
	sinceSeq := fs.Uint64("since-seq", 0, "sequence cursor")
	mode := fs.String("mode", string(orchestration.SwarmWakeMentions), "wake mode: mentions|anything")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm wait: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm wait: %v\n", err)
		return 1
	}
	m, parked, err := state.ParkWait(*actor, *sinceSeq, orchestration.SwarmWakeMode(*mode), time.Now().UTC())
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm wait: %v\n", err)
		return 2
	}
	if err := orchestration.SaveSwarmState(dir, state); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm wait: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, struct {
			Member orchestration.SwarmMember `json:"member"`
			Parked bool                      `json:"parked"`
		}{Member: m, Parked: parked})
	}
	fmt.Fprintf(stdout, "@%s parked=%v wake_mode=%s wait_since=%d\n", m.Name, parked, m.WakeMode, m.WaitSince)
	return 0
}

func runUltracodeSwarmMonitor(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm monitor", flag.ContinueOnError)
	fs.SetOutput(stderr)
	apply := fs.Bool("apply", false, "persist monitor state and post stall alert if ShouldPost")
	actor := fs.String("actor", orchestration.SwarmCoordinatorName, "posting actor when --apply posts an alert")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm monitor: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm monitor: %v\n", err)
		return 1
	}
	now := time.Now().UTC()
	verdict := orchestration.EvaluateSwarmStall(state, loadSwarmTranscripts(state), now)
	if *apply {
		if verdict.ShouldPost && verdict.Message != "" {
			if _, _, err := state.Post(*actor, verdict.Message, now); err != nil {
				fmt.Fprintf(stderr, "fak ultracode swarm monitor: post: %v\n", err)
				return 2
			}
		}
		if err := orchestration.SaveSwarmState(dir, state); err != nil {
			fmt.Fprintf(stderr, "fak ultracode swarm monitor: %v\n", err)
			return 1
		}
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, verdict)
	}
	fmt.Fprintf(stdout, "stalled=%v cause=%s target=%s should_post=%v dormant=%v\n",
		verdict.Stalled, verdict.Cause, verdict.Target, verdict.ShouldPost, verdict.Dormant)
	return 0
}

func runUltracodeSwarmAnalytics(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm analytics", flag.ContinueOnError)
	fs.SetOutput(stderr)
	tail := fs.Int("tail", 0, "include tail projection of newest N posts")
	member := fs.String("member", "", "member name for unread cursor projection")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm analytics: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm analytics: %v\n", err)
		return 1
	}
	analytics := orchestration.ComputeSwarmAnalytics(state, loadSwarmTranscripts(state), time.Now().UTC())
	if *asJSON {
		if *tail > 0 {
			proj := orchestration.BuildTailProjection(state, *member, *tail)
			return writeSwarmJSON(stdout, stderr, struct {
				Analytics orchestration.SwarmAnalytics      `json:"analytics"`
				Tail      orchestration.SwarmTailProjection `json:"tail"`
			}{Analytics: analytics, Tail: proj})
		}
		return writeSwarmJSON(stdout, stderr, analytics)
	}
	fmt.Fprintf(stdout, "swarm %s head=#%d workers=%d working=%d waiting=%d edges=%d attention=%d\n",
		analytics.ID, analytics.Head, analytics.TaskWorkerCount, analytics.WorkingCount, analytics.WaitingCount, len(analytics.Edges), len(analytics.SystemAttention))
	return 0
}

func runUltracodeSwarmPlan(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm plan", flag.ContinueOnError)
	fs.SetOutput(stderr)
	file := fs.String("file", "", "path to plan.json to validate and store")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm plan: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm plan: %v\n", err)
		return 1
	}
	if strings.TrimSpace(*file) != "" {
		raw, err := os.ReadFile(*file)
		if err != nil {
			fmt.Fprintf(stderr, "fak ultracode swarm plan: read %s: %v\n", *file, err)
			return 1
		}
		var plan orchestration.SwarmPlan
		if err := json.Unmarshal(raw, &plan); err != nil {
			fmt.Fprintf(stderr, "fak ultracode swarm plan: decode: %v\n", err)
			return 2
		}
		if err := orchestration.ValidateSwarmPlan(plan, state); err != nil {
			fmt.Fprintf(stderr, "fak ultracode swarm plan: %v\n", err)
			return 2
		}
		state.Plan = &plan
		state.UpdatedAt = time.Now().UTC()
		if err := orchestration.SaveSwarmState(dir, state); err != nil {
			fmt.Fprintf(stderr, "fak ultracode swarm plan: %v\n", err)
			return 1
		}
	}
	if *asJSON {
		return writeSwarmJSON(stdout, stderr, state.Plan)
	}
	if state.Plan == nil {
		fmt.Fprintln(stdout, "no plan set")
		return 0
	}
	fmt.Fprintf(stdout, "%s (%d threads)\n", state.Plan.Goal.Title, len(state.Plan.Threads))
	return 0
}

func runUltracodeSwarmOverview(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ultracode swarm overview", flag.ContinueOnError)
	fs.SetOutput(stderr)
	file := fs.String("file", "", "path to untrusted view.json")
	swarmDir := fs.String("swarm-dir", "", "swarm state directory")
	if rc, ok := parseFlagsOrHelp(fs, args); !ok {
		return rc
	}
	if strings.TrimSpace(*file) == "" {
		fmt.Fprintln(stderr, "fak ultracode swarm overview: --file is required")
		return 2
	}
	dir, err := resolveSwarmDir(*swarmDir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm overview: %v\n", err)
		return 1
	}
	state, err := loadOrInitSwarm(dir)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm overview: %v\n", err)
		return 1
	}
	raw, err := os.ReadFile(*file)
	if err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm overview: read %s: %v\n", *file, err)
		return 1
	}
	var ov orchestration.SwarmOverview
	if err := json.Unmarshal(raw, &ov); err != nil {
		fmt.Fprintf(stderr, "fak ultracode swarm overview: decode: %v\n", err)
		return 2
	}
	return writeSwarmJSON(stdout, stderr, orchestration.SanitizeSwarmOverview(ov, state))
}
