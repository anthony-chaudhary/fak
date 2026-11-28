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
		Model:     *model,
		N:         *n,
		Tasks:     tasks,
		ForkFrom:  *forkFrom,
		Workspace: orchestration.SwarmWorkspaceMode(*workspace),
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
	post, woken, err := state.Post(*actor, *body, time.Now().UTC())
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
