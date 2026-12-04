package main

// `fak nightrun` — the "run it all night" center of excellence: the one door an
// operator OR an agent uses to answer "what is the most important datum I can
// collect on THIS box right now?" and then collect it on a loop. It is the
// front end over internal/nightrun (the local-capability-aware next() selector
// + the durable collection ledger), unifying the benchmark grid and the curated
// open-witness backlog.
//
//	fak nightrun next   [--json]                 the single most important feasible datum
//	fak nightrun plan   [--json]                 the whole ranked queue for this box (+ why blocked)
//	fak nightrun run    [--apply] [--loop] [--max N] [--json]   collect (dry-run unless --apply)
//	fak nightrun ledger [--json]                 the durable collection history
//	fak nightrun caps   [--json]                 just the probed box capabilities
//
// next/plan/caps are pure reads. run is DRY-RUN by default (prints what it would
// execute, writes nothing); --apply executes real commands, captures each to an
// artifact, and appends an OBSERVED row to .fak/nightrun/collected.jsonl.

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cachevalueledger"
	"github.com/anthony-chaudhary/fak/internal/gatewayusageledger"
	"github.com/anthony-chaudhary/fak/internal/nightrun"
	"github.com/anthony-chaudhary/fak/internal/scoreboard"
)

func cmdNightrun(argv []string) { os.Exit(runNightrun(os.Stdout, os.Stderr, argv)) }

func runNightrun(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		nightrunUsage(stderr)
		return 2
	}
	sub, rest := argv[0], argv[1:]
	switch sub {
	case "next":
		return nightrunNext(stdout, stderr, rest)
	case "plan", "list", "ls":
		return nightrunPlan(stdout, stderr, rest)
	case "run":
		return nightrunRun(stdout, stderr, rest)
	case "ledger", "history":
		return nightrunLedger(stdout, stderr, rest)
	case "caps", "capabilities":
		return nightrunCaps(stdout, stderr, rest)
	case "gap", "compare":
		return nightrunGap(stdout, stderr, rest)
	case "score", "vcache-score":
		return nightrunScore(stdout, stderr, rest)
	case "post-cache-value":
		return nightrunPostCacheValue(stdout, stderr, rest)
	case "cut":
		return nightrunCut(stdout, stderr, rest)
	case "-h", "--help", "help":
		nightrunUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "fak nightrun: unknown subcommand %q\n", sub)
		nightrunUsage(stderr)
		return 2
	}
}

func nightrunUsage(w io.Writer) {
	fmt.Fprint(w, `fak nightrun — run it all night: collect the next() most important data on THIS box

usage:
  fak nightrun next            [--json]                              the single most important feasible datum
  fak nightrun plan            [--json]                              the whole ranked queue (+ why a task is blocked)
  fak nightrun run             [--apply] [--loop] [--max N] [--json] collect (dry-run unless --apply)
  fak nightrun ledger          [--json]                              the durable collection history
  fak nightrun gap             [--json]                              report ledger rows newer than published benchmark surface
  fak nightrun caps            [--json]                              the probed box capabilities
	fak nightrun score           [--floor N] [--json]                  check cache-value ledger for regressions (default floor: 0.751 - 75.1% reuse dogfooded from #1114)
  fak nightrun post-cache-value [--dry-run]                         post rolling observed multiplier to scoreboard
  fak nightrun cut             [--keep N] [--apply] [--json]        fold gateway-usage ledger rows older than the newest N into counter-preserving carryforward rows (dry-run unless --apply)

Start here:
  fak nightrun next      what should I collect right now, and the exact command to do it
`)
}

// nightrunFlags is the shared flag surface; each subcommand parses the subset it
// honours. Centralising it keeps --workspace/--overlay/--ledger/--now consistent.
type nightrunFlags struct {
	workspace string
	overlay   string
	ledger    string
	now       string
	asJSON    bool
	apply     bool
	loop      bool
	max       int
	floor     float64
}

func parseNightrunFlags(name string, fs *flag.FlagSet, argv []string) (*nightrunFlags, error) {
	f := &nightrunFlags{}
	fs.StringVar(&f.workspace, "workspace", "", "workspace root (default: repo root)")
	fs.StringVar(&f.overlay, "overlay", "", "operator overlay file (default: <root>/"+nightrun.DefaultOverlayRel+" if present)")
	fs.StringVar(&f.ledger, "ledger", "", "collection ledger path (default: <root>/"+nightrun.DefaultLedgerRel+")")
	fs.StringVar(&f.now, "now", "", "evaluate as-of this RFC3339/compact stamp (default: now UTC; pin for deterministic output)")
	fs.BoolVar(&f.asJSON, "json", false, "emit machine-readable JSON")
	if name == "run" {
		fs.BoolVar(&f.apply, "apply", false, "execute real commands (default: dry-run — print what would run, write nothing)")
		fs.BoolVar(&f.loop, "loop", false, "keep collecting until the feasible queue is exhausted or --max is hit")
		fs.IntVar(&f.max, "max", 0, "cap the number of tasks collected this session (0 = unbounded within --loop)")
	}
	if name == "score" {
		fs.Float64Var(&f.floor, "floor", 0.751, "regression floor: exit non-zero if the realized KV-prefix reuse ratio (over multi-turn sessions) is below this fraction in [0,1] (dogfood: 75.1% from #1114)")
	}
	if name == "post-cache-value" {
		fs.BoolVar(&f.apply, "dry-run", false, "render the scoreboard post without sending it")
	}
	if err := fs.Parse(argv); err != nil {
		return nil, err
	}
	return f, nil
}

// setupNightrunCmd builds the shared `fak nightrun <name>` flag set, parses argv, and
// returns the parsed flags. On a parse error it returns (nil, 2, false) so the caller
// does `f, rc, ok := setupNightrunCmd(name, stderr, argv); if !ok { return rc }`.
func setupNightrunCmd(name string, stderr io.Writer, argv []string) (*nightrunFlags, int, bool) {
	fs := flag.NewFlagSet("nightrun "+name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	f, err := parseNightrunFlags(name, fs, argv)
	if err != nil {
		return nil, 2, false
	}
	return f, 0, true
}

func (f *nightrunFlags) root() string {
	return workspaceOrRepoRoot(f.workspace)
}

func (f *nightrunFlags) overlayPath(root string) string {
	if f.overlay != "" {
		return f.overlay
	}
	def := filepath.Join(root, filepath.FromSlash(nightrun.DefaultOverlayRel))
	if _, err := os.Stat(def); err == nil {
		return def
	}
	return "" // absent default overlay is fine — built-ins only
}

func (f *nightrunFlags) ledgerPath(root string) string {
	if f.ledger != "" {
		return f.ledger
	}
	return filepath.Join(root, filepath.FromSlash(nightrun.DefaultLedgerRel))
}

// nowOrWall resolves --now to a time, defaulting to the wall clock. A pinned
// stamp makes next/plan deterministic for tests and reproducible reports.
func (f *nightrunFlags) nowOrWall() (time.Time, error) {
	if f.now == "" {
		return time.Now().UTC(), nil
	}
	return parsePinnedTimeFlag("--now", f.now)
}

// load builds the capabilities, backlog, ledger, and now — the shared prelude of
// every subcommand.
func (f *nightrunFlags) load(stderr io.Writer) (root string, caps nightrun.Capabilities, tasks []nightrun.Task, ledger []nightrun.CollectRow, now time.Time, ok bool) {
	root = f.root()
	now, err := f.nowOrWall()
	if err != nil {
		fmt.Fprintf(stderr, "fak nightrun: %v\n", err)
		return root, caps, nil, nil, now, false
	}
	caps = nightrun.ProbeLocal(root)
	tasks, err = nightrun.Backlog(f.overlayPath(root))
	if err != nil {
		fmt.Fprintf(stderr, "fak nightrun: %v\n", err)
		return root, caps, nil, nil, now, false
	}
	ledger = nightrun.ReadLedgerFile(f.ledgerPath(root))
	return root, caps, tasks, ledger, now, true
}

func nightrunNext(stdout, stderr io.Writer, argv []string) int {
	f, rc, ok := setupNightrunCmd("next", stderr, argv)
	if !ok {
		return rc
	}
	_, caps, tasks, ledger, now, ok := f.load(stderr)
	if !ok {
		return 1
	}
	ranked := nightrun.Rank(tasks, caps, ledger, now)
	next, has := nightrun.Next(ranked)
	if f.asJSON {
		rep := nightrun.NextReport{
			Schema:       nightrun.NextSchema,
			GeneratedAt:  now.Format(time.RFC3339),
			Capabilities: caps,
			HasNext:      has,
		}
		if has {
			n := next
			rep.Next = &n
		} else {
			rep.Note = "no gatherable feasible task on this box right now"
		}
		emitNightrunJSON(stdout, rep)
		return 0
	}
	nightrun.RenderNext(stdout, caps, next, has)
	return 0
}

func nightrunPlan(stdout, stderr io.Writer, argv []string) int {
	f, rc, ok := setupNightrunCmd("plan", stderr, argv)
	if !ok {
		return rc
	}
	_, caps, tasks, ledger, now, ok := f.load(stderr)
	if !ok {
		return 1
	}
	ranked := nightrun.Rank(tasks, caps, ledger, now)
	feasible := 0
	for _, s := range ranked {
		if s.Feasible {
			feasible++
		}
	}
	if f.asJSON {
		emitNightrunJSON(stdout, nightrun.PlanReport{
			Schema:       nightrun.PlanSchema,
			GeneratedAt:  now.Format(time.RFC3339),
			Capabilities: caps,
			Feasible:     feasible,
			Total:        len(ranked),
			Ranked:       ranked,
		})
		return 0
	}
	nightrun.RenderPlan(stdout, caps, ranked)
	return 0
}

func nightrunRun(stdout, stderr io.Writer, argv []string) int {
	f, rc, ok := setupNightrunCmd("run", stderr, argv)
	if !ok {
		return rc
	}
	root, caps, tasks, _, now, ok := f.load(stderr)
	if !ok {
		return 1
	}
	var maxReq *int
	if f.max > 0 {
		v := f.max
		maxReq = &v
	}
	checker := newBenchStopChecker(benchStopLimits{MaxRequests: maxReq})
	watchdog := newPhaseProgressWatchdog("nightrun", now, 10*time.Minute)
	if !checker.CanSendAnyTurn(benchStopState{}) {
		fmt.Fprintln(stderr, "fak nightrun run: stop condition reached before launch")
		return 0
	}
	summary, err := nightrun.RunLoop(context.Background(), nightrun.RunOptions{
		Root:       root,
		Caps:       caps,
		Tasks:      tasks,
		Now:        now,
		Apply:      f.apply,
		Loop:       f.loop,
		Max:        f.max,
		LedgerPath: f.ledgerPath(root),
	})
	_ = watchdog.Update("nightrun", int64(len(summary.Runs)), time.Now())
	if err != nil {
		fmt.Fprintf(stderr, "fak nightrun run: %v\n", err)
		return 1
	}
	if f.asJSON {
		emitNightrunJSON(stdout, summary)
		return 0
	}
	renderRunSummary(stdout, caps, summary)
	return 0
}

func nightrunLedger(stdout, stderr io.Writer, argv []string) int {
	f, rc, ok := setupNightrunCmd("ledger", stderr, argv)
	if !ok {
		return rc
	}
	root := f.root()
	rows := nightrun.ReadLedgerFile(f.ledgerPath(root))
	if f.asJSON {
		emitNightrunJSON(stdout, rows)
		return 0
	}
	nightrun.RenderLedger(stdout, rows)
	return 0
}

func nightrunCaps(stdout, stderr io.Writer, argv []string) int {
	f, rc, ok := setupNightrunCmd("caps", stderr, argv)
	if !ok {
		return rc
	}
	caps := nightrun.ProbeLocal(f.root())
	if f.asJSON {
		emitNightrunJSON(stdout, caps)
		return 0
	}
	nightrun.RenderCapabilities(stdout, caps)
	return 0
}

func nightrunGap(stdout, stderr io.Writer, argv []string) int {
	f, rc, ok := setupNightrunCmd("gap", stderr, argv)
	if !ok {
		return rc
	}
	root := f.root()
	rows := nightrun.ReadLedgerFile(f.ledgerPath(root))
	report := nightrun.CompareWithAuthority(rows, root)
	if f.asJSON {
		emitNightrunJSON(stdout, report)
		return 0
	}
	nightrun.RenderLedgerGapReport(stdout, report)
	return 0
}

func nightrunScore(stdout, stderr io.Writer, argv []string) int {
	f, rc, ok := setupNightrunCmd("score", stderr, argv)
	if !ok {
		return rc
	}
	root := f.root()
	ledgerPath := filepath.Join(root, filepath.FromSlash(cachevalueledger.DefaultLedgerRel))
	result, err := cachevalueledger.ScoreLedger(ledgerPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak nightrun score: %v\n", err)
		return 1
	}
	if f.asJSON {
		emitNightrunJSON(stdout, result)
	} else {
		fmt.Fprintf(stdout, "cache-value ledger score (epic #1072, issue #1075):\n")
		fmt.Fprintf(stdout, "  ledger: %s\n", ledgerPath)
		fmt.Fprintf(stdout, "  sessions: %d (multi-turn %d, single-turn %d)\n", result.TotalSessions, result.MultiTurnSessions, result.SingleTurnSessions)
		fmt.Fprintf(stdout, "  turns: %d (frozen %d, partial %d, cold %d)\n", result.TotalTurns, result.FrozenTurns, result.PartialTurns, result.ColdTurns)
		fmt.Fprintf(stdout, "  gate corpus (turns>=2): %d turns, reused %d / %d prompt tokens\n", result.MultiTurnTurns, result.GateReusedTokens, result.GatePromptTokens)
		fmt.Fprintf(stdout, "  realized KV-prefix reuse ratio: %.3f (WITNESSED; %s)\n", result.RealizedReuseRatio, result.PublishableValueFamily)
	}
	// Honest gate: enforce the reuse-ratio floor only over a thick-enough multi-turn corpus
	// (single-turn cold runs have no reuse opportunity and never count). A thin corpus is
	// reported INSUFFICIENT and passes — it is not evidence of a regression.
	if !result.HasEnoughData() {
		if !f.asJSON {
			fmt.Fprintf(stdout, "  verdict: INSUFFICIENT — only %d multi-turn turns (need %d); not gating\n", result.MultiTurnTurns, cachevalueledger.MinGateTurns)
		}
		return 0
	}
	if result.RealizedReuseRatio < f.floor {
		fmt.Fprintf(stderr, "fak nightrun score: regression detected — realized reuse ratio %.3f is below floor %.3f\n", result.RealizedReuseRatio, f.floor)
		return 1
	}
	if !f.asJSON {
		fmt.Fprintf(stdout, "  verdict: OK — reuse ratio %.3f >= floor %.3f\n", result.RealizedReuseRatio, f.floor)
	}
	return 0
}

func nightrunPostCacheValue(stdout, stderr io.Writer, argv []string) int {
	f, rc, ok := setupNightrunCmd("post-cache-value", stderr, argv)
	if !ok {
		return rc
	}
	root := f.root()
	ledgerPath := filepath.Join(root, filepath.FromSlash(cachevalueledger.DefaultLedgerRel))
	result, err := cachevalueledger.ScoreLedger(ledgerPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak nightrun post-cache-value: %v\n", err)
		return 1
	}
	if !result.HasEnoughData() {
		fmt.Fprintf(stdout, "insufficient multi-turn cache-value data yet (%d/%d turns) — skipping scoreboard post\n", result.MultiTurnTurns, cachevalueledger.MinGateTurns)
		return 0
	}

	// Post the WITNESSED realized reuse ratio, never the #1066-forbidden vs-naive multiple.
	ratio := result.RealizedReuseRatio
	value := fmt.Sprintf("%.1f%%", 100*ratio)

	grade := "A"
	verdict := "OK"
	switch {
	case ratio < 0.5:
		grade, verdict = "F", "ACTION"
	case ratio < 0.7:
		grade = "C"
	case ratio < 0.9:
		grade = "B"
	}

	source := os.Getenv("FAK_SCOREBOARD_SOURCE")
	if source == "" {
		if h, err := os.Hostname(); err == nil {
			source = h
		}
	}

	up := scoreboard.Update{
		Title:   "kv-prefix-realized-reuse",
		Score:   value,
		Grade:   grade,
		Verdict: verdict,
		Detail: fmt.Sprintf("realized reuse %.1f%% over %d multi-turn turns (%d sessions); %s",
			100*ratio, result.MultiTurnTurns, result.MultiTurnSessions, result.PublishableValueFamily),
		Source: source,
	}

	return scoreboardPostFlow(stdout, stderr, up, scoreboardPostOpts{
		prefix:        "fak nightrun post-cache-value",
		channelFlag:   "",
		tokenFlag:     "",
		resolveChan:   scoreboard.ResolveChannel,
		resolveToken:  scoreboard.ResolveToken,
		noChannelHint: "fak nightrun post-cache-value: no channel: set FAK_SCOREBOARD_CHANNEL or add it to .env.slack.local",
		dryRun:        !f.apply,
		dedupe:        true,
	})
}

// nightrunCut is the operator door for gatewayusageledger.Cut (#3490): bound the
// append-only .fak/nightrun/gateway-usage.jsonl by folding everything older than
// the newest --keep rows into counter-preserving carryforward rows. DRY-RUN by
// default, mirroring `fak nightrun run` — nothing rewrites a tracked ledger file
// unless the operator passes --apply. It deliberately does NOT run on any ticker
// or session path: the ledger stays append-only from a session's point of view.
func nightrunCut(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("nightrun cut", flag.ContinueOnError)
	fs.SetOutput(stderr)
	keep := fs.Int("keep", 500, "newest row count to keep at full per-row granularity; everything older folds into carryforward rows")
	apply := fs.Bool("apply", false, "rewrite the ledger (default: dry-run — report what would fold, write nothing)")
	ledgerFlag := fs.String("usage-ledger", "", "gateway-usage ledger path (default: <repo-root>/"+gatewayusageledger.DefaultLedgerRel+")")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	path := *ledgerFlag
	if path == "" {
		path = nightrunLedgerPath(gatewayusageledger.DefaultLedgerRel)
	}
	res, err := gatewayusageledger.Cut(path, *keep, !*apply, time.Now().UTC())
	if err != nil {
		fmt.Fprintf(stderr, "fak nightrun cut: %v\n", err)
		return 1
	}
	if *asJSON {
		emitNightrunJSON(stdout, res)
		return 0
	}
	mode := "DRY-RUN (nothing written; pass --apply to cut)"
	if !res.DryRun && res.Performed {
		mode = "APPLIED (ledger rewritten)"
	}
	fmt.Fprintf(stdout, "gateway-usage ledger cut (#3490):\n  ledger: %s\n  %s\n", res.Path, mode)
	if !res.Performed && res.RowsBefore <= *keep {
		fmt.Fprintf(stdout, "  nothing to cut — %d rows <= keep %d\n", res.RowsBefore, *keep)
		return 0
	}
	fmt.Fprintf(stdout, "  rows: %d -> %d (folded %d into %d carryforward rows, kept %d)\n",
		res.RowsBefore, res.RowsAfter, res.FoldedRows, res.CarryforwardRows, res.KeptRows)
	fmt.Fprintf(stdout, "  bytes: %d -> %d\n", res.BytesBefore, res.BytesAfter)
	if res.PreservedLines > 0 {
		fmt.Fprintf(stdout, "  preserved %d undecodable line(s) verbatim\n", res.PreservedLines)
	}
	return 0
}

// renderRunSummary prints the honest record of a run/dry-run session: each
// attempt, its outcome, and why the loop stopped.
func renderRunSummary(w io.Writer, caps nightrun.Capabilities, s nightrun.RunSummary) {
	nightrun.RenderCapabilities(w, caps)
	mode := "DRY-RUN (nothing executed; pass --apply to collect)"
	if s.Applied {
		mode = "APPLY (commands executed; ledger updated)"
	}
	fmt.Fprintf(w, "%s\n\n", mode)
	if len(s.Runs) == 0 {
		fmt.Fprintf(w, "no task attempted — %s\n", s.StopReason)
		return
	}
	for i, r := range s.Runs {
		fmt.Fprintf(w, "%d. [%s] %s\n   %s\n", i+1, r.Outcome, r.Task.ID, r.Task.Run)
		if r.Number != "" {
			fmt.Fprintf(w, "   number (observed): %s\n", r.Number)
		}
		if r.Artifact != "" {
			fmt.Fprintf(w, "   artifact: %s\n", r.Artifact)
		}
		if r.Err != "" {
			fmt.Fprintf(w, "   error: %s\n", r.Err)
		}
	}
	fmt.Fprintf(w, "\nstopped: %s\n", s.StopReason)
}

func emitNightrunJSON(w io.Writer, v any) {
	_ = writeIndentedJSONNoEscape(w, v)
}
