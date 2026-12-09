package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/loopmgr"
	"github.com/anthony-chaudhary/fak/internal/looprecover"
	"github.com/anthony-chaudhary/fak/internal/procguard"
	"github.com/anthony-chaudhary/fak/pkg/procctl"
)

var (
	procctlTriageFn = procctl.Triage
	procctlTreeFn   = procctl.Tree
	procctlOpsFn    = procctl.DefaultOps
)

func cmdProcessGuard(args []string) {
	if code := runProcessGuard(os.Stdout, os.Stderr, args); code != 0 {
		os.Exit(code)
	}
}

func runProcessGuard(stdout, stderr io.Writer, args []string) int {
	mode := "report"
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		mode = args[0]
		args = args[1:]
	}
	switch mode {
	case "scan", "report":
		return runProcessGuardScanReport(stdout, stderr, mode, args)
	case "triage":
		return runProcessGuardTriage(stdout, stderr, args)
	case "suspects", "bad":
		return runProcessGuardSuspects(stdout, stderr, args)
	case "tree":
		return runProcessGuardTree(stdout, stderr, args)
	case "stop":
		return runProcessGuardStop(stdout, stderr, args)
	case "freeze":
		return runProcessGuardFreeze(stdout, stderr, args)
	case "thaw":
		return runProcessGuardThaw(stdout, stderr, args)
	case "reap":
		return runProcessGuardReap(stdout, stderr, args)
	default:
		fmt.Fprintf(stderr, "fak process-guard: unknown mode %q (want scan|report|triage|suspects|tree|stop|freeze|thaw|reap)\n", mode)
		return 2
	}
}

func runProcessGuardScanReport(stdout, stderr io.Writer, mode string, args []string) int {
	fs := flag.NewFlagSet("process-guard", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var (
		maxThreads    = fs.Int("max-threads", procguard.DefaultMaxThreads, "thread-count ceiling (0 disables)")
		maxHandles    = fs.Int("max-handles", procguard.DefaultMaxHandles, "handle-count ceiling (0 disables)")
		maxWSMB       = fs.Int("max-ws-mb", procguard.DefaultMaxWorkingSetMB, "working-set-MB ceiling (0 disables)")
		maxCPUPct     = fs.Float64("max-cpu-pct", procguard.DefaultMaxCPUPct, "sustained per-core CPU%% ceiling (0 disables; report mode only)")
		cpuWindow     = fs.Float64("cpu-window", procguard.DefaultCPUWindowSec, "seconds between consecutive CPU samples")
		cpuSamples    = fs.Int("cpu-samples", procguard.DefaultCPUSamples, "CPU snapshots to take (>=2)")
		cpuConfirm    = fs.Int("cpu-reap-confirm", procguard.DefaultCPUReapConfirm, "reap a CPU-only pin only after N consecutive flagged runs")
		reapOrphans   = fs.Bool("reap-orphans", false, "also flag orphaned ephemeral helpers whose owning session exited")
		reapIdle      = fs.Bool("reap-idle-shells", false, "also flag idle launcher shells with zero live children")
		reapDeadOwner = fs.Bool("reap-dead-owner", false, "also flag fak-owned loop/worker trees whose owning run-lease is dead/absent (report mode; keys on the loop ledger)")
		loopLedger    = fs.String("loop-ledger", "", "loop ledger path for the dead-owner lease lookup (default: the standard loop ledger)")
		idleAgeMin    = fs.Int("idle-shell-age-min", procguard.DefaultIdleShellAgeSec/60, "age floor in minutes for idle-shell flagging")
		enact         = fs.Bool("enact", false, "DESTRUCTIVE: kill flagged non-protected processes (default: report only)")
		asJSON        = fs.Bool("json", false, "emit the machine-readable JSON contract")
		logDir        = fs.String("log-dir", "", "streak-ledger dir (default: tools/_watchdog)")
	)
	var orphanPatterns multiFlag
	fs.Var(&orphanPatterns, "orphan-pattern", "extra name/cmdline substring marking an ephemeral helper (repeatable)")
	var allowNames multiFlag
	fs.Var(&allowNames, "allow", "process name to exempt from flagging (repeatable)")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	cpuPinEnabled := mode == "report" && *maxCPUPct > 0
	cpuSampled := mode == "report" && (cpuPinEnabled || *reapOrphans)
	orphanEnabled := mode == "report" && (*reapOrphans || len(orphanPatterns) > 0 || *reapIdle)
	deadOwnerEnabled := mode == "report" && *reapDeadOwner

	dir := *logDir
	if dir == "" {
		dir = filepath.Join("tools", "_watchdog")
	}

	var streaksPrev map[string]int
	if cpuPinEnabled {
		streaksPrev = procguard.LoadCPUStreaks(dir)
	}

	var procs []procguard.Proc
	var collectErr string
	if cpuSampled {
		procs, collectErr = procguard.CollectProcessesCPU(*cpuWindow, *cpuSamples, nil)
	} else {
		procs, collectErr = procguard.CollectProcesses()
	}

	protectedPIDs := procctl.CurrentAncestorPIDs()

	var orphanRows, deadOwnerRows []procguard.Finding
	if orphanEnabled || deadOwnerEnabled {
		relations, relErr := procguard.CollectRelations()
		if relErr != "" && collectErr == "" {
			collectErr = relErr
		}
		top := procguard.NewRelationTopology(relations)
		if orphanEnabled {
			patterns := append([]string{}, procguard.DefaultOrphanPatterns...)
			patterns = append(patterns, orphanPatterns...)
			minAgeSec := max(0, *idleAgeMin) * 60
			orphanRows = procguard.ClassifyOrphans(
				relations, top.LivePIDs, top.ChildCounts,
				patterns, procguard.DefaultIdleShellNames, minAgeSec, *reapIdle,
				protectedPIDs, allowNames,
			)
			if *reapOrphans {
				if cwd, err := os.Getwd(); err == nil {
					root := findRepoRoot(cwd)
					if _, err := os.Stat(filepath.Join(root, ".git")); err == nil {
						orphanRows = append(orphanRows, classifyHungDispatchOrphans(
							relations,
							procs,
							top,
							dispatchLeasedWorkerPIDs(root),
							minAgeSec,
							protectedPIDs,
							allowNames,
						)...)
					} else {
						fmt.Fprintln(stderr, "fak process-guard: hung dispatch-orphan mode skipped: no repository root, so live leases cannot be proven")
					}
				}
			}
		}
		if deadOwnerEnabled {
			leaseAlive, note := loadLeaseLiveness(*loopLedger)
			if note != "" {
				fmt.Fprintf(stderr, "fak process-guard: dead-owner mode skipped: %s\n", note)
			}
			if leaseAlive != nil {
				deadOwnerRows = procguard.ClassifyDeadOwnerOrphans(relations, top, procguard.DeadOwnerOptions{
					LeaseAlive:    leaseAlive,
					ProtectedPIDs: protectedPIDs,
					AllowNames:    allowNames,
				})
			}
		}
	}

	th := procguard.Thresholds{MaxThreads: *maxThreads, MaxHandles: *maxHandles, MaxWSMB: *maxWSMB}
	if cpuPinEnabled {
		th.MaxCPUPct = *maxCPUPct
	}

	var killer func(int) (bool, string)
	if *enact {
		killer = verifiedTreeReaper(procguard.KillPID, dispatchPIDAlive, time.Sleep)
	}

	payload := procguard.Build(procs, procguard.Options{
		Thresholds:     th,
		ProtectedPIDs:  protectedPIDs,
		AllowNames:     allowNames,
		Enact:          *enact,
		CPUReapConfirm: *cpuConfirm,
		CPUStreaksPrev: streaksPrev,
		OrphanRows:     orphanRows,
		DeadOwnerRows:  deadOwnerRows,
		Platform:       runtime.GOOS,
		CollectError:   collectErr,
		Killer:         killer,
	})

	if cpuPinEnabled {
		procguard.SaveCPUStreaks(dir, payload.CPUStreaks)
	}

	if *asJSON {
		out, _ := json.MarshalIndent(payload, "", "  ")
		fmt.Fprintln(stdout, string(out))
	} else {
		fmt.Fprintln(stdout, renderProcGuard(payload))
	}
	if !payload.OK {
		return 1
	}
	return 0
}

func runProcessGuardTriage(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("process-guard triage", flag.ContinueOnError)
	fs.SetOutput(stderr)
	topN := fs.Int("top", procctl.DefaultTopN, "top N entries per section")
	highRAM := fs.Int("ram-mb", procctl.DefaultHighRAMMB, "HIGH_RAM threshold in MB")
	highThreads := fs.Int("threads", procctl.DefaultHighThreads, "HIGH_THREADS threshold")
	highHandles := fs.Int("handles", procctl.DefaultHighHandles, "HIGH_HANDLES threshold")
	match := fs.String("match", "", "case-insensitive substring to scope/prioritize suspects by name or cmdline")
	minAge := fs.Duration("min-age", procctl.DefaultMinAge, "minimum process age before flagging idle/stale/stalled")
	probe := fs.Duration("probe", 0, "optional CPU stall probe interval (0..2s)")
	badOnly := fs.Bool("bad-only", false, "render compact suspects-only view")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	minAgeSec := 0
	if *minAge > 0 {
		minAgeSec = int(minAge.Seconds())
	}
	rep, err := procctlTriageFn(procctl.TriageOptions{
		TopN:          *topN,
		ProbeInterval: *probe,
		Match:         *match,
		MatchOnly:     *match != "",
		Classify: procctl.ClassifyOptions{
			HighRAMMB:    *highRAM,
			HighThreads:  *highThreads,
			HighHandles:  *highHandles,
			MinAgeSec:    minAgeSec,
			HasMinAgeSec: true,
		},
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard triage: %v\n", err)
		return 1
	}
	if *asJSON {
		return encodeJSONOrFail(stdout, stderr, rep, "fak process-guard triage")
	}
	if *badOnly {
		renderProcctlSuspects(stdout, rep)
		return 0
	}
	renderProcctlTriage(stdout, rep)
	return 0
}

func runProcessGuardSuspects(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("process-guard suspects", flag.ContinueOnError)
	fs.SetOutput(stderr)
	match := fs.String("match", "", "case-insensitive substring to scope suspects by name or cmdline")
	minAge := fs.Duration("min-age", procctl.DefaultMinAge, "minimum process age before flagging idle/stale/stalled")
	probe := fs.Duration("probe", 0, "optional CPU stall probe interval (0..2s)")
	topN := fs.Int("top", procctl.DefaultTopN, "top N suspects to display")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	minAgeSec := 0
	if *minAge > 0 {
		minAgeSec = int(minAge.Seconds())
	}
	rep, err := procctlTriageFn(procctl.TriageOptions{
		TopN:          *topN,
		ProbeInterval: *probe,
		Match:         *match,
		MatchOnly:     *match != "",
		Classify: procctl.ClassifyOptions{
			MinAgeSec:    minAgeSec,
			HasMinAgeSec: true,
		},
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard suspects: %v\n", err)
		return 1
	}
	if *asJSON {
		return encodeJSONOrFail(stdout, stderr, rep, "fak process-guard suspects")
	}
	renderProcctlSuspects(stdout, rep)
	return 0
}

func runProcessGuardTree(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("process-guard tree", flag.ContinueOnError)
	fs.SetOutput(stderr)
	rootPID := fs.Int("pid", 0, "optional root PID (default: all roots)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	normalized := reorderPositionalLast(args, map[string]bool{"--pid": true, "-pid": true})
	if err := fs.Parse(normalized); err != nil {
		return 2
	}
	if *rootPID <= 0 && fs.NArg() > 0 {
		v, err := strconv.Atoi(fs.Arg(0))
		if err != nil || v <= 0 {
			fmt.Fprintf(stderr, "fak process-guard tree: invalid pid %q\n", fs.Arg(0))
			return 2
		}
		*rootPID = v
	}
	rep, err := procctlTreeFn(procctl.TreeOptions{RootPID: *rootPID})
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard tree: %v\n", err)
		return 1
	}
	if *asJSON {
		return encodeJSONOrFail(stdout, stderr, rep, "fak process-guard tree")
	}
	renderProcctlTree(stdout, rep)
	return 0
}

func runProcessGuardStop(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("process-guard stop", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var pidFlags multiFlag
	fs.Var(&pidFlags, "pid", "target PID (repeatable or comma-separated)")
	tree := fs.Bool("tree", true, "stop start-time-fenced descendant tree in post-order")
	grace := fs.Duration("grace", procctl.DefaultGrace, "graceful interrupt wait before hard terminate")
	expectedStart := fs.String("expected-start", "", "optional RFC3339Nano start-time fence")
	allowHostUI := fs.Bool("allow-host-ui", false, "allow stopping PROTECTED_HOST_UI processes")
	dryRun := fs.Bool("dry-run", false, "preview affected PIDs without signaling")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	normalized := reorderPositionalLast(args, map[string]bool{
		"--pid": true, "-pid": true,
		"--grace": true, "-grace": true,
		"--expected-start": true, "-expected-start": true,
	})
	if err := fs.Parse(normalized); err != nil {
		return 2
	}
	targets, err := collectProcctlTargets(pidFlags, fs.Args(), *expectedStart)
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard stop: %v\n", err)
		return 2
	}
	rep, err := procctlOpsFn().Stop(targets, procctl.StopOptions{
		Tree:        *tree,
		Single:      !*tree,
		Grace:       *grace,
		DryRun:      *dryRun,
		AllowHostUI: *allowHostUI,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard stop: %v\n", err)
		return 1
	}
	return emitProcctlAction(stdout, stderr, "stop", rep, *asJSON)
}

func runProcessGuardFreeze(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("process-guard freeze", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var pidFlags multiFlag
	fs.Var(&pidFlags, "pid", "target PID (repeatable or comma-separated)")
	tree := fs.Bool("tree", true, "freeze descendant tree")
	yield := fs.Bool("yield", true, "trim working set after suspending")
	expectedStart := fs.String("expected-start", "", "optional RFC3339Nano start-time fence")
	allowHostUI := fs.Bool("allow-host-ui", false, "allow freezing PROTECTED_HOST_UI processes")
	dryRun := fs.Bool("dry-run", false, "preview affected PIDs without suspending")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	normalized := reorderPositionalLast(args, map[string]bool{
		"--pid": true, "-pid": true,
		"--expected-start": true, "-expected-start": true,
	})
	if err := fs.Parse(normalized); err != nil {
		return 2
	}
	targets, err := collectProcctlTargets(pidFlags, fs.Args(), *expectedStart)
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard freeze: %v\n", err)
		return 2
	}
	rep, err := procctlOpsFn().Freeze(targets, procctl.FreezeOptions{
		Tree:        *tree,
		Yield:       *yield,
		AllowHostUI: *allowHostUI,
		DryRun:      *dryRun,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard freeze: %v\n", err)
		return 1
	}
	return emitProcctlAction(stdout, stderr, "freeze", rep, *asJSON)
}

func runProcessGuardThaw(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("process-guard thaw", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var pidFlags multiFlag
	fs.Var(&pidFlags, "pid", "target PID (repeatable or comma-separated)")
	tree := fs.Bool("tree", true, "thaw descendant tree")
	expectedStart := fs.String("expected-start", "", "optional RFC3339Nano start-time fence")
	dryRun := fs.Bool("dry-run", false, "preview affected PIDs without resuming")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	normalized := reorderPositionalLast(args, map[string]bool{
		"--pid": true, "-pid": true,
		"--expected-start": true, "-expected-start": true,
	})
	if err := fs.Parse(normalized); err != nil {
		return 2
	}
	targets, err := collectProcctlTargets(pidFlags, fs.Args(), *expectedStart)
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard thaw: %v\n", err)
		return 2
	}
	rep, err := procctlOpsFn().Thaw(targets, procctl.ThawOptions{
		Tree:   *tree,
		DryRun: *dryRun,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard thaw: %v\n", err)
		return 1
	}
	return emitProcctlAction(stdout, stderr, "thaw", rep, *asJSON)
}

func runProcessGuardReap(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("process-guard reap", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var classes multiFlag
	fs.Var(&classes, "class", "reap class: orphans|runaways|descendants|idle-shells|builds-tests|stale-subtools|stalled|all-safe (repeatable)")
	budget := fs.Int("budget", procctl.DefaultReapBudget, "maximum processes to reap")
	minAge := fs.Duration("min-age", procctl.DefaultMinAge, "minimum process age before reaping")
	grace := fs.Duration("grace", procctl.DefaultGrace, "graceful interrupt wait before terminate")
	match := fs.String("match", "", "case-insensitive substring to scope reap candidates by name or cmdline")
	probe := fs.Duration("probe", 0, "optional CPU stall probe interval (0..2s)")
	apply := fs.Bool("apply", false, "DESTRUCTIVE: enact terminations (default: dry-run)")
	allowHostUI := fs.Bool("allow-host-ui", false, "allow reaping PROTECTED_HOST_UI processes")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	rep, err := procctlOpsFn().Reap(procctl.ReapOptions{
		Classes:       classes,
		Budget:        *budget,
		MinAge:        *minAge,
		Grace:         *grace,
		Match:         *match,
		ProbeInterval: *probe,
		Apply:         *apply,
		AllowHostUI:   *allowHostUI,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak process-guard reap: %v\n", err)
		return 1
	}
	return emitProcctlAction(stdout, stderr, "reap", rep, *asJSON)
}

func reorderPositionalLast(args []string, valueFlags map[string]bool) []string {
	flags := make([]string, 0, len(args))
	pos := make([]string, 0)
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") {
			flags = append(flags, a)
			if !strings.Contains(a, "=") && valueFlags[a] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		pos = append(pos, a)
	}
	return append(flags, pos...)
}

func collectProcctlTargets(pidFlags, posArgs []string, expectedStart string) ([]procctl.TargetSpec, error) {
	seen := map[int]bool{}
	targets := make([]procctl.TargetSpec, 0, len(pidFlags)+len(posArgs))
	addPID := func(raw string) error {
		for _, part := range strings.Split(raw, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			pid, err := strconv.Atoi(part)
			if err != nil || pid <= 0 {
				return fmt.Errorf("invalid pid %q", part)
			}
			if seen[pid] {
				continue
			}
			seen[pid] = true
			targets = append(targets, procctl.TargetSpec{PID: pid, ExpectedStart: expectedStart})
		}
		return nil
	}
	for _, raw := range pidFlags {
		if err := addPID(raw); err != nil {
			return nil, err
		}
	}
	for _, raw := range posArgs {
		if err := addPID(raw); err != nil {
			return nil, err
		}
	}
	if len(targets) == 0 {
		return nil, fmt.Errorf("at least one target PID is required (positional or --pid)")
	}
	return targets, nil
}

func emitProcctlAction(stdout, stderr io.Writer, verb string, rep procctl.ActionReport, asJSON bool) int {
	if asJSON {
		if rc := encodeJSONOrFail(stdout, stderr, rep, "fak process-guard "+verb); rc != 0 {
			return rc
		}
	} else {
		renderProcctlAction(stdout, rep)
	}
	if !rep.OK {
		return 1
	}
	return 0
}

func renderProcctlSuspectLine(w io.Writer, s procctl.Suspect) {
	fmt.Fprintf(w, "  [%s] score=%d pid=%d ppid=%d %s class=%s age=%ds tree=%d ws=%dMB reasons=%s :: %s\n",
		s.Severity, s.Score, s.Process.PID, s.Process.PPID, s.Process.Name, s.Class,
		s.Process.AgeSec, s.TreeCount, s.TreeWSMB, strings.Join(s.Reasons, ","), s.ReapCommand)
}

func renderProcctlSuspects(w io.Writer, rep procctl.TriageReport) {
	fmt.Fprintf(w, "proc-suspects: host=%s avail=%d/%dMB (%.1f%% used) suspects=%d\n",
		rep.Host.Level, rep.Host.AvailPhysicalMB, rep.Host.TotalPhysicalMB, rep.Host.UsedPct, len(rep.Suspects))
	if len(rep.Suspects) == 0 {
		fmt.Fprintln(w, "  (none)")
	} else {
		for _, s := range rep.Suspects {
			renderProcctlSuspectLine(w, s)
		}
	}
	for _, a := range rep.SuggestedActions {
		fmt.Fprintf(w, "next: %s (%s)\n", a.Command, a.Reason)
	}
}

func renderProcctlTriage(w io.Writer, rep procctl.TriageReport) {
	fmt.Fprintf(w, "proc-triage: host=%s avail=%d/%dMB (%.1f%% used) total=%d protected=%d\n",
		rep.Host.Level, rep.Host.AvailPhysicalMB, rep.Host.TotalPhysicalMB, rep.Host.UsedPct,
		rep.TotalProcesses, len(rep.ProtectedPIDs))
	if len(rep.Suspects) > 0 {
		fmt.Fprintln(w, "suspects:")
		for _, s := range rep.Suspects {
			renderProcctlSuspectLine(w, s)
		}
	}
	if len(rep.Runaways) > 0 {
		fmt.Fprintln(w, "runaways:")
		for _, p := range rep.Runaways {
			fmt.Fprintf(w, "  pid=%d %s ws=%dMB threads=%d handles=%d flags=%s\n",
				p.PID, p.Name, p.WSMB, p.Threads, p.Handles, strings.Join(p.Flags, ","))
		}
	}
	if len(rep.Orphans) > 0 {
		fmt.Fprintln(w, "orphans:")
		for _, p := range rep.Orphans {
			fmt.Fprintf(w, "  pid=%d ppid=%d %s age=%ds ws=%dMB flags=%s\n",
				p.PID, p.PPID, p.Name, p.AgeSec, p.WSMB, strings.Join(p.Flags, ","))
		}
	}
	if len(rep.Descendants) > 0 {
		fmt.Fprintln(w, "descendants:")
		for _, p := range rep.Descendants {
			fmt.Fprintf(w, "  pid=%d ppid=%d %s ws=%dMB age=%ds\n", p.PID, p.PPID, p.Name, p.WSMB, p.AgeSec)
		}
	}
	if len(rep.TopByRAM) > 0 {
		fmt.Fprintln(w, "top_by_ram:")
		for _, p := range rep.TopByRAM {
			prot := ""
			if p.Protected {
				prot = " [" + p.ProtectedReason + "]"
			}
			fmt.Fprintf(w, "  pid=%d %s ws=%dMB threads=%d rel=%s%s\n",
				p.PID, p.Name, p.WSMB, p.Threads, p.Relation, prot)
		}
	}
	for _, s := range rep.SuggestedActions {
		fmt.Fprintf(w, "next: %s (%s)\n", s.Command, s.Reason)
	}
}

func renderProcctlTree(w io.Writer, rep procctl.TreeReport) {
	fmt.Fprintf(w, "proc-tree: root=%d nodes=%d protected=%d\n", rep.RootPID, rep.TotalNodes, len(rep.ProtectedPIDs))
	var walk func(procctl.TreeNode, int)
	walk = func(n procctl.TreeNode, depth int) {
		indent := strings.Repeat("  ", depth)
		prot := ""
		if n.Process.Protected {
			prot = " [" + n.Process.ProtectedReason + "]"
		}
		fmt.Fprintf(w, "%spid=%d %s rel=%s ws=%dMB%s\n", indent, n.Process.PID, n.Process.Name, n.Process.Relation, n.Process.WSMB, prot)
		for _, c := range n.Children {
			walk(c, depth+1)
		}
	}
	for _, r := range rep.Roots {
		walk(r, 0)
	}
}

func renderProcctlAction(w io.Writer, rep procctl.ActionReport) {
	mode := "ENACTED"
	if rep.DryRun {
		mode = "DRY-RUN"
	}
	fmt.Fprintf(w, "proc-%s (%s): ok=%v outcomes=%d reclaimed_ws=%dMB\n",
		rep.Action, mode, rep.OK, len(rep.Outcomes), rep.TotalReclaimedWSMB)
	for _, o := range rep.Outcomes {
		status := "ok"
		if !o.OK {
			status = "refused:" + o.Refusal
		}
		fmt.Fprintf(w, "  [%s] pid=%d %s affected=%v :: %s\n", status, o.PID, o.Name, o.AffectedPIDs, o.Detail)
	}
}

const (
	hungDispatchOrphanKind = "hung-dispatch-orphan"
	idleWorkerCPUCutoff    = 1.0
	rootExitCheckAttempts  = 20
	rootExitCheckInterval  = 100 * time.Millisecond
)

func classifyHungDispatchOrphans(
	relations []procguard.Proc,
	samples []procguard.Proc,
	top procguard.RelationTopology,
	leasedPIDs map[int]bool,
	minAgeSec int,
	protectedPIDs []int,
	allowNames []string,
) []procguard.Finding {
	metrics := make(map[int]procguard.Proc, len(samples))
	for _, p := range samples {
		if p.PID > 0 {
			metrics[p.PID] = p
		}
	}
	protected := map[int]bool{}
	for _, pid := range protectedPIDs {
		protected[pid] = true
	}
	allow := map[string]bool{}
	for _, name := range allowNames {
		if stem := dispatchProcessNameStem(name); stem != "" {
			allow[stem] = true
		}
	}

	flagged := []procguard.Finding{}
	for _, p := range relations {
		if p.PID <= 0 || leasedPIDs[p.PID] || !dispatchIsWorkerCmdline(p.Cmdline) {
			continue
		}
		stem := dispatchProcessNameStem(p.Name)
		if stem == "" || allow[stem] {
			continue
		}
		if p.PPID == nil || *p.PPID <= 0 || top.LivePIDs[*p.PPID] {
			continue
		}
		if minAgeSec > 0 && (p.AgeSec == nil || *p.AgeSec < minAgeSec) {
			continue
		}
		sample, ok := metrics[p.PID]
		if !ok || sample.CPUPct == nil || *sample.CPUPct < 0 || *sample.CPUPct > idleWorkerCPUCutoff {
			continue
		}

		age := 0
		if p.AgeSec != nil {
			age = *p.AgeSec
		}
		start := sample.Start
		if start == "" {
			start = p.Start
		}
		threads := sample.Threads
		if threads == nil {
			threads = p.Threads
		}
		handles := sample.Handles
		if handles == nil {
			handles = p.Handles
		}
		ws := sample.WSMB
		if ws == nil {
			ws = p.WSMB
		}
		flagged = append(flagged, procguard.Finding{
			PID:        p.PID,
			Name:       strings.TrimSpace(p.Name),
			Threads:    threads,
			Handles:    handles,
			WSMB:       ws,
			CPUPct:     sample.CPUPct,
			PPID:       p.PPID,
			ParentName: top.ParentNames[*p.PPID],
			Start:      start,
			Reasons: []string{fmt.Sprintf(
				"hung dispatch orphan: marker present, owner pid %d not alive, no live lease, cpu %.2f%%, age %ds",
				*p.PPID,
				*sample.CPUPct,
				age,
			)},
			Protected: protected[p.PID] || procguard.ProtectedNames[stem],
			Kind:      hungDispatchOrphanKind,
		})
	}
	sort.Slice(flagged, func(i, j int) bool { return flagged[i].PID < flagged[j].PID })
	return flagged
}

func verifiedTreeReaper(
	kill func(int) (bool, string),
	alive func(int) bool,
	sleep func(time.Duration),
) func(int) (bool, string) {
	return func(pid int) (bool, string) {
		ok, detail := kill(pid)
		if !ok {
			return false, detail
		}
		if alive == nil {
			if detail != "" {
				detail += "; "
			}
			return false, detail + "root liveness unavailable"
		}
		for attempt := 0; attempt < rootExitCheckAttempts; attempt++ {
			if !alive(pid) {
				return true, detail
			}
			if attempt+1 < rootExitCheckAttempts && sleep != nil {
				sleep(rootExitCheckInterval)
			}
		}
		if detail != "" {
			detail += "; "
		}
		detail += fmt.Sprintf("target pid %d still alive after reap; access denied or elevation required", pid)
		return false, detail
	}
}

func renderProcGuard(p procguard.Payload) string {
	status := "ok"
	if !p.OK {
		status = "ACTION"
	}
	lines := []string{
		fmt.Sprintf("proc-resource-guard: %s (scanned %d, flagged %d)", status, p.Scanned, p.FlaggedCount),
		fmt.Sprintf("thresholds: max_threads=%d max_handles=%d max_ws_mb=%d max_cpu_pct=%.0f",
			p.Thresholds.MaxThreads, p.Thresholds.MaxHandles, p.Thresholds.MaxWSMB, p.Thresholds.MaxCPUPct),
	}
	for _, row := range p.Flagged {
		tag := row.Action
		if row.Protected {
			tag = "PROTECTED"
		}
		if tag == "" {
			tag = "report"
		}
		kind := ""
		if row.Kind != "" {
			kind = row.Kind + " "
		}
		cpuStr := ""
		if row.CPUPct != nil {
			sfx := ""
			if row.CPUStreak != nil {
				sfx = fmt.Sprintf(" streak=%d", *row.CPUStreak)
			}
			cpuStr = fmt.Sprintf("cpu=%.0f%%/core%s ", *row.CPUPct, sfx)
		}
		lines = append(lines, fmt.Sprintf("  [%s] %spid=%d %s %sthreads=%s handles=%s ws_mb=%s :: %s",
			tag, kind, row.PID, row.Name, cpuStr,
			ptrStr(row.Threads), ptrStr(row.Handles), ptrStr(row.WSMB),
			strings.Join(row.Reasons, ", ")))
	}
	lines = append(lines, "next: "+p.NextAction)
	return strings.Join(lines, "\n")
}

func ptrStr(p *int) string {
	if p == nil {
		return "None"
	}
	return fmt.Sprintf("%d", *p)
}

func loadLeaseLiveness(ledger string) (func(string) bool, string) {
	if strings.TrimSpace(ledger) == "" {
		ledger = defaultLoopLedger()
	}
	if _, err := os.Stat(ledger); err != nil {
		return nil, fmt.Sprintf("loop ledger %q not readable (%v); no lease liveness, nothing flagged", ledger, err)
	}
	events, _, err := loopmgr.LoadPrefix(ledger)
	if err != nil {
		return nil, fmt.Sprintf("loop ledger %q unreadable (%v); no lease liveness, nothing flagged", ledger, err)
	}
	res := looprecover.Plan(looprecover.Input{
		Runs:    foldRuns(events),
		NowUnix: time.Now().Unix(),
	})
	alive := map[string]bool{}
	for _, r := range res.Runs {
		if r.Disposition == looprecover.DispRunning {
			alive[r.RunID] = true
		}
	}
	return func(runID string) bool { return alive[runID] }, ""
}
