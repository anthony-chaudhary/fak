package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/debtlane"
	"github.com/anthony-chaudhary/fak/internal/privatepath"
)

func cmdDebtLanes(argv []string) {
	os.Exit(runDebtLanes(os.Stdout, os.Stderr, argv))
}

func cmdDebtOrchestrator(argv []string) {
	os.Exit(runDebtOrchestrator(os.Stdout, os.Stderr, argv))
}

func cmdDebtLanesScorecard(argv []string) {
	os.Exit(runDebtLanes(os.Stdout, os.Stderr, argv))
}

func cmdDebtOrchestratorScorecard(argv []string) {
	os.Exit(runDebtOrchestrator(os.Stdout, os.Stderr, argv))
}

func runMaturityDebtLanes(stdout, stderr io.Writer, argv []string) int {
	return runDebtLanes(stdout, stderr, argv)
}

func runDebtOrchestrator(stdout, stderr io.Writer, argv []string) int {
	return runDebtLanesInternal(stdout, stderr, "fak debt-orchestrator", true, argv)
}

func runDebtLanes(stdout, stderr io.Writer, argv []string) int {
	return runDebtLanesInternal(stdout, stderr, "fak debt-lanes", false, argv)
}

func runDebtLanesInternal(stdout, stderr io.Writer, flagSetName string, defaultPlanWaves bool, argv []string) int {
	fs := flag.NewFlagSet(flagSetName, flag.ContinueOnError)
	fs.SetOutput(stderr)
	workspace := fs.String("workspace", "", "workspace root (default: repo root)")
	targetRepo := fs.String("target-repo", "", "target repository: fak, fak-private, or both (default: fak)")
	privateRoot := fs.String("private-root", "", "path to private fak-private repository root (default: auto-detected)")
	asJSON := fs.Bool("json", false, "emit control-pane JSON")
	asMarkdown := fs.Bool("markdown", false, "emit scorecard markdown")
	check := fs.Bool("check", false, "gate mode: exit non-zero if active maturity debt exists")
	comparePath := fs.String("compare", "", "compare against a prior --json payload")
	laneFilter := fs.String("lane", "", "filter to a specific lane name")
	query := fs.String("query", "", "filter lanes by query substring over name, unit, drivers, health, and related items")
	fs.StringVar(query, "q", "", "alias for --query")
	health := fs.String("health", "", "filter lanes by health status (healthy, degraded, critical)")
	crossIndex := fs.Bool("cross-index", false, "display cross-indexed related items and dual-repo companions")
	criticality := fs.String("criticality", "", "filter by criticality (core, enabling, stewardship, peripheral)")
	minGap := fs.Float64("min-gap", 0, "filter lanes with maturity gap >= min-gap")
	topN := fs.Int("top", 10, "number of top debt hotspots to display")
	planWaves := fs.Bool("plan-waves", defaultPlanWaves, "plan concurrent-safe multi-wave campaign to retire debt")
	waveSize := fs.Int("wave-size", 4, "maximum concurrent workers per wave")
	maxWaves := fs.Int("max-waves", 0, "maximum number of waves to plan (0 = all necessary)")
	excludeLanes := fs.String("exclude-lanes", "", "comma-separated list of lanes to exclude from wave plan")
	noDetectHeld := fs.Bool("no-detect-held", false, "disable auto-detection of currently held leases in .dos")
	targetGrade := fs.String("target-grade", "", "campaign target grade (e.g. 80%, 85%, 90%)")
	var targetPoints float64
	fs.Float64Var(&targetPoints, "target-points", 0, "campaign target points to retire")
	fs.Float64Var(&targetPoints, "points", 0, "alias for --target-points")
	opencodeCommands := fs.Bool("opencode-commands", false, "render ready-to-run OpenCode leaf worker commands for planned waves")
	perfFocus := fs.Bool("perf-focus", false, "apply 3x harsher performance focus: prioritize unbenchmarked, unproven, and modularity debt in waves")
	harsherPerf := fs.Bool("harsher-perf", false, "alias for --perf-focus")
	variant := fs.String("variant", "high", "OpenCode worker variant (default: high)")
	agent := fs.String("agent", "worker", "OpenCode worker agent profile (default: worker)")
	model := fs.String("model", "", "OpenCode model override")
	interactive := fs.Bool("interactive", false, "generate interactive OpenCode run (-i) commands")
	expandedSurfaces := fs.Bool("expanded-surfaces", true, "inventory >=9 surface classes (cmd, tools, skills, workflows, examples, docs) (#12318)")
	noExpandedSurfaces := fs.Bool("no-expanded-surfaces", false, "disable expanded surfaces; scan package roots only")
	surfaceFilter := fs.String("surface", "", "filter by surface class (internal, pkg, platform, cmd, tools, skills, workflows, examples, docs)")
	coverageReceipt := fs.Bool("coverage", false, "display machine-readable coverage receipt summary")

	if !parseFlags(fs, argv) {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintf(stderr, "%s: unexpected argument %q\n", flagSetName, fs.Arg(0))
		return 2
	}

	root := *workspace
	if root == "" {
		root = repoRoot()
	}

	privRoot := *privateRoot
	if privRoot == "" {
		if resolved, err := privatepath.ResolveRoot(privatepath.Options{RepoRoot: root}); err == nil {
			privRoot = resolved
		}
	}

	enabledExpanded := !*noExpandedSurfaces && *expandedSurfaces
	report, err := debtlane.Scan(debtlane.Options{
		WorkspaceRoot:     root,
		TargetRepo:        *targetRepo,
		PrivateRoot:       privRoot,
		LaneFilter:        *laneFilter,
		QueryFilter:       *query,
		HealthFilter:      *health,
		SurfaceFilter:     *surfaceFilter,
		NoExpandedBreadth: !enabledExpanded,
		ExpandedBreadth:   enabledExpanded,
		CrossIndex:        *crossIndex,
		CriticalityFilter: *criticality,
		MinGap:            *minGap,
		TopN:              *topN,
	})
	if err != nil {
		fmt.Fprintf(stderr, "%s: %v\n", flagSetName, err)
		return 2
	}

	if staleness := detectCheckoutStaleness(root); staleness != nil {
		report.CheckoutStaleness = staleness
		fmt.Fprintf(stderr, "%s: warning: %s\n", flagSetName, staleness.Warning)
	}

	if *comparePath != "" {
		baseBytes, err := os.ReadFile(*comparePath)
		if err != nil {
			fmt.Fprintf(stderr, "%s: read compare baseline: %v\n", flagSetName, err)
			return 2
		}
		var base debtlane.Report
		if err := json.Unmarshal(baseBytes, &base); err != nil {
			fmt.Fprintf(stderr, "%s: decode compare baseline JSON: %v\n", flagSetName, err)
			return 2
		}
		fmt.Fprintln(stdout, debtlane.Compare(report, base))
		if *check && !report.OK {
			return 1
		}
		return 0
	}

	if *planWaves {
		var excluded []string
		if *excludeLanes != "" {
			for _, part := range strings.Split(*excludeLanes, ",") {
				trimmed := strings.TrimSpace(part)
				if trimmed != "" {
					excluded = append(excluded, trimmed)
				}
			}
		}

		effectivePerfFocus := *perfFocus || *harsherPerf
		plan := debtlane.PlanWaves(report, debtlane.WavePlanOptions{
			WaveSize:         *waveSize,
			MaxWaves:         *maxWaves,
			TargetGrade:      *targetGrade,
			TargetPoints:     targetPoints,
			ExcludedLanes:    excluded,
			AutoDetectHeld:   !*noDetectHeld,
			OpencodeCommands: *opencodeCommands,
			PerfFocus:        effectivePerfFocus,
			OpencodeOptions: debtlane.OpencodeChatOptions{
				Model:       *model,
				Agent:       *agent,
				Variant:     *variant,
				AutoApprove: true,
				Interactive: *interactive,
				PerfFocus:   effectivePerfFocus,
			},
		})

		switch {
		case *asJSON:
			if err := writeIndentedJSON(stdout, plan); err != nil {
				fmt.Fprintf(stderr, "%s: encode json: %v\n", flagSetName, err)
				return 1
			}
		case *asMarkdown:
			fmt.Fprint(stdout, debtlane.MarkdownWaves(plan, report.ProductionGrade))
		default:
			fmt.Fprint(stdout, debtlane.RenderWaves(plan, report.ProductionGrade))
		}

		if *check && !report.OK {
			return 1
		}
		return 0
	}

	switch {
	case *coverageReceipt:
		if err := writeIndentedJSON(stdout, report.Coverage); err != nil {
			fmt.Fprintf(stderr, "%s: encode json: %v\n", flagSetName, err)
			return 1
		}
	case *asJSON:
		if err := writeIndentedJSON(stdout, report); err != nil {
			fmt.Fprintf(stderr, "%s: encode json: %v\n", flagSetName, err)
			return 1
		}
	case *asMarkdown:
		fmt.Fprint(stdout, debtlane.Markdown(report))
	case *crossIndex:
		fmt.Fprint(stdout, debtlane.RenderCrossIndex(report))
	default:
		fmt.Fprint(stdout, debtlane.Render(report))
	}

	if *check && !report.OK {
		return 1
	}
	return 0
}

func detectCheckoutStaleness(root string) *debtlane.CheckoutStaleness {
	if root == "" {
		return nil
	}
	if _, err := os.Stat(filepath.Join(root, ".git")); err != nil {
		return nil
	}
	countOut, err := exec.Command("git", "-C", root, "rev-list", "--count", "HEAD..origin/main").Output()
	if err != nil {
		return nil
	}
	behind, err := strconv.Atoi(strings.TrimSpace(string(countOut)))
	if err != nil || behind <= 0 {
		return nil
	}
	headOut, _ := exec.Command("git", "-C", root, "rev-parse", "--short", "HEAD").Output()
	originOut, _ := exec.Command("git", "-C", root, "rev-parse", "--short", "origin/main").Output()
	headSHA := strings.TrimSpace(string(headOut))
	originSHA := strings.TrimSpace(string(originOut))
	return &debtlane.CheckoutStaleness{
		HeadSHA:       headSHA,
		OriginMainSHA: originSHA,
		CommitsBehind: behind,
		Stale:         true,
		Warning: fmt.Sprintf(
			"stale checkout: HEAD (%s) is %d commit(s) behind origin/main (%s); debt scan may miss recent trunk changes",
			headSHA, behind, originSHA,
		),
	}
}
