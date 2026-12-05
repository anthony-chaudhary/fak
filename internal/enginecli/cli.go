package enginecli

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/enginegallery"
	"github.com/anthony-chaudhary/fak/internal/engineinit"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/rsi"
)

func Run(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		fmt.Fprintln(stderr, "usage: fak engine <init|gallery|selfcheck|components|rsi>")
		return 2
	}
	switch argv[0] {
	case "init":
		return runInit(stdout, stderr, argv[1:])
	case "gallery":
		return runGallery(stdout, stderr, argv[1:])
	case "selfcheck":
		return runSelfcheck(stdout, stderr, argv[1:])
	case "components":
		return engineinit.RunComponents(stdout, stderr, argv[1:])
	case "rsi":
		return runRSI(stdout, stderr, argv[1:])
	default:
		fmt.Fprintln(stderr, "usage: fak engine <init|gallery|selfcheck|components|rsi>")
		return 2
	}
}

func runInit(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine init", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", "", "external engine module directory")
	module := fs.String("module", "", "Go module path for the engine")
	preset := fs.String("preset", "", "engine gallery preset ID")
	version := fs.String("fak-version", engineinit.DefaultFAKVersion, "pinned fak module version")
	jsonOut := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	res, err := engineinit.Init(engineinit.Options{
		Dir:        pathutil.ExpandTilde(*dir),
		Module:     *module,
		FAKVersion: *version,
		Preset:     *preset,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak engine init: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "initialized engine module at %s (spec_digest=%s)\nrun: cd %s && go run ./cmd/engine --selfcheck --json\n", res.Directory, res.SpecDigest, res.Directory)
	return 0
}

func runGallery(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		fmt.Fprintln(stderr, "usage: fak engine gallery <list|show|init|selfcheck>")
		return 2
	}
	switch argv[0] {
	case "list":
		fs := flag.NewFlagSet("engine gallery list", flag.ContinueOnError)
		fs.SetOutput(stderr)
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		presets := enginegallery.Builtins()
		if *jsonOut {
			return encodeJSON(stdout, stderr, presets)
		}
		fmt.Fprintln(stdout, "Engine gallery presets")
		for _, p := range presets {
			fmt.Fprintf(stdout, "\n%s - %s\n  For: %s\n  Better because: %s\n  Witness: %s\n", p.ID, p.Name, p.For, p.BetterBecause, p.Witness)
		}
		fmt.Fprintln(stdout, "\nNext: inspect one preset with fak engine gallery show --id <preset>")
		return 0
	case "show":
		fs := flag.NewFlagSet("engine gallery show", flag.ContinueOnError)
		fs.SetOutput(stderr)
		id := fs.String("id", "", "preset ID")
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		p, ok := enginegallery.Find(*id)
		if !ok {
			fmt.Fprintf(stderr, "unknown engine preset %q\n", *id)
			return 1
		}
		if *jsonOut {
			return encodeJSON(stdout, stderr, p)
		}
		fmt.Fprintf(stdout, "%s (%s)\n\nFor: %s\nProblem: %s\nToday: %s\nBetter because: %s\nWitness: %s\n\nNext: fak engine gallery init --id %s --dir ./%s-pack\n",
			p.Name, p.ID, p.For, p.Problem, p.Today, p.BetterBecause, p.Witness, p.ID, p.ID)
		return 0
	case "init":
		fs := flag.NewFlagSet("engine gallery init", flag.ContinueOnError)
		fs.SetOutput(stderr)
		id := fs.String("id", "", "preset ID")
		dir := fs.String("dir", "", "starter directory")
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		res, err := enginegallery.Init(*id, pathutil.ExpandTilde(*dir))
		if err != nil {
			fmt.Fprintf(stderr, "fak engine gallery init: %v\n", err)
			return 1
		}
		if *jsonOut {
			return encodeJSON(stdout, stderr, res)
		}
		fmt.Fprintf(stdout, "Initialized %s in %s\nCreated: %v\nPreserved: %v\n", *id, res.Directory, res.Created, res.Preserved)
		return 0
	case "selfcheck":
		fs := flag.NewFlagSet("engine gallery selfcheck", flag.ContinueOnError)
		fs.SetOutput(stderr)
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		presets := enginegallery.Builtins()
		if err := enginegallery.Validate(presets); err != nil {
			fmt.Fprintf(stderr, "fak engine gallery selfcheck: %v\n", err)
			return 1
		}
		if *jsonOut {
			return encodeJSON(stdout, stderr, map[string]any{"ok": true, "presets": len(presets)})
		}
		fmt.Fprintf(stdout, "engine-gallery-selfcheck OK presets=%d\n", len(presets))
		return 0
	default:
		fmt.Fprintln(stderr, "usage: fak engine gallery <list|show|init|selfcheck>")
		return 2
	}
}

func runSelfcheck(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine selfcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repoRoot := fs.String("repo-root", "", "path to the fak repository root (defaults to auto-detect from cwd)")
	jsonOut := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	root := *repoRoot
	if root == "" {
		root = DetectFAKRepoRoot()
	}
	report, err := engineinit.Selfcheck(context.Background(), root)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine selfcheck: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, report)
	}
	fmt.Fprintf(stdout, "ENGINE SELFCHECK | PASS | preset=%s engine=%s events=%d hooks_preserved=%t floor_code=%s\n",
		report.Preset, report.EngineReport.EngineID, report.SemanticEvents, report.HooksPreserved, report.FloorEnforcedCode)
	return 0
}

func DetectFAKRepoRoot() string {
	wd, err := os.Getwd()
	if err != nil {
		return ""
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "pkg", "enginekit", "enginekit.go")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return wd
		}
		dir = parent
	}
}

func encodeJSON(stdout, stderr io.Writer, v any) int {
	if err := json.NewEncoder(stdout).Encode(v); err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	return 0
}

func runRSI(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine rsi", flag.ContinueOnError)
	fs.SetOutput(stderr)
	target := fs.String("target", "", "live enginekit HTTP URL")
	objective := fs.String("objective", "minimize_interactive_p95_ttft", "deployment objective x")
	agentURL := fs.String("agent-url", "", "optional OpenAI-compatible inference URL (e.g. fak serve) driving proposals")
	agentModel := fs.String("agent-model", "qwen3.8-8b", "model name when --agent-url is set")
	rounds := fs.Int("rounds", 2, "maximum RSI iterations")
	demo := fs.Bool("demo", false, "run against an in-process pkg/enginekit deployment with mixed traffic")
	jsonOut := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}

	targetURL := *target
	if *demo {
		srv, err := startDemoRSIDeployment()
		if err != nil {
			fmt.Fprintf(stderr, "fak engine rsi: %v\n", err)
			return 1
		}
		defer srv.Close()
		targetURL = srv.URL
	}
	if targetURL == "" {
		fmt.Fprintln(stderr, "fak engine rsi: --target or --demo is required")
		return 2
	}

	var proposer rsi.Proposer = &rsi.TrafficHeuristicProposer{}
	if *agentURL != "" {
		proposer = &rsi.OpenAICompatProposer{
			AgentURL: *agentURL,
			Model:    *agentModel,
		}
	}

	report, err := rsi.NewDriver().Run(context.Background(), rsi.LoopConfig{
		TargetURL: targetURL,
		MaxRounds: *rounds,
		Objective: rsi.Objective{
			Name:              *objective,
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
			Invariants: rsi.Invariants{
				MinAdmitRate: 0.40,
			},
		},
		Proposer:  proposer,
		Evaluator: &rsi.TrafficWorkloadEvaluator{},
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak engine rsi: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, report)
	}
	fmt.Fprintf(stdout, "ENGINE RSI | PASS=%t | engine=%s proposer=%s baseline=%.2f final=%.2f improvement=%.2f%% kept=%d reverted=%d rejected=%d\n",
		report.Passed, report.EngineID, report.ProposerName, report.BaselineScore, report.FinalScore, report.ImprovementPct, report.KeptRounds, report.RevertedRounds, report.RejectedRounds)
	return 0
}

func startDemoRSIDeployment() (*httptest.Server, error) {
	eng, err := enginekit.New("rsi-demo-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "cuda", Device: "workstation", VRAMGB: 16, Count: 1}).
		WithModel(enginekit.ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", Quantization: "q4_k_m", ContextWindow: 32768}).
		WithUseCase(enginekit.UseCaseProfile{Audience: "ops", UseCase: "mixed-traffic", Workload: "serving", LatencySLOMs: 40}).
		WithCybernetics(enginekit.CyberneticsPolicy{
			Enabled:   true,
			Mode:      "bounded-pid",
			Objective: "minimize_tau",
			Guardrails: enginekit.ControlGuardrails{
				Enabled:              true,
				MinBatchSize:         1,
				MaxBatchSize:         8,
				MinDraftDepth:        0,
				MaxDraftDepth:        4,
				MinConcurrency:       1,
				MaxConcurrency:       4,
				AllowedKVTIers:       []string{"fp8", "fp16"},
				CooldownSteps:        2,
				HysteresisPct:        5.0,
				RollbackOnRegression: true,
			},
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:        enginekit.CyberFailClosed,
			LockedFloors:   []string{"zero_egress", "signed_receipts"},
			ZeroEgress:     true,
			SignedReceipts: true,
		}).
		Build()
	if err != nil {
		return nil, err
	}

	var mu sync.Mutex
	kvPressure := 0.85

	runner := enginekit.NewRunner(eng, enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, state enginekit.ControlState) (enginekit.DecodeResult, error) {
			mu.Lock()
			defer mu.Unlock()
			if req.Metadata["workload"] == "background" {
				kvPressure = 0.88
				return enginekit.DecodeResult{
					Tokens:        req.MaxTokens,
					Text:          "bg-ok",
					TauMsPerTok:   14.0,
					FSpecMsPerTok: 12.0,
					TTFTMs:        95.0,
					KVPressure:    kvPressure,
				}, nil
			}
			ttft := 70.0 + float64(state.BatchSize)*10.0
			if req.Metadata["rsi.prefix_pin"] == "true" {
				ttft -= 45.0
			}
			if req.Metadata["rsi.kv_eviction"] == "lru-pinned" {
				ttft -= 12.0
				kvPressure = 0.45
			} else if req.Metadata["rsi.kv_eviction"] == "fifo" {
				ttft += 20.0
			}
			if ttft < 8.0 {
				ttft = 8.0
			}
			return enginekit.DecodeResult{
				Tokens:        req.MaxTokens,
				Text:          "int-ok",
				TauMsPerTok:   8.0,
				FSpecMsPerTok: 6.5,
				TTFTMs:        ttft,
				KVPressure:    kvPressure,
			}, nil
		},
	})
	return httptest.NewServer(enginekit.NewHTTPHandler(runner)), nil
}
