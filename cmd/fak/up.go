package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/allinone"
	"github.com/anthony-chaudhary/fak/internal/appversion"
	"github.com/anthony-chaudhary/fak/internal/compute"
	computestrix "github.com/anthony-chaudhary/fak/internal/compute/strix"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/gpulease"
	"github.com/anthony-chaudhary/fak/internal/hfhub"
	"github.com/anthony-chaudhary/fak/internal/macfit"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelreg"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

type upMode string

const (
	upModeTurnkey  upMode = "turnkey"
	upModeAllInOne upMode = "all-in-one"
	upModeServe    upMode = "serve"
)

type upModeSpec struct {
	Mode        upMode
	Summary     string
	DefaultAddr string
	Triggers    []string // flag names (without leading dashes) that imply this mode
}

// upModeTable is the single source of truth for `fak up` modes: resolveMode,
// printUpHelp, and usageUp all derive from it.
var upModeTable = []upModeSpec{
	{
		Mode:        upModeTurnkey,
		Summary:     "Zero-config local model provisioner, OpenAI-compatible HTTP server, and interactive chat REPL",
		DefaultAddr: "127.0.0.1:8080",
		Triggers: []string{
			"headless", "json", "memory-gib", "context", "kv-precision",
			"gpu-idle-exit", "max-rss", "max-rss-sustain", "max-rss-headroom",
			"max-rss-strict", "code-workspace",
		},
	},
	{
		Mode:        upModeAllInOne,
		Summary:     "Deployable runtime supervisor booted from a product lock (--lock) or .fakpack bundle (--bundle)",
		DefaultAddr: "127.0.0.1:4000",
		Triggers:    []string{"lock", "bundle", "bundle-verify-key"},
	},
	{
		Mode:        upModeServe,
		Summary:     "Direct delegation to `fak serve` for explicit GGUF, upstream proxy, backend, or profile flags",
		DefaultAddr: "127.0.0.1:8080",
		Triggers: []string{
			"session-registry", "session-state", "gguf", "base-url",
			"metrics-snapshot", "require-key-env", "policy-check", "plan-json",
			"profile", "serve", "config", "backend",
		},
	},
}

func parseUpMode(raw string) (upMode, bool) {
	switch upMode(strings.ToLower(strings.TrimSpace(raw))) {
	case upModeTurnkey:
		return upModeTurnkey, true
	case upModeAllInOne:
		return upModeAllInOne, true
	case upModeServe:
		return upModeServe, true
	default:
		return "", false
	}
}

func printUpModes(w io.Writer) {
	fmt.Fprintln(w, "Modes (--mode <turnkey|all-in-one|serve>):")
	for _, spec := range upModeTable {
		fmt.Fprintf(w, "  %-12s %s (default: %s)\n", spec.Mode, spec.Summary, spec.DefaultAddr)
	}
}

func printUpHelp(w io.Writer) {
	fmt.Fprintln(w, "Usage: fak up [--mode <turnkey|all-in-one|serve>] [flags]")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Turnkey zero-configuration local model provisioner, all-in-one deployable runtime, and `fak serve` entry point.")
	fmt.Fprintln(w, "In turnkey mode, probes host memory, auto-selects optimal model tier and context, picks CUDA/Vulkan/Metal/CPU automatically,")
	fmt.Fprintln(w, "launches a local OpenAI-compatible server on :8080, and opens an interactive chat REPL.")
	fmt.Fprintln(w, "")
	printUpModes(w)
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Flags:")
	// Flag names are rendered from the same registration the parser uses, so a
	// new flag cannot become undiscoverable via --help (see
	// TestUpHelpListsEveryRegisteredFlag); the human-readable usage synopsis and
	// placement below are curated.
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	registerUpFlags(fs)
	for _, line := range upHelpFlagLines() {
		fmt.Fprintln(w, line)
	}
	fmt.Fprintln(w, "  --lock <path>               path to harness product lock JSON (v2) [all-in-one mode]")
	fmt.Fprintln(w, "  --bundle <path>             path to .fakpack bundle [all-in-one mode]")
	fmt.Fprintln(w, "  --bundle-verify-key <key>   optional public key / signature verification key for bundle")
	fmt.Fprintln(w, "  --policy <path>             path to security policy file")
	fmt.Fprintln(w, "  --help, -h                  show this help message")
	printUpServiceHelp(w)
}

// upHelpFlagLines renders the human-readable synopsis for each flag registered
// by registerUpFlags, keyed by flag name so the order and wording stay curated
// while the set of names can never drift from the parser.
func upHelpFlagLines() []string {
	synopsis := map[string]string{
		"mode":             "--mode <mode>               explicit execution mode: turnkey, all-in-one, or serve (default: inferred, else turnkey)",
		"addr":             "--addr <addr>               address to bind HTTP server (default: 127.0.0.1:8080)",
		"mock":             "--mock                      enable mock completion responses for testing/offline",
		"headless":         "--headless                  run server in foreground without interactive REPL",
		"dry-run":          "--dry-run                   validate topology or profile hardware without running",
		"json":             "--json                      emit plan in JSON format",
		"memory-gib":       "--memory-gib <gib>          override detected system memory in GiB",
		"model":            "--model <tier>              override auto-selected model tier (e.g. 7B, 27B, 70B)",
		"context":          "--context <tokens>          override auto-selected context budget tokens",
		"kv-precision":     "--kv-precision <prec>       KV cache storage tier: f32 (default, exact) or q8_0 (~2x more context)",
		"engine":           "--engine <engine>           model engine ID (default: inkernel; mock only with --mock)",
		"gpu-idle-exit":    "--gpu-idle-exit <dur>       stop the resident server after this idle window so its GPU lease and model residency are released (0 keeps the process-lifetime holder)",
		"max-rss":          "--max-rss <bytes|size|auto> stop the resident server when its own RSS stays above this ceiling for --max-rss-sustain, so unbounded growth cannot drive the host into swap exhaustion; bytes, a size like 30GiB, or auto (measured idle footprint + one session's KV + --max-rss-headroom); 0/unset disables the guard (env FAK_UP_MAX_RSS, same grammar; the flag wins)",
		"max-rss-sustain":  "--max-rss-sustain <dur>     how long RSS must stay above --max-rss before the guard stops the server, absorbing the model-load high-water mark",
		"max-rss-headroom": "--max-rss-headroom <pct>    margin above idle footprint + session KV for --max-rss auto and for raising a stale explicit ceiling (default 15; env FAK_UP_MAX_RSS_HEADROOM)",
		"max-rss-strict":   "--max-rss-strict            refuse to start (exit 78) when an explicit --max-rss is at or below idle footprint + session KV, instead of raising it (env FAK_UP_MAX_RSS_STRICT=1)",
		"code-workspace":   "--code-workspace <dir>      workspace whose AGENTS.md seeds the startup agent KV-cache warm (default: FAK_UP_CODE_WORKSPACE, then the current directory)",
	}
	return []string{
		"  " + synopsis["mode"],
		"  " + synopsis["addr"],
		"  " + synopsis["mock"],
		"  " + synopsis["headless"],
		"  " + synopsis["dry-run"],
		"  " + synopsis["json"],
		"  " + synopsis["memory-gib"],
		"  " + synopsis["model"],
		"  " + synopsis["context"],
		"  " + synopsis["kv-precision"],
		"  " + synopsis["engine"],
		"  " + synopsis["gpu-idle-exit"],
		"  " + synopsis["max-rss"],
		"  " + synopsis["max-rss-sustain"],
		"  " + synopsis["max-rss-headroom"],
		"  " + synopsis["max-rss-strict"],
		"  " + synopsis["code-workspace"],
	}
}

// upBootPlan is the resolved dispatch plan produced by resolveMode and consumed
// by launchUp.
type upBootPlan struct {
	Mode         upMode
	ExplicitMode bool
	Argv         []string
	Triggers     []string
}

// upExitError carries a process exit code alongside a structured error so
// runTurnkeyUp, runAllInOneUp, and resolveMode never call os.Exit mid-flow.
type upExitError struct {
	Code    int
	Err     error
	Printed bool
}

func (e *upExitError) Error() string {
	if e == nil || e.Err == nil {
		return ""
	}
	return e.Err.Error()
}

func (e *upExitError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

func upExitCode(err error) int {
	if err == nil {
		return 0
	}
	var xe *upExitError
	if errors.As(err, &xe) && xe.Code != 0 {
		return xe.Code
	}
	return 1
}

// upModeConflictError is returned when argv mixes flags belonging to multiple
// `fak up` modes or passes flags incompatible with an explicit --mode.
type upModeConflictError struct {
	ExplicitMode upMode
	Matches      map[upMode][]string
}

func (e *upModeConflictError) Error() string {
	modes := make([]string, 0, len(e.Matches))
	for m := range e.Matches {
		modes = append(modes, string(m))
	}
	sort.Strings(modes)
	parts := make([]string, 0, len(modes))
	for _, m := range modes {
		flags := e.Matches[upMode(m)]
		parts = append(parts, fmt.Sprintf("%s (%s)", m, strings.Join(flags, ", ")))
	}
	if e.ExplicitMode != "" {
		return fmt.Sprintf("conflicting flags for --mode %s: incompatible %s", e.ExplicitMode, strings.Join(parts, "; "))
	}
	return fmt.Sprintf("conflicting mode flags: %s; pass --mode <turnkey|all-in-one|serve> or remove incompatible flags", strings.Join(parts, " vs "))
}

func upTriggerIndex() map[string]upMode {
	idx := make(map[string]upMode, 32)
	for _, spec := range upModeTable {
		for _, f := range spec.Triggers {
			idx[f] = spec.Mode
		}
	}
	return idx
}

// resolveMode parses explicit --mode (if any) and classifies mode-specific
// flags into one deterministic upBootPlan. Contradictory or mixed mode flags
// fail closed with a typed *upModeConflictError (exit code 2).
func resolveMode(argv []string) (upBootPlan, error) {
	triggerMode := upTriggerIndex()
	matches := make(map[upMode][]string)
	seen := make(map[upMode]map[string]bool)
	recordMatch := func(m upMode, flagName string) {
		if seen[m] == nil {
			seen[m] = make(map[string]bool)
		}
		if seen[m][flagName] {
			return
		}
		seen[m][flagName] = true
		matches[m] = append(matches[m], "--"+flagName)
	}

	var explicitMode upMode
	hasExplicitMode := false
	hasModelFlag := false
	rest := make([]string, 0, len(argv))

	for i := 0; i < len(argv); i++ {
		arg := argv[i]
		if arg == "--" {
			rest = append(rest, argv[i:]...)
			break
		}
		if !strings.HasPrefix(arg, "-") || arg == "-" {
			rest = append(rest, arg)
			continue
		}
		trimmed := strings.TrimPrefix(arg, "--")
		if trimmed == arg {
			trimmed = strings.TrimPrefix(arg, "-")
		}
		name, val, hasEq := strings.Cut(trimmed, "=")
		if name == "mode" {
			if !hasEq {
				if i+1 >= len(argv) || strings.HasPrefix(argv[i+1], "-") {
					return upBootPlan{}, &upExitError{
						Code: 2,
						Err:  errors.New("--mode requires a value (turnkey, all-in-one, or serve)"),
					}
				}
				i++
				val = argv[i]
			}
			parsed, ok := parseUpMode(val)
			if !ok {
				return upBootPlan{}, &upExitError{
					Code: 2,
					Err:  fmt.Errorf("invalid --mode %q (want turnkey, all-in-one, or serve)", val),
				}
			}
			if hasExplicitMode && explicitMode != parsed {
				return upBootPlan{}, &upExitError{
					Code: 2,
					Err:  fmt.Errorf("conflicting --mode values: %q and %q", explicitMode, parsed),
				}
			}
			explicitMode = parsed
			hasExplicitMode = true
			continue
		}

		rest = append(rest, arg)
		if name == "model" {
			hasModelFlag = true
			continue
		}
		if m, ok := triggerMode[name]; ok {
			recordMatch(m, name)
		}
	}

	// `--model` means a turnkey tier override in turnkey mode and an advertised
	// model ID in serve mode, and is unsupported in all-in-one mode. Without an
	// explicit --mode, treat `--model` as a turnkey trigger so mixed invocations
	// like `fak up --model 27B --backend vulkan` fail closed instead of silently
	// rerouting to serve. With explicit `--mode serve`, `--model` is valid.
	if hasModelFlag {
		if !hasExplicitMode || explicitMode != upModeServe {
			recordMatch(upModeTurnkey, "model")
		}
	}

	if hasExplicitMode {
		incompatible := make(map[upMode][]string)
		for m, flags := range matches {
			if m != explicitMode {
				incompatible[m] = flags
			}
		}
		if len(incompatible) > 0 {
			return upBootPlan{}, &upExitError{
				Code: 2,
				Err:  &upModeConflictError{ExplicitMode: explicitMode, Matches: incompatible},
			}
		}
		return upBootPlan{
			Mode:         explicitMode,
			ExplicitMode: true,
			Argv:         rest,
			Triggers:     matches[explicitMode],
		}, nil
	}

	if len(matches) > 1 {
		return upBootPlan{}, &upExitError{
			Code: 2,
			Err:  &upModeConflictError{Matches: matches},
		}
	}
	for _, spec := range upModeTable {
		if flags, ok := matches[spec.Mode]; ok {
			return upBootPlan{
				Mode:     spec.Mode,
				Argv:     rest,
				Triggers: flags,
			}, nil
		}
	}
	return upBootPlan{
		Mode: upModeTurnkey,
		Argv: rest,
	}, nil
}

func isServeDelegation(argv []string) bool {
	plan, err := resolveMode(argv)
	return err == nil && plan.Mode == upModeServe
}

type upExecIO struct {
	In     io.Reader
	Stdout io.Writer
	Stderr io.Writer
}

type upExecutor func(ioCfg upExecIO, plan upBootPlan) error

var defaultUpExecutors = map[upMode]upExecutor{
	upModeTurnkey: func(ioCfg upExecIO, plan upBootPlan) error {
		return runTurnkeyUp(ioCfg.In, ioCfg.Stdout, ioCfg.Stderr, plan.Argv)
	},
	upModeAllInOne: func(ioCfg upExecIO, plan upBootPlan) error {
		return runAllInOneUp(ioCfg.Stdout, ioCfg.Stderr, plan.Argv)
	},
	upModeServe: func(_ upExecIO, plan upBootPlan) error {
		cmdServe(plan.Argv)
		return nil
	},
}

func launchUp(ioCfg upExecIO, plan upBootPlan) error {
	return launchUpWith(ioCfg, plan, defaultUpExecutors)
}

func launchUpWith(ioCfg upExecIO, plan upBootPlan, executors map[upMode]upExecutor) error {
	execFn, ok := executors[plan.Mode]
	if !ok || execFn == nil {
		return &upExitError{Code: 2, Err: fmt.Errorf("unsupported up mode %q", plan.Mode)}
	}
	return execFn(ioCfg, plan)
}

// cmdUp is the product entry point for the unified deployable runtime,
// turnkey local model provisioner, and `fak serve` delegation.
func cmdUp(argv []string) {
	if isUpServiceVerb(argv) {
		cmdUpService(argv)
		return
	}
	for _, arg := range argv {
		if arg == "--help" || arg == "-h" || arg == "help" {
			printUpHelp(os.Stdout)
			return
		}
	}

	plan, err := resolveMode(argv)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fak up: %v\n", err)
		os.Exit(upExitCode(err))
	}
	if err := launchUp(upExecIO{In: os.Stdin, Stdout: os.Stdout, Stderr: os.Stderr}, plan); err != nil {
		var xe *upExitError
		if !errors.As(err, &xe) || !xe.Printed {
			fmt.Fprintf(os.Stderr, "fak up: %v\n", err)
		}
		os.Exit(upExitCode(err))
	}
}

func runAllInOneUp(stdout, stderr io.Writer, argv []string) error {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	fs.SetOutput(stderr)
	lockPath := fs.String("lock", "", "path to harness product lock JSON (v2)")
	bundlePath := fs.String("bundle", "", "path to .fakpack bundle")
	bundleVerifyKey := fs.String("bundle-verify-key", "", "optional verification key for bundle")
	addr := fs.String("addr", "127.0.0.1:4000", "address to bind HTTP server")
	policyPath := fs.String("policy", "", "path to security policy file")
	engineID := fs.String("engine", "inkernel", "model engine ID (default inkernel; mock only with --mock)")
	dryRun := fs.Bool("dry-run", false, "validate topology and print execution plan without running")
	mock := fs.Bool("mock", false, "enable mock engine and test components")

	if err := fs.Parse(argv); err != nil {
		return &upExitError{Code: 2, Err: err, Printed: true}
	}

	explicit := explicitFlagNames(fs)
	resolvedEngine := *engineID
	if *mock && !explicit["engine"] {
		resolvedEngine = "mock"
	}

	cfg := allinone.Config{
		LockPath:        *lockPath,
		BundlePath:      *bundlePath,
		BundleVerifyKey: *bundleVerifyKey,
		Addr:            *addr,
		PolicyPath:      *policyPath,
		Engine:          resolvedEngine,
		DryRun:          *dryRun,
		Mock:            *mock,
	}

	sup, err := allinone.NewSupervisor(cfg)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}

	if cfg.DryRun {
		plan, err := sup.DryRunTopology()
		if err != nil {
			fmt.Fprintf(stderr, "fak up dry-run failed: %v\n", err)
			return &upExitError{Code: 1, Err: fmt.Errorf("dry-run failed: %w", err), Printed: true}
		}
		raw, err := json.MarshalIndent(plan, "", "  ")
		if err != nil {
			fmt.Fprintf(stderr, "fak up json marshal: %v\n", err)
			return &upExitError{Code: 1, Err: fmt.Errorf("json marshal: %w", err), Printed: true}
		}
		fmt.Fprintln(stdout, string(raw))
		return nil
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := sup.Start(ctx); err != nil {
		fmt.Fprintf(stderr, "fak up start failed: %v\n", err)
		return &upExitError{Code: 1, Err: fmt.Errorf("start failed: %w", err), Printed: true}
	}
	ver := appversion.Current()
	if id := guardShortBuildID(); id != "" {
		ver += " (" + id + ")"
	}
	isTTY := false
	if f, ok := stdout.(*os.File); ok {
		isTTY = guardFdIsTerminal(int(f.Fd()))
	}
	readyBadge := "[READY]"
	if isTTY && os.Getenv("NO_COLOR") == "" {
		readyBadge = tuiSGRGreenBold + "[READY]" + tuiSGRReset
	}
	supAddr := sup.Addr()
	if !strings.HasPrefix(supAddr, "http://") && !strings.HasPrefix(supAddr, "https://") {
		supAddr = "http://" + supAddr
	}
	fmt.Fprintf(stdout, "\n%s fak up %s running on %s\n", readyBadge, ver, supAddr)
	if sup.ServesChatCompletions() {
		fmt.Fprintf(stdout, "  • OpenAI-compatible endpoint: %s/v1/chat/completions\n", supAddr)
	}
	fmt.Fprintf(stdout, "  • Agent sessions endpoint:    %s/v1/fak/agent/sessions\n", supAddr)
	fmt.Fprintf(stdout, "  • Health check endpoint:      %s/healthz\n\n", supAddr)
	if f, ok := stdout.(*os.File); ok {
		_ = f.Sync()
	}

	<-ctx.Done()
	shutdownTimeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = sup.Shutdown(shutdownTimeout)
	return nil
}

func turnkeyPlanIsNonTierOverride(plan macfit.TurnkeyProfile) bool {
	if plan.Tier.Name == "" {
		return false
	}
	_, ok := macfit.LookupModelTier(plan.Tier.Name)
	return !ok
}

// configureUpTurnkey sends automatic and explicit tiers through the same memory plan.
func configureUpTurnkey(memoryBytes uint64, opts macfit.TurnkeyOptions, modelOverride string) (macfit.TurnkeyProfile, error) {
	var unresolvedContext uint64
	if tier, ok := macfit.LookupModelTier(modelOverride); ok && modelOverride != "" {
		opts.Tier = &tier
		modelOverride = ""
	} else if modelOverride != "" {
		// Leave the raw artifact to native load-time admission rather than bounding it against the auto tier.
		unresolvedContext = opts.ContextTokens
		opts.ContextTokens = 0
	}
	plan, err := macfit.ConfigureTurnkeyWithOptions(memoryBytes, opts)
	if err == nil && modelOverride != "" {
		// Preserve support for raw paths and aliases. Their actual geometry is
		// checked by native loading after resolution.
		plan.Tier.ModelID = modelOverride
		plan.Tier.Name = modelOverride
		plan.Tier.FixedContextTokens = 0
		plan.ArtifactGeometryPending = true
		plan.HeadroomBytes = 0
		plan.HeadroomRatio = 0
		if unresolvedContext != 0 {
			plan.ContextBudgetTokens = unresolvedContext
		}
	}
	return plan, err
}

// upFlagSet is the single source of truth for `fak up` flags: the parser and
// printUpHelp both derive from it, so a new flag cannot become undiscoverable.
type upFlagSet struct {
	mode            *string
	addr            *string
	mock            *bool
	headless        *bool
	dryRun          *bool
	asJSON          *bool
	memoryGiB       *float64
	modelOverride   *string
	contextOverride *uint64
	kvPrecision     *string
	engineID        *string
	gpuIdleExit     *time.Duration
	maxRSS          *string
	maxRSSSustain   *time.Duration
	maxRSSHeadroom  *float64
	maxRSSStrict    *bool
	codeWorkspace   *string
}

// registerUpFlags registers every `fak up` flag on fs and returns bound pointers.
func registerUpFlags(fs *flag.FlagSet) upFlagSet {
	return upFlagSet{
		mode:            fs.String("mode", "", "explicit execution mode: turnkey, all-in-one, or serve (default: inferred, else turnkey)"),
		addr:            fs.String("addr", "127.0.0.1:8080", "address to bind HTTP server"),
		mock:            fs.Bool("mock", false, "enable mock completion responses for testing/offline"),
		headless:        fs.Bool("headless", false, "run server only without interactive REPL"),
		dryRun:          fs.Bool("dry-run", false, "profile hardware and print execution plan without running"),
		asJSON:          fs.Bool("json", false, "emit plan in JSON format"),
		memoryGiB:       fs.Float64("memory-gib", 0, "override detected system memory in GiB"),
		modelOverride:   fs.String("model", "", "override auto-selected model tier (e.g. 7B, 27B, 70B)"),
		contextOverride: fs.Uint64("context", 0, "override auto-selected context budget tokens"),
		kvPrecision:     fs.String("kv-precision", "", "KV cache storage tier: f32 (default, exact) or q8_0 (dense mixed: f32 pre-RoPE K + q8_0 K/V; ~2x more context). Also settable via FAK_UP_KV_PRECISION."),
		engineID:        fs.String("engine", "inkernel", "model engine ID (default inkernel; mock only with --mock)"),
		gpuIdleExit:     fs.Duration("gpu-idle-exit", defaultGPUIdleExit, "stop the resident server after this idle window (no in-flight request) so its GPU lease and model residency are released for a queued peer (e.g. modelbench, #13135); 0 keeps the historical process-lifetime holder"),
		maxRSS:          fs.String("max-rss", "", "stop the resident server when its own RSS stays above this ceiling for --max-rss-sustain, so an unbounded-growth process cannot drive the host into swap exhaustion (launchd KeepAlive then restarts a fresh process). Bytes, a size like 30GiB, or \"auto\" (measured idle footprint plus one session's KV plus --max-rss-headroom); 0 or unset disables the guard (historical unbounded holder). Env: FAK_UP_MAX_RSS (same grammar; the flag wins)"),
		maxRSSSustain:   fs.Duration("max-rss-sustain", defaultMemGuardSustain, "how long RSS must stay above --max-rss before the guard stops the server; absorbs the model-load high-water"),
		maxRSSHeadroom:  fs.Float64("max-rss-headroom", defaultMaxRSSHeadroomPct, "percent margin above idle footprint plus one session's KV, used by --max-rss auto and when raising a stale explicit ceiling. Env: FAK_UP_MAX_RSS_HEADROOM"),
		maxRSSStrict:    fs.Bool("max-rss-strict", false, "refuse to start (exit 78) when an explicit --max-rss is at or below the idle footprint plus one session's KV, instead of raising it to the derived ceiling. Env: FAK_UP_MAX_RSS_STRICT=1"),
		codeWorkspace:   fs.String("code-workspace", "", "workspace whose AGENTS.md seeds the startup agent KV-cache warm; empty defaults to FAK_UP_CODE_WORKSPACE then the current directory (turnkey parity with `fak serve --native-code-workspace`)"),
	}
}

func runTurnkeyUp(in io.Reader, stdout, stderr io.Writer, argv []string) error {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	fs.SetOutput(stderr)
	upFlags := registerUpFlags(fs)
	addr, mock, headless, dryRun, asJSON := upFlags.addr, upFlags.mock, upFlags.headless, upFlags.dryRun, upFlags.asJSON
	memoryGiB, modelOverride, contextOverride := upFlags.memoryGiB, upFlags.modelOverride, upFlags.contextOverride
	kvPrecision, engineID, gpuIdleExit := upFlags.kvPrecision, upFlags.engineID, upFlags.gpuIdleExit
	maxRSSSustain := upFlags.maxRSSSustain
	codeWorkspace := upFlags.codeWorkspace

	if err := fs.Parse(argv); err != nil {
		return &upExitError{Code: 2, Err: err, Printed: true}
	}

	explicit := explicitFlagNames(fs)
	// A detached server's stdin reaches EOF immediately; only an attended
	// terminal should select the REPL by default. Explicit mode flags still win.
	if !explicit["headless"] {
		if f, ok := in.(*os.File); ok {
			*headless = !guardFdIsTerminal(int(f.Fd()))
		}
	}
	if explicit["engine"] && *engineID == "mock" {
		*mock = true
	}

	topo := resolveTurnkeyTopologyAndMemory(*memoryGiB)
	if topo.MemoryProbeErr != nil {
		err := fmt.Errorf("cannot determine memory capacity; use --memory-gib: %w", topo.MemoryProbeErr)
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}
	memoryBytes := topo.EffectiveBytes

	kvPrec, err := resolveUpKVPrecision(*kvPrecision)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}

	turnkeyOpts := macfit.TurnkeyOptions{KVPrecision: kvPrec, ContextTokens: *contextOverride}
	if *modelOverride == "" {
		if tier, ok := turnkeyMacDefaultTierFor(runtime.GOOS, runtime.GOARCH, memoryBytes); ok {
			turnkeyOpts.Tier = &tier
		}
	}
	plan, err := configureUpTurnkey(memoryBytes, turnkeyOpts, *modelOverride)
	if err != nil {
		err = fmt.Errorf("planning failed: %w", err)
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}

	maxRSSOpts, err := resolveUpMaxRSSOptions(upFlags, explicit, os.Getenv)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 2, Err: err, Printed: true}
	}
	// The startup agent KV-cache warm resolves its workspace like the memory
	// guard above: an explicit --code-workspace wins, otherwise FAK_UP_CODE_WORKSPACE,
	// otherwise the current directory. Pinning the resolved value back into the env
	// keeps the flag and the env from disagreeing for any nested resolve.
	if strings.TrimSpace(*codeWorkspace) == "" {
		*codeWorkspace = strings.TrimSpace(os.Getenv("FAK_UP_CODE_WORKSPACE"))
	}
	if strings.TrimSpace(*codeWorkspace) != "" {
		_ = os.Setenv("FAK_UP_CODE_WORKSPACE", *codeWorkspace)
	}

	if *dryRun {
		modelRef := plan.Tier.ModelID
		if modelRef == "" {
			modelRef = modelreg.DefaultAlias
		}
		ref := resolveTurnkeyModelRef(modelRef)
		explicit := turnkeyRefIsExplicit(modelRef) || turnkeyPlanIsNonTierOverride(plan)
		resolvedURI, _ := modelreg.Resolve(ref)
		if err := validateTurnkeyArtifact(plan.Tier, describeTurnkeyArtifact(resolvedURI, explicit)); err != nil {
			fmt.Fprintf(stderr, "fak up: %v\n", err)
			return &upExitError{Code: 1, Err: err, Printed: true}
		}

		if *asJSON {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			_ = enc.Encode(plan)
			return nil
		}
		fmt.Fprintln(stdout, "fak up — Turnkey Execution Plan")
		fmt.Fprintf(stdout, "System Memory  : %.1f GiB\n", float64(plan.MemoryBytes)/float64(macfit.GiB))
		fmt.Fprintf(stdout, "Model Tier     : %s (%s, quant: %s)\n", plan.Tier.Name, plan.Tier.ModelID, plan.Tier.QuantTier)
		if resolvedURI != "" {
			fmt.Fprintf(stdout, "Resolved URI   : %s\n", resolvedURI)
		}
		kvPrecLabel := string(plan.KVPrecision)
		if kvPrecLabel == "" {
			kvPrecLabel = string(fakmodel.KVPrecisionFP16)
		}
		if plan.ArtifactGeometryPending {
			fmt.Fprintf(stdout, "Context Budget : %d tokens (KV: %s)\n", plan.ContextBudgetTokens, kvPrecLabel)
			fmt.Fprintln(stdout, "Headroom       : unavailable before native artifact admission")
		} else {
			fmt.Fprintf(stdout, "Weights Size   : %.2f GiB\n", float64(plan.Tier.WeightBytes)/float64(macfit.GiB))
			fmt.Fprintf(stdout, "Context Budget : %d tokens (KV: %s, %.2f GiB)\n", plan.ContextBudgetTokens, kvPrecLabel, float64(plan.ContextBudgetTokens*plan.KVBytesPerToken)/float64(macfit.GiB))
			fmt.Fprintf(stdout, "Headroom       : %.1f%% (20%% memory reserve)\n", plan.HeadroomRatio*100)
		}
		if topo.DeviceCount > 0 {
			fmt.Fprintf(stdout, "GPU Topology   : %s (%d device(s), %.1f GiB total VRAM, %.1f GiB free)\n",
				topo.Mode, topo.DeviceCount, float64(topo.TotalVRAMBytes)/float64(macfit.GiB), float64(topo.FreeVRAMBytes)/float64(macfit.GiB))
		}
		printTurnkeyAccelerationSummary(stdout, buildTurnkeyAccelerationReport(topo, plan, kvPrec, *mock, nil))
		return nil
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	// The capability floor (and FAK_PROFILE) `fak serve` installs by default.
	applyFloorWithProfile("", "")
	server, err := startTurnkeyServerWithTopology(ctx, plan, topo, *addr, *mock)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}
	plan = server.Plan()
	defer func() {
		shutdownTimeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = server.Shutdown(shutdownTimeout)
	}()

	ver := appversion.Current()
	if id := guardShortBuildID(); id != "" {
		ver += " (" + id + ")"
	}
	maxRSSRes, err := server.resolveMaxRSS(maxRSSOpts)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		shutdownTimeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		_ = server.Shutdown(shutdownTimeout)
		cancel()
		return &upExitError{Code: upExitStructural, Err: err, Printed: true}
	}
	logMaxRSSResolution(stderr, maxRSSRes, maxRSSOpts.headroomPct)
	maxRSSCeiling := maxRSSRes.Ceiling
	server.armGPUIdleExit(*gpuIdleExit)
	server.armMemGuard(maxRSSCeiling, *maxRSSSustain)
	server.armHostMemoryBudget(maxRSSCeiling)
	printTurnkeyReady(stdout, ver, server.Addr(), plan)
	printTurnkeyBackendStamp(stdout, server.metalDecision, metalResidencyStampFrom(server.liveResidencyReport()))
	if server.native != nil && server.metalDecision == (serveMetalDecision{}) {
		printTurnkeyComputeBackendStamp(stdout, server.native.Startup.BackendName)
	}
	printTurnkeyAccelerationSummary(stdout, server.accelerationReport())
	if *gpuIdleExit > 0 {
		fmt.Fprintf(stdout, "  • GPU idle-exit:             stops after %s idle so a queued GPU peer can run (#13135)\n", *gpuIdleExit)
	}

	if *headless || in == nil {
		select {
		case <-ctx.Done():
		case <-server.done:
			// The bounded idle exit already ran the graceful shutdown and
			// released the GPU lease; nothing further to unwind here.
		}
		return memGuardExitError(server)
	}

	_ = runTurnkeyREPL(ctx, in, stdout, "http://"+server.Addr(), plan)
	return memGuardExitError(server)
}

// memGuardExitError turns a guard stop into a non-zero transient exit error so
// a supervisor sees a failure instead of a clean stop. The guard's stop already
// ran Shutdown.
func memGuardExitError(server *turnkeyServer) error {
	if server.memGuardFired() {
		return &upExitError{Code: upExitTransient, Err: errors.New("memory guard stopped server"), Printed: true}
	}
	return nil
}

func printTurnkeyReady(w io.Writer, ver, addr string, plan macfit.TurnkeyProfile) {
	isTTY := false
	if f, ok := w.(*os.File); ok {
		isTTY = guardFdIsTerminal(int(f.Fd()))
	}
	readyBadge := "[READY]"
	if isTTY && os.Getenv("NO_COLOR") == "" {
		readyBadge = tuiSGRGreenBold + "[READY]" + tuiSGRReset
	}
	fmt.Fprintf(w, "\n%s fak up %s running on http://%s\n", readyBadge, ver, addr)
	kvPrecLabel := string(plan.KVPrecision)
	if kvPrecLabel == "" {
		kvPrecLabel = string(fakmodel.KVPrecisionFP16)
	}
	headroom := fmt.Sprintf("%.1f%%", plan.HeadroomRatio*100)
	if plan.ArtifactGeometryPending {
		headroom = "unavailable for the requested artifact"
	}
	fmt.Fprintf(w, "  • Model:                      %s (%s, quant: %s) | Context: %d tokens | KV precision: %s | Headroom: %s\n",
		plan.Tier.Name, plan.Tier.ModelID, plan.Tier.QuantTier, plan.ContextBudgetTokens, kvPrecLabel, headroom)
	fmt.Fprintf(w, "  • OpenAI-compatible endpoint: http://%s/v1/chat/completions\n", addr)
	fmt.Fprintf(w, "  • Health check endpoint:      http://%s/healthz\n\n", addr)
	if f, ok := w.(*os.File); ok {
		_ = f.Sync()
	}
}

type turnkeyServer struct {
	plan             macfit.TurnkeyProfile
	topo             upGPUTopology
	accelReport      upAccelerationReport
	mock             bool
	engineID         string
	planner          agent.Planner
	native           *turnkeyNativeResources
	metalDecision    serveMetalDecision
	listener         net.Listener
	boundAddr        string
	httpServer       *http.Server
	residencyRelease func()
	requestCount     int64
	totalTokens      int64
	mu               sync.Mutex
	stopping         bool
	releaseRequested bool
	activeRequests   int
	admittedTotal    int64
	shedTotal        int64
	residencyOnce    sync.Once
	ready            *readinessGate
	// agentWarm is the CW-09 (#13332) agent KV-cache readiness gate. Nil is the
	// zero value (unconfigured), so a server that never installs a warm profile
	// stays byte-for-byte unaffected. Every gate method is nil-safe.
	agentWarm *turnkeyAgentWarmGate
	// agentWarmReleaseOnce makes the planner's startup-warm release fire exactly
	// once across Close/Shutdown/idle-stop convergence.
	agentWarmReleaseOnce sync.Once
	// adjudicator runs every proposed tool call through the serve floor before
	// the wire (toolAdjudicator). It is closed with the residency release.
	adjudicator *gateway.Server
	// idleExit stops the resident server after a bounded idle window so the GPU
	// lease and model residency are released instead of pinned for the process
	// lifetime (#13135). Nil preserves the historical lifetime holder.
	idleExit *gpuIdleExitGovernor
	// memGuard stops the resident server when its own RSS stays above a ceiling
	// for a sustained window, so an unbounded-growth process cannot drive the
	// host into the compressor/swap cascade that the macOS 27B turnkey incident
	// exhibited. Nil preserves the historical unbounded holder.
	memGuard *memGuardGovernor
	// stop triggers the bounded stop from the idle governor; done is closed when
	// the stop has been requested so the run loop can return through the same
	// graceful-shutdown path a SIGTERM drives.
	stop     func()
	stopOnce sync.Once
	done     chan struct{}
}

// readinessGate is a small package-main equivalent of the gateway warmup gate
// (internal/gateway/readiness_warmup.go): it records whether a boot-time warmup
// phase is still in flight so /healthz and /readyz can tell the TRUTH about
// readiness instead of hardcoding ok/ready. The zero value means "not warming",
// so a bare &turnkeyServer{} is ready — existing tests that construct one stay
// byte-for-byte unaffected. Guarded by its own mutex; safe on a nil receiver.
type readinessGate struct {
	mu       sync.Mutex
	armed    bool
	complete bool
}

// armWarming declares that boot work (e.g. the synchronous model load) is in
// flight and the server is not ready until markReady is called.
func (g *readinessGate) armWarming() {
	if g == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.armed = true
	g.complete = false
}

// markReady records that boot work finished and the server is ready. The first
// completion wins; marking ready also overrides an armed gate.
func (g *readinessGate) markReady() {
	if g == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.armed = true
	g.complete = true
}

// pending reports whether readiness is being HELD for an incomplete warmup —
// true only when the gate was armed and warmup has not completed. A never-armed
// or already-complete gate returns false (readiness unaffected / already warm).
func (g *readinessGate) pending() bool {
	if g == nil {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.armed && !g.complete
}

// readyState reports the readiness as a state string and a boolean: while
// armed-and-incomplete it is ("warming_up", false); otherwise ready ("ok", true).
func (g *readinessGate) readyState() (state string, isReady bool) {
	if g == nil {
		return "ok", true
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.armed && !g.complete {
		return "warming_up", false
	}
	return "ok", true
}

func (s *turnkeyServer) Addr() string {
	return s.boundAddr
}

// armGPUIdleExit installs the bounded idle-exit governor (#13135). A zero or
// negative window disables it, preserving the historical process-lifetime
// holder. It is a no-op when the server is mock (no GPU lease to release) or
// has no stop wired.
func (s *turnkeyServer) armGPUIdleExit(idle time.Duration) {
	if s == nil || s.stop == nil || idle <= 0 {
		return
	}
	s.mu.Lock()
	s.idleExit = newGPUIdleExitGovernor(idle, s.stop, func(format string, args ...any) {
		fmt.Fprintf(os.Stderr, format+"\n", args...)
	})
	s.mu.Unlock()
}

// armMemGuard installs the bounded memory guard. A zero limit disables it,
// preserving the historical unbounded holder. It is a no-op when the server has
// no stop wired.
func (s *turnkeyServer) armMemGuard(limit uint64, sustain time.Duration) {
	if s == nil || s.stop == nil || limit == 0 {
		return
	}
	logf := func(format string, args ...any) {
		fmt.Fprintf(os.Stderr, format+"\n", args...)
	}
	s.mu.Lock()
	s.memGuard = newMemGuardGovernor(limit, defaultMemGuardInterval, sustain, processRSSBytes, s.stop, logf)
	if s.memGuard != nil {
		s.memGuard.onStop = func(ev memGuardStopEvent) { recordMemGuardStop(ev, logf) }
	}
	s.mu.Unlock()
}

func (s *turnkeyServer) Plan() macfit.TurnkeyProfile {
	return s.plan
}

func (s *turnkeyServer) Planner() agent.Planner {
	return s.planner
}

func (s *turnkeyServer) Shutdown(ctx context.Context) error {
	s.mu.Lock()
	s.stopping = true
	idleExit := s.idleExit
	memGuard := s.memGuard
	s.mu.Unlock()
	idleExit.close()
	memGuard.close()
	err := s.httpServer.Shutdown(ctx)
	if err == nil {
		s.requestResidencyRelease()
	}
	s.releaseTurnkeyAgentWarm()
	return err
}

func (s *turnkeyServer) Close() error {
	// Close does not wait for active handlers. The final handler releases native
	// resources and their admission lease after a successful server close.
	s.mu.Lock()
	s.stopping = true
	idleExit := s.idleExit
	memGuard := s.memGuard
	s.mu.Unlock()
	idleExit.close()
	memGuard.close()
	err := s.httpServer.Close()
	if err == nil {
		s.requestResidencyRelease()
	}
	s.releaseTurnkeyAgentWarm()
	return err
}

func (s *turnkeyServer) releaseResidency() {
	s.residencyOnce.Do(func() {
		if s.residencyRelease != nil {
			s.residencyRelease()
		}
		_ = s.native.Close()
		if s.adjudicator != nil {
			s.adjudicator.Close()
		}
	})
}

func (s *turnkeyServer) requestResidencyRelease() {
	s.mu.Lock()
	s.releaseRequested = true
	idle := s.activeRequests == 0
	s.mu.Unlock()
	if idle {
		s.releaseResidency()
	}
}

// beginChatRequest admits a request when capacity allows and the server is not
// stopping. It is the legacy bool form of admitChatRequest, kept for existing
// callers/tests: a request denied by the KV budget returns false, so callers that
// only understand "stopping" must use admitChatRequest to tell the two refusals
// apart and emit the right status (#13075).
func (s *turnkeyServer) beginChatRequest() bool {
	return s.admitChatRequest() == admissionGranted
}

func (s *turnkeyServer) endChatRequest() {
	s.mu.Lock()
	s.activeRequests--
	release := s.releaseRequested && s.activeRequests == 0
	idleExit := s.idleExit
	s.mu.Unlock()
	if idleExit != nil {
		idleExit.requestEnded()
	}
	if release {
		s.releaseResidency()
	}
}

// readiness reports whether the turnkey HTTP surface is accepting new work as
// the tuple (ready, state, reason). Readiness is a published contract (see
// help.go: GET /readyz is 503 until the server is up and passing its health
// gates), not merely a liveness flag, so it folds BOTH independent not-ready
// conditions: the boot warmup gate (s.ready, armed until the synchronous model
// load completes — #12984) and the stopping transition (the same s.stopping
// state beginChatRequest gates on). A zero-value turnkeyServer is ready:
// nothing has asked it to stop and no warmup was armed. Callers must not hold
// s.mu while encoding or writing the response.
func (s *turnkeyServer) readiness() (ready bool, state string, reason string) {
	if readyState, isReady := s.ready.readyState(); !isReady {
		return false, readyState, "boot warmup in flight"
	}
	// CW-09 (#13332): a CONFIGURED agent-warm profile holds readiness until a live
	// receipt is observed, so the first real turn cannot land on a cold prefix the
	// turnkey serve promised to warm. Unconfigured/unsupported never blocks.
	if blocked, status, why := s.agentWarm.admit(); blocked {
		if why == "" {
			why = "agent cache is warming up"
		}
		return false, status, why
	}
	s.mu.Lock()
	stopping := s.stopping
	s.mu.Unlock()
	if stopping {
		return false, "stopping", "server is stopping"
	}
	// An armed host budget with no room at idle declines every request: not admissible.
	if s.admissionStarved() {
		return false, readinessAdmissionStarved, readinessAdmissionStarved
	}
	return true, "ok", ""
}

func newInKernelChatPlanner(model *fakmodel.Model, tok *tokenizer.Tokenizer, modelID string, q4k bool, backend compute.Backend, metal bool) *agent.InKernelPlanner {
	return newTurnkeyInKernelPlanner(model, tok, modelID, q4k, backend, metal, 0)
}

func newTurnkeyInKernelPlanner(model *fakmodel.Model, tok *tokenizer.Tokenizer, modelID string, q4k bool, backend compute.Backend, metal bool, contextTokens int) *agent.InKernelPlanner {
	// The realized KV tier is resolved once at startup (--kv-precision > FAK_UP_KV_PRECISION)
	// and published to FAK_UP_KV_PRECISION so the loader dep path (which carries no KV field)
	// and any nested serve planner agree on one value. Unset means f32, byte-identical.
	kvPrec, err := resolveUpKVPrecision("")
	if err != nil {
		panic(err)
	}
	halo, _, err := computestrix.DetectPhysicalGFX1151("", "")
	if err != nil {
		panic(&haloHardwareDetectionError{Cause: err})
	}
	// Turnkey fan-out admits concurrent requests but, without this, each ran its own
	// prefill/decode forward serialized on the device mutex (#1590). Opt the turnkey
	// planner into the existing continuous-batch decode coalescer so N concurrent
	// same-prefix requests share one batched forward; the per-request serial path
	// remains the typed fallback and the FAK_INKERNEL_BATCH=off env still opts out.
	return agent.NewInKernelPlannerWithConfig(model, tok, modelID, q4k, backend, metal, agent.InKernelPlannerConfig{
		ContextTokens: contextTokens,
		// Same shed-line derivation the resident serve path uses, so `fak up` and
		// `fak serve` compact a long transcript at the same point instead of one
		// refusing at the window and the other shrinking. See
		// agent.DeriveCompactHistoryBudget for why this is not the raw window.
		CompactHistoryBudget:   agent.DeriveCompactHistoryBudget(contextTokens, 0),
		KVPrecision:            kvPrec,
		BatchDecode:            true,
		RequireDeviceExecution: halo,
		IncrementalContext:     true,
	})
}

func startTurnkeyServer(ctx context.Context, plan macfit.TurnkeyProfile, addr string, mock bool, custom ...*agent.InKernelPlanner) (*turnkeyServer, error) {
	return startTurnkeyServerWithTopology(ctx, plan, resolveTurnkeyTopologyAndMemory(0), addr, mock, custom...)
}

func startTurnkeyServerWithTopology(ctx context.Context, plan macfit.TurnkeyProfile, topo upGPUTopology, addr string, mock bool, custom ...*agent.InKernelPlanner) (*turnkeyServer, error) {
	contextTokens, err := turnkeyContextTokens(plan.ContextBudgetTokens)
	if err != nil {
		return nil, err
	}
	var planner agent.Planner
	var native *turnkeyNativeResources
	var nativeModelPath string
	var capturedMetalDecision serveMetalDecision
	var inkling2Release func()
	// Declare the boot phase honestly: until the model/planner is constructed and
	// the listener is about to bind, a readiness probe must not claim ready.
	ready := &readinessGate{}
	ready.armWarming()
	if !mock {
		if len(custom) > 0 && custom[0] != nil {
			planner = custom[0]
		} else {
			modelRef := plan.Tier.ModelID
			if modelRef == "" {
				modelRef = modelreg.DefaultAlias
			}
			ref := resolveTurnkeyModelRef(modelRef)
			explicit := turnkeyRefIsExplicit(modelRef) || turnkeyPlanIsNonTierOverride(plan)
			ref, _ = modelreg.Resolve(ref)
			if err := validateTurnkeyArtifact(plan.Tier, describeTurnkeyArtifact(ref, explicit)); err != nil {
				return nil, err
			}
			ref = pathutil.ExpandTilde(ref)
			if hfhub.IsURI(ref) {
				resolved, err := fetchModelArtifact(ctx, ref, os.Stderr)
				if err != nil {
					return nil, fmt.Errorf("fetch %s: %w", ref, err)
				}
				ref = resolved
			}
			if _, err := os.Stat(ref); err != nil {
				return nil, fmt.Errorf("model %q (%s) is not a known alias, an hf:// URI, or an existing .gguf path", plan.Tier.ModelID, ref)
			}
			// Re-check with the concrete on-disk size now that the artifact is local.
			if err := validateTurnkeyArtifact(plan.Tier, describeTurnkeyArtifact(ref, explicit)); err != nil {
				return nil, err
			}

			if serveIsInkling2GGUF(ref) {
				// The generic loader below cannot hold the looped forward.
				planner, inkling2Release, err = openTurnkeyInkling2(ref, plan.Tier.ModelID)
				if err != nil {
					return nil, err
				}
			} else {
				deps := defaultTurnkeyNativeLoadDeps()
				// Pin the loader's admission to a STABLE, reserve-based budget instead of
				// a live host-free probe. A momentary dip in reclaimable memory (cold
				// page cache, a just-loaded sibling) must not spuriously refuse the
				// turnkey plan the reserve-based envelope already admitted; the same 20%
				// reserve macfit plans against is the headroom here, so the two agree.
				// Genuine live pressure is still caught downstream by the local
				// admission reservation and the Metal GPU lease.
				deps.fitOverride = turnkeyTopologyFitBudget(topo, plan.MemoryBytes)
				// The reservation lives below the loader and re-samples live memory,
				// so it needs the SAME stable envelope: otherwise a momentary dip
				// refuses a plan the loader just admitted (the macfit/loader and
				// reservation budgets disagreeing is the original defect).
				deps.fitFloor = deps.fitOverride
				resolveBackend := deps.resolveBackend
				admitMetal := deps.admitAndLoad
				var selectedBackend compute.Backend
				deps.resolveBackend = func() (compute.Backend, error) {
					backend, err := resolveBackend()
					selectedBackend = backend
					return backend, err
				}
				deps.admitAndLoad = func(metal bool, path string, load func(), fitFloor *serveFitBudget) (func(), error) {
					if selectedBackend != nil && selectedBackend.Name() == "vulkan" {
						return loadLocalLauncherModelWithVulkanLease(true, path, gpulease.Options{}, load)
					}
					return admitMetal(metal, path, load, fitFloor)
				}

				var err error
				native, err = loadTurnkeyNativeResourcesWith(ctx, ref, plan.Tier.ModelID, contextTokens, deps)
				if err != nil {
					return nil, err
				}
				if env, envErr := solveTurnkeyServeEnvelope(plan, plan.KVPrecision, topo, native.Backend, native.Model, native.Startup.MTPActive); envErr == nil {
					native.Startup.Envelope = env
				}
				nativeModelPath = ref
				metalDecision := native.Startup.MetalDecision
				if metalDecision == (serveMetalDecision{}) && runtime.GOOS == "darwin" &&
					(native.Startup.BackendName == "" || native.Startup.BackendName == "cpu") {
					metalDecision = serveMetalDecision{live: native.Startup.MetalLive}
					if !metalDecision.live && native.Startup.MetalCompiled {
						metalDecision.skippedBecause = skipReasonNoDevice
					} else if !metalDecision.live {
						metalDecision.skippedBecause = skipReasonNotCompiled
					}
				}
				capturedMetalDecision = metalDecision
				planner = native.Planner
			}
		}
	}
	if contextWindow := turnkeyPlannerContextWindow(planner); contextWindow > 0 {
		plan.ContextBudgetTokens = uint64(contextWindow)
	}

	if addr == "" {
		addr = "127.0.0.1:8080"
	}
	// CW-09 (#13332): arm the agent KV-cache warm profile BEFORE readiness is
	// bound, so the operator's first real turn through the turnkey entrypoint
	// reuses the prepared stable prefix instead of paying a full prefill. Install
	// the effective workspace instruction bytes and ordered coding-tool schemas
	// first (the warmer re-encodes the descriptor's boundary from them), then
	// derive and materialize the warm. A profile that cannot be established (no
	// readable instruction snapshot, a planner that cannot warm) leaves readiness
	// unaffected — an explicit unconfigured/cold serve, never a fabricated warm.
	agentWarm := &turnkeyAgentWarmGate{}
	agentWarmWorkspace := resolveUpAgentWarmWorkspace("")
	agentWarmArmed := installTurnkeyAgentWarmForPlanner(planner, agentWarm, agentWarmWorkspace, os.Stderr)
	if agentWarmArmed && native != nil {
		// umem TICKET-03: arm the bounded expert/Engram aux layers the background
		// WarmPrefix runs after the KV prefix (FAK_SERVE_STARTUP_WARM=off disarms).
		installServeAuxWarm(planner, serveAuxWarmFactsFor(native.Model, nativeModelPath, agentWarmWorkspace), os.Getenv, os.Stderr, "up")
	}
	engineID := "inkernel"
	if mock {
		engineID = "mock"
	}
	adjudicator, err := newTurnkeyToolAdjudicator(engineID)
	if err != nil {
		_ = native.Close()
		if inkling2Release != nil {
			inkling2Release()
		}
		return nil, fmt.Errorf("tool-call adjudicator: %w", err)
	}
	// Boot work (model load + planner construction) is complete here; the server
	// flips to ready immediately before binding the listener. A configured agent
	// warm holds readiness until a live receipt is observed (agent_warm_pending).
	ready.markReady()
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		adjudicator.Close()
		_ = native.Close()
		if inkling2Release != nil {
			inkling2Release()
		}
		return nil, fmt.Errorf("listen on %s: %w", addr, err)
	}

	accelReport := buildTurnkeyAccelerationReport(topo, plan, plan.KVPrecision, mock, native)
	ts := &turnkeyServer{
		plan:          plan,
		topo:          topo,
		accelReport:   accelReport,
		mock:          mock,
		engineID:      engineID,
		planner:       planner,
		adjudicator:   adjudicator,
		metalDecision: capturedMetalDecision,
		native:        native,
		listener:      ln,
		boundAddr:     ln.Addr().String(),
		ready:         ready,
		done:          make(chan struct{}),
		agentWarm:     agentWarm,
	}
	if agentWarmArmed {
		// Materialize the warm in the background alongside the listener so a
		// client's cold-request timeout cannot cancel it by racing an early
		// ready mark; the profile already holds readiness until it completes.
		go func() { ts.runTurnkeyAgentWarmup(ctx) }()
	}
	// The idle-exit stop and the signal-driven stop converge here: both request
	// the graceful shutdown and release the same residency/GPU lease exactly once.
	ts.stop = func() {
		ts.stopOnce.Do(func() {
			shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_ = ts.Shutdown(shutdownCtx)
			close(ts.done)
		})
	}
	if native != nil {
		// Release the admission (including the machine-wide GPU lease) as the
		// residency half of the bounded stop; requestResidencyRelease fires it
		// when the last in-flight request drains, and Shutdown if already idle.
		ts.residencyRelease = func() { native.ReleaseAdmission() }
	} else if inkling2Release != nil {
		ts.residencyRelease = inkling2Release
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", ts.handleHealthz)
	mux.HandleFunc("/readyz", ts.handleReadyz)
	mux.HandleFunc("/v1/models", ts.handleModels)
	mux.HandleFunc("/v1/chat/completions", ts.handleChatCompletions)
	mux.HandleFunc("/v1/completions", ts.handleCompletions)
	mux.HandleFunc("/v1/fak/tokenize", ts.handleTokenize)

	ts.httpServer = &http.Server{
		Handler: mux,
	}

	go func() {
		_ = ts.httpServer.Serve(ln)
	}()

	return ts, nil
}

func (s *turnkeyServer) accelerationReport() upAccelerationReport {
	if s == nil {
		return upAccelerationReport{}
	}
	if len(s.accelReport.Features) > 0 {
		return s.accelReport
	}
	return buildTurnkeyAccelerationReport(s.topo, s.plan, s.plan.KVPrecision, s.mock, s.native)
}

func turnkeyPlannerContextWindow(planner agent.Planner) int {
	if contextual, ok := planner.(interface{ ContextWindow() int }); ok {
		return contextual.ContextWindow()
	}
	return 0
}

func turnkeyMaxOutputTokens(contextTokens uint64) int {
	const defaultMax = 1024
	if contextTokens > 0 && contextTokens < defaultMax {
		return int(contextTokens)
	}
	return defaultMax
}

// Keep the command's internal response and request names for the REPL and existing
// tests while using the gateway's canonical OpenAI wire shape.
type chatCompletionResponse = gateway.ChatResponse
type chatCompletionRequest = gateway.ChatRequest
type chatCompletionMessage = agent.Message

func (s *turnkeyServer) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	switch s.admitChatRequest() {
	case admissionGranted:
		// admitted
	case admissionAtCapacity:
		writeTurnkeyBackpressure(w, "server_at_capacity", s.capacity().MaxSessions)
		return
	default:
		http.Error(w, "server stopping", http.StatusServiceUnavailable)
		return
	}
	defer s.endChatRequest()

	decoded, herr := decodeTurnkeyChatRequest(r.Body, s.plan.Tier.ModelID)
	if herr != nil {
		herr.write(w)
		return
	}
	req, modelID := decoded.Req, decoded.ModelID
	if req.Stream && !s.mock {
		if sp, ok := s.planner.(agent.StreamingPlanner); ok && sp.StreamingSupported() {
			s.handleChatCompletionsStream(w, r, req, modelID, sp)
			return
		}
	}

	promptTokens := 0
	compTokens := 0
	totalTokens := 0
	finishReason := "stop"
	answer := agent.Message{Role: agent.RoleAssistant}
	var usage agent.Usage
	var nativeReceipt *fakmodel.NativeInferenceReceipt
	var adjudications []gateway.ToolAdjudication

	if !s.mock && s.planner != nil {
		sampleOpts := turnkeyChatSampleOpts(req, s.plan.ContextBudgetTokens)
		if req.Fak != nil {
			sampleOpts = append(sampleOpts, agent.WithNativeInferenceReceipt(req.Fak.NativeInferenceReceipt))
		}
		comp, err := s.planner.Complete(turnkeyRequestContext(r.Context()), req.Messages, req.Tools, sampleOpts...)
		if err != nil {
			s.writeInferenceError(w, err)
			return
		}
		if comp.ToolCallsDropped && len(comp.Message.ToolCalls) == 0 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadGateway)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{
					"message": "upstream tool-call format not recognized; refusing to skip adjudication",
					"type":    "server_error",
					"code":    "tool_call_conformance",
				},
			})
			return
		}
		answer = comp.Message
		if answer.Role == "" {
			answer.Role = agent.RoleAssistant
		}
		promptTokens = comp.Usage.PromptTokens
		compTokens = comp.Usage.CompletionTokens
		totalTokens = comp.Usage.TotalTokens
		usage = comp.Usage
		nativeReceipt = comp.NativeInference
		if comp.FinishReason != "" {
			finishReason = comp.FinishReason
		}
		if len(answer.ToolCalls) > 0 {
			adjudicator, err := s.toolAdjudicator()
			if err != nil {
				writeTurnkeyAdjudicationUnavailable(w)
				return
			}
			finishReason, adjudications = adjudicator.AdjudicateAssistantTurn(r.Context(), &answer, req.Tools, finishReason, turnkeyRequestTrace(r))
		}
		if len(answer.ToolCalls) > 0 {
			finishReason = "tool_calls"
		} else if compTokens == 0 && answer.Content != "" {
			compTokens = len(strings.Fields(answer.Content))
			if compTokens == 0 {
				compTokens = 1
			}
			totalTokens = promptTokens + compTokens
		}
	} else {
		lastUserContent := ""
		for _, m := range req.Messages {
			words := len(strings.Fields(m.Content))
			promptTokens += words + 4
			if m.Role == "user" {
				lastUserContent = m.Content
			}
		}
		if promptTokens == 0 {
			promptTokens = 8
		}

		chatWord := metalStampChatWord(s.metalDecision.live)
		if lastUserContent != "" {
			answer.Content = fmt.Sprintf("Turnkey %s completion locally (%s). Probed system RAM with %.1f%% headroom. Processed: %s",
				s.plan.Tier.Name, chatWord, s.plan.HeadroomRatio*100, lastUserContent)
		} else {
			answer.Content = fmt.Sprintf("Turnkey %s completion locally via %s. Ready to assist.", s.plan.Tier.Name, chatWord)
		}

		compTokens = len(strings.Fields(answer.Content))
		if compTokens == 0 {
			compTokens = 12
		}
		totalTokens = promptTokens + compTokens
	}
	usage.PromptTokens = promptTokens
	usage.CompletionTokens = compTokens
	usage.TotalTokens = totalTokens

	atomic.AddInt64(&s.requestCount, 1)
	atomic.AddInt64(&s.totalTokens, int64(compTokens))

	created := time.Now().Unix()
	cmplID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())

	if req.Stream {
		writeTurnkeyBufferedChatSSE(w, cmplID, created, modelID, answer, finishReason, usage, adjudications)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	resp := gateway.ChatResponse{
		ID:      cmplID,
		Object:  "chat.completion",
		Created: created,
		Model:   modelID,
		Choices: []gateway.ChatChoice{
			{
				Index:        0,
				Message:      answer,
				FinishReason: finishReason,
			},
		},
		Usage: usage,
	}
	if len(adjudications) > 0 {
		resp.Fak = &gateway.FakExt{Adjudications: adjudications}
	}
	if req.Fak != nil && req.Fak.NativeInferenceReceipt {
		if resp.Fak == nil {
			resp.Fak = &gateway.FakExt{}
		}
		resp.Fak.NativeInferenceReceipt = nativeReceipt
	}
	_ = json.NewEncoder(w).Encode(resp)
}

// writeTurnkeyBufferedChatSSE replays an already-complete assistant turn as an
// OpenAI chat.completion.chunk stream when stream=true but token-by-token streaming
// is unavailable (mock mode or a non-streaming planner).
func writeTurnkeyBufferedChatSSE(w http.ResponseWriter, cmplID string, created int64, modelID string, answer agent.Message, finishReason string, usage agent.Usage, adjudications []gateway.ToolAdjudication) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)

	sendChunk := func(delta map[string]any, finishReason *string) {
		chunk := map[string]any{
			"id":      cmplID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   modelID,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         delta,
					"finish_reason": finishReason,
				},
			},
		}
		if finishReason != nil {
			chunk["usage"] = usage
			if len(adjudications) > 0 {
				chunk["fak"] = gateway.FakExt{Adjudications: adjudications}
			}
		}
		raw, _ := json.Marshal(chunk)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", raw)
		if flusher != nil {
			flusher.Flush()
		}
	}

	sendChunk(map[string]any{"role": "assistant"}, nil)
	if answer.ReasoningContent != "" {
		sendChunk(map[string]any{"reasoning_content": answer.ReasoningContent}, nil)
	}
	if answer.Content != "" {
		sendChunk(map[string]any{"content": answer.Content}, nil)
	}
	if len(answer.ToolCalls) > 0 {
		calls := make([]gateway.ChatDeltaToolCall, 0, len(answer.ToolCalls))
		for i, call := range answer.ToolCalls {
			calls = append(calls, gateway.ChatDeltaToolCall{Index: i, ID: call.ID, Type: call.Type, Function: call.Function})
		}
		sendChunk(map[string]any{"tool_calls": calls}, nil)
	}
	stop := finishReason
	sendChunk(map[string]any{}, &stop)
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

// armHostMemoryBudget hands the --max-rss ceiling to the in-kernel planner (#13267) so
// the host-session (Metal) seam prices every request against it BEFORE allocating, and
// declines typed instead of growing past it. The memory guard stays the backstop that
// stops a process whose RSS still breaches the ceiling. A zero limit, or a planner
// without the seam, leaves the historical unbounded path untouched.
func (s *turnkeyServer) armHostMemoryBudget(limit uint64) {
	if s == nil || limit == 0 {
		return
	}
	armer, ok := s.planner.(interface {
		SetHostMemoryBudget(ceiling int64, used func() (int64, bool))
	})
	if !ok {
		return
	}
	ceiling := int64(math.MaxInt64)
	if limit < uint64(math.MaxInt64) {
		ceiling = int64(limit)
	}
	armer.SetHostMemoryBudget(ceiling, func() (int64, bool) {
		rss := platformCurrentRSS()
		if rss == 0 || rss > uint64(math.MaxInt64) {
			return 0, false
		}
		return int64(rss), true
	})
}

// turnkeyREPLClient builds the HTTP client the interactive REPL uses for its
// buffered native chat completions. It deliberately carries NO client-level
// whole-request timeout: the request is already bound to ctx (the
// signal-cancelled process context), so a valid native generation is not
// cancelled by an arbitrary wall-clock ceiling — while Ctrl-C / SIGTERM still
// terminates an in-flight request through that context. (#12926)
func turnkeyREPLClient() *http.Client {
	return &http.Client{}
}

func runTurnkeyREPL(ctx context.Context, in io.Reader, out io.Writer, baseURL string, profile macfit.TurnkeyProfile) error {
	fmt.Fprintf(out, "\nInteractive chat on %s — Type prompt, press Enter. /quit or Ctrl-D to exit.\n", profile.Tier.ModelID)
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	client := turnkeyREPLClient()
	turn := 0

	promptUser := func() { fmt.Fprint(out, "you> ") }
	promptUser()
	for sc.Scan() {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		rawInput := sc.Text()
		trimmedInput := strings.TrimSpace(rawInput)
		if trimmedInput == "" {
			promptUser()
			continue
		}
		if trimmedInput == "/exit" || trimmedInput == "/quit" {
			break
		}

		turn++
		t0 := time.Now()

		reqPayload := map[string]any{
			"model": profile.Tier.ModelID,
			"messages": []map[string]string{
				{"role": "user", "content": trimmedInput},
			},
			"stream": false,
		}
		reqBody, _ := json.Marshal(reqPayload)

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/v1/chat/completions", bytes.NewReader(reqBody))
		if err != nil {
			fmt.Fprintf(out, "fak> request error: %v\n", err)
			promptUser()
			continue
		}
		req.Header.Set("Content-Type", "application/json")

		resp, err := client.Do(req)
		if err != nil {
			fmt.Fprintf(out, "fak> connection error: %v\n", err)
			promptUser()
			continue
		}

		var compResp chatCompletionResponse
		err = json.NewDecoder(resp.Body).Decode(&compResp)
		_ = resp.Body.Close()

		if err != nil || len(compResp.Choices) == 0 {
			fmt.Fprintf(out, "fak> response parse error: %v\n", err)
			promptUser()
			continue
		}

		elapsed := time.Since(t0)
		answer := compResp.Choices[0].Message.Content
		compTokens := compResp.Usage.CompletionTokens
		if compTokens == 0 {
			compTokens = len(strings.Fields(answer))
		}
		secs := elapsed.Seconds()
		if secs <= 0 {
			secs = 0.001
		}
		toksPerSec := float64(compTokens) / secs

		fmt.Fprintf(out, "fak> %s\n", strings.TrimSpace(answer))
		fmt.Fprintf(out, "     [telemetry: %.1f tok/s | %d tokens | %s | context: %d/%d]\n",
			toksPerSec, compTokens, elapsed.Round(time.Millisecond), compResp.Usage.TotalTokens, profile.ContextBudgetTokens)
		promptUser()
	}
	return nil
}
