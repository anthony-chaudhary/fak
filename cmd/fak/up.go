package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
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
			"task", "agent", "code-tools", "sys-tools", "max-turns", "out",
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
		"task":             "--task <prompt>             run a single mediated agent task in-process via InKernelPlanner without opening a network listener",
		"agent":            "--agent                     open interactive in-process mediated agent mode without opening a network listener",
		"code-tools":       "--code-tools                enable mediated workspace coding tools in agent mode (default: true)",
		"sys-tools":        "--sys-tools                 enable mediated system inspection tools in agent mode (default: true)",
		"max-turns":        "--max-turns <n>             maximum agent turns per task in agent mode (default: 12)",
		"out":              "--out <path>                output receipt JSON path for --task (default: agent-report.json)",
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
		"  " + synopsis["task"],
		"  " + synopsis["agent"],
		"  " + synopsis["code-tools"],
		"  " + synopsis["sys-tools"],
		"  " + synopsis["max-turns"],
		"  " + synopsis["out"],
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
