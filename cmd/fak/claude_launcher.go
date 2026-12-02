package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/childprocess"
	"github.com/anthony-chaudhary/fak/internal/claudeprofile"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/procguard"
	"github.com/anthony-chaudhary/fak/internal/projectassets"
)

// claudeLaunchOptions contains configuration for launching raw Claude Code against fak serve.
type claudeLaunchOptions struct {
	guard           bool
	dryRun          bool
	printEnv        bool
	probePrompt     string
	serverURL       string
	model           string
	apiKey          string
	apiKeyEnv       string
	apiTimeoutMS    int
	claudeConfigDir string
	command         string
	// skipPermissions is set only by a resolved bypass profile (see
	// claudeprofile.ForLaunch); no launcher default sets it.
	skipPermissions bool
	// permArgs is the resolved profile's flags (mode, settings JSON), minus the
	// bypass pair when skipPermissions already carries the bypass.
	permArgs []string
	quiet    bool
	noProbe  bool
	// frontDoor records that this launch rides the live-router loopback front
	// door: the upstream credential is the per-launch front-door bearer (already
	// resolved into apiKey/env), so the guard wrapper must forward that bearer
	// instead of defaulting to the Claude subscription OAuth token.
	frontDoor   bool
	passthrough []string
}

type claudeStatusReport struct {
	OK      bool   `json:"ok"`
	Model   string `json:"model"`
	Backend string `json:"engine"`
}

var (
	claudeLaunchRun     = execClaudeLaunchChild
	claudeStatusFetcher = fetchClaudeServerStatus
	// claudePermissionGetenv and claudePermissionManagedPaths are the host seams
	// ForLaunch reads through; tests replace them so the operator's real
	// ~/.claude and managed settings are never read.
	claudePermissionGetenv       = os.Getenv
	claudePermissionManagedPaths []string
)

func cmdClaude(argv []string) {
	os.Exit(runClaude(os.Stdout, os.Stderr, argv))
}

// defaultClaudeAddr resolves the fak serve gateway when neither --gateway-url nor
// --base-url is given. FAK_MAC_GATEWAY wins: it is the fak-specific variable a
// person sets on purpose. ANTHROPIC_BASE_URL comes next, and only when it names a
// non-Anthropic host (a custom fak serve gateway). The Claude desktop app and Claude
// Code export ANTHROPIC_BASE_URL=https://api.anthropic.com into every child shell,
// so trusting that value would point a local launch (local model id, dogfood key)
// at the real Anthropic API. Otherwise the local default applies.
func defaultClaudeAddr() string {
	if v := strings.TrimSpace(os.Getenv("FAK_MAC_GATEWAY")); v != "" {
		return projectassets.NormalizeClaudeBaseURL(v)
	}
	if v := strings.TrimSpace(os.Getenv("ANTHROPIC_BASE_URL")); v != "" && !claudeIsOfficialAnthropicURL(v) {
		return projectassets.NormalizeClaudeBaseURL(v)
	}
	return projectassets.DefaultClaudeBaseURL
}

// claudeIsOfficialAnthropicURL reports whether raw names Anthropic's own API (any
// scheme, case, trailing slash or path; a bare host counts too), which can never
// be a fak serve gateway.
func claudeIsOfficialAnthropicURL(raw string) bool {
	return nodeIsAnthropicUpstream(raw) || nodeIsAnthropicUpstream(projectassets.NormalizeClaudeBaseURL(raw))
}

// defaultClaudeModel is the fallback model when no --model is given and the
// /healthz probe names no served model. An inherited ANTHROPIC_MODEL is kept on
// purpose: the Claude desktop app does not export it (only ANTHROPIC_BASE_URL),
// and a live launch prefers the model fak serve reports over this fallback.
func defaultClaudeModel() string {
	if v := strings.TrimSpace(os.Getenv("ANTHROPIC_MODEL")); v != "" {
		return v
	}
	if v := strings.TrimSpace(os.Getenv("FAK_MAC_MODEL")); v != "" {
		return v
	}
	return projectassets.DefaultClaudeModelID
}

func defaultClaudeAPIKey(keyEnv string) string {
	if keyEnv != "" {
		if v := strings.TrimSpace(os.Getenv(keyEnv)); v != "" {
			return v
		}
	}
	if v := strings.TrimSpace(os.Getenv("FAK_GATEWAY_KEY")); v != "" {
		return v
	}
	if v := strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY")); v != "" {
		return v
	}
	return projectassets.DefaultClaudeAPIKey
}

func runClaude(stdout, stderr io.Writer, argv []string) int {
	if len(argv) > 0 && argv[0] == "config" {
		return runClaudeConfig(stdout, stderr, argv[1:])
	}

	fs := flag.NewFlagSet("claude", flag.ContinueOnError)
	fs.SetOutput(stderr)
	verbFlagUsage(fs, "claude")

	guard := fs.Bool("guard", false, "launch Claude Code through fak guard for this session")
	dryRun := fs.Bool("dry-run", false, "print the Claude Code command and environment and exit without launching")
	printEnv := fs.Bool("print-env", false, "print shell export statements for Claude Code environment and exit")
	probePrompt := fs.String("probe", "", "run a single headless probe turn with this prompt and exit with JSON output")
	promptFlag := fs.String("prompt", "", "alias for probe prompt (or pass -p)")
	fs.StringVar(promptFlag, "p", "", "alias for probe prompt")
	serverURL := fs.String("gateway-url", defaultClaudeAddr(), "fak serve backend address URL")
	baseURL := fs.String("base-url", "", "alias for --gateway-url")
	model := fs.String("model", "", "model identifier (default: auto-detected from fak serve, or qwen38:27b-q4 on Mac)")
	apiKeyEnv := fs.String("api-key-env", "", "env var holding the server bearer/API key")
	apiKey := fs.String("api-key", "", "explicit API key string (default: fak-local-dogfood or $FAK_GATEWAY_KEY)")
	apiTimeoutMS := fs.Int("api-timeout-ms", 1800000, "Claude Code API timeout in milliseconds (default: 1800000 = 30m)")
	claudeConfigDir := fs.String("claude-config-dir", "", "isolated CLAUDE_CONFIG_DIR for this session")
	command := fs.String("command", "claude", "Claude Code executable name or path")
	skipPermissions := fs.Bool("skip-permissions", false, "opt in to bypassing Claude Code permission prompts for this launch (logged as the bypass reason)")
	dangerouslySkipPermissions := fs.Bool("dangerously-skip-permissions", false, "alias for --skip-permissions: opt in to bypassing Claude Code permission prompts (logged)")
	quiet := fs.Bool("quiet", false, "suppress launcher status messages")
	noProbe := fs.Bool("no-probe", false, "skip preflight health probe of fak serve backend")
	noRouter := fs.Bool("no-router", false, "do not prefer the live fak router; use the direct --gateway-url/--base-url/default backend")

	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: fak claude [launcher flags] [-- <claude args...>]")
		fmt.Fprintln(stderr, "       fak claude config [--write] [--addr ADDR] [--model MODEL]")
		fmt.Fprintln(stderr, "")
		fmt.Fprintln(stderr, "First-class support for Claude Code as harness. By default the launcher")
		fmt.Fprintln(stderr, "points Claude Code at a local fak serve gateway (--gateway-url, default")
		fmt.Fprintln(stderr, "http://127.0.0.1:8080); start one first with `fak serve`. A fak router is an")
		fmt.Fprintln(stderr, "optional, separately distributed component: when no backend is named and one")
		fmt.Fprintln(stderr, "answers on FAK_ROUTER_URL (else http://127.0.0.1:18101), the launcher fronts")
		fmt.Fprintln(stderr, "it instead. With no router it silently keeps the fak serve default.")
		fmt.Fprintln(stderr, "Pass --no-router to skip the router probe.")
		fmt.Fprintln(stderr, "")
		fmt.Fprintln(stderr, "examples:")
		fmt.Fprintln(stderr, "  fak claude                                    # local fak serve (or a live router)")
		fmt.Fprintln(stderr, "  fak claude --no-router                        # direct local backend only")
		fmt.Fprintln(stderr, "  fak claude --dry-run                          # preview environment and command")
		fmt.Fprintln(stderr, "  fak claude --print-env                        # print shell export lines")
		fmt.Fprintln(stderr, "  fak claude --probe \"Reply with: pong\"         # headless JSON probe turn")
		fmt.Fprintln(stderr, "  fak claude config --write                     # write .claude/settings.json")
		fmt.Fprintln(stderr, "")
		fs.PrintDefaults()
	}

	if !parseFlags(fs, argv) {
		return 2
	}

	// Passthrough permission flags are explicit operator input: they are lifted out of
	// the child argv here and resolved by the profile below, so each is logged once.
	childArgs, passPerms, passErr := claudeprofile.StripPassthrough(fs.Args())
	if passErr != nil {
		fmt.Fprintf(stderr, "fak claude: %v\n", passErr)
		return 2
	}
	explicitBypass := passPerms.BypassFlag()
	if flagSet(fs, "dangerously-skip-permissions") && *dangerouslySkipPermissions {
		explicitBypass = "--dangerously-skip-permissions"
	} else if flagSet(fs, "skip-permissions") && *skipPermissions {
		explicitBypass = "--skip-permissions"
	}
	var profile claudeprofile.Plan
	if !*printEnv {
		cwd, _ := os.Getwd()
		var profErr error
		profile, profErr = claudeprofile.ForLaunch(claudeprofile.LaunchOptions{
			Launcher:           "fak claude",
			ProjectDir:         cwd,
			ChildUserDir:       pathutil.ExpandTilde(*claudeConfigDir),
			ExplicitBypassFlag: explicitBypass,
			ExplicitMode:       passPerms.Mode,
			ManagedPaths:       claudePermissionManagedPaths,
			Getenv:             claudePermissionGetenv,
			Stderr:             stderr,
		})
		if profErr != nil {
			fmt.Fprintf(stderr, "fak claude: refusing to launch: %v\n", profErr)
			return 2
		}
	}

	effectiveServer := *serverURL
	if *baseURL != "" {
		effectiveServer = *baseURL
	}
	effectiveServer = projectassets.NormalizeClaudeBaseURL(effectiveServer)

	effectivePrompt := *probePrompt
	if effectivePrompt == "" && *promptFlag != "" {
		effectivePrompt = *promptFlag
	}

	effectiveKey := *apiKey
	if effectiveKey == "" {
		effectiveKey = defaultClaudeAPIKey(*apiKeyEnv)
	}

	effectiveModel := strings.TrimSpace(*model)
	var statusInfo *claudeStatusReport
	var probeErr error

	// Live-router default. When the operator names no backend (no --gateway-url/
	// --base-url and no FAK_MAC_GATEWAY), and a fak router is live, serve Claude
	// Code through a private loopback front door to that router and use its
	// current model. This keeps the launcher on the router's model (e.g.
	// DeepSeek) instead of the stale hardcoded 8080 / qwen38:27b-q4 placeholder.
	// --no-router opts out. --guard joins the same front door: the guarded path
	// is the full-fak path (kernel adjudication under the permissive default_open
	// floor in front of the router), so it must not fall back to the dead 8080
	// default when a router is live.
	var routerFrontDoor *claudeFrontDoor
	useLiveRouter := false
	if !*noRouter && !*printEnv && !flagSet(fs, "gateway-url") && !flagSet(fs, "base-url") && !flagSet(fs, "addr") {
		if strings.TrimSpace(os.Getenv("FAK_MAC_GATEWAY")) == "" {
			routerOrigin := claudeRouterOrigin("")
			rc := &http.Client{Timeout: 2 * time.Second}
			if liveModel, live := claudeRouterLive(routerOrigin, 2*time.Second); live {
				useLiveRouter = true
				// The front door admits only its per-launch bearer; an operator
				// who named --api-key-env expects that env to be the upstream
				// credential, so say plainly that the front door shadows it.
				if strings.TrimSpace(*apiKeyEnv) != "" && !*quiet {
					fmt.Fprintf(stderr, "fak claude: --api-key-env %s is shadowed on the live-router front door; the per-launch front-door bearer is the upstream credential\n", *apiKeyEnv)
				}
				// Prefer the router's default-backend model over the first
				// advertised id when nothing pins the model. An explicit
				// --model or FAK_ROUTER_MODEL still wins: the preference runs
				// only while effectiveModel is "" and no router-model pin is
				// set (the pin is honored inside claudeRouterModel below).
				if effectiveModel == "" && strings.TrimSpace(os.Getenv("FAK_ROUTER_MODEL")) == "" {
					if m := claudeRouterPreferredModelFn(routerOrigin); m != "" {
						effectiveModel = m
					}
				}
				if effectiveModel == "" {
					effectiveModel = claudeRouterModel(rc, routerOrigin)
				}
				if effectiveModel == "" {
					effectiveModel = liveModel
				}
				if effectiveModel == "" {
					effectiveModel = defaultClaudeModel()
				}
				if !*dryRun {
					fakBin, binErr := claudeFakBinary()
					if binErr != nil {
						fmt.Fprintf(stderr, "fak claude: %v\n", binErr)
						return 1
					}
					fd, err := startClaudeFrontDoor(context.Background(), fakBin, routerOrigin, effectiveModel, stderr)
					if err != nil {
						fmt.Fprintf(stderr, "fak claude: live-router front door failed: %v\n", err)
						return 1
					}
					routerFrontDoor = fd
					defer routerFrontDoor.Stop()
					effectiveServer = fd.origin
					effectiveKey = fd.token
				} else {
					// dry-run: preview the loopback origin without binding.
					effectiveServer = "http://127.0.0.1:<free>"
					effectiveKey = "<per-launch front-door bearer>"
				}
			}
		}
	}

	if !useLiveRouter && !*noProbe && !*printEnv {
		statusInfo, probeErr = claudeStatusFetcher(effectiveServer, 2*time.Second)
	}

	// Auto-detect served model if caller did not supply one explicitly
	if effectiveModel == "" {
		if statusInfo != nil && strings.TrimSpace(statusInfo.Model) != "" {
			effectiveModel = statusInfo.Model
		} else {
			effectiveModel = defaultClaudeModel()
		}
	}

	launch := claudeLaunchOptions{
		guard:           *guard,
		dryRun:          *dryRun,
		printEnv:        *printEnv,
		probePrompt:     effectivePrompt,
		serverURL:       effectiveServer,
		model:           effectiveModel,
		apiKey:          effectiveKey,
		apiKeyEnv:       *apiKeyEnv,
		apiTimeoutMS:    *apiTimeoutMS,
		claudeConfigDir: pathutil.ExpandTilde(*claudeConfigDir),
		command:         *command,
		skipPermissions: profile.Bypass(),
		permArgs:        claudePermissionArgs(profile),
		quiet:           *quiet,
		noProbe:         *noProbe,
		frontDoor:       useLiveRouter,
		passthrough:     childArgs,
	}

	if launch.printEnv {
		printClaudeShellEnv(stdout, launch)
		return 0
	}

	argvOut := buildClaudeLaunchArgv(launch)
	envMap := buildClaudeLaunchEnvMap(launch)
	// Launch-scoped session id via Claude Code's ANTHROPIC_CUSTOM_HEADERS so fak serve can
	// attribute this launch's subagent prefix reuse (launch_session.go).
	if id := newLaunchSessionID("claude"); id != "" {
		envMap["ANTHROPIC_CUSTOM_HEADERS"] = claudeCustomHeadersWithSession(os.Getenv("ANTHROPIC_CUSTOM_HEADERS"), id)
	}
	envList := mergeEnv(os.Environ(), envMap)
	if launch.guard {
		argvOut = buildClaudeGuardLaunchArgv(tuiExecutable(), launch, argvOut)
	}

	if launch.dryRun {
		fmt.Fprintln(stderr, "fak claude: dry-run - not launching")
		fmt.Fprintf(stderr, "  gateway     = %s\n", launch.serverURL)
		fmt.Fprintf(stderr, "  model       = %s\n", launch.model)
		if launch.guard {
			fmt.Fprintf(stderr, "  harness     = claude (fak guard enabled)\n")
		} else {
			fmt.Fprintf(stderr, "  harness     = claude (direct; pass --guard for kernel adjudication)\n")
		}
		if useLiveRouter {
			fmt.Fprintf(stderr, "  backend     = live fak router via loopback front door (/v1/messages -> %s)\n", claudeRouterOrigin(""))
		} else {
			fmt.Fprintf(stderr, "  backend     = fak serve on Mac (/v1/messages)\n")
		}
		fmt.Fprintln(stderr, "  environment =")
		for _, k := range []string{
			"ANTHROPIC_BASE_URL",
			"ANTHROPIC_API_KEY",
			"ANTHROPIC_MODEL",
			"ANTHROPIC_DEFAULT_OPUS_MODEL",
			"ANTHROPIC_DEFAULT_SONNET_MODEL",
			"ANTHROPIC_DEFAULT_HAIKU_MODEL",
			"ANTHROPIC_SMALL_FAST_MODEL",
			"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
			"API_TIMEOUT_MS",
		} {
			if v, ok := envMap[k]; ok {
				fmt.Fprintf(stderr, "    %s=%s\n", k, v)
			}
		}
		if launch.claudeConfigDir != "" {
			fmt.Fprintf(stderr, "    CLAUDE_CONFIG_DIR=%s\n", launch.claudeConfigDir)
		}
		fmt.Fprintf(stderr, "  command     = %s\n", strings.Join(argvOut, " "))
		fmt.Fprintln(stdout, strings.Join(argvOut, " "))
		return 0
	}

	// In live mode, verify that the backend is reachable
	if !launch.noProbe && probeErr != nil {
		fmt.Fprintf(stderr, "fak claude: fak serve backend is unreachable at %s: %v\n", launch.serverURL, probeErr)
		printClaudeUnreachableNextStep(stderr, launch.serverURL, runtime.GOOS)
		return 1
	}

	if !launch.quiet {
		srvLabel := "fak serve"
		if statusInfo != nil && statusInfo.Backend != "" {
			srvLabel = fmt.Sprintf("fak serve (%s)", statusInfo.Backend)
		}
		fmt.Fprintf(stderr, "fak claude: connected to %s at %s (model: %s)\n", srvLabel, launch.serverURL, launch.model)
		if launch.guard {
			fmt.Fprintln(stderr, "fak claude: launching Claude Code through fak guard ...")
		} else {
			fmt.Fprintln(stderr, "fak claude: launching Claude Code directly (without guard) ...")
		}
	}

	started := time.Now()
	code := claudeLaunchRun(stdout, stderr, argvOut, envList)
	if code == 0 && !launch.quiet {
		fmt.Fprintf(stderr, "fak claude: Claude Code session ended successfully (%s)\n", time.Since(started).Round(time.Millisecond))
	}
	return code
}

func buildClaudeGuardLaunchArgv(fakBin string, o claudeLaunchOptions, child []string) []string {
	argv := []string{fakBin, "guard", "--provider", "anthropic"}
	if o.serverURL != "" {
		argv = append(argv, "--base-url", o.serverURL)
	}
	if o.model != "" {
		argv = append(argv, "--model", o.model)
	}
	switch {
	case o.frontDoor:
		// The loopback front door admits only its per-launch bearer, which the
		// launcher already resolved into ANTHROPIC_API_KEY. Name that env var so
		// the guard's gateway forwards it upstream; guard's anthropic default
		// (subscription OAuth) would be rejected by the front door.
		argv = append(argv, "--api-key-env", "ANTHROPIC_API_KEY")
	case o.apiKeyEnv != "":
		argv = append(argv, "--api-key-env", o.apiKeyEnv)
	}
	if o.probePrompt != "" {
		argv = append(argv, "--probe")
	}
	argv = append(argv, "--")
	return append(argv, child...)
}

func fetchClaudeServerStatus(serverURL string, timeout time.Duration) (*claudeStatusReport, error) {
	healthURL := strings.TrimRight(serverURL, "/") + "/healthz"
	client := &http.Client{Timeout: timeout}
	resp, err := client.Get(healthURL)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP status %d", resp.StatusCode)
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	var info claudeStatusReport
	if err := json.Unmarshal(body, &info); err != nil {
		return &claudeStatusReport{OK: true}, nil
	}
	return &info, nil
}

func buildClaudeLaunchArgv(o claudeLaunchOptions) []string {
	command := o.command
	if command == "" {
		command = "claude"
	}
	argv := []string{command}

	if o.probePrompt != "" {
		argv = append(argv, "-p", o.probePrompt, "--output-format", "json")
		if !hasArg(o.passthrough, "--safe-mode") {
			argv = append(argv, "--safe-mode")
		}
		if !hasArg(o.passthrough, "--no-session-persistence") {
			argv = append(argv, "--no-session-persistence")
		}
	}

	if o.skipPermissions {
		argv = append(argv, "--dangerously-skip-permissions")
	}
	argv = append(argv, o.permArgs...)

	argv = append(argv, o.passthrough...)
	return argv
}

// claudePermissionArgs is the profile's flags for the child. A bypass plan drops its
// --permission-mode pair because --dangerously-skip-permissions already carries the
// bypass; the settings JSON (carried deny/ask) still applies.
func claudePermissionArgs(pl claudeprofile.Plan) []string {
	args := pl.CLIArgs()
	if !pl.Bypass() {
		return args
	}
	out := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		if args[i] == "--permission-mode" && i+1 < len(args) && args[i+1] == claudeprofile.ModeBypass {
			i++
			continue
		}
		out = append(out, args[i])
	}
	return out
}

func buildClaudeLaunchEnvMap(o claudeLaunchOptions) map[string]string {
	envMap := projectassets.ClaudeEnvMap(o.serverURL, o.model, o.apiKey)
	if o.apiTimeoutMS > 0 {
		envMap["API_TIMEOUT_MS"] = strconv.Itoa(o.apiTimeoutMS)
	}
	if o.claudeConfigDir != "" {
		envMap["CLAUDE_CONFIG_DIR"] = o.claudeConfigDir
	}
	return envMap
}

func mergeEnv(existing []string, overrides map[string]string) []string {
	seen := make(map[string]bool, len(overrides))
	var result []string

	for _, entry := range existing {
		parts := strings.SplitN(entry, "=", 2)
		key := parts[0]
		if val, override := overrides[key]; override {
			result = append(result, fmt.Sprintf("%s=%s", key, val))
			seen[key] = true
		} else {
			result = append(result, entry)
		}
	}

	for k, v := range overrides {
		if !seen[k] {
			result = append(result, fmt.Sprintf("%s=%s", k, v))
		}
	}
	return result
}

func printClaudeShellEnv(w io.Writer, o claudeLaunchOptions) {
	envMap := buildClaudeLaunchEnvMap(o)
	fmt.Fprintln(w, "# Environment configuration for Claude Code with fak serve backend on Mac")
	for _, k := range []string{
		"ANTHROPIC_BASE_URL",
		"ANTHROPIC_API_KEY",
		"ANTHROPIC_MODEL",
		"ANTHROPIC_DEFAULT_OPUS_MODEL",
		"ANTHROPIC_DEFAULT_SONNET_MODEL",
		"ANTHROPIC_DEFAULT_HAIKU_MODEL",
		"ANTHROPIC_SMALL_FAST_MODEL",
		"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
		"API_TIMEOUT_MS",
	} {
		if v, ok := envMap[k]; ok {
			fmt.Fprintf(w, "export %s=%q\n", k, v)
		}
	}
	if o.claudeConfigDir != "" {
		fmt.Fprintf(w, "export CLAUDE_CONFIG_DIR=%q\n", o.claudeConfigDir)
	}
}

func execClaudeLaunchChild(stdout, stderr io.Writer, argv, env []string) int {
	ctx, stop := signal.NotifyContext(context.Background(), terminatingSignals()...)
	defer stop()
	if len(argv) == 0 {
		fmt.Fprintln(stderr, "fak claude: empty command")
		return 2
	}
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	cmd.Env = env
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, stdout, stderr
	cmd.WaitDelay = 5 * time.Second
	cmd.Cancel = func() error {
		if cmd.Process != nil && cmd.Process.Pid > 0 {
			procguard.KillPID(cmd.Process.Pid)
		}
		return nil
	}
	if err := cmd.Run(); err != nil {
		code := childprocess.ExitCode(err, 1)
		if code == 1 {
			fmt.Fprintf(stderr, "fak claude: %v\n", err)
		}
		return code
	}
	return 0
}

func runClaudeConfig(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("claude config", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("addr", projectassets.DefaultClaudeBaseURL, "fak serve gateway address")
	model := fs.String("model", projectassets.DefaultClaudeModelID, "served model ID")
	key := fs.String("key", projectassets.DefaultClaudeAPIKey, "API key for Claude Code")
	write := fs.Bool("write", false, "write or update .claude/settings.json in the current workspace")
	dir := fs.String("dir", ".", "workspace directory containing .claude/settings.json")

	if !parseFlags(fs, argv) {
		return 2
	}

	*dir = pathutil.ExpandTilde(*dir)

	baseURL := projectassets.NormalizeClaudeBaseURL(*addr)
	modelID := projectassets.NormalizeClaudeModelID(*model)
	apiKey := projectassets.NormalizeClaudeAPIKey(*key)

	if *write {
		modified, err := projectassets.EnsureClaudeSettingsConfig(*dir, baseURL, modelID, apiKey)
		if err != nil {
			fmt.Fprintf(stderr, "fak claude config: %v\n", err)
			return 1
		}
		targetPath := filepath.Join(*dir, ".claude", "settings.json")
		if modified {
			fmt.Fprintf(stdout, "fak claude config: updated %s with fak serve backend (baseURL: %s, model: %s)\n", targetPath, baseURL, modelID)
		} else {
			fmt.Fprintf(stdout, "fak claude config: %s already configured with fak serve backend\n", targetPath)
		}
		return 0
	}

	out, err := projectassets.GenerateClaudeSettings(baseURL, modelID, apiKey)
	if err != nil {
		fmt.Fprintf(stderr, "fak claude config: %v\n", err)
		return 1
	}
	fmt.Fprintln(stdout, string(out))
	return 0
}

// printClaudeUnreachableNextStep names the public way to bring up a backend for
// a loopback gateway that did not answer. `fak up` is not offered because its
// turnkey server has no Anthropic /v1/messages route; `fak serve` does.
func printClaudeUnreachableNextStep(w io.Writer, serverURL, goos string) {
	if !strings.Contains(serverURL, "127.0.0.1") && !strings.Contains(serverURL, "localhost") {
		return
	}
	addr := strings.TrimSuffix(strings.TrimPrefix(strings.TrimPrefix(serverURL, "http://"), "https://"), "/")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Start a local fak serve gateway, then rerun fak claude:")
	if goos == "darwin" {
		fmt.Fprintf(w, "    fak serve --addr %s --gguf qwen38:27b-q4            # Mac Metal GPU backend\n", addr)
	}
	fmt.Fprintf(w, "    fak serve --addr %s --base-url <upstream>/v1 --model <id>\n", addr)
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Or point to an existing gateway:")
	fmt.Fprintln(w, "    fak claude --gateway-url http://<host>:8080")
}
