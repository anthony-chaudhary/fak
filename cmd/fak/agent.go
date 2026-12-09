package main

import (
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/dropin"
	"github.com/anthony-chaudhary/fak/internal/journal"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
	"github.com/anthony-chaudhary/fak/internal/systools"
	"github.com/anthony-chaudhary/fak/internal/toolbound"
	"github.com/anthony-chaudhary/fak/pkg/fakclient"
	"github.com/anthony-chaudhary/fak/pkg/gatewayauth"
)

type agentFlags struct {
	task                  *string
	outputStyle           *string
	consoleConfig         *string
	workProfile           *string
	reasoningProfile      *string
	effort                *string
	thinkingBudget        *int
	provider              *string
	baseURL               *string
	model                 *string
	apiKeyEnv             *string
	anthropicAuth         *string
	native                *bool
	raw                   *bool
	mode                  *string
	stream                *string
	maxTurns              *int
	gracefulDrain         *bool
	out                   *string
	logOut                *string
	policyPath            *string
	codeTools             *bool
	codeWorkspace         *string
	allowBashCommands     exactBashCommandList
	ctxTargets            ctxTargetList
	bashPolicy            string
	bashCommandTimeout    *time.Duration
	bashCommandTimeoutSet bool
	sysTools              *bool
	mcpTools              *bool
	procTools             *bool
	toolOutputBound       *bool
	toolOutputMaxBytes    *int
	toolOutputMaxLines    *int
	progressiveTools      *bool
	subagents             *bool
	swarm                 *bool
	swarmDir              *string
	swarmID               *string
	routeManifest         *string
	routeAccounts         *string
	keepAwake             *string
	skills                *bool
	skillsDir             *string
	workflow              *string
	workflowStep          *bool
	workflowCheckpointDir *string
	memory                *bool
	memoryStore           *string
	posture               *string
	mcpConfig             *string
	session               *string
	resume                *string
	sessionDir            *string
}

func newAgentFlagSet() (*flag.FlagSet, *agentFlags) {
	fs := flag.NewFlagSet("agent", flag.ExitOnError)
	verbFlagUsage(fs, "agent")
	af := &agentFlags{}
	af.task = fs.String("task", "", "task for a one-shot run; omit one-shot selectors to start the interactive governed agent")
	af.outputStyle = fs.String("output-style", agentDefaultOutputStyle, "response shape: full|native:{low|medium|high}|caveman:{low|medium|high}; defaults to caveman:medium, full disables it (see `fak agent profiles`)")
	af.consoleConfig = fs.String("console-config", defaultTUIConsoleFile(), "persisted operator preferences (default: FAK_CONSOLE_FILE, else ~/.fak/console.json)")
	af.workProfile = fs.String("work-profile", agentDefaultWorkProfile, "implementation policy: ponytail:{low|medium|high}|standard; defaults to ponytail:medium, standard disables it (see `fak agent profiles`)")
	af.reasoningProfile = fs.String("reasoning-profile", agent.ReasoningProfileDefault, "named reasoning profile: default|baseline|deep-reason (default: default)")
	af.effort = fs.String("effort", "", "reasoning and subagent effort: none|low|fast|medium|med|standard|balanced|adaptive|high|rigor|ultra|ultracode (default: balanced/medium with subagents active)")
	af.thinkingBudget = fs.Int("thinking-budget", -1, "explicit thinking token budget ceiling (>=0 overrides --effort; 0 disables thinking)")
	af.provider = fs.String("provider", "openai", "provider transcript wire: openai, openai-responses, astra, anthropic, gemini, or xai")
	af.baseURL = fs.String("base-url", "", "provider base URL (OpenAI-compatible: .../v1; Gemini native: .../v1beta; Anthropic native: https://api.anthropic.com)")
	af.model = fs.String("model", "gemini-3.8-flash", "model id")
	af.apiKeyEnv = fs.String("api-key-env", "GEMINI_API_KEY", "env var holding the API key")
	af.anthropicAuth = fs.String("anthropic-auth", "auto", "(--provider anthropic) how to present the credential: auto (sniff the token shape - correct for api.anthropic.com), bearer, or x-api-key. Pass bearer for a THIRD-PARTY Anthropic-compatible endpoint whose tenant token is not an sk-ant-* key: auto would send x-api-key and the call would 401 even with a correct base URL, model, and body")
	af.native = fs.Bool("native", false, "run one kernel-mediated arm and print its final answer (basic terminal mode)")
	af.raw = fs.Bool("raw", false, "run one unmediated baseline harness arm (skipping the mediated fak kernel arm)")
	af.mode = fs.String("mode", "", "one-shot execution mode: dual (default with an explicit task), native, or raw")
	af.stream = fs.String("stream", "auto", "(--native) transport for the arm: auto streams when the planner supports it (self-healing a stream-only upstream), on forces the streaming arm, off forces the buffered arm (byte-identical to pre-stream behavior)")
	af.maxTurns = fs.Int("max-turns", 10, "max model turns per arm")
	af.gracefulDrain = fs.Bool("graceful-drain", true, "(--native) when the turn cap is reached without a final answer, run one no-tools synthesis turn; with --code-tools the finish protocol also guarantees a non-empty final answer")
	af.out = fs.String("out", defaultAgentReportPath(), "report output path (default: .fak/agent/agent-report.json under the git checkout, else ./agent-report.json)")
	af.logOut = fs.String("log", "", "optional path to write the per-call trace log")
	af.policyPath = fs.String("policy", "", "load the capability floor from a manifest (default: the built-in floor plus bounded repository code tools when enabled; see `fak policy --dump`)")
	fs.Var(&af.ctxTargets, "ctx-target", "pre-populate Turn-1 context: path[:symbol] (repeatable or comma-separated) injects a bounded symbol slice plus fv1 version into the task")
	af.codeTools = fs.Bool("code-tools", true, "arm bounded kernel Read/Write/Edit/Bash/Grep/Glob in the current repository; use --code-tools=false to disable")
	af.codeWorkspace = fs.String("code-workspace", "", "override the workspace root for default-on bounded repository code tools")
	fs.Var(&af.allowBashCommands, "allow-bash-command", "grant one byte-exact command in focused native Bash (repeatable; selects focused in auto mode)")
	fs.Func("bash-policy", "native Bash admission: auto (focused with grants, a policy manifest, or fail_closed; default_open otherwise), default_open, or focused", af.setBashPolicy)
	af.bashCommandTimeout = fs.Duration("bash-command-timeout", 2*time.Minute, "hard timeout for each bounded native Bash command (positive, maximum 10m)")
	af.sysTools = fs.Bool("sys-tools", true, "arm safe read-only system and web utility tools (get_time, fetch_web, web_search); use --sys-tools=false to disable")
	af.mcpTools = fs.Bool("mcp-tools", true, "arm native fak MCP features (fak_read, fak_tools_search, fak_adjudicate, fak_syscall); use --mcp-tools=false to disable")
	af.procTools = fs.Bool("proc-tools", true, "arm bounded process triage and reap tools (fak_proc_triage, fak_proc_reap); use --proc-tools=false to disable")
	af.toolOutputBound = fs.Bool("tool-output-bound", true, "bound oversized tool outputs at settlement with spill files; use --tool-output-bound=false to disable")
	af.toolOutputMaxBytes = fs.Int("tool-output-max-bytes", 32768, "maximum settled tool output bytes before spilling to disk")
	af.toolOutputMaxLines = fs.Int("tool-output-max-lines", 250, "maximum settled tool output lines before spilling to disk")
	af.progressiveTools = fs.Bool("progressive-tools", true, "enable progressive tool discovery and on-demand schema loading (hot core at turn 0; cold tools fault in via fak_tools_search/fak_tool_load or direct call)")
	af.subagents = fs.Bool("subagents", true, "arm kernel-mediated child subagent task tools (task_spawn, task_wait, task_status, task_cancel); enabled by default")
	af.swarm = fs.Bool("swarm", true, "arm first-class board-coordinated swarm tool (swarm) backed by native subagents; use --swarm=false to disable")
	af.swarmDir = fs.String("swarm-dir", "", "optional directory to persist swarm-state.json plus Antigravity swarm_board mirrors (board.jsonl, members.json)")
	af.swarmID = fs.String("swarm-id", "", "optional swarm identifier (defaults to session id or agent-swarm)")
	af.routeManifest = fs.String("route-manifest", "", "model-routing policy to install for the fak arm; each tool call is classified and a single-model PICK binds abi.ToolCall.Engine before kernel submit")
	af.routeAccounts = fs.String("route-accounts", "", "model-account roster used to resolve routed model ids to account-bound engine routes")
	af.keepAwake = fs.String("keep-awake", KeepAwakeOff, "prevent OS sleep during execution: off|while-active|always (default off)")
	af.skills = fs.Bool("skills", true, "enable Agent Skills discovery and dynamic faulting")
	af.skillsDir = fs.String("skills-dir", "", "optional custom directory to search for SKILL.md definitions")
	af.workflow = fs.String("workflow", "", "name of workflow to execute (e.g. fleet-wave)")
	af.workflowStep = fs.Bool("workflow-step", false, "execute a single workflow phase step instead of full workflow")
	af.workflowCheckpointDir = fs.String("workflow-checkpoint-dir", ".fak/workflows", "directory for workflow state checkpoints")
	af.memory = fs.Bool("memory", true, "discover and inject verified workspace memory notes into agent prompt; use --memory=false to disable")
	af.memoryStore = fs.String("memory-store", "", "optional custom memory store path (directory or MEMORY.md); defaults to auto-discovery")
	af.posture = fs.String("posture", "default_open", "adjudication posture: default_open|fail_closed|admit_and_log (default: default_open; env: FAK_AGENT_POSTURE or FAK_GUARD_POSTURE)")
	af.mcpConfig = fs.String("mcp-config", os.Getenv("FAK_MCP_CONFIG"), "optional path to MCP client configuration file")
	af.session = fs.String("session", "", "session ID for durable checkpointing in .fak/sessions/ (generates unique ID if 'auto' or empty with flag)")
	af.resume = fs.String("resume", "", "resume from existing session ID or checkpoint path")
	af.sessionDir = fs.String("session-dir", ".fak/sessions", "directory for session checkpoints (default: .fak/sessions)")
	return fs, af
}

// fak agent starts a governed native REPL when invoked without one-shot selectors.
// An explicit task, resume, workflow, execution mode, or report output preserves the
// one-shot harness: a real model drives a multi-turn tool-calling
// conversation through the selected native, raw, or dual A/B execution path.
func cmdAgent(argv []string) {
	runAgent(argv)
}

// agentRouterOrigin is the loopback fallback when no gateway was selected by
// environment or `fak node use`.
const agentRouterOrigin = "http://127.0.0.1:8080"

// agentRouterProbe probes the selected fak router for liveness, the served model
// id, and the origin that actually answered (the literal origin or its loopback
// family fallback, e.g. 127.0.0.1 -> localhost). It is a package var so tests
// override it with a stub instead of binding 127.0.0.1:8080 — a dev-box mock
// serve on that port must never be able to flip a test verdict.
var agentRouterProbe = probeLocalRouterOrigin

// routerOrigin resolves the explicit agent origin, then the node paired by
// `fak node use`, then the loopback fallback. A configured node remains the
// target when down; falling through to a local router would switch providers.
func routerOrigin() string {
	if o := strings.TrimSpace(os.Getenv("FAK_AGENT_ROUTER_ORIGIN")); o != "" {
		return strings.TrimRight(o, "/")
	}
	if cfg, err := nodeReadCfg(); err == nil {
		if o := strings.TrimRight(strings.TrimSpace(cfg.URL), "/"); o != "" {
			return o
		}
	}
	return agentRouterOrigin
}

// Remote LAN gateways need a bounded network allowance. Keep the existing
// 150ms probe for loopback so a missing local serve fails quickly.
func agentRouterProbeTimeout(origin string) time.Duration {
	host, _, err := nodeUpstreamHost(origin)
	if err == nil && !nodeHostIsLoopback(host) {
		return 2 * time.Second
	}
	return 150 * time.Millisecond
}

// A redirect could let the selected origin borrow a different gateway's
// liveness response or HMAC proof, then receive the saved bearer itself.
func agentRouterProbeClient(origin string) *http.Client {
	return &http.Client{
		Timeout: agentRouterProbeTimeout(origin),
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

// probeLocalRouterOrigin probes the selected fak router origin and reports the
// origin that answered, so a caller that later dials the endpoint uses the
// address family that is actually live (a WSL2 gateway can be exposed on [::1]
// only, where the 127.0.0.1 literal is refused).
func probeLocalRouterOrigin() (origin, model string, ok bool) {
	o := routerOrigin()
	client := agentRouterProbeClient(o)
	// Probe the literal and its family fallback with the single-origin probe so
	// the ORIGIN THAT ANSWERED is known — probeLocalGateway would silently retry
	// the fallback and report the literal as live, sending the eventual inference
	// call back to the unreachable address family.
	if m, ok := probeGatewayOnce(client, o); ok {
		return o, m, true
	}
	if fallback, ok := fakclient.LoopbackFallbackURL(o); ok {
		if m, ok := probeGatewayOnce(client, fallback); ok {
			return fallback, m, true
		}
	}
	return "", "", false
}

// agentEndpoint is the resolved endpoint the fak agent runs on.
type agentEndpoint struct {
	// baseURL is the effective provider base URL; "" means no endpoint was
	// resolvable (the fail-loud case).
	baseURL string
	// routerKey is populated only after the auto-connected path proves possession
	// of the candidate credential. This is not process identity: a local proxy could
	// relay the challenge to a real gateway. The credential is never logged.
	routerKey string
	// routerProbed is true when the native fak-router probe ran — the
	// no-flag path. baseURL=="" + routerProbed means the router was probed
	// and is not live, not that no endpoint question was asked.
	routerProbed bool
	// refusal is the typed reason the endpoint was refused outright (an
	// explicit empty --base-url); set means runAgent exits before any dial.
	refusal string
}

// agentEndpointResolver is the injectable seam for runAgent; tests stub it via
// agentRouterProbe, which it consults for the native-router default.
var agentEndpointResolver = resolveAgentEndpoint

// resolveAgentEndpoint resolves the endpoint `fak agent` runs on, in priority
// order: explicit --base-url, the provider env var, an explicit provider's
// default base URL, then a live probe of the selected fak router — the NATIVE
// default that mirrors `fak chat`'s auto-connect and the pi/opencode launchers:
// the agent points at the unified endpoint without flags, so provider, key,
// and model churn is absorbed behind the router instead of re-entering the
// harness. The probed served model id is adopted only when --model was not
// explicit and the id is not the mock serve's placeholder — a mock id must not
// pollute a live run's model default (the witnessed probePiBackend class).
func resolveAgentEndpoint(af *agentFlags, baseURLExplicit, providerExplicit, modelExplicit bool, stderr io.Writer) agentEndpoint {
	if stderr == nil {
		stderr = os.Stderr
	}
	if reason := explicitEmptyBaseURLRefusal(baseURLExplicit, *af.baseURL); reason != "" {
		writeExplicitEmptyBaseURLRefusal(stderr, "fak agent", reason)
		return agentEndpoint{refusal: reason}
	}
	effective := *af.baseURL
	if effective == "" {
		if env := os.Getenv(dropin.EnvVar(*af.provider, "")); env != "" {
			effective = env
			fmt.Fprintf(stderr, "fak agent: base URL from %s\n", dropin.EnvVar(*af.provider, ""))
		} else if providerExplicit {
			effective = dropin.DefaultBaseURL(*af.provider)
		}
	}
	if effective == "" && !baseURLExplicit {
		if origin, localModel, ok := agentRouterProbe(); ok {
			effective = origin + "/v1"
			if !modelExplicit && localModel != "" && localModel != "mock" {
				*af.model = localModel
			}
			routerKey := resolveRouterAPIKey("", false, true, effective)
			if !modelExplicit && (localModel == "" || localModel == "mock") {
				if served := routerModelWithKey(effective, routerKey); served != "" && served != "mock" {
					*af.model = served
				}
			}
			fmt.Fprintf(stderr, "fak agent: auto-connected to the fak router at %s (model: %s)\n", effective, *af.model)
			return agentEndpoint{baseURL: effective, routerKey: routerKey, routerProbed: true}
		}
		return agentEndpoint{routerProbed: true}
	}
	if effective != "" && !modelExplicit {
		if serverModel := detectServerModel(effective); serverModel != "" && serverModel != "mock" {
			*af.model = serverModel
			fmt.Fprintf(stderr, "fak agent: auto-detected model %q from %s\n", *af.model, effective)
		}
	}
	return agentEndpoint{baseURL: effective}
}

// agentNoEndpointGuidance writes the fail-loud guidance emitted when a bare
// `fak agent` has no model endpoint. When the native-router probe ran and the
// router was not live, the message names the probed router rather than claiming
// no base URL was given.
func agentNoEndpointGuidance(stderr io.Writer, routerProbed bool) {
	if stderr == nil {
		stderr = os.Stderr
	}
	if routerProbed {
		fmt.Fprintf(stderr, "fak agent: fak router at %s not responding; no model endpoint configured\n", routerOrigin())
	} else {
		fmt.Fprintln(stderr, "fak agent: no model endpoint configured")
	}
	fmt.Fprintln(stderr, "  pass --base-url URL --model M --api-key-env VAR (or set the provider base-url env, e.g. OPENAI_BASE_URL, or start `fak up --model 3B`)")
}

var errAgentTaskRequired = errors.New("--task is required for a one-shot run (resume may recover it from a checkpoint)")

func validateAgentOneShotTask(interactive bool, task string) error {
	if !interactive && strings.TrimSpace(task) == "" {
		return errAgentTaskRequired
	}
	return nil
}

func agentLogIsAuditJournal(logOut string) bool {
	return strings.HasSuffix(strings.ToLower(logOut), ".jsonl")
}

func validateAgentLogMode(isRaw bool, logOut string) error {
	if isRaw && logOut != "" && !agentLogIsAuditJournal(logOut) {
		return errors.New("fak agent: --raw does not support --log; use --out for its receipt")
	}
	return nil
}

func runAgent(argv []string) {
	runAgentWithPlanner(argv, nil)
}

// runAgentWithPlanner is the dependency-injected form used by package tests.
// Shipped CLI paths always call runAgent and therefore always resolve a real model.
func runAgentWithPlanner(argv []string, plannerOverride agent.Planner) {
	if handleAgentEarlySubcommands(&argv) {
		return
	}
	fs, af := newAgentFlagSet()
	_ = fs.Parse(argv)
	exp := collectAgentExplicitFlags(fs, af)
	must(validateAgentBashCommandGrants(*af.codeTools, af.allowBashCommands))
	must(validateAgentBashCommandTimeout(*af.codeTools, *af.bashCommandTimeout, af.bashCommandTimeoutSet))

	if *af.resume == "" && fs.NArg() > 0 && fs.Arg(0) == "resume" {
		if fs.NArg() < 2 || strings.HasPrefix(fs.Arg(1), "-") {
			fmt.Fprintln(os.Stderr, "fak agent resume: requires a session ID or checkpoint path")
			os.Exit(2)
		}
		*af.resume = fs.Arg(1)
	}

	resumedCP, defaultSessionDir := applyAgentResumeOrSession(af, exp)
	configureAgentPosture(af, exp.posture)
	isRaw, isNative, err := resolveAgentMode(*af.raw, *af.native, *af.mode)
	must(err)
	interactive := !exp.task && !exp.mode && !exp.raw && !exp.native &&
		!exp.workflow && !exp.resume && !exp.out && !exp.log &&
		strings.TrimSpace(*af.resume) == "" && strings.TrimSpace(*af.workflow) == ""

	if af.reasoningProfile != nil && *af.reasoningProfile != "" {
		if err := validateReasoningProfile(*af.reasoningProfile); err != nil {
			fmt.Fprintf(os.Stderr, "fak agent: %v\n", err)
			os.Exit(2)
		}
	}
	if *af.workflow != "" {
		if err := runWorkflowCLI(*af.workflow, *af.workflowStep, *af.workflowCheckpointDir); err != nil {
			os.Exit(1)
		}
		return
	}
	must(af.constrainBashPolicy(isNative || interactive))
	if err := validateAgentLogMode(isRaw, *af.logOut); err != nil {
		must(err)
	}
	if err := validateAgentOneShotTask(interactive, *af.task); err != nil {
		fmt.Fprintf(os.Stderr, "fak agent: %v\n", err)
		os.Exit(2)
	}

	keepAwakeMode, err := validateKeepAwake(*af.keepAwake)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fak agent: %v\n", err)
		os.Exit(2)
	}
	*af.keepAwake = keepAwakeMode
	if processWakeReleaser, err := acquireProcessKeepAwake(*af.keepAwake, "fak agent (always)"); err != nil {
		fmt.Fprintf(os.Stderr, "fak agent: keep-awake: %v\n", err)
	} else if processWakeReleaser != nil {
		defer processWakeReleaser.Release()
	}

	preference, restoreStyle, restoreWork := applyAgentConsoleAndWorkProfiles(af, exp)
	defer restoreStyle()
	defer restoreWork()

	if !isRaw {
		applyPolicy(*af.policyPath)
	}
	runOpts, root := buildAgentBaseRunOpts(af, exp, preference, isRaw, resumedCP)
	if *af.toolOutputBound {
		bounder := agent.ArmToolOutputBound(toolbound.Options{
			MaxBytes: *af.toolOutputMaxBytes,
			MaxLines: *af.toolOutputMaxLines,
		})
		defer func() {
			agent.DisarmToolOutputBound()
			_, _ = bounder.CleanupSpillFiles(24 * time.Hour)
		}()
	}
	catalog, cleanupTools := armAgentToolCatalog(af, root)
	defer cleanupTools()

	runOpts = appendAgentCheckpointOpts(runOpts, af, exp, resumedCP, defaultSessionDir)
	planner, effectiveBaseURL := resolveAgentPlanner(af, exp, plannerOverride, &runOpts)
	var cleanupSubagents func()
	catalog, runOpts, cleanupSubagents = configureAgentSubagents(af, planner, preference, effectiveBaseURL, isNative, interactive, catalog, runOpts)
	defer cleanupSubagents()
	if len(catalog) > 0 {
		runOpts = append(runOpts, agent.WithToolCatalog(catalog))
		if *af.progressiveTools {
			runOpts = append(runOpts, agent.WithProgressiveTools(buildAgentProgressiveSurface(catalog)))
		}
	}

	auditJournal := openAgentAuditJournal(af, &runOpts)
	if auditJournal != nil {
		defer func() {
			_ = auditJournal.Flush()
			_ = auditJournal.Close()
		}()
	}

	executeAgentMode(af, planner, isRaw, isNative, interactive, runOpts, auditJournal)
}

type agentExplicitFlags struct {
	posture, task, model, provider, baseURL, apiKey, session, sessionDir bool
	mode, raw, native, workflow, resume, out, log                        bool
	outputStyle, workProfile                                             bool
}

func handleAgentEarlySubcommands(argv *[]string) bool {
	args := *argv
	if len(args) > 0 && args[0] == "status" {
		if code := runAgentStatusCLI(os.Stdout, os.Stderr, args[1:]); code != 0 {
			os.Exit(code)
		}
		return true
	}
	if len(args) > 0 && (args[0] == "list" || args[0] == "descriptors" || args[0] == "declarative") {
		code := runAgentsList(os.Stdout, os.Stderr, args[1:])
		if code != 0 {
			os.Exit(code)
		}
		return true
	}
	if len(args) > 0 && args[0] == "profiles" {
		if err := printAgentOutputProfiles(os.Stdout, args[1:]); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
		return true
	}
	if len(args) > 0 && args[0] == "resume" {
		if len(args) < 2 || strings.HasPrefix(args[1], "-") {
			fmt.Fprintln(os.Stderr, "fak agent resume: requires a session ID or checkpoint path")
			os.Exit(2)
		}
		*argv = append([]string{"--resume", args[1]}, args[2:]...)
	}
	return false
}

func collectAgentExplicitFlags(fs *flag.FlagSet, af *agentFlags) agentExplicitFlags {
	var exp agentExplicitFlags
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "bash-command-timeout":
			af.bashCommandTimeoutSet = true
		case "posture":
			exp.posture = true
		case "task":
			exp.task = true
		case "model":
			exp.model = true
		case "provider":
			exp.provider = true
		case "base-url":
			exp.baseURL = true
		case "api-key-env":
			exp.apiKey = true
		case "session":
			exp.session = true
		case "session-dir":
			exp.sessionDir = true
		case "mode":
			exp.mode = true
		case "raw":
			exp.raw = true
		case "native":
			exp.native = true
		case "workflow":
			exp.workflow = true
		case "resume":
			exp.resume = true
		case "out":
			exp.out = true
		case "log":
			exp.log = true
		case "output-style":
			exp.outputStyle = true
		case "work-profile":
			exp.workProfile = true
		}
	})
	return exp
}

func applyAgentResumeOrSession(af *agentFlags, exp agentExplicitFlags) (*agent.SessionCheckpoint, string) {
	defaultSessionDir := *af.sessionDir
	if defaultSessionDir == "" {
		defaultSessionDir = agent.DefaultSessionCheckpointDir
	}
	if *af.resume != "" {
		if !exp.sessionDir {
			if dir := filepath.Dir(*af.resume); dir != "." && dir != "" && dir != string(filepath.Separator) {
				defaultSessionDir = dir
			}
		}
		cp, err := agent.LoadSessionCheckpoint(*af.resume, defaultSessionDir)
		must(err)
		if *af.session == "" {
			*af.session = cp.SessionID
		}
		if !exp.task && cp.Task != "" {
			*af.task = cp.Task
		}
		if !exp.model && cp.Model != "" {
			*af.model = cp.Model
		}
		if !exp.provider && cp.Provider != "" {
			*af.provider = cp.Provider
		}
		if !exp.baseURL && cp.BaseURL != "" {
			*af.baseURL = cp.BaseURL
		}
		return cp, defaultSessionDir
	}
	if exp.session || *af.session != "" {
		if *af.session == "" || strings.EqualFold(*af.session, "auto") {
			*af.session = generateAgentSessionID()
		}
	}
	return nil, defaultSessionDir
}

func configureAgentPosture(af *agentFlags, postureExplicit bool) {
	rawPosture := *af.posture
	if !postureExplicit {
		if env := os.Getenv("FAK_AGENT_POSTURE"); env != "" {
			rawPosture = env
		} else if env := os.Getenv("FAK_GUARD_POSTURE"); env != "" {
			rawPosture = env
		}
	}
	switch strings.ToLower(strings.TrimSpace(rawPosture)) {
	case "fail_closed", "strict":
		agent.SetConfiguredPosture(adjudicator.PostureFailClosed)
	case "admit_and_log":
		agent.SetConfiguredPosture(adjudicator.PostureAdmitAndLog)
	default:
		agent.SetConfiguredPosture(adjudicator.PostureDefaultOpen)
	}
}

func applyAgentConsoleAndWorkProfiles(af *agentFlags, exp agentExplicitFlags) (agentOutputStylePreference, func(), func()) {
	preference, err := resolveAgentOutputStylePreference(*af.outputStyle, exp.outputStyle, *af.consoleConfig)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	restoreStyle, err := applyAgentOutputStyle(preference.Style)
	if err != nil {
		fmt.Fprintf(os.Stderr, "agent: set --output-style: %v\n", err)
		os.Exit(2)
	}
	work, err := resolveAgentWorkProfilePreference(*af.workProfile, exp.workProfile)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	restoreWork, err := applyAgentWorkProfile(work.Profile)
	if err != nil {
		fmt.Fprintf(os.Stderr, "agent: set --work-profile: %v\n", err)
		os.Exit(2)
	}
	printAgentProfileValue(os.Stderr, preference, work)
	return preference, restoreStyle, restoreWork
}

func buildAgentBaseRunOpts(af *agentFlags, exp agentExplicitFlags, preference agentOutputStylePreference, isRaw bool, resumedCP *agent.SessionCheckpoint) ([]agent.RunOption, string) {
	loadedRoute, loadedAccounts, runOpts, err := loadAgentRouteOptionsWithAccounts(*af.routeManifest, *af.routeAccounts)
	must(err)
	if !isRaw && (*af.policyPath != "" || strings.TrimSpace(os.Getenv("FAK_PROFILE")) != "") {
		snapshot := adjudicator.Default.PolicySnapshot()
		if exp.posture || os.Getenv("FAK_AGENT_POSTURE") != "" || os.Getenv("FAK_GUARD_POSTURE") != "" {
			snapshot.Posture = agent.ConfiguredPosture()
		}
		runOpts = append(runOpts, agent.WithPolicySnapshot(snapshot))
	}
	runOpts = append(runOpts, agent.WithResponseProfileSource(preference.Source))
	if loadedRoute != nil && !isRaw {
		fmt.Fprintf(os.Stderr, "fak agent: loaded model-routing policy from %s\n", *af.routeManifest)
	}
	if !isRaw {
		announceAgentRouteAccounts(os.Stderr, *af.routeAccounts, loadedAccounts)
	}
	root := strings.TrimSpace(*af.codeWorkspace)
	if root == "" {
		root, err = os.Getwd()
		must(err)
	}
	if resumedCP == nil && *af.codeTools {
		*af.task = prependTicketContextPacket(ctx(), root, af.ctxTargets, *af.task)
	}
	runOpts = append(runOpts, agentEffortRunOptions(af)...)
	if opt := agentReasoningProfileRunOption(af); opt != nil {
		runOpts = append(runOpts, opt)
	}
	if *af.progressiveTools {
		if memOpt, _ := resolveAgentProgressiveMemoryOption(*af.progressiveTools, *af.memory, *af.memoryStore, root); memOpt != nil {
			runOpts = append(runOpts, memOpt)
		}
	} else if memOpt, _ := resolveAgentMemoryOption(*af.memory, *af.memoryStore, root); memOpt != nil {
		runOpts = append(runOpts, memOpt)
	}
	return runOpts, root
}

func armAgentToolCatalog(af *agentFlags, root string) ([]agent.ToolDef, func()) {
	var catalog []agent.ToolDef
	var cleanups []func()
	if *af.codeTools {
		codeCatalog, armErr := armAgentCodeTools(root, af)
		must(armErr)
		cleanups = append(cleanups, agent.DisarmCodeTools)
		catalog = append(catalog, codeCatalog...)
	}
	if *af.sysTools {
		sysCatalog, sysErr := agent.ArmSysTools(systools.Config{})
		must(sysErr)
		cleanups = append(cleanups, agent.DisarmSysTools)
		catalog = append(catalog, sysCatalog...)
	}
	if *af.mcpTools {
		mcpCatalog, mcpErr := agent.ArmMCPTools()
		must(mcpErr)
		cleanups = append(cleanups, agent.DisarmMCPTools)
		catalog = append(catalog, mcpCatalog...)
	}
	if *af.procTools {
		procCatalog, procErr := agent.ArmProcTools(agent.ProcToolsOptions{WorkspaceRoot: root})
		must(procErr)
		cleanups = append(cleanups, agent.DisarmProcTools)
		catalog = append(catalog, procCatalog...)
	}
	if *af.progressiveTools {
		if *af.memory {
			memCatalog, memErr := agent.ArmMemoryTools(root, *af.memoryStore)
			must(memErr)
			cleanups = append(cleanups, agent.DisarmMemoryTools)
			catalog = append(catalog, memCatalog...)
		}
		sessCatalog, sessErr := agent.ArmSessionTools()
		must(sessErr)
		cleanups = append(cleanups, agent.DisarmSessionTools)
		catalog = append(catalog, sessCatalog...)
		if *af.mcpTools {
			progCatalog, progErr := agent.ArmProgressiveTools()
			must(progErr)
			cleanups = append(cleanups, agent.DisarmProgressiveTools)
			catalog = append(catalog, progCatalog...)
		}
	}
	return catalog, func() {
		for i := len(cleanups) - 1; i >= 0; i-- {
			cleanups[i]()
		}
	}
}

func appendAgentCheckpointOpts(runOpts []agent.RunOption, af *agentFlags, exp agentExplicitFlags, resumedCP *agent.SessionCheckpoint, defaultSessionDir string) []agent.RunOption {
	if resumedCP != nil {
		runOpts = append(runOpts, agent.WithSessionCheckpointState(resumedCP, defaultSessionDir))
		msgs := append([]agent.Message(nil), resumedCP.Messages...)
		if exp.task && *af.task != "" && *af.task != resumedCP.Task {
			if len(msgs) > 0 && msgs[len(msgs)-1].Role == agent.RoleAssistant {
				msgs = append(msgs, agent.Message{Role: agent.RoleUser, Content: *af.task})
			}
		}
		return append(runOpts, agent.WithConversation(msgs))
	}
	if *af.session != "" {
		return append(runOpts, agent.WithSessionCheckpoint(*af.session, defaultSessionDir))
	}
	return runOpts
}

func resolveAgentPlanner(af *agentFlags, exp agentExplicitFlags, plannerOverride agent.Planner, runOpts *[]agent.RunOption) (agent.Planner, string) {
	endpoint := agentEndpoint{}
	if plannerOverride == nil {
		endpoint = agentEndpointResolver(af, exp.baseURL, exp.provider, exp.model, os.Stderr)
		if endpoint.refusal != "" {
			os.Exit(2)
		}
	}
	effectiveBaseURL := endpoint.baseURL
	if plannerOverride == nil {
		ensureAgentLocalEndpointDefaults(effectiveBaseURL, os.Stderr)
	}
	if *af.provider != "" {
		*runOpts = append(*runOpts, agent.WithProvider(*af.provider))
	}
	if effectiveBaseURL != "" {
		*runOpts = append(*runOpts, agent.WithBaseURL(effectiveBaseURL))
	}
	if plannerOverride != nil {
		return plannerOverride, effectiveBaseURL
	}
	if effectiveBaseURL == "" {
		agentNoEndpointGuidance(os.Stderr, endpoint.routerProbed)
		os.Exit(2)
	}
	key := resolveAgentCredential(*af.apiKeyEnv, exp.apiKey, effectiveBaseURL)
	if endpoint.routerProbed && !exp.apiKey {
		key = endpoint.routerKey
	}
	if key == "" {
		if endpoint.routerProbed && !exp.apiKey {
			fmt.Fprintln(os.Stderr, "fak agent: no verified gateway credential; if this gateway requires authentication, re-pair with `fak node use HOST[:PORT] --key KEY` or pass --api-key-env VAR")
		} else {
			fmt.Fprintf(os.Stderr, "fak agent: env %s is empty  -  proceeding with no auth header (fine for a local endpoint)\n", *af.apiKeyEnv)
		}
	}
	p, err := agent.NewProviderHTTPPlanner(*af.provider, effectiveBaseURL, *af.model, key)
	must(err)
	p.ContextWindow = advertisedModelWindow(effectiveBaseURL, key, *af.model)
	logAgentWindow(os.Stderr, effectiveBaseURL, *af.model, p.ContextWindow)
	if agent.IsLocalEndpoint(effectiveBaseURL) {
		p.IdenticalRetryLimit = 1
	}
	scheme, ok := agent.ParseAnthropicAuthScheme(*af.anthropicAuth)
	if !ok {
		must(fmt.Errorf("--anthropic-auth %q: want auto, bearer, or x-api-key", *af.anthropicAuth))
	}
	p.AnthropicAuthScheme = scheme
	sessionHeaderID := strings.TrimSpace(*af.session)
	if sessionHeaderID == "" {
		sessionHeaderID = generateAgentSessionID()
	}
	p.ExtraHeaders = map[string]string{
		"X-Opencode-Session": sessionHeaderID,
		"X-Fak-Session-Id":   sessionHeaderID,
	}
	return p, effectiveBaseURL
}

func configureAgentSubagents(af *agentFlags, planner agent.Planner, preference agentOutputStylePreference, effectiveBaseURL string, isNative, interactive bool, catalog []agent.ToolDef, runOpts []agent.RunOption) ([]agent.ToolDef, []agent.RunOption, func()) {
	cleanup := func() {}
	prof := agent.ResolveSubagentEffortProfile(*af.effort)
	var swarmRunner agent.ChildTaskRunner
	if *af.subagents && prof.SubagentsEnabled {
		if isNative || interactive {
			childOpts := []agent.RunOption{
				agent.WithProvider(*af.provider),
				agent.WithResponseProfileSource(preference.Source),
			}
			if effectiveBaseURL != "" {
				childOpts = append(childOpts, agent.WithBaseURL(effectiveBaseURL))
			}
			childOpts = append(childOpts, agentEffortRunOptions(af)...)
			if opt := agentReasoningProfileRunOption(af); opt != nil {
				childOpts = append(childOpts, opt)
			}
			swarmRunner = newNativeChildTaskRunner(planner, *af.maxTurns, childOpts, catalog, adjudicator.Default.PolicySnapshot())
			runOpts = append(runOpts, agent.WithChildTaskRunner(prof.MaxActiveTasks, prof.MaxBacklogTasks, swarmRunner))
		} else {
			taskCatalog, taskErr := agent.ArmTaskToolsWithLimits(prof.MaxActiveTasks, prof.MaxBacklogTasks)
			must(taskErr)
			cleanup = agent.DisarmTaskTools
			catalog = append(catalog, taskCatalog...)
		}
	}
	if *af.swarm && (isNative || interactive) {
		swarmID := strings.TrimSpace(*af.swarmID)
		if swarmID == "" {
			swarmID = strings.TrimSpace(*af.session)
		}
		if swarmID == "" {
			swarmID = "agent-swarm"
		}
		runOpts = append(runOpts, agent.WithSwarmRuntime(agent.SwarmRunConfig{
			ID:           swarmID,
			Dir:          *af.swarmDir,
			DefaultModel: planner.Model(),
			MaxActive:    prof.MaxActiveTasks,
			Runner:       swarmRunner,
		}))
	}
	return catalog, runOpts, cleanup
}

func openAgentAuditJournal(af *agentFlags, runOpts *[]agent.RunOption) *journal.Journal {
	if *af.logOut == "" || !agentLogIsAuditJournal(*af.logOut) {
		return nil
	}
	if dir := filepath.Dir(*af.logOut); dir != "" && dir != "." {
		_ = os.MkdirAll(dir, 0o755)
	}
	j, err := journal.Open(*af.logOut)
	must(err)
	*runOpts = append(*runOpts, agent.WithAuditJournal(j))
	return j
}

func executeAgentMode(af *agentFlags, planner agent.Planner, isRaw, isNative, interactive bool, runOpts []agent.RunOption, auditJournal *journal.Journal) {
	if interactive {
		activeWakeReleaser, _ := acquireAgentRunKeepAwake(*af.keepAwake)
		if activeWakeReleaser != nil {
			defer activeWakeReleaser.Release()
		}
		runChat(os.Stdin, os.Stdout, planner, *af.maxTurns, runOpts...)
		return
	}
	if isRaw {
		activeWakeReleaser, _ := acquireAgentRunKeepAwake(*af.keepAwake)
		metrics, err := agent.RunArm(ctx(), planner, *af.task, false, *af.maxTurns, nil, runOpts...)
		if activeWakeReleaser != nil {
			_ = activeWakeReleaser.Release()
		}
		mustAgentRun(err)
		if auditJournal != nil {
			_ = auditJournal.Flush()
		}
		receipt := newRawAgentReceipt(*af.task, planner.Model(), metrics)
		data := jsonIndent(receipt)
		if *af.out == "" || *af.out == "-" || *af.out == "stdout" {
			fmt.Fprintln(os.Stdout, string(data))
		} else {
			must(writeAgentReport(*af.out, data, 0o644))
			fmt.Fprintln(os.Stdout, metrics.FinalAnswer)
			announceAgentReport(os.Stderr, *af.out)
		}
		return
	}
	if isNative {
		executeNativeAgentMode(af, planner, runOpts, auditJournal)
		return
	}
	activeWakeReleaser, _ := acquireAgentRunKeepAwake(*af.keepAwake)
	res, trace, err := agent.Run(ctx(), planner, *af.task, *af.maxTurns, runOpts...)
	if activeWakeReleaser != nil {
		_ = activeWakeReleaser.Release()
	}
	if *af.logOut != "" && auditJournal == nil {
		_ = os.WriteFile(*af.logOut, agent.RenderTrace(trace), 0o644)
	}
	mustAgentRun(err)
	if auditJournal != nil {
		_ = auditJournal.Flush()
	}
	must(writeAgentReport(*af.out, jsonIndent(res), 0o644))
	agent.PrintReport(os.Stdout, res, trace, *af.out)
	announceAgentReport(os.Stderr, *af.out)
}

func executeNativeAgentMode(af *agentFlags, planner agent.Planner, runOpts []agent.RunOption, auditJournal *journal.Journal) {
	runOpts = append(runOpts, agent.WithGracefulDrain(*af.gracefulDrain))
	if *af.codeTools {
		runOpts = append(runOpts, agent.WithFinishProtocol(true))
	}
	streamMode, err := resolveStreamMode(*af.stream)
	must(err)
	activeWakeReleaser, _ := acquireAgentRunKeepAwake(*af.keepAwake)
	var metrics agent.ArmMetrics
	var traceLog agent.TraceLog
	if streamMode == streamOn || (streamMode == streamAuto && plannerSupportsStreaming(planner)) {
		if plannerSupportsStreaming(planner) {
			metrics, err = agent.RunArmStream(ctx(), planner, *af.task, true, *af.maxTurns, streamToStderr, traceLog.Events(), runOpts...)
		} else {
			if streamMode == streamOn {
				must(errors.New("fak agent: --stream=on requires a streaming-capable planner (this provider/wire cannot stream)"))
			}
			metrics, err = agent.RunArm(ctx(), planner, *af.task, true, *af.maxTurns, traceLog.Events(), runOpts...)
		}
	} else {
		metrics, err = agent.RunArm(ctx(), planner, *af.task, true, *af.maxTurns, traceLog.Events(), runOpts...)
	}
	if activeWakeReleaser != nil {
		_ = activeWakeReleaser.Release()
	}
	if auditJournal != nil {
		_ = auditJournal.Flush()
	}
	if *af.logOut != "" && auditJournal == nil {
		_ = os.WriteFile(*af.logOut, traceLog.Render(), 0o644)
	}
	metrics.FailoverExhausted = agent.PlannerFailoverExhausted(planner)
	receipt := newNativeAgentReceiptWithError(*af.task, planner.Model(), metrics, err)
	if err != nil {
		_ = writeAgentReport(*af.out, jsonIndent(receipt), 0o644)
		mustAgentRun(err)
	}
	must(writeAgentReport(*af.out, jsonIndent(receipt), 0o644))
	fmt.Fprintln(os.Stdout, metrics.FinalAnswer)
	announceAgentReport(os.Stderr, *af.out)
}

func mustAgentRun(err error) {
	if err == nil {
		return
	}
	termination := agent.ClassifyTermination(err)
	if termination.Cause == agent.TerminationAuth {
		fmt.Fprintf(os.Stderr, "fak agent: model authentication failed [%s]: %s\n", termination.Cause, termination.Evidence)
		fmt.Fprintln(os.Stderr, "  Set FAK_GATEWAY_KEY to the gateway key, or pass --api-key-env VAR, then retry.")
		os.Exit(1)
	}
	must(err)
}

const (
	routerAuthChallengeHeader = "X-Fak-Auth-Challenge"
	routerAuthProofHeader     = "X-Fak-Auth-Proof"
	routerAuthProofDomain     = "fak-health-v1\x00"
)

// verifiedRouterCredential checks key possession on the selected endpoint path.
// A successful proof can be relayed, so it must not be treated as process identity.
func verifiedRouterCredential(origin, candidate string) string {
	if candidate == "" {
		return ""
	}
	client := agentRouterProbeClient(origin)
	if probeRouterAuthProof(client, origin, candidate) {
		return candidate
	}
	return ""
}

func probeRouterAuthProof(client *http.Client, origin, candidate string) bool {
	if client == nil || candidate == "" {
		return false
	}
	budget := 150 * time.Millisecond
	if client.Timeout > 0 && client.Timeout < budget {
		budget = client.Timeout
	}
	ctx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()
	probeClient := *client
	probeClient.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	nonce := make([]byte, 32)
	if _, err := rand.Read(nonce); err != nil {
		return false
	}
	origin = strings.TrimRight(strings.TrimSuffix(strings.TrimRight(origin, "/"), "/v1"), "/")
	for i, path := range []string{gatewayauth.KeyProofPath, "/healthz"} {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, origin+path, nil)
		if err != nil {
			return false
		}
		req.Header.Set(routerAuthChallengeHeader, base64.StdEncoding.EncodeToString(nonce))
		resp, err := probeClient.Do(req)
		if err != nil {
			return false
		}
		// Legacy health proof is permitted only when the new endpoint is
		// unsupported, and consumes the same request deadline.
		if i == 0 && (resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusMethodNotAllowed || resp.StatusCode == http.StatusNotImplemented) {
			_ = resp.Body.Close()
			continue
		}
		if resp.StatusCode != http.StatusOK {
			_ = resp.Body.Close()
			return false
		}
		proof, err := base64.StdEncoding.DecodeString(strings.TrimSpace(resp.Header.Get(routerAuthProofHeader)))
		_ = resp.Body.Close()
		if err != nil || len(proof) != sha256.Size {
			return false
		}
		mac := hmac.New(sha256.New, []byte(candidate))
		_, _ = mac.Write([]byte(routerAuthProofDomain))
		_, _ = mac.Write(nonce)
		return hmac.Equal(proof, mac.Sum(nil))
	}
	return false
}

// pairedNodeRouterAPIKey returns the saved key only when the selected origin
// matches node.json or its single loopback-family fallback and answers a fresh
// HMAC health challenge at that selected origin. paired distinguishes a missing
// or rejected paired key from no matching node, so callers do not fall through
// to another saved credential on auth failure.
func pairedNodeRouterAPIKey(origin string) (key string, paired bool) {
	cfg, err := nodeReadCfg()
	selected := strings.TrimRight(strings.TrimSpace(origin), "/")
	configured := strings.TrimRight(strings.TrimSpace(cfg.URL), "/")
	if err != nil || selected == "" || configured == "" {
		return "", false
	}
	if selected != configured {
		fallback, ok := fakclient.LoopbackFallbackURL(configured)
		if !ok || strings.TrimRight(fallback, "/") != selected {
			return "", false
		}
	}
	if isTemplateCredential(strings.TrimSpace(cfg.Key)) {
		return "", true
	}
	return verifiedRouterCredential(selected, cfg.Key), true
}

func resolveRouterAPIKey(apiKeyEnv string, explicitKeyEnv, autoRouter bool, baseURL string) string {
	if autoRouter && !explicitKeyEnv {
		origin := strings.TrimSuffix(strings.TrimRight(baseURL, "/"), "/v1")
		if key := os.Getenv("FAK_GATEWAY_KEY"); key != "" {
			return verifiedRouterCredential(origin, key)
		}
		if key, paired := pairedNodeRouterAPIKey(origin); paired {
			return key
		}
		return workspaceRouterAPIKey(baseURL)
	}
	if apiKeyEnv == "" {
		return ""
	}
	return os.Getenv(apiKeyEnv)
}

func workspaceRouterAPIKey(baseURL string) string {
	data, err := os.ReadFile("opencode.json")
	if err != nil {
		return ""
	}
	var cfg struct {
		Provider map[string]struct {
			Options struct {
				APIKey  string `json:"apiKey"`
				BaseURL string `json:"baseURL"`
			} `json:"options"`
		} `json:"provider"`
	}
	if json.Unmarshal(data, &cfg) != nil {
		return ""
	}
	options := cfg.Provider["fak-router"].Options
	if options.BaseURL != baseURL {
		return ""
	}
	key := strings.TrimSpace(options.APIKey)
	if isTemplateCredential(key) {
		return ""
	}
	return key
}

func isTemplateCredential(key string) bool {
	if key == "" {
		return true
	}
	lower := strings.ToLower(key)
	return strings.HasPrefix(key, "$") ||
		strings.Contains(key, "${") ||
		strings.Contains(key, "{{") ||
		strings.Contains(key, "}}") ||
		strings.Contains(key, "<") ||
		strings.Contains(key, ">") ||
		lower == "changeme" ||
		lower == "replace-me" ||
		lower == "your-api-key"
}
func loadAgentRouteOptions(path string) (*modelroute.Manifest, []agent.RunOption, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil, nil, nil
	}
	manifest, err := modelroute.LoadManifest(path)
	if err != nil {
		return nil, nil, fmt.Errorf("fak agent: --route-manifest: %w", err)
	}
	return &manifest, []agent.RunOption{agent.WithRouteManifest(&manifest)}, nil
}

func agentEffortRunOptions(af *agentFlags) []agent.RunOption {
	var opts []agent.RunOption
	if af == nil {
		return opts
	}
	if af.effort != nil && *af.effort != "" {
		opts = append(opts, agent.WithRunReasoningEffort(*af.effort))
	}
	if af.thinkingBudget != nil && *af.thinkingBudget >= 0 {
		opts = append(opts, agent.WithRunThinkingBudget(*af.thinkingBudget))
	}
	return opts
}

type nativeChildPlanner struct {
	agent.Planner
	allowed map[string]struct{}
}

func (p nativeChildPlanner) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	completion, err := p.Planner.Complete(ctx, messages, tools, opts...)
	if err != nil || completion == nil {
		return completion, err
	}
	for _, call := range completion.Message.ToolCalls {
		if _, ok := p.allowed[call.Function.Name]; !ok {
			return nil, fmt.Errorf("native child task: tool %q is outside the inherited child capability floor", call.Function.Name)
		}
	}
	return completion, nil
}

func newNativeChildTaskRunner(planner agent.Planner, maxTurns int, baseOpts []agent.RunOption, parentCatalog []agent.ToolDef, policy adjudicator.Policy) agent.ChildTaskRunner {
	return agent.NewNativeChildTaskRunner(planner, maxTurns, baseOpts, parentCatalog, policy)
}

func nativeChildToolCatalog(parent []agent.ToolDef, readOnly bool) []agent.ToolDef {
	return agent.NativeChildToolCatalog(parent, readOnly)
}

func agentReasoningProfileRunOption(af *agentFlags) agent.RunOption {
	if af == nil || af.reasoningProfile == nil || *af.reasoningProfile == "" {
		return nil
	}
	return agent.WithReasoningProfile(*af.reasoningProfile)
}

func validateReasoningProfile(profile string) error {
	switch strings.ToLower(strings.TrimSpace(profile)) {
	case agent.ReasoningProfileDefault, agent.ReasoningProfileBaseline, agent.ReasoningProfileDeepReason:
		return nil
	default:
		return fmt.Errorf("unknown --reasoning-profile %q (want default, baseline, or deep-reason)", profile)
	}
}

func resolveAgentMode(raw, native bool, mode string) (isRaw, isNative bool, err error) {
	modeVal := strings.ToLower(strings.TrimSpace(mode))
	switch modeVal {
	case "", "dual", "ab":
		// default dual/A-B mode unless explicit boolean flags set
	case "raw":
		if native {
			return false, false, errors.New("fak agent: cannot specify both native and raw execution modes")
		}
		raw = true
	case "native":
		if raw {
			return false, false, errors.New("fak agent: cannot specify both native and raw execution modes")
		}
		native = true
	default:
		return false, false, fmt.Errorf("fak agent: unknown --mode %q (want dual, ab, native, or raw)", mode)
	}
	if raw && native {
		return false, false, errors.New("fak agent: cannot specify both raw and native execution modes")
	}
	return raw, native, nil
}

func validateAgentMode(raw, native bool, mode string) (isRaw, isNative bool, err error) {
	return resolveAgentMode(raw, native, mode)
}

// Stream-mode selector values for --stream (see resolveStreamMode). It is a closed set so a
// typo fails fast rather than silently picking the buffered arm.
const (
	streamAuto = "auto" // stream when the planner supports it, else buffered
	streamOn   = "on"   // force the streaming arm (error if the wire cannot stream)
	streamOff  = "off"  // force the buffered arm (byte-identical to pre-stream behavior)
)

// resolveStreamMode maps --stream to one of the closed stream-mode values. An empty value is
// auto, so an unset flag preserves the new self-healing default while `--stream=off` restores
// the exact pre-stream behavior for a buffered-only provider.
func resolveStreamMode(v string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "", streamAuto:
		return streamAuto, nil
	case streamOn:
		return streamOn, nil
	case streamOff:
		return streamOff, nil
	default:
		return "", fmt.Errorf("fak agent: unknown --stream %q (want auto, on, or off)", v)
	}
}

// plannerSupportsStreaming reports whether the planner can drive a live token stream. It is
// the CLI-side mirror of the engine's StreamingPlanner capability: a typed assertion plus the
// configuration-aware StreamingSupported() check, so an OpenAI-wire planner reports true and
// every other wire reports false.
func plannerSupportsStreaming(p agent.Planner) bool {
	sp, ok := p.(agent.StreamingPlanner)
	return ok && sp.StreamingSupported()
}

// streamToStderr mirrors live content fragments to stderr during the streaming native arm, so
// an operator sees tokens as they arrive while stdout stays reserved for the final answer.
// The sink never fails the run: a stderr write error cannot abort a completed turn.
func streamToStderr(frag string) error {
	_, _ = fmt.Fprint(os.Stderr, frag)
	return nil
}

func generateAgentSessionID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err == nil {
		return fmt.Sprintf("session-%s-%s", time.Now().UTC().Format("20060102-150405"), hex.EncodeToString(b[:]))
	}
	return fmt.Sprintf("session-%s-%x", time.Now().UTC().Format("20060102-150405"), time.Now().UnixNano())
}
