package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/fleetspine"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/guard"
	"github.com/anthony-chaudhary/fak/internal/guardsessions"
	"github.com/anthony-chaudhary/fak/internal/harnessres"
	"github.com/anthony-chaudhary/fak/internal/headroom"
	"github.com/anthony-chaudhary/fak/internal/journal"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/policy"
	"github.com/anthony-chaudhary/fak/internal/resume"
	"github.com/anthony-chaudhary/fak/internal/session"
)

// launchRun is the state of one guard launch as cmdManageCommand walks its stages in
// order. Pure motion from the former single-function body: a local that crosses a stage
// boundary (or is read by more than one stage) is a field here, and its value is the
// same value the local held before the split.
type launchRun struct {
	commandName              string
	t0                       time.Time
	parseDur                 time.Duration
	fs                       *flag.FlagSet
	gf                       *manageFlagSet
	guardSetFlags            map[string]bool
	guardNativeConfig        nativeControlConfig
	hasGuardResourceBudget   bool
	guardResourceBudget      session.ResourceBudget
	launchPlan               guardLaunchPlan
	resolvedRotateMode       string
	guardTraceID             string
	guardDurabilityWanted    bool
	guardBudgetEnvelope      session.BudgetEnvelope
	hasGuardBudgetEnvelope   bool
	contextBudgetLimit       int
	maxDurationLimit         time.Duration
	prepared                 guardManagedCommandPreparation
	command                  []string
	gwLogf                   func(string, ...any)
	logLabel                 string
	auditLabel               string
	auditJournal             *journal.Journal
	auditSeq0                uint64
	refusalCarryForward      []guardRefusalCarry
	rt                       policy.Runtime
	floorSource              string
	policyDigest             string
	policyDur                time.Duration
	effectiveResponseProfile string
	effectiveWorkProfile     string
	remoteBase               string
	routerUp                 *guardRouterUpstream
	localModel               bool
	localAlongside           bool
	localAlias               string
	localDetectDur           time.Duration
	remotePreflightDur       time.Duration
	upstreamResolveDur       time.Duration
	pathLookupDur            time.Duration
	posture                  guardUpstreamPosture
	providerAutodetected     bool
	stance                   guardManagedCachePosture
	requireKey               string
	lk                       guardManageInKernel
	listenDur                time.Duration
	ln                       net.Listener
	netCounter               *harnessres.CountingListener
	gwURL                    string
	guardReadBearer          string
	guardMCPSessionBearer    string
	restartEnabled           bool
	onBudgetExhausted        func(context.Context, gateway.SessionState, []agent.Message)
	superviseChild           func(rotation *guardRotationRuntime, spawnMeta guardChildSpawnMetadata, dumpStartupOnLaunchFail bool)
	startupPhases            []gateway.StartupPhase
	gatewayModel             string
	wireErrors               *guardWireErrorGauge
	observeUpstreamResponse  func(int, http.Header)
	srv                      *gateway.Server
	ctx                      context.Context
	cancel                   func()
	serveErr                 chan error
	resSampler               *harnessres.Sampler
	injected                 [][2]string
	wire                     guardManageHookWiring
	installersStarted        time.Time
	installView              func(view *guardStartupView)
	opencodeInstall          openCodeConfigInstall
	mcpInstall               guardMCPInstall
	cleanupPi                func()
	cleanupMCP               func()
	restoreNativeHooks       func()
	startupProgress          *guardStartupProgress
}

// parseArgs peels --core-lock-all, builds the flag set, rewrites the legacy argv forms,
// and parses. It is the first stage of cmdManageCommand.
func (r *launchRun) parseArgs(argv []string) {
	// --core-lock-all (#5423, epic #5170 Track C) is the session-wide RATCHET posture:
	// for the life of this launch no channel — operator allow/deny overlay reload, the
	// allow watcher, POST /v1/fak/policy/reload, or a self-authored overlay — may WIDEN
	// the capability floor; only tighten-only and no-op amendments are installed. It is
	// PEELED here rather than registered on the FlagSet below because fs is
	// flag.ExitOnError: the posture has to be recorded before any parse, and the peel
	// keeps the flag off the wrapped child's argv (see guardLaunchCoreLockAll). Recorded
	// before the verb peels' successors and long before the gateway binds, so every
	// amendment site that reads guardCoreLockAllActive() sees the final value.
	var guardCoreLock bool
	guardCoreLock, argv = guardLaunchCoreLockAll(argv)
	setGuardCoreLockAll(guardCoreLock)
	r.fs = flag.NewFlagSet(r.commandName, flag.ExitOnError)
	r.gf = defineManageFlags(r.fs)
	guardHelpAll := guardArgvHasAll(argv)
	r.fs.Usage = func() { printGuardUsage(os.Stderr, r.fs, r.commandName, guardHelpAll) }
	argv = rewriteLegacyDenyAllArgs(argv)
	var fleetBusRewriteErr error
	argv, fleetBusRewriteErr = rewriteLegacyGuardFleetBusArgs(argv)
	if fleetBusRewriteErr != nil {
		fmt.Fprintln(os.Stderr, "fak guard:", fleetBusRewriteErr)
		os.Exit(2)
	}
	_ = r.fs.Parse(argv)
}

// validateInputs rejects malformed flag values and installs the resource-budget config.
func (r *launchRun) validateInputs() {
	gf := r.gf
	// The lease-admission posture is a security boundary (it decides whether the
	// gateway's own floor stands or admits-and-logs), so an unknown token fails
	// loud at flag-parse time with the valid set rather than booting on a silent
	// default. An empty value (no flag, no env) is the open default and parses clean.
	if _, err := gateway.ParseWorkspaceAdmissionMode(*gf.workspaceAdmission); err != nil {
		fmt.Fprintln(os.Stderr, "fak guard:", err)
		os.Exit(2)
	}
	if err := validateNativeQwenQ4KPrefillChunk(*gf.guardNativeFlags.prefillChunk); err != nil {
		fmt.Fprintln(os.Stderr, "fak guard:", err)
		os.Exit(2)
	}
	r.guardNativeConfig = gf.guardNativeFlags.config()
	if *gf.childResourcePoll < 100*time.Millisecond {
		fmt.Fprintln(os.Stderr, "fak guard: --child-resource-poll must be at least 100ms")
		os.Exit(2)
	}
	headroomDebounce := gf.resolvedHeadroomDebounce()
	r.hasGuardResourceBudget = strings.TrimSpace(*gf.resourceBudgetSpec) != ""
	if r.hasGuardResourceBudget {
		var err error
		r.guardResourceBudget, err = session.ParseResourceBudget(*gf.resourceBudgetSpec)
		if err != nil {
			fmt.Fprintf(os.Stderr, "fak guard: --resource-budget: %v\n", err)
			os.Exit(2)
		}
	}
	setGuardResourceConfig(guardResourceConfig{
		MaxMemoryMB:      *gf.childMaxMemoryMB,
		PollInterval:     *gf.childResourcePoll,
		ReceiptPath:      *gf.childResourceJournal,
		HeadroomDebounce: headroomDebounce,
		ResourceBudget:   r.guardResourceBudget,
	})
}

// resolveLaunch resolves the launch plan, the tool grant, and the rotate mode.
func (r *launchRun) resolveLaunch() {
	r.launchPlan = newGuardLaunchPlan(r.fs.Args())
	setLaunchToolGrant(r.gf.allowTools)
	rotateSet := false
	r.fs.Visit(func(f *flag.Flag) {
		if f.Name == "rotate" {
			rotateSet = true
		}
	})
	mode, rotateErr := normalizeGuardRotateMode(*r.gf.rotateMode, rotateSet, r.launchPlan.interactive())
	if rotateErr != nil {
		fmt.Fprintln(os.Stderr, rotateErr)
		os.Exit(2)
	}
	r.resolvedRotateMode = mode
	// Boot-timeline instrumentation: mirror serve.go's StartupPhases (internal/gateway/startup.go)
	// so a slow `fak guard` launch is diagnosable from THIS session's own boot timeline instead of
	// only fak_gateway_startup_phase_duration_seconds on an ephemeral port that closes with the
	// session. Populated as each phase completes below; wired into gateway.Config near the bind.
	r.parseDur = time.Since(r.t0)
}

// resolveBudgets resolves the explicit-flag set, the compaction budget, the trace id,
// the budget envelope, and the deadline settings.
func (r *launchRun) resolveBudgets() {
	gf := r.gf
	// Which flags did the operator set EXPLICITLY (vs leave at their default)? Used below so
	// an explicit --debug-stats can win over the interactive auto-suppress that keeps the
	// per-turn economy line out of an attended agent's full-screen UI.
	r.guardSetFlags = map[string]bool{}
	r.fs.Visit(func(f *flag.Flag) { r.guardSetFlags[f.Name] = true })
	// Floor-aware compaction budget for EVERY guard launch (resolveGuardCompactBudget): a
	// Claude-Code system+tools floor sits at/above the lean 48k default, so TOTAL resident
	// (floor + conversation) is permanently past the budget — tripping the per-turn inversion
	// nudge (debug_stats) and the fleet's compact-runaway spawn-hold. On a headless worker the
	// cut then correctly bails under_budget (only the post-floor suffix is sheddable); on the
	// head-anchored interactive path the whole array is compactible, so it instead re-fires every
	// turn for a trivial shed and emits a `[fak] compacted` stub each time (#4888). Sizing keys
	// off the floor the launch carries, NOT the expose profile — an explicit operator budget wins.
	*gf.compactHistoryBudget = resolveGuardCompactBudget(
		*gf.compactHistoryBudget, r.guardSetFlags["compact-history-budget"])
	r.guardTraceID = strings.TrimSpace(*gf.sessionID)
	r.guardBudgetEnvelope, r.hasGuardBudgetEnvelope, r.contextBudgetLimit, r.maxDurationLimit = resolveGuardBudgetEnvelope(gf, r.guardSetFlags)
	applyGuardDeadlineEnvOverrides(gf.softDeadlineLead, gf.commitGracePeriod, gf.childStopGrace)
}

// applyProcessEnv normalizes flags into the process environment and raises the timeout
// floors the wrapped child needs.
func (r *launchRun) applyProcessEnv() {
	gf := r.gf
	// The --landlock-hooks flag and FAK_GUARD_LANDLOCK env are equivalent; normalize the
	// flag into the env so buildGuardChild (called from two paths) consults one source.
	if *gf.landlockHooks {
		_ = os.Setenv(guard.EnvOptIn, "1")
	}
	if *gf.sandboxMode != "" {
		_ = os.Setenv("FAK_SANDBOX_TIER", *gf.sandboxMode)
	}
	// --compress activates the native context-compressor for THIS guard process: the
	// result-admit gate (already registered, but no-op while noop is selected) starts
	// shrinking benign tool results before they enter model context. The gate keeps
	// its own "when not" discipline — never compress poison, only past the worth-it
	// floor, original preserved in the CAS — so activation is safe and reversible. An
	// explicit FAK_COMPRESSOR (incl. =noop to opt out) always wins; the flag only
	// fills an unset default, mirroring the --landlock-hooks/env normalization above.
	if compressActivates(*gf.compress, os.Getenv("FAK_COMPRESSOR")) {
		headroom.Select(headroom.NativeName)
	}
	// Expand a leading ~ in the --gguf / --tokenizer paths up front (PowerShell and most
	// quoting pass ~ through literally and Go never expands it), so `--gguf ~/models/x.gguf`
	// opens. The alias/URI resolution + download is deferred until AFTER the flag-conflict
	// check below, so a `--gguf foo --base-url bar` typo fails loud before any multi-GB pull.
	*gf.ggufPath = pathutil.ExpandTilde(*gf.ggufPath)
	*gf.tokPath = pathutil.ExpandTilde(*gf.tokPath)
	// Raise the gateway's HTTP write/planner timeout floors for the wrapped session. A
	// frontier Claude turn with extended thinking can run well past fak serve's 90 s
	// WriteTimeout / 60 s planner default, which would cut the stream off mid-turn and
	// surface to the worker as a "context canceled" upstream error. Guard binds its own
	// listener and calls Serve() directly, so it must set these BEFORE the server reads
	// them (gateway.Serve consults FAK_HTTP_WRITE_TIMEOUT_S via durEnv). An explicit
	// operator value always wins — guardEnsureTimeoutFloor never clobbers a set var.
	guardEnsureTimeoutFloor("FAK_HTTP_WRITE_TIMEOUT_S", guardTimeoutFloorS)
	guardEnsureTimeoutFloor("FAK_PLANNER_TIMEOUT_S", guardTimeoutFloorS)
	// Pin the streaming IDLE-read deadline too — but deliberately SMALL, the opposite of the
	// 600s write/planner floors above. Those are RAISED so a long but healthy turn is not cut
	// off mid-stream; the stall timeout must stay short so a SILENT upstream (a mid-stream API
	// stall) fails in ~a minute instead of hanging for the whole 600s write window. Reusing
	// guardTimeoutFloorS here would re-introduce exactly that hang. The agent default is
	// already 60s; this makes the value explicit in the wrapped child's env beside the other
	// two floors, and (like them) never clobbers an operator-set value.
	guardEnsureTimeoutFloor("FAK_STREAM_STALL_TIMEOUT_S", guardStallFloorS)
}

// dumpOrReplay handles the two policy-dump exits (done=true) and the replay mode, which
// runs the guard over a recorded fixture and exits with its status.
func (r *launchRun) dumpOrReplay() (done bool) {
	gf := r.gf
	if *gf.dumpPolicy {
		os.Stdout.Write(guardDefaultPolicyJSON)
		return true
	}
	if *gf.dumpStrictPolicy {
		os.Stdout.Write(guardStrictPolicyJSON)
		return true
	}
	// --replay-trace runs the guard end to end over a recorded fixture instead of
	// wrapping a live agent: it is the observable, no-API-key way to watch the floor
	// fire on a trace that leads to token work. It shares the SAME floor + gateway +
	// journal + summary as the live path (see guard_replay.go), so what it shows is what
	// a real session would do.
	if *gf.replayTrace != "" {
		os.Exit(runGuardReplay(*gf.replayTrace, *gf.replayWire, *gf.policyPath, *gf.auditPath, false, os.Stdout))
	}
	return false
}

// prepareCommand resolves the wrapped command and the launch gates that run before any
// gateway listener binds.
func (r *launchRun) prepareCommand() {
	gf := r.gf
	preparedCommand := prepareGuardManagedCommand(r.fs, r.launchPlan, guardManagedCommandInputs{
		OutputProfile:           gf.outputProfile,
		WorkProfile:             gf.workProfile,
		CodexLoopGate:           gf.codexLoopGate,
		CodexHome:               gf.codexHome,
		CodexLoopGateSinceHours: gf.codexLoopGateSinceHours,
		CodexLoopGateLimit:      gf.codexLoopGateLimit,
		SessionPressureGate:     gf.sessionAudit,
		Provider:                gf.provider,
		APIKeyEnv:               gf.apiKeyEnv,
		Model:                   gf.model,
		Banner:                  gf.bannerFlag,
		DebugStats:              gf.debugStats,
		Quiet:                   gf.quiet,
		SetFlags:                r.guardSetFlags,
	})
	r.prepared = preparedCommand
	r.command = preparedCommand.Command
	r.launchPlan = preparedCommand.LaunchPlan
}

// openLogSink opens the gateway log sink and returns its closer (nil when there is none).
func (r *launchRun) openLogSink() (closeLog func()) {
	// Observability sink for the gateway's structured per-request + per-verdict logs
	// (event=gateway_http_request / event=gateway_operation, each carrying the trace_id).
	// Default OFF (a no-op) so the wrapped agent's terminal stays clean; --log FILE (or
	// '-' for stderr) turns the full stream back on. /metrics, /debug/vars, and the
	// FAK_AUDIT_JOURNAL durable audit trail are independent of this — see the banner.
	logf, logCloser, label := guardLogSink(*r.gf.logPath, os.Stderr)
	r.gwLogf = logf
	r.logLabel = label
	if logCloser != nil {
		return func() { _ = logCloser.Close() }
	}
	return nil
}

// loadFloor keys and arms the session-scope allow overlay, then installs the capability
// floor. The order is load-bearing: key before arm, and both before the floor reads the
// overlay layers (see guard_allow_scope.go).
func (r *launchRun) loadFloor() {
	// Key the session-scope allow overlay to THIS launch (#5417), then arm its drop (#5180) —
	// both BEFORE the floor reads the overlay layers. The order is load-bearing three ways:
	// key before arm, or the armed path is the shared fallback every other guard also resolves;
	// arm before the floor, or the armed path is not the one the floor read; and BOTH before
	// loadGuardCapabilityFloor, because that is where protectGuardPolicyConfig write-protects
	// the layer paths — protecting a path resolved under a different id than the one read would
	// hand the wrapped agent a writable overlay over its own permissions. guardTraceID here is
	// only the explicit --session-id (or ""), used as a legible file-name base; it is NOT the
	// resolved trace, which is finalized ~220 lines below and collapses to the constant "guard"
	// on an ordinary launch. The matching drop runs in finishGuardChildAndReport's terminal
	// region, and the id reaches the child via $FAK_GUARD_SESSION_ID — see guard_allow_scope.go.
	setGuardAllowSessionScopeID(guardAllowSessionScopeLaunchID(r.guardTraceID))
	armGuardAllowSessionScopeTeardown()
	// 1. Install the capability floor: an explicit --policy file wins; otherwise the embedded
	//    guard floor, unioned with the operator allow overlay. With NO floor the kernel
	//    default-denies every tool, so guard ALWAYS loads one, fail-loud. See guard_startup.go.
	r.effectiveResponseProfile, r.effectiveWorkProfile = "full", "standard"
	if rc := r.prepared.ResponseProfileCapture; rc != nil {
		r.effectiveResponseProfile = rc.OutputProfile
		r.effectiveWorkProfile = rc.WorkProfile
	}
	r.rt, r.floorSource, r.policyDigest, r.policyDur = loadGuardCapabilityFloor(*r.gf.policyPath, *r.gf.postureFlag, *r.gf.profileFlag, *r.gf.selfModifyFlag)
	configureGuardPromotionLedger(r.rt.Adjudicator.Complain, guardPromotionDefaultThreshold)
}

// enableAudit turns on the durable decision journal and reads the prior refusal carry.
func (r *launchRun) enableAudit() {
	// 1b. Default the durable DECISION JOURNAL on. fak guard is the disinterested
	//     referee; a tamper-evident, hash-chained record of every verdict is what
	//     lets an auditor confirm after the fact what the kernel allowed and blocked
	//     — the witness that makes the refereeing checkable rather than self-reported.
	//     So it is ON by default (announced in the banner, not silent). The kernel's
	//     EvDecide/EvDeny events on the proxy adjudication path are exactly what the
	//     journal records, so a guard session produces a populated ledger. Precedence:
	//     FAK_AUDIT_JOURNAL honored at boot wins; --audit off disables;
	//     --audit PATH or a repo-local per-session path otherwise. Enable BEFORE serving so
	//     the emitter is registered before the first decision crosses the floor.
	r.auditLabel, r.auditJournal = guardEnableAudit(*r.gf.auditPath, false)
	if r.auditJournal != nil {
		r.auditSeq0, _, _ = r.auditJournal.Stats()
		r.refusalCarryForward = guardReadPriorRefusalCarryForward(r.auditJournal.Path(), r.guardTraceID, guardFindReasonRoot())
	}
}

// resolveSources resolves --remote-serve, the fak router, and the local-model decision.
func (r *launchRun) resolveSources() {
	gf := r.gf
	// 2. --remote-serve sugar: run the guarded turn's INFERENCE on a lab box you chose.
	//    It is a one-name shorthand for the informal "treat a remote fak serve as a
	//    provider URL" chain (`--provider openai --base-url http://HOST:PORT/v1`): it
	//    forces the OpenAI-compatible wire and sets the base URL to the box, so the kernel
	//    still adjudicates locally while the model runs on the lab GPU. Resolve + validate
	//    it BEFORE binding anything so a typo or a down box fails loud, not mid-session.
	remoteBase, remoteErr := resolveGuardRemoteServe(*gf.remoteServe)
	if remoteErr != nil {
		fmt.Fprintf(os.Stderr, "fak guard: --remote-serve: %v\n", remoteErr)
		os.Exit(2)
	}
	r.remoteBase = remoteBase
	// --router (opt-in): the fak router is the model provider. Validated and preflighted
	// here, before --local/--gguf can rewrite the upstream flags and before anything binds;
	// the posture below then skips the subscription-OAuth resolution entirely. nil unless
	// --router was passed, so the default upstream path is unchanged.
	if *gf.useRouter {
		routerProvider, _ := r.launchPlan.resolveProvider(*gf.provider)
		ru, err := resolveGuardRouterUpstream(guardRouterInputs{
			provider: routerProvider, baseURL: *gf.baseURL, remoteServe: *gf.remoteServe, apiKeyEnv: *gf.apiKeyEnv,
			anthropicOAuth: *gf.anthropicOAuth, localAuto: *gf.localAuto, ggufPath: *gf.ggufPath,
			allowCleartext: *gf.routerAllowCleartext, modelFlag: *gf.model, routerModelMap: *gf.routerModelMap,
		}, os.Getenv)
		if err != nil {
			guardRouterFail(err)
		}
		if err := guardPreflightRouter(ru); err != nil {
			guardRouterFail(err)
		}
		r.routerUp = &ru
		if !*gf.quiet {
			fmt.Fprintln(os.Stderr, guardRouterBanner(ru))
		}
	}
	// --gguf turns the in-process gateway into a LOCAL in-kernel model server (fak runs
	// the model itself). Alone, the local model IS the upstream; with --alongside (or an
	// explicit --base-url) it serves ALONGSIDE the API upstream instead — the gateway's
	// dual planner routes requests addressed to the local model id in-kernel and proxies
	// everything else. Decide + validate up front, before binding or pulling weights.
	localModel, localAlongside, localConflict := guardLocalModelDecision(*gf.ggufPath, *gf.baseURL, remoteBase, *gf.alongside)
	if localConflict != "" {
		fmt.Fprintln(os.Stderr, "fak guard:", localConflict)
		os.Exit(2)
	}
	r.localModel = localModel
	r.localAlongside = localAlongside
	// The alias the operator typed (before resolution rewrites *ggufPath to a file path)
	// is the model id a client asks for to reach the local side in alongside mode.
	r.localAlias = strings.TrimSpace(*gf.ggufPath)
	r.localDetectDur = guardResolveLocalAuto(*gf.localAuto, localModel, *gf.quiet, remoteBase, gf.provider, gf.baseURL, gf.model)
	r.remotePreflightDur = guardCheckRemoteServe(remoteBase, *gf.baseURL, *gf.provider)
}

// resolveUpstream resolves the upstream wire and credential posture (local-only vs proxy).
func (r *launchRun) resolveUpstream() {
	gf := r.gf
	// 3. Resolve the upstream wire + credential posture: LOCAL-ONLY (--gguf without
	//    --alongside, where fak IS the upstream and there is no credential at all) vs the
	//    PROXY default (provider + base URL + API key, the Claude subscription-OAuth
	//    default, the per-request token re-resolver a long session needs, and the
	//    account-failover controls the gateway and the live status area consult later).
	//    The whole two-world resolution lives in guard_upstream_posture.go; a credential
	//    the wrapped agent could never repair still fails the launch there, before any
	//    spawn, exactly as it did inline.
	tUpstream := time.Now()
	launchProvider, launchProviderAutodetected := r.launchPlan.resolveProvider(*gf.provider)
	if r.remoteBase != "" {
		launchProviderAutodetected = false
	} else if r.routerUp == nil && strings.TrimSpace(*gf.baseURL) == "" && !r.localModel {
		launchProvider, *gf.model, launchProviderAutodetected = r.launchPlan.applyOpenCodeModelRoute(*gf.provider, launchProvider, *gf.model, launchProviderAutodetected)
	}
	r.providerAutodetected = launchProviderAutodetected
	r.posture = resolveGuardUpstreamPosture(guardUpstreamPostureInputs{
		command:        r.command,
		profile:        r.launchPlan.harnessProfile(),
		provider:       launchProvider,
		baseURL:        *gf.baseURL,
		remoteBase:     r.remoteBase,
		apiKeyEnv:      *gf.apiKeyEnv,
		anthropicOAuth: *gf.anthropicOAuth,
		oauthTokenEnv:  *gf.oauthTokenEnv,
		model:          *gf.model,
		codexHome:      *gf.codexHome,
		quiet:          *gf.quiet,
		localModel:     r.localModel,
		localAlongside: r.localAlongside,
		router:         r.routerUp,
	})
	r.upstreamResolveDur = time.Since(tUpstream)
}

// admitPosture admits the managed cache stance and validates the auth and budget flags.
func (r *launchRun) admitPosture() {
	gf := r.gf
	p := r.posture
	r.stance, r.pathLookupDur = admitGuardManagePosture(r.guardSetFlags, p.up, p.resolvedBase, gf.ggufPath, gf.compactHistoryBudget, gf.elideStaleReads, gf.deferColdTools, gf.managedCache, r.localModel, r.localAlongside, p.apiKey, p.oauthSource, p.keychainAPIKey, r.command)
	requireKey, ok := resolveRequiredKey(*gf.requireKeyEnv, os.Getenv)
	if !ok {
		fmt.Fprintf(os.Stderr, "fak guard: --require-key-env %s is set but empty — refusing to start a gateway with NO authentication (set it or drop the flag)\n", *gf.requireKeyEnv)
		os.Exit(2)
	}
	r.requireKey = requireKey
	validateGuardBudgetFlags(*gf.contextBudgetTokens, r.contextBudgetLimit, *gf.resetOnBudget, *gf.restartOnBudget, *gf.restartLimit, *gf.nativeAdmissionTokenBudget, r.maxDurationLimit)
}

// registerSession finalizes the trace id, mints the MCP bearer, records the session index
// and the interactive row. It returns the tombstone cleanup (nil when no row is recorded).
func (r *launchRun) registerSession() (cleanup func()) {
	gf := r.gf
	// Session durability (the file-backed registry restore + the git-backed leaseref
	// publish) is only useful for RESUME/DISPATCH of THIS session later — a plain
	// attended `fak guard -- claude` never reads it back. So GATE the whole block on an
	// actual signal that durability is wanted (#1833): an explicit --session-id (the
	// caller named a stable id to resume against) or --context-budget-tokens > 0 (budget
	// tracking implies the caller cares about this session's persisted drive state).
	// Neither set: skip it entirely — sessionDescriptorMeta/configureServeSessionDurability/
	// registerServeSessionDurability never run, so a default launch spawns zero git
	// subprocesses for this. guardTraceID itself never needs git: an explicit --session-id
	// is used verbatim; an ordinary non-durable launch keeps the process-local "guard" id;
	// and an implicitly named durable launch gets a fresh host/cwd/argv-derived id. The fresh
	// suffix is load-bearing: reusing "guard" would let the registry restore a previous run's
	// STOPPED/TIME_BUDGET_EXHAUSTED state into a brand-new --max-duration launch.
	r.guardDurabilityWanted = r.guardSetFlags["session-id"] || r.contextBudgetLimit > 0 || r.maxDurationLimit > 0 || r.hasGuardBudgetEnvelope || r.hasGuardResourceBudget
	r.guardTraceID = resolveGuardSessionID(r.guardTraceID, r.guardDurabilityWanted, session.DescriptorMeta{
		CacheKey: sessionCacheKey(sessionDurabilityHost(), sessionWorkingDir(), "", r.command),
	}, newGuardLaunchNonce())
	if *gf.mcpRegister && guardSupportsMCPRegistration(r.command) {
		var err error
		r.guardMCPSessionBearer, err = newGuardMCPSessionBearer()
		if err != nil {
			fmt.Fprintln(os.Stderr, "fak guard:", err)
			os.Exit(1)
		}
	}
	if err := installGuardDevAttestation(r.guardTraceID, *gf.policyPath); err != nil {
		fmt.Fprintln(os.Stderr, "fak guard: development lease attestation refused:", err)
		os.Exit(2)
	}
	maybeRecordGuardSessionIndex(r.auditJournal, r.guardTraceID, r.command, time.Now())
	// Record the operator-owned terminal session before its child starts. Normal
	// return appends a tombstone; WT/RDP teardown cannot run the defer, leaving an
	// actuator-ready crash row independent of the terminal host.
	if guardOwnsInteractiveTerminal() {
		cwd, _ := os.Getwd()
		row := guardsessions.NewInteractiveRow(r.guardTraceID, r.prepared.AgentName, os.Getpid(), cwd, r.auditJournal.Path(), "", time.Now(), r.command, *gf.hostRecovery)
		if err := recordInteractiveSessionRows(row); err != nil && !*gf.quiet {
			fmt.Fprintf(os.Stderr, "fak guard: interactive session registry start: %v\n", err)
		}
		// #5400: this row is recorded BEFORE the listener binds, so it cannot carry the
		// gateway address yet. Register it for the post-bind stamp below; the republish goes
		// through the SAME recorder, so the machine control-plane mirror gets it too, and it
		// updates `row` in place so the deferred tombstone keeps the same fields.
		trackGuardSessionGatewayPublish(&row, recordInteractiveSessionRows)
		cleanup = func() {
			if err := recordInteractiveSessionRows(row.Ended(time.Now())); err != nil && !*gf.quiet {
				fmt.Fprintf(os.Stderr, "fak guard: interactive session registry exit: %v\n", err)
			}
		}
	}
	return cleanup
}

// applyBudgetEnvelope arms the wall-clock and token budget for this trace and builds the
// budget restarter.
func (r *launchRun) applyBudgetEnvelope() {
	gf := r.gf
	// Wall-clock budget (issue #1584): an INDEPENDENT axis from --context-budget-tokens
	// above — a managed run may be fine on tokens but out of real time, or vice versa.
	// StartTimeBudget both configures the envelope and arms the clock at the current
	// instant, so `fak session status` can report remaining wall-clock time from the very
	// first turn. This governs the SAME guardTraceID the token budget above does; a hidden
	// restart driven by --restart-on-budget re-arms this trace's clock via the ordinary
	// Recontinue path (RecontinueAt), which carries the accumulated elapsed time forward
	// rather than resetting it to zero — see internal/session/timebudget.go.
	var contextOverride *int
	if r.guardSetFlags["context-budget-tokens"] {
		contextOverride = gf.contextBudgetTokens
	}
	applyGuardSessionBudgetEnvelope(serveSessions, r.guardTraceID, r.guardBudgetEnvelope, r.hasGuardBudgetEnvelope, contextOverride, r.contextBudgetLimit, r.maxDurationLimit, time.Now())
	if r.hasGuardResourceBudget && serveSessions != nil {
		serveSessions.SetResourceBudget(r.guardTraceID, r.guardResourceBudget)
	}
	restarter := newGuardBudgetRestarter(*gf.restartOnBudget, r.contextBudgetLimit, *gf.restartLimit, *gf.restartSeedDir, os.Stderr)
	restarter.seedHandback = *gf.restartSeedHandback
	r.restartEnabled = restarter.Enabled()
	r.onBudgetExhausted = restarter.OnBudgetExhausted
	r.superviseChild = func(rotation *guardRotationRuntime, spawnMeta guardChildSpawnMetadata, dumpStartupOnLaunchFail bool) {
		deadlineCfg := normalizeGuardDeadlineSettings(r.maxDurationLimit, *gf.softDeadlineLead, *gf.commitGracePeriod, *gf.childStopGrace)
		runGuardChildSupervisedAndReport(r.command, r.injected, r.posture.pinUpstream, r.posture.credPath, rotation, spawnMeta, r.wire.sessionStartInstall.StatePath, restarter, deadlineCfg, r.wireErrors, r.srv, r.cancel, r.serveErr, *r.gf.quiet, r.auditJournal, r.auditSeq0, r.guardTraceID, r.prepared.AgentName, r.posture.up, *r.gf.dojoMode, r.resSampler, dumpStartupOnLaunchFail, r.startupProgress)
	}
	// DEFER the durability setup's git spawns (sessionStartSHA's `git rev-parse HEAD` and
	// PublishSession's `git hash-object -w` + `git update-ref`) until AFTER the gateway is
	// bound and MarkReady()'d (see the goroutine below, right after srv.MarkReady()) rather
	// than blocking the critical path between flag-parse and the agent exec. The register/
	// publish path is already best-effort (sessionDurability.publishBestEffort logs and
	// continues on failure), so running it a few hundred ms late is safe; guardTraceID
	// above is fixed synchronously so the deferred registration publishes under the exact
	// id the gateway is already using as DefaultTraceID.
}

// loadInKernel loads the local in-kernel model (--gguf) before the listener binds and
// returns its release func (nil when no model was loaded).
func (r *launchRun) loadInKernel() (release func()) {
	// 3b. LOCAL in-kernel model (--gguf): resolve the alias/URI (downloading on demand),
	//     pick the decode backend, and load the weights + tokenizer through the SAME serve
	//     loaders `fak serve --gguf` uses — so a name works here exactly as it does there.
	//     Done BEFORE binding so a load failure (or a download) is a clean fail-loud, not a
	//     bound-but-broken gateway. nil/false in the proxy path leaves gateway.New
	//     byte-for-byte the pre-existing behavior.
	r.lk = loadGuardManageInKernel(r.localModel, r.localAlongside, r.localAlias, r.contextBudgetLimit, r.guardNativeConfig, r.gf.ggufPath, r.gf.tokPath, r.gf.gpuBackend, r.gf.metalFlag, r.gf.quiet, r.gf.speculativeMode, r.gf.bannerFlag)
	return r.lk.release
}

// bindListener binds the gateway listener up front so the real port is known before the
// child is wired.
func (r *launchRun) bindListener() {
	// 4. Bind the listener up front so the real port is known BEFORE we wire the child,
	//    and so there is no bind race between serving and exec. Serve(ctx, ln) accepts
	//    immediately on the goroutine below.
	listenAddr := strings.TrimSpace(*r.gf.addr)
	if listenAddr == "" {
		listenAddr = "127.0.0.1:0" // an OS-picked free loopback port.
	}
	tListen := time.Now()
	ln, err := net.Listen("tcp", listenAddr)
	must(err)
	// Harness network tracking (#2049): wrap the gateway listener so the wire bytes it
	// SERVES (the child↔gateway traffic the proxy carries, plus any /metrics scrape) are
	// tallied for the kernel half's network axis — WITNESSED in-process, cross-platform,
	// no privileged per-process socket accounting. Only when resource stats are on, so the
	// default path keeps its listener byte-for-byte. Addr/Close delegate via embedding.
	if *r.gf.resourceStats {
		r.netCounter = harnessres.NewCountingListener(ln)
		ln = r.netCounter
	}
	r.listenDur = time.Since(tListen)
	r.ln = ln
	r.gwURL = "http://" + ln.Addr().String()
	// #5400: mint THIS session's read-scoped observability bearer here, before the gateway is
	// built, because it is a gateway.Config field AND the token published with gwURL into the
	// guard-session index. The gateway honors it only on /healthz, /debug/vars and /metrics,
	// so the published credential can read this session's status and can never steer it.
	r.guardReadBearer = newGuardReadBearer()
	// A gateway bound BEYOND loopback with no required key is an UNAUTHENTICATED kernel
	// reachable off-host. `fak serve` warns about this in ListenAndServe, but guard binds
	// its own listener and calls Serve() directly (to know the port up front), which skips
	// that check — so re-assert it here rather than let the warning silently vanish.
	if r.requireKey == "" && !guardLoopbackOnly(ln.Addr().String()) {
		fmt.Fprintf(os.Stderr, "fak guard: WARNING — binding %s with no --require-key-env: the kernel gateway is reachable off-host with NO authentication. Bind a loopback --addr or set --require-key-env.\n", ln.Addr().String())
	}
}

// bootPhases builds the boot timeline and the per-launch gateway observers.
func (r *launchRun) bootPhases() {
	// Boot timeline for THIS guard process (mirrors fak serve's StartupPhases,
	// internal/gateway/startup.go): flag-parse and policy-load always fire; the rest are
	// zero-and-omitted when their flag wasn't used, so a plain `fak guard -- claude` launch
	// reports a short, honest phase list rather than a wall of zero-duration rows.
	r.startupPhases = guardBootStartupPhases(r.parseDur, r.policyDur, r.localDetectDur, r.remotePreflightDur, r.upstreamResolveDur, r.pathLookupDur, r.lk.loadPhase, r.lk.tokenizerLoadDur, r.listenDur)
	r.gatewayModel = guardCodexGatewayModelForProfile(r.launchPlan.harnessProfile(), *r.gf.model, r.posture.up)
	r.wireErrors = &guardWireErrorGauge{}
	r.observeUpstreamResponse = guardLaunchUpstreamObserver(r.command)
	// Pin the compaction anchor mode this launch runs under for the durable per-session
	// compaction-health witness (#3152). Stamped here, next to the CompactAnchorHead the
	// gateway is about to be built with, so the row can never disagree with the server; the
	// exit funnel reads it when it writes the witness.
	setGuardCompactionAnchorMode(*r.gf.compactAnchorHead)
}

// bindGateway constructs the managed gateway and attaches its admission, lane, and
// model-load wiring.
func (r *launchRun) bindGateway() {
	gf := r.gf
	p := r.posture
	lk := r.lk
	// Launch-time lane designation (#3707/#3708/#3709): --lane wins, then the
	// coordinator-controlled spawn env the dispatcher already sets for fleet
	// workers. Resolved BEFORE the gateway binds so the served Meta and the
	// startup log can never disagree about which lane this session runs under.
	sessionLane := resolveGuardLaunchLane(gf)
	if sessionLane != "" {
		r.gwLogf("guard: session lane designated at launch: %s (test-lane floors resolve this lane for every served tool call)", sessionLane)
	}
	// Gateway lease-admission posture (--workspace-admission): an explicit mode
	// (flag or FAK_WORKSPACE_ADMISSION) wins; the legacy permissive bool resolves
	// to permissive; otherwise the going-forward open default. An unknown token
	// already failed loud at flag-parse time; New re-validates defensively.
	wsAdmissionMode, err := resolveWorkspaceAdmission(*gf.workspaceAdmission, *gf.workspaceAdmissionPermissive)
	if err != nil {
		fmt.Fprintln(os.Stderr, "fak guard:", err)
		os.Exit(2)
	}
	reloadPolicy, rollbackPolicy := guardPolicyReloaderPair(*gf.policyPath)
	r.srv = newGuardManageGateway(gf, guardManageGatewayInputs{
		wsAdmissionMode: wsAdmissionMode, sessionLane: sessionLane, gatewayModel: r.gatewayModel,
		resolvedBase: p.resolvedBase, up: p.up, apiKey: p.apiKey,
		loopbackOnly:     guardLoopbackOnly(r.ln.Addr().String()),
		badRequestNotify: guardUpstreamBadRequestAuditNotify(r.auditJournal, r.guardTraceID),
		failureObserver:  guardUpstreamFailureObserver(r.auditJournal, r.guardTraceID, r.wireErrors, r.gwLogf, debugStatsSink(r.prepared.DebugStatsStderr)),
		guardTraceID:     r.guardTraceID, wireErrors: r.wireErrors, observeUpstreamResponse: r.observeUpstreamResponse,
		apiKeyFunc: p.apiKeyFunc, extraHeaders: p.extraHeaders, extraHeadersFunc: p.extraHeadersFunc,
		pinUpstream: p.pinUpstream, modelTiers: p.modelTiers, accountFailoverFunc: p.accountFailoverFunc, transientTargetFunc: p.transientTargetFunc,
		inKernelModel: lk.model, inKernelTok: lk.tok, inKernelQ4K: lk.q4k,
		inKernelPlanner: r.guardNativeConfig.Planner, localAlias: r.localAlias, chatBackend: lk.chatBackend,
		useMetal: lk.useMetal, resolvedSpeculative: lk.speculative, requireKey: r.requireKey,
		guardReadBearer: r.guardReadBearer, toolFloorDenies: r.rt.Adjudicator.NeverAdmits, onBudgetExhausted: r.onBudgetExhausted,
		contextBudgetLimit: r.contextBudgetLimit, refusalCarryForward: r.refusalCarryForward, startTime: r.t0,
		startupPhases: r.startupPhases, gwLogf: r.gwLogf, debugStatsf: debugStatsSink(r.prepared.DebugStatsStderr),
		stance: r.stance, guardMCPSessionBearer: r.guardMCPSessionBearer, reloadPolicy: reloadPolicy, rollbackPolicy: rollbackPolicy,
	})
	if wd, wdErr := os.Getwd(); wdErr == nil {
		_, _ = armGuardToolprocReuse(r.srv, *gf.toolprocReuse, guardLoopbackOnly(r.ln.Addr().String()), wd)
	} else {
		_, _ = armGuardToolprocReuse(r.srv, *gf.toolprocReuse, guardLoopbackOnly(r.ln.Addr().String()), "")
	}
	if lk.loadProfile != nil {
		r.srv.SetModelLoadProfile(lk.loadProfile)
	}
	// LOCAL in-kernel model (--gguf, #10597): install the operator's
	// --native-admission-token-budget on the managed gateway exactly as `fak serve`
	// does, so a harness whose first prompt exceeds the default 8192 (opencode 1.18's
	// ~45k-token floor) is admitted instead of 429-shed every turn. The condition
	// mirrors gateway.New's auto-attach (in-kernel model + tokenizer, no proxy
	// upstream): alongside/remote/base-url seats keep the prior behavior byte-for-byte.
	if lk.model != nil && lk.tok != nil && strings.TrimSpace(p.resolvedBase) == "" {
		controller, admissionNote, err := newGuardNativeAdmissionController(r.commandName, *gf.nativeAdmissionTokenBudget)
		must(err)
		r.srv.SetAdmissionController(controller)
		r.srv.AddStartupMessages(admissionNote)
	}
}

// startSignals ignores Ctrl-C in the parent, builds the launch context, and starts the
// allow watcher. The returned cancel joins the watcher before the scope drop.
func (r *launchRun) startSignals() {
	// 4. Serve in the background. The gateway lives EXACTLY as long as the child: its
	//    context is cancelled when the agent exits. We deliberately do NOT tear it down
	//    on Ctrl-C — that interrupt belongs to the interactive child (it cancels a turn),
	//    so the parent IGNORES it and stays alive (which is what keeps the gateway up).
	//    Cross-platform: on Unix the freshly exec'd child resets to SIG_DFL and installs
	//    its own SIGINT handler; on Windows the console delivers CTRL_C_EVENT to every
	//    process in the group, so the child receives and handles its own either way.
	signal.Ignore(os.Interrupt)
	ctx, cancel := context.WithCancel(context.Background())
	stopAllowWatcher := startGuardAllowWatcher(ctx, guardPolicyReloader(*r.gf.policyPath), *r.gf.quiet)
	// Cancel synchronously joins the watcher before finishGuardChildAndReport drops
	// session scope (including quarantine). A defer alone misses its os.Exit paths.
	cancelContext := cancel
	cancel = func() {
		cancelContext()
		stopAllowWatcher()
	}
	r.ctx = ctx
	r.cancel = cancel
}

// startFleet installs the fleet provider and arms the control bus. It returns the stop func.
func (r *launchRun) startFleet() (stop func()) {
	fleetLogf := fleetspine.Logf(nil)
	// Compact/animated attended startup owns a hard pre-child output budget. Fleet
	// discovery is best-effort operational detail and remains visible in the full
	// startup report/logs; it must not independently scroll the child UI.
	if !*r.gf.quiet && r.prepared.BannerMode == guardBannerFull {
		fleetLogf = func(format string, args ...any) {
			fmt.Fprintf(os.Stderr, "fak guard: "+format+"\n", args...)
		}
	}
	installGuardFleetProvider(r.srv, r.ctx, fleetLogf)
	// Arm the CONTROL bus (guard_fleetbus.go) — distinct from the display pane above:
	// the provider answers "what does this box look like", this answers "and here is
	// something that can be told to change". Armed here, beside the pane and BEFORE
	// Serve, because nothing this guard can apply depends on the gateway being healthy:
	// the lifecycle ops write the process-wide session table, and seat-refresh is
	// registry-and-disk work. Waiting for MarkReady would therefore hide a guard that
	// is genuinely applyable, and a control point that refuses FLEETBUS_NO_TARGET
	// against a booting fleet is correct about the roster and wrong about the world.
	// The other direction is bounded and honest: a guard that announces and then dies
	// before ready ages out of the roster within one TTL, and until it does it folds as
	// OUTSTANDING — "addressed, never answered" — never as an apply.
	// --fleet-bus=false makes this a total no-op.
	stopGuardFleetBus := startGuardFleetBus(r.ctx, r.gf.fleetBus.enabled, r.gf.fleetBus.dir, r.gf.fleetBus.id, r.gf.fleetBus.interval, r.prepared.BannerMode != guardBannerFull)
	return stopGuardFleetBus
}

// serveAndReady serves the gateway in the background, waits for health, marks it ready,
// and publishes the session gateway into the guard-session index.
func (r *launchRun) serveAndReady() {
	r.serveErr = make(chan error, 1)
	srv, ctx, ln := r.srv, r.ctx, r.ln
	go func() { r.serveErr <- srv.Serve(ctx, ln) }()

	if err, consumed := guardWaitHealthy(r.gwURL, r.serveErr, 5*time.Second); err != nil {
		r.cancel()
		if !consumed {
			<-r.serveErr // Serve returns once cancel() fires; drain it so no goroutine leaks.
		}
		fmt.Fprintf(os.Stderr, "fak guard: gateway did not become ready: %v\n", err)
		os.Exit(1)
	}
	r.srv.MarkReady()

	// PUBLISH this session's gateway into the guard-session index (#5400) — the producer
	// half of cross-process discovery. Placed HERE, after guardWaitHealthy + MarkReady,
	// because that is the first instant the address is both known and actually answering:
	// publishing at bind time would advertise a URL that 503s, and publishing later would
	// leave `fak session status` blind for the whole startup window. Best-effort by the same
	// contract as the launch append — a failed republish leaves the launch row intact (the
	// session simply stays unreachable cross-process) and never blocks the agent.
	if _, perrs := publishGuardSessionGateway(r.gwURL, r.guardReadBearer); len(perrs) > 0 && !*r.gf.quiet {
		for _, perr := range perrs {
			fmt.Fprintf(os.Stderr, "fak guard: guard-session gateway publish: %v\n", perr)
		}
	}
}

// attachSession wires the live accounts/nodes endpoints, the account rehome route, the
// resource sampler, and the logvault metrics onto the ready gateway.
func (r *launchRun) attachSession() {
	p := r.posture
	// Feed the live accounts+nodes status area (`fak info` / /debug/vars): which Claude
	// seats and which serving nodes THIS session uses. The provider is a pull source
	// (re-read per scrape) so a mid-session account failover's active/walled marks stay
	// live; the serving-node list is resolved once from the boot upstream posture. See
	// guard_endpoints.go. guardActiveAccountDir is nil on a non-subscription session, so
	// the accounts half is simply absent there while the nodes still render.
	guardActiveAccountDir, guardWalledAccounts := p.activeAccountDir, p.walledAccounts
	r.srv.SetSessionEndpointsProvider(newGuardEndpointsProvider(guardActiveAccountDir, guardWalledAccounts, guardEndpointNodes{
		provider:     p.up,
		resolvedBase: p.resolvedBase,
		remoteServe:  r.remoteBase != "",
		localModel:   r.localModel,
		localAlong:   r.localAlongside,
		localAlias:   r.localAlias,
	}))
	// Operator seat switch (POST /v1/fak/account/rehome, `fak accounts rehome`): the
	// on-demand form of the account failover. Wired only when the failover state exists
	// (pinned Claude subscription with a resolvable home root); everywhere else the
	// route stays inert (404). See guard_account_failover.go / gateway/account_rehome.go.
	guardAccountRehome := p.accountRehome
	if guardAccountRehome != nil {
		r.srv.SetAccountRehomeFunc(guardAccountRehome)
	}
	// First-class harness resource tracking (epic #2044): start sampling THIS process's
	// own hardware-resource use (CPU/RSS/IO — the guard process hosts the in-process
	// gateway on the same PID, so this covers the whole kernel half) now that the gateway
	// is ready and before the agent takes the terminal. The wrapped child (the agent half)
	// is folded from its exit state in finishGuardChildAndReport. nil when disabled, which
	// every downstream call tolerates.
	r.resSampler = startGuardResourceSampler(*r.gf.resourceStats, r.netCounter, r.lk.chatBackend, r.srv)
	// Vault observability (#2455): expose the three fak_logvault_* gauges on the
	// gateway's /metrics when a capture vault exists on this box, so an operator can
	// see last-capture age, footprint, and verify mismatches where they already
	// scrape — and a forced verify mismatch surfaces within one capture cycle. Each
	// value is WITNESSED (folded from logvault's own hash-chained manifest + a
	// bounded mirror re-hash); pull-only, rendered per scrape. Wired only when a
	// vault manifest is present so boxes without a vault emit no phantom family.
	installGuardLogvaultMetrics(r.srv)
}

// startDurabilityAndSplit runs the deferred session durability publish, opens the 20%
// info pane when split mode is on, and logs the dojo episode start.
func (r *launchRun) startDurabilityAndSplit() {
	gf := r.gf
	// Deferred session durability (#1833): only now — after the gateway is bound and
	// ready, off the critical path to the agent exec — do the git-spawning setup for an
	// opted-in durable session (guardDurabilityWanted, decided above from --session-id /
	// --context-budget-tokens). sessionDescriptorMeta() shells out to `git rev-parse HEAD`
	// and registerServeSessionDurability's PublishSession shells out to `git hash-object -w`
	// + `git update-ref` — three subprocess spawns that used to sit unconditionally between
	// flag-parse and the child exec. Running them in a background goroutine here means a
	// slow or failing git (a huge repo, a detached worktree, no git on PATH) can never delay
	// the agent's first byte; every failure path already routes through stderr warnings
	// (configureServeSessionDurability/registerServeSessionDurability) or
	// publishBestEffort's warnf, so a late or failed write is observable but never fatal.
	startGuardDurabilityPublish(r.guardDurabilityWanted, r.guardTraceID, r.command, sessionDescriptorMeta)
	// Default-launch UI: open the 20% `fak info` pane beside the (inline) 80% agent pane, so
	// fak's live cache economy + floor safety counters stay visible the whole session instead
	// of Claude's full-screen repaint hiding them. AUTO fires only for an attended interactive
	// launch inside a multiplexer and is a pure no-op everywhere else, so a bad value is the
	// only failure here. The gateway is up (MarkReady), so gwURL is live for the pane to poll;
	// the pane is opened BEFORE the agent takes the terminal. FAK_GUARD_SPLIT marks the spawned
	// pane + child so a nested guard never re-splits.
	if splitOn, splitErr := guardSplitEnabled(*gf.splitMode, os.Getenv, cmdGuardStdinInteractive(), r.launchPlan.interactive()); splitErr != nil {
		r.cancel()
		fmt.Fprintf(os.Stderr, "fak guard: %v\n", splitErr)
		os.Exit(2)
	} else if splitOn {
		os.Setenv("FAK_GUARD_SPLIT", "1")
		openGuardInfoPane(os.Stderr, os.Getenv, *gf.splitWhere, r.gwURL, *gf.splitInterval)
	}
	// If --dojo is enabled, log the start of a live dojo episode.
	if *gf.dojoMode {
		if err := logDojoEpisodeStart("guard"); err != nil {
			fmt.Fprintf(os.Stderr, "fak guard: --dojo episode logging failed: %v (continuing without dojo)\n", err)
		}
	}
}

// wireChildHooks injects the gateway URL and the lifecycle IPC into the child env and
// installs the child-side hook wiring. It returns the lifecycle IPC closer (nil when the
// IPC is unavailable).
func (r *launchRun) wireChildHooks() (closeIPC func()) {
	// 5. Wire the child: inject ONLY the gateway URL into the child's environment —
	//    never the parent shell, never settings.json. A `claude` in another terminal is
	//    untouched.
	r.injected = guardInjectedEnv(r.posture.up, *r.gf.envName, r.gwURL)
	lifecycleIPC, lifecycleErr := startGuardLifecycleServer(r.srv)
	if lifecycleErr == nil {
		closeIPC = func() { lifecycleIPC.Close() }
		r.injected = append(r.injected, lifecycleIPC.Env()...)
	} else {
		fmt.Fprintf(os.Stderr, "fak guard: lifecycle IPC unavailable; external hooks will use /metrics fallback: %v\n", lifecycleErr)
	}
	r.installersStarted = time.Now()
	r.wire = cmdManageChildHookWiring(guardManageHookInputs{
		gf: r.gf, cancel: r.cancel, command: r.command, injected: r.injected, launchPlan: r.launchPlan,
		gwURL: r.gwURL, guardTraceID: r.guardTraceID, setFlags: r.guardSetFlags,
	})
	r.command, r.injected, r.launchPlan = r.wire.command, r.wire.injected, r.wire.launchPlan
	return closeIPC
}

// childInstallers installs the Codex, Codex-auth, and Pi child stages. It rebinds
// r.cancel and sets r.cleanupPi when the Pi extension was applied.
func (r *launchRun) childInstallers() {
	gf := r.gf
	// First-class `fak guard -- codex`: Codex reads custom upstreams from `-c` provider overrides,
	// not OPENAI_BASE_URL. Repoint only Codex children, after the Claude-specific hook installers
	// have had a chance to no-op.
	command, codexInstall := installGuardCodexConfigForProfile(r.command, r.launchPlan.harnessProfile(), *gf.codexConfig, r.gwURL, *gf.apiKeyEnv, *gf.codexHome)
	r.command = command
	if *gf.approveForMe && len(r.command) > 0 && r.launchPlan.isCodex() {
		r.command = configureGuardCodexApproveForMe(r.command)
	}
	r.launchPlan = r.launchPlan.withExecutableCommand(r.command)
	if codexInstall.Applied && r.posture.pinUpstream && r.posture.up == "openai-responses" && strings.TrimSpace(r.posture.oauthSource) != "" {
		codexInstall.AuthMode = "chatgpt"
		codexInstall.AuthSource = r.posture.oauthSource
	}
	var codexAuthEnv [][2]string
	var codexAuthErr error
	if r.routerUp != nil && codexInstall.Applied {
		codexAuthEnv, codexAuthErr = guardCodexAuthEnv(codexInstall, "", true, func(string) string { return "" })
	} else {
		codexAuthEnv, codexAuthErr = guardCodexAuthEnv(codexInstall, r.posture.apiKey, r.localModel && !r.localAlongside, os.Getenv)
	}
	if codexAuthErr != nil {
		r.cancel()
		fmt.Fprintln(os.Stderr, "fak guard:", codexAuthErr)
		os.Exit(2)
	}
	r.injected = append(r.injected, codexAuthEnv...)
	// First-class `fak guard -- pi`: Pi speaks the Anthropic wire but reads baseUrl from provider
	// config, so the env repoint cannot route it. Pi-only; no-ops for every other child.
	piCommand, piInstall, err := installGuardPiExtension(r.command, *gf.piExtension, r.gwURL)
	if err != nil {
		abortChildWiring(r.cancel, "Pi extension setup", err, 1)
	}
	r.command = piCommand
	r.installView = func(view *guardStartupView) {
		view.codexInstall = codexInstall
		view.piInstall = piInstall
	}
	if piInstall.Applied {
		// finishGuardChildAndReport ends with os.Exit, so defer alone cannot cover the child
		// lifecycle. Bind cleanup to cancel (called synchronously before every terminal exit)
		// and retain the defer for setup paths that return normally. The once keeps both safe.
		var piCleanupOnce sync.Once
		cleanupPi := func() {
			piCleanupOnce.Do(func() {
				if err := cleanupGuardPiExtension(piInstall); err != nil {
					fmt.Fprintf(os.Stderr, "fak guard: Pi extension cleanup failed: %v\n", err)
				}
			})
		}
		r.cleanupPi = cleanupPi
		cancelGateway := r.cancel
		r.cancel = func() {
			cleanupPi()
			cancelGateway()
		}
	}
}

// mcpAndEnvTail runs the OpenCode/env tail, records the installer phase, registers the
// MCP surface, and rebinds r.cancel and r.cleanupMCP when MCP registration was applied.
func (r *launchRun) mcpAndEnvTail() {
	gf := r.gf
	r.command, r.injected, r.launchPlan, r.opencodeInstall = cmdManageChildEnvTail(r.command, r.injected, r.launchPlan, gf, r.gwURL, r.posture.up)
	// Live discovery (#1499): register fak's runtime self-query/memory/search surface
	// MCP tools into the wrapped Claude child by default, so a default `fak guard --
	// claude` session can reach them with no manual .mcp.json setup.
	r.srv.RecordStartupPhase("guard-installers", time.Since(r.installersStarted), "measured")
	mcpStarted := time.Now()
	var err error
	r.command, r.mcpInstall, err = installGuardMCPRegistrationWithAuth(r.command, *gf.mcpRegister, r.gwURL, r.guardMCPSessionBearer, r.requireKey)
	r.srv.RecordStartupPhase("mcp-registration", time.Since(mcpStarted), "measured")
	if err != nil {
		r.cancel()
		fmt.Fprintf(os.Stderr, "fak guard: MCP registration setup failed: %v\n", err)
		os.Exit(1)
	}
	if r.mcpInstall.Applied {
		// The generated config carries launch and gateway bearers. Remove it on every
		// normal terminal path; the guarded temp-dir reaper handles hard process death.
		var mcpCleanupOnce sync.Once
		cleanupMCP := func() {
			mcpCleanupOnce.Do(func() {
				if err := cleanupGuardMCPRegistration(r.mcpInstall); err != nil {
					fmt.Fprintf(os.Stderr, "fak guard: MCP registration cleanup failed: %v\n", err)
				}
			})
		}
		r.cleanupMCP = cleanupMCP
		cancelGateway := r.cancel
		r.cancel = func() {
			cleanupMCP()
			cancelGateway()
		}
	}
	if r.mcpInstall.Applied && r.mcpInstall.IsFak {
		r.injected = append(r.injected, [2]string{"FAK_MCP_CONFIG", r.mcpInstall.ConfigPath})
	}
}

// showStartup renders and registers the full startup report, spills the banner the
// launch asks for, and builds the startup progress indicator.
func (r *launchRun) showStartup() {
	gf := r.gf
	p := r.posture
	// Render the FULL startup report and register it on the gateway so the session serves it
	// back on demand for its whole life (`fak info --startup` / startup_report on /debug/vars),
	// then spill to the terminal RIGHT NOW only what bannerMode asks for. See guard_startup.go.
	view := guardStartupView{
		providerAutodetected: r.providerAutodetected,
		up:                   p.up,
		command:              r.command,
		gwURL:                r.gwURL,
		resolvedBase:         p.resolvedBase,
		remoteBase:           r.remoteBase,
		floorSource:          r.floorSource,
		policyDigest:         r.policyDigest,
		injected:             r.injected,
		responseProfile:      r.effectiveResponseProfile,
		workProfile:          r.effectiveWorkProfile,
		logLabel:             r.logLabel,
		auditLabel:           r.auditLabel,
		refusalCarryForward:  r.refusalCarryForward,
		localModel:           r.localModel,
		ggufPath:             *gf.ggufPath,
		preCompactInstall:    r.wire.preCompactInstall,
		stopHookInstall:      r.wire.stopHookInstall,
		handoffCfg:           r.wire.handoffCfg,
		opencodeInstall:      r.opencodeInstall,
		mcpInstall:           r.mcpInstall,
		debugStatsStderr:     r.prepared.DebugStatsStderr,
		debugStats:           *gf.debugStats,
		quiet:                *gf.quiet,
		pinUpstream:          p.pinUpstream,
		router:               r.routerUp,
		apiKey:               p.apiKey,
		apiKeyEnv:            *gf.apiKeyEnv,
		keychainAPIKey:       p.keychainAPIKey,
		oauthSource:          p.oauthSource,
		mcache:               r.stance,
		contextBudgetLimit:   r.contextBudgetLimit,
		guardTraceID:         r.guardTraceID,
		resetOnBudget:        *gf.resetOnBudget,
		restartOnBudget:      *gf.restartOnBudget,
		maxDurationLimit:     r.maxDurationLimit,
		auditJournal:         r.auditJournal,
		bannerMode:           r.prepared.BannerMode,
		upstreamTrustNote:    p.upstreamTrustNote,
		cloudRouteWaived:     p.cloudRouteWaived,
	}
	r.installView(&view)
	startupReport := renderGuardStartupReport(view)
	r.srv.SetStartupReport(startupReport)
	emitGuardStartupBanner(view, startupReport)
	r.startupProgress = newGuardStartupProgress(os.Stderr, !*gf.quiet && r.prepared.BannerMode != guardBannerOff, guardFdIsTerminal(int(os.Stderr.Fd())), guardStartupProgressDelay)
}

// nativeHooks seeds the task-manager origin and installs the managed native hooks. It
// returns done=true when the install failed and the launch has been aborted.
func (r *launchRun) nativeHooks() (done bool) {
	// Seed the guard child into the opt-in process task manager at origin, with the
	// durable policy/budget/Stop-ledger paths that already exist before launch.
	policyEvidence := guardPolicyOriginEvidencePath(r.guardTraceID, *r.gf.policyPath)
	budgetEvidence := writeGuardBudgetEnvelopeEvidence(r.guardTraceID, r.contextBudgetLimit, r.maxDurationLimit.String())
	registerGuardChildOriginTask(r.guardTraceID, r.prepared.AgentName, policyEvidence, resume.IdentityLedgerPath(resolveSweepRegDir("")), budgetEvidence, r.wire.stopHookInstall.StopsLedger)
	r.startupProgress.Phase("native-hook install")
	command, restoreNativeHooks, err := installManagedNativeHooksForProfile(r.command, r.launchPlan.harnessProfile())
	if err != nil {
		r.startupProgress.Abort()
		fmt.Fprintf(os.Stderr, "fak %s: install native hooks: %v\n", r.commandName, err)
		r.cancel()
		return true
	}
	r.command = command
	r.restoreNativeHooks = restoreNativeHooks
	r.launchPlan = r.launchPlan.withExecutableCommand(r.command)
	return false
}

// dispatch runs the wrapped agent under the supervised or plain child runner, after
// admitting the launch lease.
func (r *launchRun) dispatch() {
	// 6. Run the wrapped agent, then tear the gateway down and report the session.
	rotationRuntime := guardRotationRuntimeForProfile(r.launchPlan.harnessProfile(), r.resolvedRotateMode)
	spawnMeta := newGuardChildSpawnMetadata(r.guardTraceID, r.policyDigest, r.posture.up, r.rt, r.launchPlan)
	// On a genuine launch FAILURE, spill the full startup report to stderr — except under
	// --banner=full, which already streamed it at boot (avoid printing it twice).
	dumpStartupOnLaunchFail := guardDumpStartupOnLaunchFail(r.prepared.BannerMode)
	arbitrateLease, arbitrateErr := admitGuardLaunchLease(r.startupProgress, r.gf.arbitrateConfig)
	if arbitrateErr != nil {
		r.cancel()
		os.Exit(1)
	}
	if arbitrateLease != nil {
		defer arbitrateLease.Close()
	}
	r.startupProgress.Phase("broker/preparing child")
	// The supervised loop is required whenever the child must be interrupted mid-run:
	// a --restart-on-budget context restart OR a --max-duration wall-clock envelope that
	// must be ENFORCED (#2229). A --max-duration-only run routes here with a disabled
	// restarter (its events channel never fires), gaining only the time-budget ticker.
	if r.restartEnabled || r.maxDurationLimit > 0 {
		r.superviseChild(&rotationRuntime, spawnMeta, dumpStartupOnLaunchFail)
		return
	}
	runGuardChildAndReport(r.command, r.injected, r.posture.pinUpstream, r.posture.credPath, &rotationRuntime, spawnMeta, r.wire.sessionStartInstall.StatePath, r.wireErrors, r.srv, r.cancel, r.serveErr, *r.gf.quiet, r.auditJournal, r.auditSeq0, r.guardTraceID, r.prepared.AgentName, r.posture.up, *r.gf.dojoMode, r.resSampler, dumpStartupOnLaunchFail, r.startupProgress)
}
