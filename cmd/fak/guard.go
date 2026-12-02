package main

import (
	"context"
	_ "embed"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/accountobs"
	"github.com/anthony-chaudhary/fak/internal/appversion"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/fleetspine"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/goalpark"
	"github.com/anthony-chaudhary/fak/internal/guard"
	"github.com/anthony-chaudhary/fak/internal/guardsessions"
	"github.com/anthony-chaudhary/fak/internal/harnessres"
	"github.com/anthony-chaudhary/fak/internal/headroom"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/resume"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/toolcallcontrol"
)

func cmdGuard(argv []string) {
	cmdManageCommand("guard", argv)
}

func cmdManageCommand(commandName string, argv []string) {
	guardUsageStart = time.Now()
	guardUsageOnce = new(sync.Once)
	if routeGuardOperatorSubcommand(commandName, argv) {
		return
	}
	t0 := time.Now()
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
	fs := flag.NewFlagSet(commandName, flag.ExitOnError)
	gf := defineManageFlags(fs)
	guardHelpAll := guardArgvHasAll(argv)
	fs.Usage = func() { printGuardUsage(os.Stderr, fs, commandName, guardHelpAll) }
	argv = rewriteLegacyDenyAllArgs(argv)
	var fleetBusRewriteErr error
	argv, fleetBusRewriteErr = rewriteLegacyGuardFleetBusArgs(argv)
	if fleetBusRewriteErr != nil {
		fmt.Fprintln(os.Stderr, "fak guard:", fleetBusRewriteErr)
		os.Exit(2)
	}
	_ = fs.Parse(argv)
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
	guardNativeConfig := gf.guardNativeFlags.config()
	if *gf.childResourcePoll < 100*time.Millisecond {
		fmt.Fprintln(os.Stderr, "fak guard: --child-resource-poll must be at least 100ms")
		os.Exit(2)
	}
	headroomDebounce := gf.resolvedHeadroomDebounce()
	var guardResourceBudget session.ResourceBudget
	hasGuardResourceBudget := strings.TrimSpace(*gf.resourceBudgetSpec) != ""
	if hasGuardResourceBudget {
		var err error
		guardResourceBudget, err = session.ParseResourceBudget(*gf.resourceBudgetSpec)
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
		ResourceBudget:   guardResourceBudget,
	})
	launchPlan := newGuardLaunchPlan(fs.Args())
	setLaunchToolGrant(gf.allowTools)
	rotateSet := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "rotate" {
			rotateSet = true
		}
	})
	resolvedRotateMode, rotateErr := normalizeGuardRotateMode(*gf.rotateMode, rotateSet, launchPlan.interactive())
	if rotateErr != nil {
		fmt.Fprintln(os.Stderr, rotateErr)
		os.Exit(2)
	}
	// Boot-timeline instrumentation: mirror serve.go's StartupPhases (internal/gateway/startup.go)
	// so a slow `fak guard` launch is diagnosable from THIS session's own boot timeline instead of
	// only fak_gateway_startup_phase_duration_seconds on an ephemeral port that closes with the
	// session. Populated as each phase completes below; wired into gateway.Config near the bind.
	parseDur := time.Since(t0)
	var (
		localDetectDur     time.Duration
		remotePreflightDur time.Duration
		upstreamResolveDur time.Duration
		pathLookupDur      time.Duration
		tokenizerLoadDur   time.Duration
	)

	// Which flags did the operator set EXPLICITLY (vs leave at their default)? Used below so
	// an explicit --debug-stats can win over the interactive auto-suppress that keeps the
	// per-turn economy line out of an attended agent's full-screen UI.
	guardSetFlags := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { guardSetFlags[f.Name] = true })

	// Floor-aware compaction budget for EVERY guard launch (resolveGuardCompactBudget): a
	// Claude-Code system+tools floor sits at/above the lean 48k default, so TOTAL resident
	// (floor + conversation) is permanently past the budget — tripping the per-turn inversion
	// nudge (debug_stats) and the fleet's compact-runaway spawn-hold. On a headless worker the
	// cut then correctly bails under_budget (only the post-floor suffix is sheddable); on the
	// head-anchored interactive path the whole array is compactible, so it instead re-fires every
	// turn for a trivial shed and emits a `[fak] compacted` stub each time (#4888). Sizing keys
	// off the floor the launch carries, NOT the expose profile — an explicit operator budget wins.
	*gf.compactHistoryBudget = resolveGuardCompactBudget(
		*gf.compactHistoryBudget, guardSetFlags["compact-history-budget"])
	guardTraceID := strings.TrimSpace(*gf.sessionID)
	var guardBudgetEnvelope session.BudgetEnvelope
	hasGuardBudgetEnvelope := strings.TrimSpace(*gf.budgetEnvelopeSpec) != ""
	if hasGuardBudgetEnvelope {
		var err error
		guardBudgetEnvelope, err = session.ParseBudgetEnvelope(*gf.budgetEnvelopeSpec)
		if err != nil {
			fmt.Fprintf(os.Stderr, "fak guard: --budget-envelope: %v\n", err)
			os.Exit(2)
		}
	}
	contextBudgetLimit := *gf.contextBudgetTokens
	if hasGuardBudgetEnvelope && !guardSetFlags["context-budget-tokens"] && guardBudgetEnvelope.Budget.ContextTokensLeft > 0 {
		contextBudgetLimit = guardBudgetEnvelope.Budget.ContextTokensLeft
	}
	maxDurationLimit := *gf.maxDuration
	if hasGuardBudgetEnvelope && !guardSetFlags["max-duration"] && guardBudgetEnvelope.WallClockLimit() > 0 {
		maxDurationLimit = guardBudgetEnvelope.WallClockLimit()
	}
	applyGuardDeadlineEnvOverrides(gf.softDeadlineLead, gf.commitGracePeriod, gf.childStopGrace)
	deadlineCfg := normalizeGuardDeadlineSettings(maxDurationLimit, *gf.softDeadlineLead, *gf.commitGracePeriod, *gf.childStopGrace)

	// --split-dry-run is a pure PREVIEW: render the resolved 80/20 split plan and exit BEFORE
	// any gateway bind, pane spawn, or agent launch. The live gateway URL is not known yet (the
	// OS picks the port at bind time), so the preview shows a placeholder loopback URL — the
	// resolved multiplexer, geometry, and `fak info` argv shape are what the operator is
	// previewing, and those do not depend on the port.
	if *gf.splitDryRun {
		out, code := renderGuardInfoPaneDryRun(os.Getenv, *gf.splitWhere, "http://127.0.0.1:<gateway-port>", *gf.splitInterval)
		fmt.Fprint(os.Stdout, out)
		os.Exit(code)
	}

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

	if *gf.dumpPolicy {
		os.Stdout.Write(guardDefaultPolicyJSON)
		return
	}
	if *gf.dumpStrictPolicy {
		os.Stdout.Write(guardStrictPolicyJSON)
		return
	}

	// --replay-trace runs the guard end to end over a recorded fixture instead of
	// wrapping a live agent: it is the observable, no-API-key way to watch the floor
	// fire on a trace that leads to token work. It shares the SAME floor + gateway +
	// journal + summary as the live path (see guard_replay.go), so what it shows is what
	// a real session would do.
	if *gf.replayTrace != "" {
		os.Exit(runGuardReplay(*gf.replayTrace, *gf.replayWire, *gf.policyPath, *gf.auditPath, false, os.Stdout))
		return
	}

	preparedCommand := prepareGuardManagedCommand(fs, launchPlan, guardManagedCommandInputs{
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
		SetFlags:                guardSetFlags,
	})
	command := preparedCommand.Command
	responseProfileCapture := preparedCommand.ResponseProfileCapture
	launchPlan = preparedCommand.LaunchPlan
	agentName := preparedCommand.AgentName
	debugStatsStderr := preparedCommand.DebugStatsStderr
	bannerMode := preparedCommand.BannerMode

	// Observability sink for the gateway's structured per-request + per-verdict logs
	// (event=gateway_http_request / event=gateway_operation, each carrying the trace_id).
	// Default OFF (a no-op) so the wrapped agent's terminal stays clean; --log FILE (or
	// '-' for stderr) turns the full stream back on. /metrics, /debug/vars, and the
	// FAK_AUDIT_JOURNAL durable audit trail are independent of this — see the banner.
	gwLogf, logCloser, logLabel := guardLogSink(*gf.logPath, os.Stderr)
	if logCloser != nil {
		defer func() { _ = logCloser.Close() }()
	}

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
	setGuardAllowSessionScopeID(guardAllowSessionScopeLaunchID(guardTraceID))
	armGuardAllowSessionScopeTeardown()

	// 1. Install the capability floor: an explicit --policy file wins; otherwise the embedded
	//    guard floor, unioned with the operator allow overlay. With NO floor the kernel
	//    default-denies every tool, so guard ALWAYS loads one, fail-loud. See guard_startup.go.
	effectiveResponseProfile, effectiveWorkProfile := "full", "standard"
	if responseProfileCapture != nil {
		effectiveResponseProfile = responseProfileCapture.OutputProfile
		effectiveWorkProfile = responseProfileCapture.WorkProfile
	}

	rt, floorSource, policyDigest, policyDur := loadGuardCapabilityFloor(*gf.policyPath, *gf.postureFlag, *gf.profileFlag, *gf.selfModifyFlag)
	configureGuardPromotionLedger(rt.Adjudicator.Complain, guardPromotionDefaultThreshold)
	var err error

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
	auditLabel, auditJournal := guardEnableAudit(*gf.auditPath, false)
	var auditSeq0 uint64
	var refusalCarryForward []guardRefusalCarry
	if auditJournal != nil {
		auditSeq0, _, _ = auditJournal.Stats()
		refusalCarryForward = guardReadPriorRefusalCarryForward(auditJournal.Path(), guardTraceID, guardFindReasonRoot())
	}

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

	// --router (opt-in): the fak router is the model provider. Validated and preflighted
	// here, before --local/--gguf can rewrite the upstream flags and before anything binds;
	// the posture below then skips the subscription-OAuth resolution entirely. nil unless
	// --router was passed, so the default upstream path is unchanged.
	var routerUp *guardRouterUpstream
	if *gf.useRouter {
		routerProvider, _ := launchPlan.resolveProvider(*gf.provider)
		ru, err := resolveGuardRouterUpstream(guardRouterInputs{
			provider: routerProvider, baseURL: *gf.baseURL, remoteServe: *gf.remoteServe, apiKeyEnv: *gf.apiKeyEnv,
			anthropicOAuth: *gf.anthropicOAuth, localAuto: *gf.localAuto, ggufPath: *gf.ggufPath,
		}, os.Getenv)
		if err != nil {
			guardRouterFail(err)
		}
		if err := guardPreflightRouter(ru.origin); err != nil {
			guardRouterFail(fmt.Errorf("--router: the fak router at %s is not reachable: %v\n  start it with `fak serve`, or point FAK_AGENT_ROUTER_ORIGIN or --base-url at it", ru.origin, err))
		}
		routerUp = &ru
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
	// The alias the operator typed (before resolution rewrites *ggufPath to a file path)
	// is the model id a client asks for to reach the local side in alongside mode.
	localAlias := strings.TrimSpace(*gf.ggufPath)

	localDetectDur = guardResolveLocalAuto(*gf.localAuto, localModel, *gf.quiet, remoteBase, gf.provider, gf.baseURL, gf.model)

	remotePreflightDur = guardCheckRemoteServe(remoteBase, *gf.baseURL, *gf.provider)

	// 3. Resolve the upstream wire + credential posture: LOCAL-ONLY (--gguf without
	//    --alongside, where fak IS the upstream and there is no credential at all) vs the
	//    PROXY default (provider + base URL + API key, the Claude subscription-OAuth
	//    default, the per-request token re-resolver a long session needs, and the
	//    account-failover controls the gateway and the live status area consult later).
	//    The whole two-world resolution lives in guard_upstream_posture.go; a credential
	//    the wrapped agent could never repair still fails the launch there, before any
	//    spawn, exactly as it did inline.
	tUpstream := time.Now()
	launchProvider, launchProviderAutodetected := launchPlan.resolveProvider(*gf.provider)
	if remoteBase != "" {
		launchProviderAutodetected = false
	} else if strings.TrimSpace(*gf.baseURL) == "" && !localModel {
		launchProvider, *gf.model, launchProviderAutodetected = launchPlan.applyOpenCodeModelRoute(*gf.provider, launchProvider, *gf.model, launchProviderAutodetected)
	}
	posture := resolveGuardUpstreamPosture(guardUpstreamPostureInputs{
		command:        command,
		profile:        launchPlan.harnessProfile(),
		provider:       launchProvider,
		baseURL:        *gf.baseURL,
		remoteBase:     remoteBase,
		apiKeyEnv:      *gf.apiKeyEnv,
		anthropicOAuth: *gf.anthropicOAuth,
		oauthTokenEnv:  *gf.oauthTokenEnv,
		model:          *gf.model,
		codexHome:      *gf.codexHome,
		quiet:          *gf.quiet,
		localModel:     localModel,
		localAlongside: localAlongside,
		router:         routerUp,
	})
	upstreamResolveDur = time.Since(tUpstream)
	up, providerAutodetected, resolvedBase := posture.up, launchProviderAutodetected, posture.resolvedBase
	apiKey, pinUpstream, oauthSource := posture.apiKey, posture.pinUpstream, posture.oauthSource
	keychainAPIKey, credPath := posture.keychainAPIKey, posture.credPath
	apiKeyFunc, extraHeaders, extraHeadersFunc := posture.apiKeyFunc, posture.extraHeaders, posture.extraHeadersFunc
	accountFailoverFunc := posture.accountFailoverFunc
	transientTargetFunc := posture.transientTargetFunc
	guardActiveAccountDir, guardWalledAccounts := posture.activeAccountDir, posture.walledAccounts
	guardAccountRehome := posture.accountRehome

	stance, pathLookupDur := admitGuardManagePosture(guardSetFlags, up, resolvedBase, gf.ggufPath, gf.compactHistoryBudget, gf.elideStaleReads, gf.deferColdTools, gf.managedCache, localModel, localAlongside, apiKey, oauthSource, keychainAPIKey, command)

	requireKey, ok := resolveRequiredKey(*gf.requireKeyEnv, os.Getenv)
	if !ok {
		fmt.Fprintf(os.Stderr, "fak guard: --require-key-env %s is set but empty — refusing to start a gateway with NO authentication (set it or drop the flag)\n", *gf.requireKeyEnv)
		os.Exit(2)
	}
	validateGuardBudgetFlags(*gf.contextBudgetTokens, contextBudgetLimit, *gf.resetOnBudget, *gf.restartOnBudget, *gf.restartLimit, *gf.nativeAdmissionTokenBudget, maxDurationLimit)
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
	guardDurabilityWanted := guardSetFlags["session-id"] || contextBudgetLimit > 0 || maxDurationLimit > 0 || hasGuardBudgetEnvelope || hasGuardResourceBudget
	guardTraceID = resolveGuardSessionID(guardTraceID, guardDurabilityWanted, session.DescriptorMeta{
		CacheKey: sessionCacheKey(sessionDurabilityHost(), sessionWorkingDir(), "", command),
	}, newGuardLaunchNonce())
	guardMCPSessionBearer := ""
	if *gf.mcpRegister && guardSupportsMCPRegistration(command) {
		guardMCPSessionBearer, err = newGuardMCPSessionBearer()
		if err != nil {
			fmt.Fprintln(os.Stderr, "fak guard:", err)
			os.Exit(1)
		}
	}
	if err := installGuardDevAttestation(guardTraceID, *gf.policyPath); err != nil {
		fmt.Fprintln(os.Stderr, "fak guard: development lease attestation refused:", err)
		os.Exit(2)
	}
	maybeRecordGuardSessionIndex(auditJournal, guardTraceID, command, time.Now())
	// Record the operator-owned terminal session before its child starts. Normal
	// return appends a tombstone; WT/RDP teardown cannot run the defer, leaving an
	// actuator-ready crash row independent of the terminal host.
	if guardOwnsInteractiveTerminal() {
		cwd, _ := os.Getwd()
		row := guardsessions.NewInteractiveRow(guardTraceID, agentName, os.Getpid(), cwd, auditJournal.Path(), "", time.Now(), command, *gf.hostRecovery)
		if err := recordInteractiveSessionRows(row); err != nil && !*gf.quiet {
			fmt.Fprintf(os.Stderr, "fak guard: interactive session registry start: %v\n", err)
		}
		// #5400: this row is recorded BEFORE the listener binds, so it cannot carry the
		// gateway address yet. Register it for the post-bind stamp below; the republish goes
		// through the SAME recorder, so the machine control-plane mirror gets it too, and it
		// updates `row` in place so the deferred tombstone keeps the same fields.
		trackGuardSessionGatewayPublish(&row, recordInteractiveSessionRows)
		defer func() {
			if err := recordInteractiveSessionRows(row.Ended(time.Now())); err != nil && !*gf.quiet {
				fmt.Fprintf(os.Stderr, "fak guard: interactive session registry exit: %v\n", err)
			}
		}()
	}
	// Wall-clock budget (issue #1584): an INDEPENDENT axis from --context-budget-tokens
	// above — a managed run may be fine on tokens but out of real time, or vice versa.
	// StartTimeBudget both configures the envelope and arms the clock at the current
	// instant, so `fak session status` can report remaining wall-clock time from the very
	// first turn. This governs the SAME guardTraceID the token budget above does; a hidden
	// restart driven by --restart-on-budget re-arms this trace's clock via the ordinary
	// Recontinue path (RecontinueAt), which carries the accumulated elapsed time forward
	// rather than resetting it to zero — see internal/session/timebudget.go.
	var contextOverride *int
	if guardSetFlags["context-budget-tokens"] {
		contextOverride = gf.contextBudgetTokens
	}
	applyGuardSessionBudgetEnvelope(serveSessions, guardTraceID, guardBudgetEnvelope, hasGuardBudgetEnvelope, contextOverride, contextBudgetLimit, maxDurationLimit, time.Now())
	if hasGuardResourceBudget && serveSessions != nil {
		serveSessions.SetResourceBudget(guardTraceID, guardResourceBudget)
	}
	// DEFER the durability setup's git spawns (sessionStartSHA's `git rev-parse HEAD` and
	// PublishSession's `git hash-object -w` + `git update-ref`) until AFTER the gateway is
	// bound and MarkReady()'d (see the goroutine below, right after srv.MarkReady()) rather
	// than blocking the critical path between flag-parse and the agent exec. The register/
	// publish path is already best-effort (sessionDurability.publishBestEffort logs and
	// continues on failure), so running it a few hundred ms late is safe; guardTraceID
	// above is fixed synchronously so the deferred registration publishes under the exact
	// id the gateway is already using as DefaultTraceID.
	restarter := newGuardBudgetRestarter(*gf.restartOnBudget, contextBudgetLimit, *gf.restartLimit, *gf.restartSeedDir, os.Stderr)
	restarter.seedHandback = *gf.restartSeedHandback

	// 3b. LOCAL in-kernel model (--gguf): resolve the alias/URI (downloading on demand),
	//     pick the decode backend, and load the weights + tokenizer through the SAME serve
	//     loaders `fak serve --gguf` uses — so a name works here exactly as it does there.
	//     Done BEFORE binding so a load failure (or a download) is a clean fail-loud, not a
	//     bound-but-broken gateway. nil/false in the proxy path leaves gateway.New
	//     byte-for-byte the pre-existing behavior.
	lk := loadGuardManageInKernel(localModel, localAlongside, localAlias, contextBudgetLimit, guardNativeConfig, gf.ggufPath, gf.tokPath, gf.gpuBackend, gf.metalFlag, gf.quiet, gf.speculativeMode, gf.bannerFlag)
	if lk.release != nil {
		defer lk.release()
	}
	inKernelModel, inKernelTok, inKernelQ4K := lk.model, lk.tok, lk.q4k
	chatBackend, useMetal, resolvedSpeculative := lk.chatBackend, lk.useMetal, lk.speculative
	loadProfile, loadPhase := lk.loadProfile, lk.loadPhase
	tokenizerLoadDur = lk.tokenizerLoadDur

	// 4. Bind the listener up front so the real port is known BEFORE we wire the child,
	//    and so there is no bind race between serving and exec. Serve(ctx, ln) accepts
	//    immediately on the goroutine below.
	listenAddr := strings.TrimSpace(*gf.addr)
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
	var netCounter *harnessres.CountingListener
	if *gf.resourceStats {
		netCounter = harnessres.NewCountingListener(ln)
		ln = netCounter
	}
	listenDur := time.Since(tListen)
	gwURL := "http://" + ln.Addr().String()
	// #5400: mint THIS session's read-scoped observability bearer here, before the gateway is
	// built, because it is a gateway.Config field AND the token published with gwURL into the
	// guard-session index. The gateway honors it only on /healthz, /debug/vars and /metrics,
	// so the published credential can read this session's status and can never steer it.
	guardReadBearer := newGuardReadBearer()

	// A gateway bound BEYOND loopback with no required key is an UNAUTHENTICATED kernel
	// reachable off-host. `fak serve` warns about this in ListenAndServe, but guard binds
	// its own listener and calls Serve() directly (to know the port up front), which skips
	// that check — so re-assert it here rather than let the warning silently vanish.
	if requireKey == "" && !guardLoopbackOnly(ln.Addr().String()) {
		fmt.Fprintf(os.Stderr, "fak guard: WARNING — binding %s with no --require-key-env: the kernel gateway is reachable off-host with NO authentication. Bind a loopback --addr or set --require-key-env.\n", ln.Addr().String())
	}

	// Boot timeline for THIS guard process (mirrors fak serve's StartupPhases,
	// internal/gateway/startup.go): flag-parse and policy-load always fire; the rest are
	// zero-and-omitted when their flag wasn't used, so a plain `fak guard -- claude` launch
	// reports a short, honest phase list rather than a wall of zero-duration rows.
	startupPhases := guardBootStartupPhases(parseDur, policyDur, localDetectDur, remotePreflightDur, upstreamResolveDur, pathLookupDur, loadPhase, tokenizerLoadDur, listenDur)
	gatewayModel := guardCodexGatewayModelForProfile(launchPlan.harnessProfile(), *gf.model, up)

	wireErrors := &guardWireErrorGauge{}
	parkStore := goalpark.Store{Dir: filepath.Join(repoRoot(), ".fak", "goal-park")}
	quotaStore := accountobs.Store{Dir: filepath.Join(repoRoot(), ".fak", "account-observations")}
	quotaKey := strings.TrimSpace(os.Getenv("FAK_ACCOUNT_ADMISSION_KEY"))
	if quotaKey == "" {
		quotaKey = "default"
	}
	quotaHarvester := accountobs.NewHarvester(quotaStore, quotaKey)
	parkGoal := strings.TrimSpace(os.Getenv("DISPATCH_GOAL"))
	if parkGoal == "" {
		parkGoal = strings.TrimSpace(os.Getenv("DISPATCH_LANE"))
	}
	parkTemplate := goalpark.Record{
		Goal: parkGoal, Lane: os.Getenv("DISPATCH_LANE"), Account: os.Getenv("DISPATCH_ACCOUNT"),
		Pool: os.Getenv("DISPATCH_POOL"), Lease: os.Getenv("DISPATCH_LEASE"),
		Witness: os.Getenv("DISPATCH_WITNESS_REQUIREMENT"), Command: append([]string(nil), command...),
	}
	observeUpstreamResponse := guardUpstreamObserver(quotaHarvester, parkStore, parkGoal, parkTemplate, os.Stderr)

	// Pin the compaction anchor mode this launch runs under for the durable per-session
	// compaction-health witness (#3152). Stamped here, next to the CompactAnchorHead the
	// gateway is about to be built with, so the row can never disagree with the server; the
	// exit funnel reads it when it writes the witness.
	setGuardCompactionAnchorMode(*gf.compactAnchorHead)

	// Launch-time lane designation (#3707/#3708/#3709): --lane wins, then the
	// coordinator-controlled spawn env the dispatcher already sets for fleet
	// workers. Resolved BEFORE the gateway binds so the served Meta and the
	// startup log can never disagree about which lane this session runs under.
	sessionLane := strings.TrimSpace(*gf.laneFlag)
	if sessionLane == "" {
		sessionLane = strings.TrimSpace(os.Getenv("FAK_LANE"))
	}
	if sessionLane == "" {
		sessionLane = strings.TrimSpace(os.Getenv("DISPATCH_LANE"))
	}
	if sessionLane != "" {
		gwLogf("guard: session lane designated at launch: %s (test-lane floors resolve this lane for every served tool call)", sessionLane)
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

	srv, err := gateway.New(gateway.Config{
		WorkspaceAdmission:           wsAdmissionMode,
		WorkspaceAdmissionPermissive: *gf.workspaceAdmissionPermissive,
		// The guard product pins the interception floor ON regardless of FAK_GUARD: an operator env must not be able to silently disarm the harness guard.
		ToolGuard:   "on",
		SessionLane: sessionLane,
		EngineID:    "mock",
		Model:       gatewayModel,
		BaseURL:     resolvedBase,
		Provider:    up,
		APIKey:      apiKey,
		// The child is the only caller of a normal guard's loopback gateway, so surface
		// the upstream's scrubbed, bounded 400 detail there. This turns an opaque fakc
		// "check model/roles/ranges" failure into the provider's exact rejected field
		// (the call_id-vs-item-id bug reported input[3].id). A guard explicitly bound
		// beyond loopback keeps the no-leak default, matching fak serve.
		ExposeUpstreamErrorDetail:      guardLoopbackOnly(ln.Addr().String()),
		UpstreamBadRequestNotify:       guardUpstreamBadRequestAuditNotify(auditJournal, guardTraceID),
		UpstreamResponseObserver:       observeUpstreamResponse,
		UpstreamTransportErrorObserver: func(err error) { wireErrors.Observe(time.Now(), err) },
		UpstreamFailureObserver:        guardUpstreamFailureObserver(auditJournal, guardTraceID, wireErrors, gwLogf, debugStatsSink(debugStatsStderr)),
		// Re-resolve the pinned subscription OAuth token per request so a long session
		// never sends the stale boot-time bearer (the 401-after-relogin bug). nil in every
		// non-pinned path leaves the static-APIKey behavior byte-for-byte unchanged.
		APIKeyFunc:       apiKeyFunc,
		ExtraHeaders:     extraHeaders,
		ExtraHeadersFunc: extraHeadersFunc,
		ForceResponsesStream: pinUpstream && up == "openai-responses" &&
			strings.TrimRight(resolvedBase, "/") == guardCodexChatGPTBackendBaseURL,
		// On an ACCOUNT-SCOPED 403 wall (org OAuth disabled / region / billing), fail over to a
		// permitted sibling account instead of surfacing a 403 that no re-login can fix. nil on
		// every non-pinned path (and when the home root is unresolvable), preserving the
		// historical terminal-on-account-403 behavior exactly.
		AccountFailoverFunc: accountFailoverFunc,
		TransientTargetFunc: transientTargetFunc,
		// LOCAL in-kernel model (--gguf): a loaded model + tokenizer with an EMPTY BaseURL
		// makes the gateway serve BOTH /v1/messages (claude) and /v1/chat/completions (codex)
		// from fak's own engine — no upstream call. With --alongside (BaseURL ALSO set) the
		// gateway instead builds its dual planner: requests addressed to LocalModelID (the
		// --gguf alias as typed, or the literal "local") decode in-kernel and everything
		// else proxies upstream unchanged. nil/false in the proxy path, so the default
		// `fak guard -- claude` upstream behavior is unchanged.
		InKernelModel:         inKernelModel,
		Tokenizer:             inKernelTok,
		InKernelQ4K:           inKernelQ4K,
		InKernelPlanner:       guardNativeConfig.Planner,
		LocalModelID:          localAlias,
		Backend:               chatBackend,
		Metal:                 useMetal,
		SpeculativeMode:       resolvedSpeculative,
		PinUpstreamCredential: pinUpstream,
		RequireKey:            requireKey,
		// The read-scoped twin of RequireKey (#5400): accepted ONLY on the observability
		// reads, and published into the guard-session index so `fak session status <handle>`
		// can fetch this session's /debug/vars from another process with no port or key
		// knowledge — including on a guard bound beyond loopback, where the loopback
		// exemption does not apply and an operator would otherwise need the control key.
		ReadBearer:          guardReadBearer,
		VDSO:                true,
		Invalidation:        "global",
		Version:             appversion.Current(),
		ReloadPolicy:        guardPolicyReloader(*gf.policyPath),
		ResetTrace:          resetTrace,
		ObserveTrace:        observeTrace,
		ObserveSession:      observeSession,
		ControlSession:      controlSession,
		SteerSession:        steerSession,
		ListSessions:        listSessions,
		DecideSession:       decideSession,
		DebitSession:        debitSession,
		ResetOnBudget:       resetOnBudgetHook(*gf.resetOnBudget, contextBudgetLimit),
		OnBudgetExhausted:   restarter.OnBudgetExhausted,
		DefaultTraceID:      guardTraceID,
		MCPSessionBearer:    guardMCPSessionBearer,
		GuardRecoveryPrompt: guardRecoveryPrompt(refusalCarryForward),
		StartTime:           t0,
		StartupPhases:       startupPhases,
		// Default OFF (clean terminal); --log routes the full structured stream to a file
		// or stderr. /metrics + /debug/vars + the audit journal carry the record regardless.
		Logf: gwLogf,
		// The observable debug layer (#793) is ON by default so the cache + token-value
		// economy of every turn is visible without a flag; --debug-stats=false or --quiet
		// silences it. The full JSON --log stream stays separate (and off by default).
		DebugStatsf:          debugStatsSink(debugStatsStderr),
		CtxViewBudget:        *gf.ctxViewBudget,
		CompactHistoryBudget: *gf.compactHistoryBudget,
		AutoCheckpoint: func(session, reason string) {
			_ = runWipAutoCheckpoint(io.Discard, io.Discard, []string{"--session", session, "--reason", reason})
		},
		CompactAnchorHead:          *gf.compactAnchorHead,
		AssumeSessionTurns:         *gf.assumeSessionTurns,
		CompactSolvencyFloorTokens: *gf.compactSolvencyFloor,
		ElideResultBytes:           *gf.elideResultBytes,
		ElideStaleReads:            *gf.elideStaleReads,
		// Managed-cache posture (--managed-cache, epic #1844 C6): when active, the gateway
		// upgrades the stable-prefix cache_control breakpoint to the 1h TTL tier on the
		// outbound Anthropic wire (maybeUpgradeAnthropicCacheTTL1H). Resolved above from
		// the session's billing posture; witnessed on /metrics per turn.
		CacheTTL1H: stance.active,
		// M2 star-anchor pre-flight gate (#1493): DEFAULT-ON (--vcache-anchor). On the
		// Anthropic passthrough, APPLY cachemeta.RecommendLayout before send — hoist volatile
		// system blocks behind a byte-stable anchor and splice a cache_control breakpoint the
		// caller did NOT send — DECOUPLED from CompactHistoryBudget so --compact-history-budget=0
		// no longer takes anchoring down with it. Fail-safe identity on any ambiguity.
		VCacheAnchor:      *gf.vcacheAnchor,
		VCacheCalibration: loadVCacheRuntimeCalibration(up, gatewayModel),
		// Inbound twin of #555: prune tool DEFINITIONS the floor can never admit from the
		// Anthropic passthrough's tools[], cache-prefix-preserving. Default-ON because it is
		// behavior-preserving by construction (a pruned tool stays DEFAULT_DENY at the kernel),
		// so it only ever shrinks uncached tool-def tokens. The predicate is a pure read of the
		// installed floor (rt.Adjudicator.NeverAdmits): true only for a name no argument could
		// make Allowed. nil would disable it; we always supply it.
		ToolFloorDenies: rt.Adjudicator.NeverAdmits,
		// The 10x floor lever (--defer-cold-tools, #3232): defer the COLD tool tail
		// (defer_loading:true) and inject a tool_search_tool on the outbound Anthropic body,
		// so the provider loads only the hot core into context. DEFAULT ON
		// (gateway.DefaultDeferColdTools, the #3537 flip); --defer-cold-tools=false opts out,
		// FAK_ABLATE_DEFER_TOOLS=1 ablates the live seam, and gateway.New still ORs in
		// FAK_DEFER_COLD_TOOLS. Deterministic, cache-safe, fail-safe identity on any ambiguity.
		DeferColdTools: *gf.deferColdTools,
		// Curated headless tool surface (#3607): a dispatch worker launches with --expose-profile
		// headless, so the in-kernel fak_* registry is pruned to the allowlist it actually uses
		// (the rest page in via fak_tools_search), trimming the ~9.9k-token full-registry floor.
		// nil for an interactive launch or the FAK_GUARD_EXPOSE_PROFILE=full/off opt-out → full.
		ExposeTools: resolveGuardExposeTools(*gf.exposeProfile),
	})
	must(err)
	if wd, wdErr := os.Getwd(); wdErr == nil {
		_, _ = armGuardToolprocReuse(srv, *gf.toolprocReuse, guardLoopbackOnly(ln.Addr().String()), wd)
	} else {
		_, _ = armGuardToolprocReuse(srv, *gf.toolprocReuse, guardLoopbackOnly(ln.Addr().String()), "")
	}
	if loadProfile != nil {
		srv.SetModelLoadProfile(loadProfile)
	}
	// LOCAL in-kernel model (--gguf, #10597): install the operator's
	// --native-admission-token-budget on the managed gateway exactly as `fak serve`
	// does, so a harness whose first prompt exceeds the default 8192 (opencode 1.18's
	// ~45k-token floor) is admitted instead of 429-shed every turn. The condition
	// mirrors gateway.New's auto-attach (in-kernel model + tokenizer, no proxy
	// upstream): alongside/remote/base-url seats keep the prior behavior byte-for-byte.
	if inKernelModel != nil && inKernelTok != nil && strings.TrimSpace(resolvedBase) == "" {
		controller, admissionNote, err := newGuardNativeAdmissionController(commandName, *gf.nativeAdmissionTokenBudget)
		must(err)
		srv.SetAdmissionController(controller)
		srv.AddStartupMessages(admissionNote)
	}

	// 4. Serve in the background. The gateway lives EXACTLY as long as the child: its
	//    context is cancelled when the agent exits. We deliberately do NOT tear it down
	//    on Ctrl-C — that interrupt belongs to the interactive child (it cancels a turn),
	//    so the parent IGNORES it and stays alive (which is what keeps the gateway up).
	//    Cross-platform: on Unix the freshly exec'd child resets to SIG_DFL and installs
	//    its own SIGINT handler; on Windows the console delivers CTRL_C_EVENT to every
	//    process in the group, so the child receives and handles its own either way.
	signal.Ignore(os.Interrupt)
	ctx, cancel := context.WithCancel(context.Background())
	stopAllowWatcher := startGuardAllowWatcher(ctx, guardPolicyReloader(*gf.policyPath), *gf.quiet)
	// Cancel synchronously joins the watcher before finishGuardChildAndReport drops
	// session scope (including quarantine). A defer alone misses its os.Exit paths.
	cancelContext := cancel
	cancel = func() {
		cancelContext()
		stopAllowWatcher()
	}
	defer cancel()
	fleetLogf := fleetspine.Logf(nil)
	// Compact/animated attended startup owns a hard pre-child output budget. Fleet
	// discovery is best-effort operational detail and remains visible in the full
	// startup report/logs; it must not independently scroll the child UI.
	if !*gf.quiet && bannerMode == guardBannerFull {
		fleetLogf = func(format string, args ...any) {
			fmt.Fprintf(os.Stderr, "fak guard: "+format+"\n", args...)
		}
	}
	installGuardFleetProvider(srv, ctx, fleetLogf)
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
	stopGuardFleetBus := startGuardFleetBus(ctx, gf.fleetBus.enabled, gf.fleetBus.dir, gf.fleetBus.id, gf.fleetBus.interval, bannerMode != guardBannerFull)
	defer stopGuardFleetBus()
	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.Serve(ctx, ln) }()

	if err, consumed := guardWaitHealthy(gwURL, serveErr, 5*time.Second); err != nil {
		cancel()
		if !consumed {
			<-serveErr // Serve returns once cancel() fires; drain it so no goroutine leaks.
		}
		fmt.Fprintf(os.Stderr, "fak guard: gateway did not become ready: %v\n", err)
		os.Exit(1)
	}
	srv.MarkReady()

	// PUBLISH this session's gateway into the guard-session index (#5400) — the producer
	// half of cross-process discovery. Placed HERE, after guardWaitHealthy + MarkReady,
	// because that is the first instant the address is both known and actually answering:
	// publishing at bind time would advertise a URL that 503s, and publishing later would
	// leave `fak session status` blind for the whole startup window. Best-effort by the same
	// contract as the launch append — a failed republish leaves the launch row intact (the
	// session simply stays unreachable cross-process) and never blocks the agent.
	if _, perrs := publishGuardSessionGateway(gwURL, guardReadBearer); len(perrs) > 0 && !*gf.quiet {
		for _, perr := range perrs {
			fmt.Fprintf(os.Stderr, "fak guard: guard-session gateway publish: %v\n", perr)
		}
	}

	// Feed the live accounts+nodes status area (`fak info` / /debug/vars): which Claude
	// seats and which serving nodes THIS session uses. The provider is a pull source
	// (re-read per scrape) so a mid-session account failover's active/walled marks stay
	// live; the serving-node list is resolved once from the boot upstream posture. See
	// guard_endpoints.go. guardActiveAccountDir is nil on a non-subscription session, so
	// the accounts half is simply absent there while the nodes still render.
	srv.SetSessionEndpointsProvider(newGuardEndpointsProvider(guardActiveAccountDir, guardWalledAccounts, guardEndpointNodes{
		provider:     up,
		resolvedBase: resolvedBase,
		remoteServe:  remoteBase != "",
		localModel:   localModel,
		localAlong:   localAlongside,
		localAlias:   localAlias,
	}))

	// Operator seat switch (POST /v1/fak/account/rehome, `fak accounts rehome`): the
	// on-demand form of the account failover. Wired only when the failover state exists
	// (pinned Claude subscription with a resolvable home root); everywhere else the
	// route stays inert (404). See guard_account_failover.go / gateway/account_rehome.go.
	if guardAccountRehome != nil {
		srv.SetAccountRehomeFunc(guardAccountRehome)
	}

	// First-class harness resource tracking (epic #2044): start sampling THIS process's
	// own hardware-resource use (CPU/RSS/IO — the guard process hosts the in-process
	// gateway on the same PID, so this covers the whole kernel half) now that the gateway
	// is ready and before the agent takes the terminal. The wrapped child (the agent half)
	// is folded from its exit state in finishGuardChildAndReport. nil when disabled, which
	// every downstream call tolerates.
	resSampler := startGuardResourceSampler(*gf.resourceStats, netCounter, chatBackend, srv)

	// Vault observability (#2455): expose the three fak_logvault_* gauges on the
	// gateway's /metrics when a capture vault exists on this box, so an operator can
	// see last-capture age, footprint, and verify mismatches where they already
	// scrape — and a forced verify mismatch surfaces within one capture cycle. Each
	// value is WITNESSED (folded from logvault's own hash-chained manifest + a
	// bounded mirror re-hash); pull-only, rendered per scrape. Wired only when a
	// vault manifest is present so boxes without a vault emit no phantom family.
	installGuardLogvaultMetrics(srv)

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
	if guardDurabilityWanted {
		go func(traceID string, command []string) {
			meta := sessionDescriptorMeta(command)
			if err := configureServeSessionDurability(serveSessions, "", os.Stderr, meta); err != nil {
				fmt.Fprintln(os.Stderr, "fak guard:", err)
				return
			}
			if err := registerServeSessionDurability(context.Background(), traceID); err != nil {
				fmt.Fprintln(os.Stderr, "fak guard:", err)
			}
		}(guardTraceID, command)
	}

	// Default-launch UI: open the 20% `fak info` pane beside the (inline) 80% agent pane, so
	// fak's live cache economy + floor safety counters stay visible the whole session instead
	// of Claude's full-screen repaint hiding them. AUTO fires only for an attended interactive
	// launch inside a multiplexer and is a pure no-op everywhere else, so a bad value is the
	// only failure here. The gateway is up (MarkReady), so gwURL is live for the pane to poll;
	// the pane is opened BEFORE the agent takes the terminal. FAK_GUARD_SPLIT marks the spawned
	// pane + child so a nested guard never re-splits.
	if splitOn, splitErr := guardSplitEnabled(*gf.splitMode, os.Getenv, cmdGuardStdinInteractive(), launchPlan.interactive()); splitErr != nil {
		cancel()
		fmt.Fprintf(os.Stderr, "fak guard: %v\n", splitErr)
		os.Exit(2)
	} else if splitOn {
		os.Setenv("FAK_GUARD_SPLIT", "1")
		openGuardInfoPane(os.Stderr, os.Getenv, *gf.splitWhere, gwURL, *gf.splitInterval)
	}

	// If --dojo is enabled, log the start of a live dojo episode.
	if *gf.dojoMode {
		if err := logDojoEpisodeStart("guard"); err != nil {
			fmt.Fprintf(os.Stderr, "fak guard: --dojo episode logging failed: %v (continuing without dojo)\n", err)
		}
	}

	// 5. Wire the child: inject ONLY the gateway URL into the child's environment —
	//    never the parent shell, never settings.json. A `claude` in another terminal is
	//    untouched.
	injected := guardInjectedEnv(up, *gf.envName, gwURL)
	lifecycleIPC, lifecycleErr := startGuardLifecycleServer(srv)
	if lifecycleErr == nil {
		defer lifecycleIPC.Close()
		injected = append(injected, lifecycleIPC.Env()...)
	} else {
		fmt.Fprintf(os.Stderr, "fak guard: lifecycle IPC unavailable; external hooks will use /metrics fallback: %v\n", lifecycleErr)
	}
	var preCompactInstall guardPreCompactInstall
	var preCompactEnv [][2]string
	installersStarted := time.Now()
	command, preCompactEnv, preCompactInstall, err = installGuardPreCompactHook(command, *gf.preCompactHook, gwURL)
	if err != nil {
		abortChildWiring(cancel, "Claude PreCompact hook setup", err, 1)
	}
	injected = append(injected, preCompactEnv...)
	// Install the deny-all auto-continue Stop hook, MERGING it into the SAME --settings file the
	// PreCompact hook wrote (preCompactInstall.SettingsPath; "" when PreCompact is off, in which
	// case the Stop hook writes + injects its own). This is the harness half of the deny-all
	// false-stop fix: it resumes the agent past a turn the floor refused entirely. See guard_stophook.go.
	handoffCfg := cmdManageTaskHandoffConfig(cancel, launchPlan, guardSetFlags, *gf.taskHandoffMode, *gf.taskHandoffFile, *gf.taskHandoffRepo, *gf.taskHandoffLive, *gf.probeMode)
	// Resolve the operator-directed gate mode with the operator-absent cap: an attended interactive
	// child is capped so a human's genuine question can always end the turn; a headless child — or an
	// interactive child an orchestrator marked unattended (guardOperatorUnattended, #4951) — reaches
	// enforce. Same guardChildInteractive signal the task-handoff gate leans on above, plus the
	// operator-presence axis that tells an operator-driven interactive session from an attended one.
	operatorDirectedMode := guardOperatorDirectedEffectiveMode(*gf.operatorDirected, guardSetFlags["operator-directed"], launchPlan.interactive(), guardOperatorUnattended())
	var stopHookInstall guardStopHookInstall
	var stopHookEnv [][2]string
	command, stopHookEnv, stopHookInstall, err = installGuardStopHook(command, gf.denyAllSettings.Mode, gwURL, preCompactInstall.SettingsPath, gf.denyAllSettings.Warn, gf.denyAllSettings.Final, gf.denyAllSettings.Max, gf.denyAllSettings.SameStop, operatorDirectedMode, handoffCfg)
	if err != nil {
		abortChildWiring(cancel, "Claude Stop hook setup", err, 1)
	}
	injected = append(injected, stopHookEnv...)
	// Seam 4 of the tool process table: observation hooks (PreToolUse/PostToolUse/
	// SessionEnd -> the toolproc journal), merged into the SAME --settings file the
	// PreCompact/Stop installers wrote. Observe-by-default and fail-open: the hook
	// adapter always exits 0, so this can never wedge the child. See guard_toolproc_hooks.go.
	toolprocSettings := stopHookInstall.SettingsPath
	if toolprocSettings == "" {
		toolprocSettings = preCompactInstall.SettingsPath
	}
	var toolprocHookEnv [][2]string
	var toolprocInstall guardToolprocInstall
	command, toolprocHookEnv, toolprocInstall, err = installGuardToolprocHooks(command, *gf.toolprocHooks, toolprocSettings)
	if err != nil {
		abortChildWiring(cancel, "toolproc hook setup", err, 1)
	}
	injected = append(injected, toolprocHookEnv...)
	if mode := toolcallcontrol.ParseMode(*gf.toolcallControl); mode != toolcallcontrol.ModeOff {
		injected = append(injected, [2]string{"FAK_TOOLCALL_CONTROL_MODE", string(mode)})
	}
	// Discoverability affordance (#3092): a SessionStart hook that injects a one-line hint
	// naming fak's MCP entry verbs into the first turn, so the agent reaches past Claude
	// Code's deferred-tool wall instead of running as a generic coder. Merged into the SAME
	// --settings file the hooks above wrote. On by default; FAK_GUARD_AFFORDANCE_MODE=off opts
	// out for a lean harness.
	sessionStartSettings := guardSharedHookSettingsPath(toolprocInstall, stopHookInstall, preCompactInstall)
	// A headless/fleet worker (a `-p` child, not an attended TUI) is admitted onto the
	// long-horizon MANAGED posture: its SessionStart injection carries the persistence +
	// managed-context rule (#3512), where keep-going-past-a-long-window matters most and no
	// human is present to drive it. An attended interactive session gets the base affordance
	// only. Same headless signal the task-handoff gate leans on above (guardChildInteractive).
	sessionStartManaged := !launchPlan.interactive()
	// Thread the guard trace id into the hook argv so the running SessionStart hook holds both
	// ids and can record the A1 uuid<->trace identity join (#4112/#4113).
	var sessionStartInstall guardSessionStartInstall
	command, sessionStartInstall, err = installGuardSessionStartHookForProfile(command, launchPlan.harnessProfile(), os.Getenv(guardSessionStartEnvMode), sessionStartManaged, sessionStartSettings, guardTraceID)
	if err != nil {
		abortChildWiring(cancel, "provider SessionStart hook setup", err, 1)
	}
	routingSettings := sessionStartSettings
	if strings.TrimSpace(sessionStartInstall.SettingsPath) != "" {
		routingSettings = sessionStartInstall.SettingsPath
	}
	command, _, err = installGuardClaudeRoutingEnv(command, injected, routingSettings)
	if err != nil {
		abortChildWiring(cancel, "Claude routing env setup", err, 1)
	}
	// First-class `fak guard -- codex`: Codex reads custom upstreams from `-c`
	// provider overrides, not OPENAI_BASE_URL. Repoint only Codex children, after the
	// Claude-specific hook installers have had a chance to no-op.
	command, codexInstall := installGuardCodexConfigForProfile(command, launchPlan.harnessProfile(), *gf.codexConfig, gwURL, *gf.apiKeyEnv, *gf.codexHome)
	if *gf.approveForMe && len(command) > 0 && launchPlan.isCodex() {
		command = configureGuardCodexApproveForMe(command)
	}
	launchPlan = launchPlan.withExecutableCommand(command)
	if codexInstall.Applied && pinUpstream && up == "openai-responses" && strings.TrimSpace(oauthSource) != "" {
		codexInstall.AuthMode = "chatgpt"
		codexInstall.AuthSource = oauthSource
	}
	codexAuthEnv, codexAuthErr := guardCodexAuthEnv(codexInstall, apiKey, localModel && !localAlongside, os.Getenv)
	if codexAuthErr != nil {
		cancel()
		fmt.Fprintln(os.Stderr, "fak guard:", codexAuthErr)
		os.Exit(2)
	}
	injected = append(injected, codexAuthEnv...)
	// First-class `fak guard -- pi`: Pi (earendil-works) speaks the Anthropic wire but its
	// client reads baseUrl from provider config, not ANTHROPIC_BASE_URL, so the env repoint
	// cannot route it. Prepend a session-scoped `-e` extension that registers the anthropic
	// provider at the gateway. Pi-only; no-ops for every other child. See guard_pi.go.
	command, piInstall, err := installGuardPiExtension(command, *gf.piExtension, gwURL)
	if err != nil {
		abortChildWiring(cancel, "Pi extension setup", err, 1)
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
		defer cleanupPi()
		cancelGateway := cancel
		cancel = func() {
			cleanupPi()
			cancelGateway()
		}
	}
	var opencodeInstall openCodeConfigInstall
	if guardIsOpencode(launchPlan.agentBaseName()) {
		var opencodeEnv [][2]string
		opencodeLimits := discoverGuardOpenCodeModelLimits(gwURL, *gf.model)
		opencodeModel := *gf.model
		if strings.TrimSpace(opencodeModel) == "" {
			opencodeModel = opencodeLimits.ID
		}
		opencodeEnv, opencodeInstall = installGuardOpenCodeConfig(launchPlan.executableCommand(), gwURL, opencodeModel, os.Getenv, opencodeLimits)
		injected = append(injected, opencodeEnv...)
		if opencodeInstall.Applied {
			command = opencodeInstall.Command
			launchPlan = launchPlan.withExecutableCommand(command)
		}
	}
	injected = append(injected, guardClaudeAutoCompactWindowInjection(up, *gf.model, command)...)
	// Headless workers: make editor/pager-opening git forms (a `git commit` with no message
	// source, incl. a `-m` after `--`; `git rebase -i`) fail fast instead of hanging on a
	// TTY-less $EDITOR — the top recurring stall in the trajectory audit (#2365). No-op for an
	// attended interactive child; never overrides an inherited value. See guard_provider.go.
	injected = append(injected, guardGitNonInteractiveEnv(command, os.Getenv)...)
	// Carry THIS launch's session-scope allow id into the child (#5417), so an in-session
	// `fak guard allow --session <tool>` writes the overlay this guard actually reads and drops
	// — and so the child cannot inherit an outer guard's id and write into a live peer
	// session's layer instead. Appended late on purpose: both spawn paths take the last value
	// bound to a name, so this overwrites any ambient one. See guard_allow_scope.go.
	injected = append(injected, guardAllowSessionScopeChildEnv())
	// Live discovery (#1499): register fak's runtime self-query/memory/search surface
	// MCP tools into the wrapped Claude child by default, so a default `fak guard --
	// claude` session can reach them with no manual .mcp.json setup.
	srv.RecordStartupPhase("guard-installers", time.Since(installersStarted), "measured")
	mcpStarted := time.Now()
	command, mcpInstall, err := installGuardMCPRegistrationWithAuth(command, *gf.mcpRegister, gwURL, guardMCPSessionBearer, requireKey)
	srv.RecordStartupPhase("mcp-registration", time.Since(mcpStarted), "measured")
	if err != nil {
		cancel()
		fmt.Fprintf(os.Stderr, "fak guard: MCP registration setup failed: %v\n", err)
		os.Exit(1)
	}
	if mcpInstall.Applied {
		// The generated config carries launch and gateway bearers. Remove it on every
		// normal terminal path; the guarded temp-dir reaper handles hard process death.
		var mcpCleanupOnce sync.Once
		cleanupMCP := func() {
			mcpCleanupOnce.Do(func() {
				if err := cleanupGuardMCPRegistration(mcpInstall); err != nil {
					fmt.Fprintf(os.Stderr, "fak guard: MCP registration cleanup failed: %v\n", err)
				}
			})
		}
		defer cleanupMCP()
		cancelGateway := cancel
		cancel = func() {
			cleanupMCP()
			cancelGateway()
		}
	}
	if mcpInstall.Applied && mcpInstall.IsFak {
		injected = append(injected, [2]string{"FAK_MCP_CONFIG", mcpInstall.ConfigPath})
	}

	// Render the FULL startup report and register it on the gateway so the session serves it
	// back on demand for its whole life (`fak info --startup` / startup_report on /debug/vars),
	// then spill to the terminal RIGHT NOW only what bannerMode asks for. See guard_startup.go.
	view := guardStartupView{
		providerAutodetected: providerAutodetected,
		up:                   up,
		command:              command,
		gwURL:                gwURL,
		resolvedBase:         resolvedBase,
		remoteBase:           remoteBase,
		floorSource:          floorSource,
		policyDigest:         policyDigest,
		injected:             injected,
		responseProfile:      effectiveResponseProfile,
		workProfile:          effectiveWorkProfile,
		logLabel:             logLabel,
		auditLabel:           auditLabel,
		refusalCarryForward:  refusalCarryForward,
		localModel:           localModel,
		ggufPath:             *gf.ggufPath,
		preCompactInstall:    preCompactInstall,
		stopHookInstall:      stopHookInstall,
		handoffCfg:           handoffCfg,
		codexInstall:         codexInstall,
		piInstall:            piInstall,
		opencodeInstall:      opencodeInstall,
		mcpInstall:           mcpInstall,
		debugStatsStderr:     debugStatsStderr,
		debugStats:           *gf.debugStats,
		quiet:                *gf.quiet,
		pinUpstream:          pinUpstream,
		router:               routerUp,
		apiKey:               apiKey,
		apiKeyEnv:            *gf.apiKeyEnv,
		keychainAPIKey:       keychainAPIKey,
		oauthSource:          oauthSource,
		mcache:               stance,
		contextBudgetLimit:   contextBudgetLimit,
		guardTraceID:         guardTraceID,
		resetOnBudget:        *gf.resetOnBudget,
		restartOnBudget:      *gf.restartOnBudget,
		maxDurationLimit:     maxDurationLimit,
		auditJournal:         auditJournal,
		bannerMode:           bannerMode,
		upstreamTrustNote:    posture.upstreamTrustNote,
		cloudRouteWaived:     posture.cloudRouteWaived,
	}
	startupReport := renderGuardStartupReport(view)
	srv.SetStartupReport(startupReport)
	emitGuardStartupBanner(view, startupReport)
	startupProgress := newGuardStartupProgress(os.Stderr, !*gf.quiet && bannerMode != guardBannerOff, guardFdIsTerminal(int(os.Stderr.Fd())), guardStartupProgressDelay)
	defer startupProgress.Stop()

	// Seed the guard child into the opt-in process task manager at origin, with the
	// durable policy/budget/Stop-ledger paths that already exist before launch.
	policyEvidence := guardPolicyOriginEvidencePath(guardTraceID, *gf.policyPath)
	budgetEvidence := writeGuardBudgetEnvelopeEvidence(guardTraceID, contextBudgetLimit, maxDurationLimit.String())
	registerGuardChildOriginTask(guardTraceID, agentName, policyEvidence, resume.IdentityLedgerPath(resolveSweepRegDir("")), budgetEvidence, stopHookInstall.StopsLedger)
	startupProgress.Phase("native-hook install")
	command, restoreNativeHooks, err := installManagedNativeHooksForProfile(command, launchPlan.harnessProfile())
	if err != nil {
		startupProgress.Abort()
		fmt.Fprintf(os.Stderr, "fak %s: install native hooks: %v\n", commandName, err)
		cancel()
		return
	}
	defer restoreNativeHooks()
	launchPlan = launchPlan.withExecutableCommand(command)

	// 6. Run the wrapped agent, then tear the gateway down and report the session.
	rotationRuntime := guardRotationRuntimeForProfile(launchPlan.harnessProfile(), resolvedRotateMode)
	spawnMeta := newGuardChildSpawnMetadata(guardTraceID, policyDigest, up, rt, launchPlan)
	// On a genuine launch FAILURE, spill the full startup report to stderr — except under
	// --banner=full, which already streamed it at boot (avoid printing it twice).
	dumpStartupOnLaunchFail := guardDumpStartupOnLaunchFail(bannerMode)
	arbitrateLease, arbitrateErr := admitGuardLaunchLease(startupProgress, gf.arbitrateConfig)
	if arbitrateErr != nil {
		cancel()
		os.Exit(1)
	}
	if arbitrateLease != nil {
		defer arbitrateLease.Close()
	}
	startupProgress.Phase("broker/preparing child")

	// The supervised loop is required whenever the child must be interrupted mid-run:
	// a --restart-on-budget context restart OR a --max-duration wall-clock envelope that
	// must be ENFORCED (#2229). A --max-duration-only run routes here with a disabled
	// restarter (its events channel never fires), gaining only the time-budget ticker.
	if restarter.Enabled() || maxDurationLimit > 0 {
		runGuardChildSupervisedAndReport(command, injected, pinUpstream, credPath, &rotationRuntime, spawnMeta, sessionStartInstall.StatePath, restarter, deadlineCfg, wireErrors, srv, cancel, serveErr, *gf.quiet, auditJournal, auditSeq0, guardTraceID, agentName, up, *gf.dojoMode, resSampler, dumpStartupOnLaunchFail, startupProgress)
		return
	}
	runGuardChildAndReport(command, injected, pinUpstream, credPath, &rotationRuntime, spawnMeta, sessionStartInstall.StatePath, wireErrors, srv, cancel, serveErr, *gf.quiet, auditJournal, auditSeq0, guardTraceID, agentName, up, *gf.dojoMode, resSampler, dumpStartupOnLaunchFail, startupProgress)
}

// configureGuardSpeculativeMTP resolves the --speculative selector for `fak guard --gguf`,
// wires model.SetRetainMTP before the weight load, and emits an honest warning when a
// resident non-Metal backend lacks Qwen35SequencePrefixReplayPath.
func configureGuardSpeculativeMTP(flagValue string, metal bool, be compute.Backend, ggufPath string, getenv func(string) string, warnOut io.Writer) (string, bool, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	resolved, err := resolveSpeculativeMode(flagValue, getenv)
	if err != nil {
		return "", false, err
	}
	backendName := ""
	if be != nil {
		backendName = be.Name()
	}
	retain := serveRetainMTPForModel(resolved, metal, backendName, serveMTPPeekModelType(ggufPath), serveMTPEnvForced(getenv))
	fakmodel.SetRetainMTP(retain)
	if ok, reason := serveMTPBackendReplayStatus(resolved, metal, be); !ok && warnOut != nil {
		fmt.Fprintf(warnOut, "fak guard: WARNING: %s\n", reason)
	}
	return resolved, retain, nil
}
