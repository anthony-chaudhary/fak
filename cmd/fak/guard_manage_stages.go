package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/accountobs"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/appversion"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/goalpark"
	"github.com/anthony-chaudhary/fak/internal/harnessres"
	"github.com/anthony-chaudhary/fak/internal/logvault"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
	"github.com/anthony-chaudhary/fak/internal/toolcallcontrol"
)

// applyGuardDeadlineEnvOverrides lets FAK_GUARD_SOFT_DEADLINE_LEAD,
// FAK_GUARD_COMMIT_GRACE_PERIOD and FAK_GUARD_CHILD_STOP_GRACE override the parsed
// deadline flags when they hold a valid duration.
func applyGuardDeadlineEnvOverrides(softDeadlineLead, commitGracePeriod, childStopGrace *time.Duration) {
	if env := strings.TrimSpace(os.Getenv("FAK_GUARD_SOFT_DEADLINE_LEAD")); env != "" {
		if d, err := time.ParseDuration(env); err == nil {
			*softDeadlineLead = d
		}
	}
	if env := strings.TrimSpace(os.Getenv("FAK_GUARD_COMMIT_GRACE_PERIOD")); env != "" {
		if d, err := time.ParseDuration(env); err == nil {
			*commitGracePeriod = d
		}
	}
	if env := strings.TrimSpace(os.Getenv("FAK_GUARD_CHILD_STOP_GRACE")); env != "" {
		if d, err := time.ParseDuration(env); err == nil {
			*childStopGrace = d
		}
	}
}

// guardResolveLocalAuto implements --local: auto-detect a running local
// OpenAI-compatible server (Ollama/LM Studio/Qwen3.6 dogfood/llama.cpp) and wire the
// upstream to it. This is a PROXY path (the server
// is external), so on detection we set provider=openai + base-URL=<detected>/v1 exactly
// as if the user had typed those flags, and the standard resolution flow below handles it.
// Precedence:
//   - --gguf wins (it is the no-server in-kernel path); --local is then a no-op.
//   - --base-url / --remote-serve conflict (the detected server IS the upstream).
//   - nothing detected + no --gguf -> fail loud with how to start a server.
//
// It returns the detection duration for the boot timeline (zero when no probe ran).
func guardResolveLocalAuto(localAuto, localModel, quiet bool, remoteBase string, provider, baseURL, model *string) time.Duration {
	var localDetectDur time.Duration
	if localAuto && !localModel {
		if strings.TrimSpace(*baseURL) != "" || remoteBase != "" {
			fmt.Fprintln(os.Stderr, "fak guard: --local auto-detects the upstream server, so it is mutually exclusive with --base-url / --remote-serve — pass only one")
			os.Exit(2)
		}
		tLocal := time.Now()
		detBase, detModel, detLabel, found := guardDetectLocalBackend()
		localDetectDur = time.Since(tLocal)
		if !found {
			fmt.Fprintln(os.Stderr, guardLocalNothingDetectedMessage())
			os.Exit(2)
		}
		*provider, *baseURL = "openai", detBase
		if strings.TrimSpace(*model) == "" {
			*model = detModel
		}
		extraApplied, extraAlreadySet, _, extraErr := guardApplyLocalProviderExtraBody(detLabel, *model, os.Getenv, os.Setenv)
		if extraErr != nil {
			fmt.Fprintf(os.Stderr, "fak guard: --local could not apply Qwen3.6 provider tuning: %v\n", extraErr)
			os.Exit(2)
		}
		if !quiet {
			fmt.Fprintln(os.Stderr, guardLocalDetectedBanner(detLabel, detBase, detModel))
			switch {
			case extraApplied:
				fmt.Fprintln(os.Stderr, "-> local tuning: Qwen3.6 provider extra body enabled (top_k=20, preserve_thinking=true)")
			case extraAlreadySet:
				fmt.Fprintln(os.Stderr, "-> local tuning: using existing FAK_PROVIDER_EXTRA_BODY_JSON")
			}
		}
	} else if localAuto && localModel && !quiet {
		fmt.Fprintln(os.Stderr, "fak guard: --gguf is set, so --local is ignored (the in-kernel model is the upstream)")
	}
	return localDetectDur
}

// guardCheckRemoteServe validates --remote-serve against --base-url/--provider and
// preflights the remote box, failing loud on a conflict or an unreachable serve. It
// returns the preflight duration for the boot timeline (zero when --remote-serve is unset).
func guardCheckRemoteServe(remoteBase, baseURL, provider string) time.Duration {
	if remoteBase == "" {
		return 0
	}
	if strings.TrimSpace(baseURL) != "" && strings.TrimSpace(baseURL) != remoteBase {
		fmt.Fprintf(os.Stderr, "fak guard: --remote-serve and --base-url disagree (%s vs %s) — pass only one\n", remoteBase, strings.TrimSpace(baseURL))
		os.Exit(2)
	}
	if p := strings.ToLower(strings.TrimSpace(provider)); p == "anthropic" {
		fmt.Fprintln(os.Stderr, "fak guard: --remote-serve uses the OpenAI-compatible wire fak serve exposes; drop --provider anthropic")
		os.Exit(2)
	}
	// Preflight: a remote serve that is not answering is the most common failure here
	// (box not started, wrong port). Fail loud with the next step, mirroring the
	// exec.LookPath check above, rather than binding a gateway that 502s on first call.
	tRemote := time.Now()
	preflightErr := guardPreflightRemoteServe(remoteBase)
	remotePreflightDur := time.Since(tRemote)
	if preflightErr != nil {
		fmt.Fprintf(os.Stderr, "fak guard: --remote-serve %s is not reachable: %v\n  start it on the box with `fak serve --gguf <weights> --backend cuda --addr 0.0.0.0:8080`, or check the host/port.\n", remoteBase, preflightErr)
		os.Exit(2)
	}
	return remotePreflightDur
}

// validateGuardBudgetFlags fails loud (exit 2) on a negative or inconsistent budget,
// restart, admission, or wall-clock flag before anything binds.
func validateGuardBudgetFlags(contextBudgetTokens, contextBudgetLimit int, resetOnBudget, restartOnBudget bool, restartLimit, nativeAdmissionTokenBudget int, maxDurationLimit time.Duration) {
	if contextBudgetTokens < 0 {
		fmt.Fprintln(os.Stderr, "fak guard: --context-budget-tokens must be non-negative")
		os.Exit(2)
	}
	if resetOnBudget && contextBudgetLimit <= 0 {
		fmt.Fprintln(os.Stderr, "fak guard: --reset-on-budget requires --context-budget-tokens N")
		os.Exit(2)
	}
	if restartOnBudget && contextBudgetLimit <= 0 {
		fmt.Fprintln(os.Stderr, "fak guard: --restart-on-budget requires --context-budget-tokens N")
		os.Exit(2)
	}
	if restartLimit < 0 {
		fmt.Fprintln(os.Stderr, "fak guard: --restart-limit must be non-negative")
		os.Exit(2)
	}
	// Same wording serve refuses a non-positive --native-admission-token-budget with:
	// a typo must fail loud at launch, never silently boot a seat whose scheduler
	// budget was not the one the operator declared.
	if nativeAdmissionTokenBudget <= 0 {
		fmt.Fprintf(os.Stderr, "fak guard: --native-admission-token-budget must be positive (got %d)\n", nativeAdmissionTokenBudget)
		os.Exit(2)
	}
	if maxDurationLimit < 0 {
		fmt.Fprintln(os.Stderr, "fak guard: --max-duration must be non-negative")
		os.Exit(2)
	}
}

// guardBootStartupPhases assembles THIS guard process's boot timeline: flag-parse and
// policy-load always fire; optional phases are omitted when their duration is zero.
func guardBootStartupPhases(parseDur, policyDur, localDetectDur, remotePreflightDur, upstreamResolveDur, pathLookupDur time.Duration, loadPhase gateway.StartupPhase, tokenizerLoadDur, listenDur time.Duration) []gateway.StartupPhase {
	startupPhases := []gateway.StartupPhase{
		{Name: "flag-parse", Dur: parseDur},
		{Name: "policy-load", Dur: policyDur},
	}
	if localDetectDur > 0 {
		startupPhases = append(startupPhases, gateway.StartupPhase{Name: "local-detect", Dur: localDetectDur})
	}
	if remotePreflightDur > 0 {
		startupPhases = append(startupPhases, gateway.StartupPhase{Name: "remote-serve-preflight", Dur: remotePreflightDur})
	}
	startupPhases = append(startupPhases, gateway.StartupPhase{Name: "upstream-resolve", Dur: upstreamResolveDur})
	startupPhases = append(startupPhases, gateway.StartupPhase{Name: "path-lookup", Dur: pathLookupDur})
	if loadPhase.Name != "" {
		startupPhases = append(startupPhases, loadPhase)
	}
	if tokenizerLoadDur > 0 {
		startupPhases = append(startupPhases, gateway.StartupPhase{Name: "tokenizer-load", Dur: tokenizerLoadDur})
	}
	startupPhases = append(startupPhases, gateway.StartupPhase{Name: "listener-bind", Dur: listenDur})
	return startupPhases
}

// startGuardResourceSampler starts the kernel-half harness resource sampler when
// --resource-stats is on and exposes it on the gateway; nil when disabled.
func startGuardResourceSampler(resourceStats bool, netCounter *harnessres.CountingListener, chatBackend compute.Backend, srv *gateway.Server) *harnessres.Sampler {
	var resSampler *harnessres.Sampler
	if resourceStats {
		resSampler = harnessres.New()
		// Feed the kernel half's network axis from the listener counter installed at bind
		// time (#2049). Set BEFORE Start so the first sample already carries it.
		if netCounter != nil {
			resSampler.SetNetworkProvider(func() (rx, tx uint64, ok bool) {
				rx, tx = netCounter.Bytes()
				return rx, tx, true
			})
		}
		// Feed the GPU/accelerator VRAM axis when a model runs IN-KERNEL (--gguf/--backend):
		// the harness's hardware footprint then includes the device. The default proxy path
		// has no local GPU, so the provider reports ok=false and the axis stays honestly n/a
		// (#2052). VRAM PREFERS the same compute HAL the serve capacity checks use (the
		// in-kernel backend's own device handle); it falls back to nvidia-smi only on a host
		// where the handle cannot report — the fail-soft fallback the issue names.
		if chatBackend != nil {
			resSampler.SetGPUProvider(func() (used, total uint64, ok bool) {
				t, free, known := compute.DeviceMemoryInfo(chatBackend)
				var smi []compute.GPUStat
				if !known || t <= 0 {
					smi, _ = compute.SystemGPUStats() // fail-soft; nil → axis stays n/a
				}
				return compute.HarnessGPUVRAM(t, free, known, smi)
			})
			// Feed the GPU utilization axis. The in-kernel device-handle seam
			// (DeviceMemoryInfo) reports memory only — there is no utilization on it — so
			// this is the accelerator fallback the issue names: per-device VRAM+util folded
			// to the busiest device's percent. Fail-soft (no probe / timeout /
			// unparseable → ok=false), so the util axis stays honestly n/a rather than a
			// fabricated 0 on a host that lacks the tool (#2052, #11319).
			resSampler.SetGPUUtilProvider(func() (pct float64, ok bool) {
				stats, present := compute.SystemGPUStats()
				if !present {
					return 0, false
				}
				_, _, util, aok := compute.AggregateGPUStats(stats)
				return util, aok
			})
		}
		resSampler.Start(guardResourceSampleInterval)
		// Expose the live harness resource snapshot on the gateway's /metrics as the
		// fak_harness_* family, so a running session's CPU/mem/IO is scrapeable — not
		// only printed at exit (epic #2044 / #2047). Pull-only: rendered per scrape.
		srv.SetHarnessMetricsProvider(func() string { return resSampler.Snapshot().PrometheusText() })
		// Structured twin of the /metrics harness family, on /debug/vars, so the live `fak
		// info` pane can show the kernel CPU/RSS/IO the exit summary prints instead of only
		// scraping Prometheus text. Same pull sampler, converted to the gateway's shape.
		srv.SetSessionHarnessProvider(func() gateway.SessionHarness { return guardHarnessToSession(resSampler.Snapshot()) })
	}
	return resSampler
}

// installGuardLogvaultMetrics exposes the fak_logvault_* gauges on the gateway when a
// capture vault manifest exists on this box.
func installGuardLogvaultMetrics(srv *gateway.Server) {
	if vaultDir := resolveLogvaultDir(repoRoot()); vaultDir != "" {
		if _, statErr := os.Stat(filepath.Join(vaultDir, logvault.ManifestName)); statErr == nil {
			lv := &logvault.Vault{Dir: vaultDir}
			srv.SetLogvaultMetricsProvider(func() string {
				text, err := lv.MetricsText(logvaultMetricsVerifySample, time.Now().UnixNano())
				if err != nil {
					return "" // unreadable manifest: emit nothing rather than a broken family
				}
				return text
			})
		}
	}
}

// admitGuardManagePosture is the launch-posture stage of cmdManageCommand: it admits the
// prompt-shrink levers against the just-resolved wire, resolves the managed prompt-cache
// posture and records the billing seat, then fails loud when the wrapped agent is not on
// PATH. Returns the managed-cache posture and the PATH-lookup duration for the boot timeline.
func admitGuardManagePosture(operatorFlags map[string]bool, up, resolvedBase string, ggufPath *string, compactHistoryBudget *int, elideStaleReads, deferColdTools *bool, managedCacheMode *string, localModel, localAlongside bool, apiKey, oauthSource string, keychainAPIKey bool, command []string) (guardManagedCachePosture, time.Duration) {
	var pathLookupDur time.Duration
	// Prompt-shrink lever WIRE admission (#5538, the `fak guard` sibling of #5493):
	// --compact-history-budget, --elide-stale-reads and --defer-cold-tools are each gated,
	// inside the gateway, on the Anthropic passthrough (Server.anthropicPassthroughFor), so
	// on any other upstream wire all three stand down to identity — and all three ship
	// default-ON, which makes silently-inert the DEFAULT experience for a self-hosted guard
	// (--local forces provider=openai; --remote-serve forces the OpenAI-compatible wire; a
	// bare --gguf makes the in-kernel planner the upstream). Refuse by name when the operator
	// EXPLICITLY enabled one here, and name the default-on ones that are merely inert, so
	// "enabled but inert" is never silent and a ~0-saving A/B on this wire cannot be read as
	// a verdict on the kernel.
	//
	// Placed HERE — not beside the flag parse, where serve.go puts its twin — because guard's
	// raw --provider/--base-url are not its wire: they are auto-detected from the agent name
	// and rewritten by --local/--remote-serve, and an empty --base-url means the provider's
	// public API rather than serve's mock. Only the just-resolved posture (up, resolvedBase)
	// names the wire the gateway will actually build. Still ahead of every expensive stage:
	// the GGUF resolve/download and weight load are below, and nothing has bound yet
	// (shrink_lever_wire.go).
	if !admitGuardShrinkLevers(guardShrinkLeverInputs{
		SetFlags:             operatorFlags,
		Provider:             up,
		BaseURL:              resolvedBase,
		GGUFPath:             *ggufPath,
		CompactHistoryBudget: *compactHistoryBudget,
		ElideStaleReads:      *elideStaleReads,
		DeferColdTools:       *deferColdTools,
	}, os.Stderr) {
		os.Exit(2)
	}

	// Managed-cache posture (epic #1844 C6): decide from the JUST-resolved upstream whether
	// this session actively manages the provider prompt-cache (the stable-prefix 1h TTL
	// upgrade). AUTO keys on provable API-key billing — the OAuth branch above rewrote
	// apiKey to the subscription token but stamped oauthSource, so the pair distinguishes
	// the two credentials. Fail loud on an unknown mode before any gateway binds.
	mcIn := guardManagedCacheInputs{
		// ALONGSIDE mode still has a real provider wire on the proxy side, so only the
		// PURE local branch (no upstream at all) turns the cache posture off.
		localModel:     localModel && !localAlongside,
		provider:       up,
		apiKey:         apiKey,
		oauthSource:    oauthSource,
		keychainAPIKey: keychainAPIKey,
	}
	stance, mcErr := resolveGuardManagedCache(*managedCacheMode, mcIn)
	if mcErr != nil {
		fmt.Fprintln(os.Stderr, "fak guard:", mcErr)
		os.Exit(2)
	}
	// Publish the billing seat off the SAME resolved credential (#3664) so the Track-2
	// savings rows this session writes at exit record whether their list-priced dollars
	// were billed per token (API-key, real) or against a flat-rate subscription
	// (OAuth, notional). Without it the fleet reduction blends both seats into one
	// API-key-equivalent headline that the ledger cannot decompose.
	recordBillingMode(billingModeFrom(mcIn))

	// Fail loud BEFORE binding the gateway if the wrapped agent is not on PATH — a cold
	// adopter who installed only fak (curl|sh) and ran `fak guard -- claude` without Claude
	// Code gets an actionable next step instead of a raw exec error after the gateway
	// already started (issue #835, failure 1). Keep this after the headless no-token gate:
	// in automation, the credential refusal is the actionable failure even on hosts whose
	// test image does not have the wrapped binary installed. A command given as an explicit
	// path is left to exec to resolve.
	tPath := time.Now()
	if !strings.ContainsAny(command[0], "/\\") {
		if _, lookErr := exec.LookPath(command[0]); lookErr != nil {
			fmt.Fprintf(os.Stderr, "fak guard: %q is not on your PATH. Install it (Claude Code: https://claude.com/claude-code), or pass the full path / a different agent after `--`.\n", command[0])
			os.Exit(2)
		}
	}
	pathLookupDur = time.Since(tPath)
	return stance, pathLookupDur
}

// guardManageGatewayInputs carries the resolved launch values newGuardManageGateway needs.
type guardManageGatewayInputs struct {
	wsAdmissionMode         string
	sessionLane             string
	gatewayModel            string
	resolvedBase            string
	up                      string
	apiKey                  string
	loopbackOnly            bool
	badRequestNotify        func(string)
	failureObserver         func(gateway.UpstreamFailureReceipt)
	guardTraceID            string
	wireErrors              *guardWireErrorGauge
	observeUpstreamResponse func(int, http.Header)
	apiKeyFunc              func() string
	extraHeaders            map[string]string
	extraHeadersFunc        func() map[string]string
	pinUpstream             bool
	modelTiers              map[string]string
	accountFailoverFunc     func(reason string) (newCred string, ok bool)
	transientTargetFunc     func(status int) (newCred string, ok bool)
	inKernelModel           *fakmodel.Model
	inKernelTok             *tokenizer.Tokenizer
	inKernelQ4K             bool
	inKernelPlanner         agent.InKernelPlannerConfig
	localAlias              string
	chatBackend             compute.Backend
	useMetal                bool
	resolvedSpeculative     string
	requireKey              string
	guardReadBearer         string
	toolFloorDenies         func(toolName string) bool
	onBudgetExhausted       gateway.BudgetExhaustedFunc
	contextBudgetLimit      int
	refusalCarryForward     []guardRefusalCarry
	startTime               time.Time
	startupPhases           []gateway.StartupPhase
	gwLogf                  func(string, ...any)
	debugStatsf             func(format string, args ...any)
	stance                  guardManagedCachePosture
	guardMCPSessionBearer   string
	reloadPolicy            gateway.PolicyReloadFunc
	rollbackPolicy          gateway.PolicyReloadFunc
}

// newGuardManageGateway builds the kernel gateway for one guard launch from the
// already-resolved launch inputs. Pure motion out of cmdManageCommand: the gateway.Config
// literal is unchanged; the inputs arrive by name through guardManageGatewayInputs.
func newGuardManageGateway(gf *manageFlagSet, in guardManageGatewayInputs) *gateway.Server {
	wsAdmissionMode := in.wsAdmissionMode
	sessionLane := in.sessionLane
	gatewayModel := in.gatewayModel
	resolvedBase := in.resolvedBase
	up := in.up
	apiKey := in.apiKey
	loopbackOnly := in.loopbackOnly
	badRequestNotify := in.badRequestNotify
	failureObserver := in.failureObserver
	guardTraceID := in.guardTraceID
	wireErrors := in.wireErrors
	observeUpstreamResponse := in.observeUpstreamResponse
	apiKeyFunc := in.apiKeyFunc
	extraHeaders := in.extraHeaders
	extraHeadersFunc := in.extraHeadersFunc
	pinUpstream := in.pinUpstream
	accountFailoverFunc := in.accountFailoverFunc
	transientTargetFunc := in.transientTargetFunc
	inKernelModel := in.inKernelModel
	inKernelTok := in.inKernelTok
	inKernelQ4K := in.inKernelQ4K
	inKernelPlanner := in.inKernelPlanner
	localAlias := in.localAlias
	chatBackend := in.chatBackend
	useMetal := in.useMetal
	resolvedSpeculative := in.resolvedSpeculative
	requireKey := in.requireKey
	guardReadBearer := in.guardReadBearer
	toolFloorDenies := in.toolFloorDenies
	onBudgetExhausted := in.onBudgetExhausted
	contextBudgetLimit := in.contextBudgetLimit
	refusalCarryForward := in.refusalCarryForward
	startTime := in.startTime
	startupPhases := in.startupPhases
	gwLogf := in.gwLogf
	debugStatsf := in.debugStatsf
	stance := in.stance
	guardMCPSessionBearer := in.guardMCPSessionBearer
	reloadPolicy := in.reloadPolicy
	rollbackPolicy := in.rollbackPolicy
	srv, err := gateway.New(gateway.Config{
		WorkspaceAdmission:           wsAdmissionMode,
		WorkspaceAdmissionPermissive: *gf.workspaceAdmissionPermissive,
		LiveIntegrityMode:            *gf.liveIntegrity,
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
		ExposeUpstreamErrorDetail:      loopbackOnly,
		UpstreamBadRequestNotify:       badRequestNotify,
		UpstreamResponseObserver:       observeUpstreamResponse,
		UpstreamTransportErrorObserver: func(err error) { wireErrors.Observe(time.Now(), err) },
		UpstreamFailureObserver:        failureObserver,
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
		InKernelModel:           inKernelModel,
		Tokenizer:               inKernelTok,
		InKernelQ4K:             inKernelQ4K,
		InKernelPlanner:         inKernelPlanner,
		LocalModelID:            localAlias,
		Backend:                 chatBackend,
		Metal:                   useMetal,
		SpeculativeMode:         resolvedSpeculative,
		PinUpstreamCredential:   pinUpstream,
		AnthropicModelTiers:     in.modelTiers,
		StrictAnthropicModelMap: len(in.modelTiers) > 0,
		RequireKey:              requireKey,
		// The read-scoped twin of RequireKey (#5400): accepted ONLY on the observability
		// reads, and published into the guard-session index so `fak session status <handle>`
		// can fetch this session's /debug/vars from another process with no port or key
		// knowledge — including on a guard bound beyond loopback, where the loopback
		// exemption does not apply and an operator would otherwise need the control key.
		ReadBearer:           guardReadBearer,
		VDSO:                 true,
		Invalidation:         "global",
		Version:              appversion.Current(),
		ReloadPolicy:         reloadPolicy,
		RollbackPolicy:       rollbackPolicy,
		ResetTrace:           resetTrace,
		ObserveTrace:         observeTrace,
		ObserveSession:       observeSession,
		ControlSession:       controlSession,
		SteerSession:         steerSession,
		RedirectSession:      redirectSession,
		AddConstraintSession: addConstraintSession,
		ListSessions:         listSessions,
		DecideSession:        decideSession,
		DebitSession:         debitSession,
		ResetOnBudget:        resetOnBudgetHook(*gf.resetOnBudget, contextBudgetLimit),
		OnBudgetExhausted:    onBudgetExhausted,
		DefaultTraceID:       guardTraceID,
		MCPSessionBearer:     guardMCPSessionBearer,
		GuardRecoveryPrompt:  guardRecoveryPrompt(refusalCarryForward),
		StartTime:            startTime,
		StartupPhases:        startupPhases,
		// Default OFF (clean terminal); --log routes the full structured stream to a file
		// or stderr. /metrics + /debug/vars + the audit journal carry the record regardless.
		Logf: gwLogf,
		// The observable debug layer (#793) is ON by default so the cache + token-value
		// economy of every turn is visible without a flag; --debug-stats=false or --quiet
		// silences it. The full JSON --log stream stays separate (and off by default).
		DebugStatsf:          debugStatsf,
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
		// installed floor (toolFloorDenies): true only for a name no argument could
		// make Allowed. nil would disable it; we always supply it.
		ToolFloorDenies: toolFloorDenies,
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
	return srv
}

// guardLaunchUpstreamObserver builds the upstream-response observer for one guard launch:
// it feeds the account harvester and the goal-park store from every upstream response.
func guardLaunchUpstreamObserver(command []string) func(int, http.Header) {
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
	return guardUpstreamObserver(quotaHarvester, parkStore, parkGoal, parkTemplate, os.Stderr)
}

// resolveGuardLaunchLane resolves the launch lane: --lane wins, then FAK_LANE, then the
// coordinator-controlled DISPATCH_LANE.
func resolveGuardLaunchLane(gf *manageFlagSet) string {
	sessionLane := strings.TrimSpace(*gf.laneFlag)
	if sessionLane == "" {
		sessionLane = strings.TrimSpace(os.Getenv("FAK_LANE"))
	}
	if sessionLane == "" {
		sessionLane = strings.TrimSpace(os.Getenv("DISPATCH_LANE"))
	}
	return sessionLane
}

// startGuardDurabilityPublish runs the deferred session-durability setup in the background
// when enabled. See the comment at the call site for why it is deferred.
func startGuardDurabilityPublish(enabled bool, traceID string, command []string, descriptorMeta func([]string) session.DescriptorMeta) {
	if enabled {
		go func(traceID string, command []string) {
			meta := descriptorMeta(command)
			if err := configureServeSessionDurability(serveSessions, "", os.Stderr, meta); err != nil {
				fmt.Fprintln(os.Stderr, "fak guard:", err)
				return
			}
			if err := registerServeSessionDurability(context.Background(), traceID); err != nil {
				fmt.Fprintln(os.Stderr, "fak guard:", err)
			}
		}(traceID, command)
	}
}

// resolveGuardBudgetEnvelope parses --budget-envelope and folds it into the context-token
// and wall-clock limits, unless the operator set those flags explicitly.
func resolveGuardBudgetEnvelope(gf *manageFlagSet, operatorFlags map[string]bool) (session.BudgetEnvelope, bool, int, time.Duration) {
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
	if hasGuardBudgetEnvelope && !operatorFlags["context-budget-tokens"] && guardBudgetEnvelope.Budget.ContextTokensLeft > 0 {
		contextBudgetLimit = guardBudgetEnvelope.Budget.ContextTokensLeft
	}
	maxDurationLimit := *gf.maxDuration
	if hasGuardBudgetEnvelope && !operatorFlags["max-duration"] && guardBudgetEnvelope.WallClockLimit() > 0 {
		maxDurationLimit = guardBudgetEnvelope.WallClockLimit()
	}
	return guardBudgetEnvelope, hasGuardBudgetEnvelope, contextBudgetLimit, maxDurationLimit
}

// guardManageHookInputs is the launch state the first child hook installer stage reads.
type guardManageHookInputs struct {
	gf           *manageFlagSet
	cancel       context.CancelFunc
	command      []string
	injected     [][2]string
	launchPlan   guardLaunchPlan
	gwURL        string
	guardTraceID string
	setFlags     map[string]bool
}

// guardManageHookWiring is what the first child hook installer stage hands back to cmdManageCommand.
type guardManageHookWiring struct {
	command             []string
	injected            [][2]string
	launchPlan          guardLaunchPlan
	preCompactInstall   guardPreCompactInstall
	stopHookInstall     guardStopHookInstall
	sessionStartInstall guardSessionStartInstall
	handoffCfg          guardTaskHandoffConfig
}

// cmdManageChildHookWiring installs the first child-side hook stage for one guard launch: PreCompact,
// Stop, toolproc, SessionStart, and the Claude routing env. Pure motion from cmdManageCommand; the
// Codex and Pi stages stay in the caller so their install values keep their own types there.
func cmdManageChildHookWiring(in guardManageHookInputs) guardManageHookWiring {
	cancel, gf, command, injected, launchPlan := in.cancel, in.gf, in.command, in.injected, in.launchPlan
	gwURL, guardTraceID, setFlags := in.gwURL, in.guardTraceID, in.setFlags
	var err error
	var preCompactInstall guardPreCompactInstall
	var preCompactEnv [][2]string
	command, preCompactEnv, preCompactInstall, err = installGuardPreCompactHook(command, *gf.preCompactHook, gwURL)
	if err != nil {
		abortChildWiring(cancel, "Claude PreCompact hook setup", err, 1)
	}
	injected = append(injected, preCompactEnv...)
	// Install the deny-all auto-continue Stop hook, MERGING it into the SAME --settings file the
	// PreCompact hook wrote (preCompactInstall.SettingsPath; "" when PreCompact is off, in which
	// case the Stop hook writes + injects its own). This is the harness half of the deny-all
	// false-stop fix: it resumes the agent past a turn the floor refused entirely. See guard_stophook.go.
	handoffCfg := cmdManageTaskHandoffConfig(cancel, launchPlan, setFlags, *gf.taskHandoffMode, *gf.taskHandoffFile, *gf.taskHandoffRepo, *gf.taskHandoffLive, *gf.probeMode)
	// Resolve the operator-directed gate mode with the operator-absent cap: an attended interactive
	// child is capped so a human's genuine question can always end the turn; a headless child — or an
	// interactive child an orchestrator marked unattended (guardOperatorUnattended, #4951) — reaches
	// enforce. Same guardChildInteractive signal the task-handoff gate leans on above, plus the
	// operator-presence axis that tells an operator-driven interactive session from an attended one.
	operatorDirectedMode := guardOperatorDirectedEffectiveMode(*gf.operatorDirected, setFlags["operator-directed"], launchPlan.interactive(), guardOperatorUnattended())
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
	injected = append(injected, guardClaudeSessionHeaderEnv(command, os.Getenv("ANTHROPIC_CUSTOM_HEADERS"))...)
	routingSettings := sessionStartSettings
	if strings.TrimSpace(sessionStartInstall.SettingsPath) != "" {
		routingSettings = sessionStartInstall.SettingsPath
	}
	command, _, err = installGuardClaudeRoutingEnv(command, injected, routingSettings)
	if err != nil {
		abortChildWiring(cancel, "Claude routing env setup", err, 1)
	}
	return guardManageHookWiring{
		command:             command,
		injected:            injected,
		launchPlan:          launchPlan,
		preCompactInstall:   preCompactInstall,
		stopHookInstall:     stopHookInstall,
		sessionStartInstall: sessionStartInstall,
		handoffCfg:          handoffCfg,
	}
}

// cmdManageChildEnvTail finishes the child launch env after the Pi stage: the OpenCode config, the
// auto-compact window, the non-interactive git env, and the session-scope allow id. Pure motion from
// cmdManageCommand, in the same order.
func cmdManageChildEnvTail(command []string, injected [][2]string, launchPlan guardLaunchPlan, gf *manageFlagSet, gwURL, up string) ([]string, [][2]string, guardLaunchPlan, openCodeConfigInstall) {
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
	return command, injected, launchPlan, opencodeInstall
}
