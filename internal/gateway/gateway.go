package gateway

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/auditreceipt"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/harnessversion"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/kv"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
	"github.com/anthony-chaudhary/fak/internal/policy"
	"github.com/anthony-chaudhary/fak/internal/rungobs"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/toolplugin"
	"github.com/anthony-chaudhary/fak/internal/vcacheobserve"
	"github.com/anthony-chaudhary/fak/internal/vdso"
	"github.com/anthony-chaudhary/fak/pkg/turncost"
)

type ConfigError struct {
	Field  string
	Reason string
}

func (e *ConfigError) Error() string {
	return fmt.Sprintf("gateway: invalid configuration: %s: %s", e.Field, e.Reason)
}

type validatedServerConfig struct {
	causalEmbeddings        *causalEmbeddingProvider
	embeddingsBackend       string
	mcpSessionBearer        string
	mcpAgentID              string
	mcpSessionBearerDigest  [32]byte
	engineID                string
	toolGuardMode           string
	liveIntegrityMode       LiveIntegrityMode
	ctxPagingMode           string
	chatToolResultElideMode string
	exposeAllow             func(toolName string) bool
	tenantKeyset            *keyset
}

func validateNewServerConfig(cfg Config) (*validatedServerConfig, error) {
	if cfg.AllowLAN && len(cfg.KeyPrincipals) > 0 {
		return nil, &ConfigError{Field: "AllowLAN", Reason: "cannot be combined with KeyPrincipals: the LAN exemption would skip authentication on every route, including the host-wide operator plane, for every private-network peer"}
	}
	causalEmbeddings, embeddingErr := newCausalEmbeddingProvider(cfg)
	if embeddingErr != nil {
		return nil, embeddingErr
	}
	embeddingsBackend := strings.ToLower(strings.TrimSpace(cfg.EmbeddingsBackend))
	switch embeddingsBackend {
	case "", "hash":
	default:
		return nil, &ConfigError{Field: "EmbeddingsBackend", Reason: fmt.Sprintf("unknown backend %q (want \"\" or \"hash\")", cfg.EmbeddingsBackend)}
	}
	if err := validateDFlash2Config(cfg); err != nil {
		return nil, err
	}
	if cfg.ExpertParallelRanks > 1 {
		if err := model.ValidateEPFanoutCoverage(cfg.ExpertParallelRanks, epFanoutURLsFromEnv("")); err != nil {
			return nil, fmt.Errorf("gateway: expert-parallel fanout: %w", err)
		}
	}
	mcpSessionBearer := strings.TrimSpace(cfg.MCPSessionBearer)
	mcpAgentID := strings.TrimSpace(cfg.MCPAgentID)
	if mcpAgentID != "" && (mcpSessionBearer == "" || strings.EqualFold(mcpAgentID, string(PrincipalHuman))) {
		return nil, &ConfigError{Field: "MCPAgentID", Reason: "requires authenticated non-human MCP launch"}
	}
	if abi.Engine(agent.FakReadEngineID) == nil {
		agent.RegisterReadEngine("")
	}
	if abi.ActiveResolver() == nil {
		return nil, errors.New("gateway: no Ref resolver registered (blank-import internal/registrations before New)")
	}
	engineID := cfg.EngineID
	if engineID == "" {
		engineID = "inkernel"
	}
	if !engineRegistered(engineID) {
		return nil, fmt.Errorf("gateway: engine %q is not registered (have: %s)", engineID, strings.Join(abi.EngineIDs(), ", "))
	}
	if err := agent.ValidateSoftSlotPolicy(cfg.LlamaSoftSlotPolicy); err != nil {
		return nil, fmt.Errorf("gateway: --llama-soft-slot-policy: %w", err)
	}
	if _, err := ParseWorkspaceAdmissionMode(cfg.WorkspaceAdmission); err != nil {
		return nil, fmt.Errorf("gateway: workspace admission mode: %w", err)
	}
	toolGuardMode, err := ParseToolGuardMode(cfg.ToolGuard)
	if err != nil {
		return nil, fmt.Errorf("gateway: tool guard mode: %w", err)
	}
	liveIntegrityMode, err := ParseLiveIntegrityMode(cfg.LiveIntegrityMode)
	if err != nil {
		return nil, fmt.Errorf("gateway: live integrity mode: %w", err)
	}
	ctxPagingMode, err := ParseCtxPagingMode(cfg.CtxPaging)
	if err != nil {
		return nil, fmt.Errorf("gateway: ctx paging mode: %w", err)
	}
	chatToolResultElideMode, err := ParseChatToolResultElideMode(cfg.ChatToolResultElide)
	if err != nil {
		return nil, fmt.Errorf("gateway: chat tool-result elide mode: %w", err)
	}
	if cfg.RouteManifest != nil {
		if err := cfg.RouteManifest.Validate(); err != nil {
			return nil, fmt.Errorf("gateway: route manifest: %w", err)
		}
	}
	if cfg.RouteAccounts != nil {
		if err := cfg.RouteAccounts.Validate(); err != nil {
			return nil, fmt.Errorf("gateway: route accounts: %w", err)
		}
	}
	exposeAllow, err := compileToolExposeAllow(cfg.ExposeTools)
	if err != nil {
		return nil, err
	}
	if err := validateToolDescriptors(); err != nil {
		return nil, err
	}
	tenantKeyset, err := newTenantKeyset(cfg.KeyPrincipals)
	if err != nil {
		return nil, err
	}
	return &validatedServerConfig{
		causalEmbeddings:        causalEmbeddings,
		embeddingsBackend:       embeddingsBackend,
		mcpSessionBearer:        mcpSessionBearer,
		mcpAgentID:              mcpAgentID,
		mcpSessionBearerDigest:  sha256.Sum256([]byte(mcpSessionBearer)),
		engineID:                engineID,
		toolGuardMode:           toolGuardMode,
		liveIntegrityMode:       liveIntegrityMode,
		ctxPagingMode:           ctxPagingMode,
		chatToolResultElideMode: chatToolResultElideMode,
		exposeAllow:             exposeAllow,
		tenantKeyset:            tenantKeyset,
	}, nil
}

func initServerRuntime(cfg Config, vc *validatedServerConfig, startup *startupProfile, logf func(string, ...any)) (*Server, error) {
	modelName := cfg.Model
	if modelName == "" {
		modelName = vc.engineID
	}
	version := cfg.Version
	if version == "" {
		version = "dev"
	}

	proxyURLs, err := proxyBaseURLs(cfg)
	if err != nil {
		return nil, err
	}
	var embeddingsUp *embeddingsUpstream
	if len(proxyURLs) > 0 && vc.embeddingsBackend != "hash" {
		_, dialURL := parseReplicaEntry(proxyURLs[0])
		embeddingsUp = &embeddingsUpstream{
			baseURL:      dialURL,
			apiKey:       cfg.APIKey,
			apiKeyFunc:   cfg.APIKeyFunc,
			extraHeaders: cloneConfigHeaders(cfg.ExtraHeaders),
			client:       &http.Client{Timeout: 2 * time.Minute},
		}
	}

	planner, servedSide, upstreamSide, inKernelModelButChatIsMock, err := selectChatPlanner(cfg, modelName, proxyURLs, logf, startup)
	if err != nil {
		return nil, err
	}
	remoteCache, err := newEngineCacheClient(cfg)
	if err != nil {
		return nil, err
	}

	t := time.Now()
	if g, ok := vdso.ParseGranularity(cfg.Invalidation); ok {
		vdso.Default.SetGranularity(g)
	} else {
		return nil, fmt.Errorf("gateway: unknown invalidation granularity %q (want global|namespace|resource)", cfg.Invalidation)
	}
	startup.phase("vdso-config", time.Since(t))

	t = time.Now()
	k := kernel.New(vc.engineID, kernel.WithAdjudicators(append([]abi.Adjudicator(nil), cfg.Adjudicators...)))
	k.SetVDSO(cfg.VDSO)
	startup.phase("kernel-init", time.Since(t))

	cacheStream := cachemeta.NewStreamMetrics()
	vdso.Default.SetCacheEventSink(func(ev vdso.CacheEvent) {
		cacheStream.Observe(string(ev.Kind), ev.Entry)
	})
	rungObs := rungobs.New()
	abi.RegisterEmitter(rungObs)

	var ctxView *agent.CtxViewPlanner
	if cfg.CtxViewBudget > 0 {
		ctxView = &agent.CtxViewPlanner{Enabled: true, Budget: cfg.CtxViewBudget}
	}
	var admissionCtl *AdmissionController
	if cfg.InKernelModel != nil && cfg.Tokenizer != nil && len(proxyURLs) == 0 {
		admissionCtl = NewAdmissionController(admissionPolicyFromEnv(DefaultAdmissionPolicy()))
	}

	var nativeCodeCatalog []agent.ToolDef
	if cfg.NativeCodeWorkspace != "" {
		exactAllowedCommands := append([]string(nil), cfg.NativeExactAllowedCommands...)
		nativeCodeCatalog, err = agent.ArmCodeToolsWithOptions(agent.CodeToolsOptions{
			Root:                 cfg.NativeCodeWorkspace,
			Focused:              true,
			ExactAllowedCommands: exactAllowedCommands,
			MaxCommandTime:       cfg.NativeMaxCommandTime,
		})
		if err != nil {
			return nil, fmt.Errorf("native code workspace: %w", err)
		}
	}

	otlpCapacity := cfg.OTLPQueueCapacity
	if otlpCapacity == 0 {
		otlpCapacity = 256
	}
	otlpTimeout := cfg.OTLPTimeout
	if otlpTimeout == 0 {
		otlpTimeout = 2 * time.Second
	}
	otlp, err := newOTLPExporter(cfg.OTLPEndpoint, otlpCapacity, otlpTimeout)
	if err != nil {
		return nil, err
	}
	orgAudit, err := auditreceipt.New(cfg.OrgAudit)
	if err != nil {
		return nil, err
	}

	harnessRouter := cfg.HarnessRouter
	if harnessRouter == nil {
		harnessRouter = harnessversion.NewStickySessionRouter()
		_ = harnessRouter.Register(harnessversion.VersionDescriptor{
			Version: string(harnessversion.VersionV1),
			Weight:  100,
			Active:  true,
		})
	}
	s := buildServerBase(cfg, vc, startup, logf)
	s.version = version
	s.embeddingsUpstream = embeddingsUp
	s.k = k
	s.harnessRouter = harnessRouter
	s.servedSide = servedSide
	s.upstream = upstreamSide
	s.model = modelName
	s.planner = planner
	s.inKernelModelButChatIsMock = inKernelModelButChatIsMock
	s.engineCache = remoteCache
	s.admissionCtl = admissionCtl
	s.ctxView = ctxView
	s.cacheStream = cacheStream
	s.rungObs = rungObs
	s.otlp = otlp
	s.orgAudit = orgAudit
	s.nativeCodeCatalog = nativeCodeCatalog
	if strings.TrimSpace(cfg.OutcomeStorePath) != "" {
		if err := s.metrics.requestOutcomes.openDurable(strings.TrimSpace(cfg.OutcomeStorePath), time.Now()); err != nil {
			return nil, fmt.Errorf("outcome store: %w", err)
		}
	}
	return s, nil
}

func buildServerBase(cfg Config, vc *validatedServerConfig, startup *startupProfile, logf func(string, ...any)) *Server {
	traceIdentity := strings.TrimSpace(cfg.TraceIdentity)
	if traceIdentity == "" {
		traceIdentity = newTraceIdentity()
	}
	return &Server{
		causalEmbeddings:             vc.causalEmbeddings,
		defaultReasoningEffort:       strings.ToLower(strings.TrimSpace(cfg.DefaultReasoningEffort)),
		embeddingsHashOptIn:          vc.embeddingsBackend == "hash",
		workspaceAdmissionPermissive: cfg.WorkspaceAdmissionPermissive,
		workspaceAdmissionMode:       ResolveWorkspaceAdmissionMode(cfg),
		toolGuardOff:                 vc.toolGuardMode == ToolGuardOff,
		liveIntegrity:                NewLiveIntegrityTap(vc.liveIntegrityMode, cfg.LiveIntegrityObserver),
		ctxPagingMode:                vc.ctxPagingMode,
		chatToolResultElideOff:       vc.chatToolResultElideMode == ChatToolResultElideOff,
		sessionLane:                  strings.TrimSpace(cfg.SessionLane),
		toolPlugins:                  append([]toolplugin.Plugin(nil), cfg.ToolPlugins...),
		toolPreferences:              cfg.ToolPreferences,
		engineID:                     vc.engineID,
		controlIngress:               cfg.ControlIngress,
		requireKey:                   cfg.RequireKey,
		allowLAN:                     cfg.AllowLAN,
		readBearer:                   cfg.ReadBearer,
		policyRuntime:                cfg.PolicyRuntime,
		keyset:                       vc.tenantKeyset,
		exposeUpstreamErrorDetail:    cfg.ExposeUpstreamErrorDetail || exposeUpstreamErrorDetailEnv(),
		denialRecoveryOff:            cfg.DenialRecoveryOff,
		upstreamBadRequestNotify:     cfg.UpstreamBadRequestNotify,
		upstreamFailureObserver:      cfg.UpstreamFailureObserver,
		httpDrainTimeout:             cfg.HTTPDrainTimeout,
		logf:                         logf,
		debugStatsf:                  cfg.DebugStatsf,
		reloadPolicy:                 cfg.ReloadPolicy,
		rollbackPolicy:               cfg.RollbackPolicy,
		policyCanaryTurns:            cfg.PolicyCanaryTurns,
		observePolicy:                cfg.ObservePolicy,
		resetTrace:                   cfg.ResetTrace,
		observeTrace:                 cfg.ObserveTrace,
		observeSession:               cfg.ObserveSession,
		controlSession:               cfg.ControlSession,
		steerSession:                 cfg.SteerSession,
		redirectSession:              cfg.RedirectSession,
		addConstraintSession:         cfg.AddConstraintSession,
		listSessions:                 cfg.ListSessions,
		trajctlMetrics:               cfg.TrajctlMetrics,
		serveStatusProvider:          cfg.ServeStatusProvider,
		decideSession:                cfg.DecideSession,
		stopGate:                     cfg.StopGate,
		debitSession:                 cfg.DebitSession,
		table:                        cfg.Table,
		scheduler:                    cfg.Scheduler,
		pool:                         cfg.Pool,
		sessionViews:                 newSessionViewRegistry(cfg.SessionViewCapacity),
		resetOnBudget:                cfg.ResetOnBudget,
		budgetDrained:                cfg.OnBudgetExhausted,
		defaultTraceID:               strings.TrimSpace(cfg.DefaultTraceID),
		traceIdentity:                traceIdentity,
		mcpSessionAuthEnabled:        vc.mcpSessionBearer != "",
		mcpSessionBearerDigest:       vc.mcpSessionBearerDigest,
		mcpAgentID:                   vc.mcpAgentID,
		guardRecoveryPrompt:          strings.TrimSpace(cfg.GuardRecoveryPrompt),
		startup:                      startup,
		compactHistoryBudget:         cfg.CompactHistoryBudget,
		positiveResidualSubstitution: cfg.PositiveResidualSubstitution,
		autoCheckpoint:               cfg.AutoCheckpoint,
		ctxExpenseWarn:               ctxExpenseThresholdOr(cfg.CtxExpenseWarnTokens, ctxExpenseWarnTokensDefault),
		ctxExpenseBlock:              ctxExpenseThresholdOr(cfg.CtxExpenseBlockTokens, ctxExpenseBlockTokensDefault),
		ctxExpenseGate:               cfg.CtxExpenseGate || envEnabled("FAK_CTX_EXPENSE_GATE"),
		compactAnchorHead:            cfg.CompactAnchorHead,
		assumeSessionTurns:           cfg.AssumeSessionTurns,
		compactSolvencyFloorTokens:   cfg.CompactSolvencyFloorTokens,
		exposeProfile:                cfg.ExposeProfile,
		elideResultBytes:             ablateUncachedTrimBytes(cfg.ElideResultBytes),
		elideStaleReads:              cfg.ElideStaleReads,
		modelPassthrough:             cfg.ModelPassthrough,
		provider:                     strings.TrimSpace(cfg.Provider),
		prefixGuard:                  cfg.PrefixGuard || envEnabled("FAK_ABLATE_PREFIX_GUARD"),
		contextEpoch:                 newContextEpochGate(envEnabled("FAK_ABLATE_CONTEXT_EPOCH")),
		vcacheAnchor:                 cfg.VCacheAnchor || envEnabled("FAK_ABLATE_BP_PLAN"),
		vcacheCalibration:            cloneVCacheRuntimeCalibration(cfg.VCacheCalibration),
		toolFloorDenies:              cfg.ToolFloorDenies,
		exposeAllow:                  vc.exposeAllow,
		deferMCPTools:                cfg.DeferMCPTools || envEnabled("FAK_DEFER_MCP_TOOLS"),
		disableMCPDefer:              cfg.DisableMCPDefer,
		mcpToolCeiling:               cfg.MCPToolCeiling,
		modelVision:                  cfg.ModelVision,
		deferColdTools:               cfg.DeferColdTools || envEnabled("FAK_DEFER_COLD_TOOLS"),
		observers:                    newObserverStratum(observerJournalPath(), logf),
		feed:                         newCoherenceFeed(0),
		sessionFeed:                  newSessionFeed(0),
		activity:                     newSessionActivity(),
		toolPages:                    ctxmmu.NewToolPageTable(nil),
		metrics:                      newGatewayMetrics(time.Now()),
		nativeReceiptMetrics:         nativeperf.NewReceiptMetrics(0),
		turnCost:                     turncost.NewCollector(),
		route:                        newRouteLive(cfg.RouteManifest),
		roster:                       cfg.RouteAccounts,
		llamaSlotAffinity:            cfg.LlamaSlotAffinity,
		llamaSoftSlot:                cfg.LlamaSoftSlot,
		llamaSoftPolicy:              cfg.LlamaSoftSlotPolicy,
		native:                       cfg.Native,
		nativeMaxTurns:               nativeMaxTurnsOr(cfg.NativeMaxTurns),
		nativeSpeculate:              cfg.NativeSpeculate,
		vdsoProxyFill:                cfg.VDSOProxyFill,
		maxAgeByTool:                 cfg.ToolMaxAge,
		pinUpstreamCredential:        cfg.PinUpstreamCredential,
		anthropicModelTiers:          cloneAnthropicModelTiers(cfg.AnthropicModelTiers),
		strictAnthropicModelMap:      cfg.StrictAnthropicModelMap,
	}
}

func wireServerHooks(s *Server, cfg Config) {
	s.installRichDashboardManager(cfg.RichDashboards)
	if s.roster != nil {
		s.rosterLive.Store(s.roster)
	}
	if router := replicaDispatchOf(s.planner); router != nil {
		s.fleetRouter = router
		s.SetFleetMembership(router.FleetMembership())
		if envEnabled("FAK_GATEWAY_STICKY_PREFIX_ROUTE") {
			n := len(router.Replicas())
			if n < 1 {
				n = 1
			}
			s.UseFleetPickPolicy(context.Background(), NewFleetCachePickPolicy(NewSlackTolerantFleetCacheRouter(n, 64, 1.5)))
		}
	}
	if envEnabled("FAK_GATEWAY_CHANNEL_SPLIT") {
		s.channelSplit = NewChannelSplit(64, 64)
	}
	if envEnabled("FAK_GATEWAY_PAIR_ROUTER") {
		s.pairRouter = newGatewayPairRouter(s.fleetRouter)
	}
	if envEnabled("FAK_GATEWAY_TENSORFOLD_SCORER") {
		armChoiceScorer(s.planner != nil)
	}
	if cfg.ReloadRoute != nil {
		s.routeWatcher.Store(cfg.ReloadRoute)
	}
	s.ensureBuiltinComponentReloaders()
	s.cacheTTL1H.Store(cfg.CacheTTL1H || envEnabled("FAK_ABLATE_TTL_1H"))

	walkHTTPPlanners(s.planner, func(hp *agent.HTTPPlanner) {
		hp.LocalFitDisabled = true
		hp.RetryNotify = s.onUpstreamRetry
		hp.AuthRefreshNotify = s.onAuthRefresh
		hp.ForbiddenRetryNotify = s.onForbiddenRetry
		hp.AccountFailoverNotify = s.onAccountFailover
		hp.SoftStallNotify = s.onSoftProgressStall
	})

	s.loops = newBgloopSupervisor(s)
	if window := cfg.FirstTokenWatchdog; window > 0 {
		s.firstTokenWatchdog = func() time.Duration { return window }
	}

	var anchor int
	if cfg.CompactAnchorHead {
		anchor = 1
	}
	var streamTimeoutMs uint32
	if cfg.StreamProgressTimeout > 0 {
		streamTimeoutMs = uint32(cfg.StreamProgressTimeout / time.Millisecond)
	} else if cfg.StreamProgressTimeout == 0 {
		streamTimeoutMs = uint32(agent.DefaultStreamProgressTimeout / time.Millisecond)
	}
	s.versionedConfig.Store(&VersionedScalarConfig{
		Epoch: 1,
		Config: ScalarConfig{
			CompletionDeadlineMs:    0,
			StreamProgressTimeoutMs: streamTimeoutMs,
			MaxWaitingSeqs:          1024,
			CompactHistoryBudget:    cfg.CompactHistoryBudget,
			CompactAnchorHead:       anchor,
			LogLevel:                "info",
		},
	})

	if s.admissionCtl != nil {
		if s.table != nil {
			s.admissionCtl.SetTable(s.table)
		}
		if s.scheduler != nil {
			s.admissionCtl.SetSequencer(s.scheduler)
		}
		if s.pool != nil {
			s.admissionCtl.SetFleet(s.pool)
		}
	}
	if s.observeSession == nil && s.table != nil {
		s.observeSession = func(_ context.Context, traceID string) SessionState {
			return s.enrichSessionState(toGatewaySessionState(s.table.Get(traceID)))
		}
	}
	if s.listSessions == nil && s.table != nil {
		s.listSessions = func(_ context.Context) []SessionState {
			snap := s.table.Snapshot()
			out := make([]SessionState, 0, len(snap))
			for _, st := range snap {
				out = append(out, s.enrichSessionState(toGatewaySessionState(st)))
			}
			return out
		}
	}
	if s.table != nil && s.sessionFeed != nil {
		s.table.WatchRevisions(func(st session.State) {
			s.PublishSessionRevision(toGatewaySessionState(st))
		})
	}

	kvs := cfg.KVStore
	if kvs == nil {
		if store, err := kv.DefaultStore(); err == nil {
			kvs = store
		}
	}
	s.kvStore = kvs

	if ikp, ok := s.planner.(*agent.InKernelPlanner); ok {
		ikp.SetRestoreStash(s.stashRestore)
	}
	if dp, ok := s.planner.(*DualPlanner); ok {
		if ikp, ok := dp.local.(*agent.InKernelPlanner); ok {
			ikp.SetRestoreStash(s.stashRestore)
		}
	}
	if s.metalMTPCoord == nil {
		s.metalMTPCoord = s.activeMetalMTPCoordinator()
	}
	s.metrics.setPerfIdentity(s.model, s.perfIdentity())
	s.metrics.nativePhases = s.nativeReceiptMetrics
}

func New(cfg Config) (*Server, error) {
	vc, err := validateNewServerConfig(cfg)
	if err != nil {
		return nil, err
	}
	attachStepObservation()

	logf := cfg.Logf
	if logf == nil {
		logf = func(format string, args ...any) { log.Printf(format, args...) }
	}
	startup := newStartupProfile(cfg.StartTime)
	for _, ph := range cfg.StartupPhases {
		startup.phaseWithProvenance(ph.Name, ph.Dur, ph.Provenance)
	}

	s, err := initServerRuntime(cfg, vc, startup, logf)
	if err != nil {
		return nil, err
	}
	wireServerHooks(s, cfg)
	return s, nil
}

func (s *Server) KVStore() kv.Store {
	return s.kvStore
}

func (s *Server) CompactDenySummary(adjs []ToolAdjudication) string {
	return CompactDenySummary(adjs)
}

func (s *Server) VerifyNominalHostCallbacks(variants []ExecutionVariant, hasOOMProof bool) (CallbackElisionAuditReceipt, error) {
	return VerifyNominalHostCallbackRetention(variants, hasOOMProof)
}

func (s *Server) ApplyGrammarMask(logits []float32, allowedTokens map[int]bool) (GrammarMaskDomainMonotonicityReceipt, error) {
	return ApplyGrammarMaskWithMonotonicity(logits, allowedTokens)
}

func (s *Server) EvaluateSpeculativeRunaway(hardPrompts []string, maxTokens int) (RunawayEvaluationReceipt, error) {
	return EvaluateSpeculativeRecoveryRunaway(hardPrompts, maxTokens)
}

func (s *Server) installRichDashboardManager(cfg RichDashboardConfig) {
	s.richDashboards = newRichDashboardManager(cfg)
	s.richDashboards.listenerAddress = func() string {
		if addr := s.boundAddr.Load(); addr != nil {
			return *addr
		}
		return ""
	}
}

func selectChatPlanner(cfg Config, model string, proxyURLs []string, logf func(string, ...any), startup *startupProfile) (agent.Planner, servingLocality, *servingLocality, bool, error) {
	var planner agent.Planner
	var err error
	t := time.Now()
	inKernelModelButChatIsMock := false
	side := localityUnknown
	switch {
	case len(proxyURLs) == 0 && cfg.NativeChatPlanner != nil:
		planner = cfg.NativeChatPlanner
		side = localitySelfHosted
	case len(proxyURLs) != 0 && cfg.InKernelModel != nil && cfg.Tokenizer != nil:
		proxy, perr := newProxyPlanner(cfg, model, proxyURLs)
		if perr != nil {
			return nil, localityUnknown, nil, false, perr
		}
		localID := localModelIDOr(cfg.LocalModelID)
		planner, err = NewDualPlanner(proxy, newInKernelChatPlanner(cfg, localID, logf), localID)
		if err != nil {
			return nil, localityUnknown, nil, false, err
		}
		logf("gateway: dual planner — model id %q (and \"local\") decodes in-kernel; every other model id proxies upstream", localID)
	case len(proxyURLs) != 0:
		planner, err = newProxyPlanner(cfg, model, proxyURLs)
		if err != nil {
			return nil, localityUnknown, nil, false, err
		}
	case cfg.InKernelModel != nil && cfg.Tokenizer != nil:
		planner = newInKernelChatPlanner(cfg, model, logf)
		side = localitySelfHosted
	case cfg.InKernelModel != nil:
		return nil, localityUnknown, nil, false, &ConfigError{
			Field:  "Tokenizer",
			Reason: "loaded in-kernel model cannot fall back to scripted chat without a tokenizer; configure Tokenizer or an explicit proxy",
		}
	default:
		logf("gateway: WARNING — POST /v1/chat/completions is served by the DETERMINISTIC MOCK planner: responses are SCRIPTED, not model output. Pass --base-url (proxy a real provider) or --gguf/FAK_MODEL_DIR (serve the in-kernel model) to disable the mock.")
		planner = agent.NewMockPlanner(model)
	}
	startup.phase("planner-init", time.Since(t))
	return planner, side, upstreamAttribution(proxyURLs), inKernelModelButChatIsMock, nil
}

func ablateUncachedTrimBytes(configured int) int {
	if configured <= 0 && envEnabled("FAK_ABLATE_UNCACHED_TRIM") {
		return DefaultElideResultBytes
	}
	return configured
}

func admissionPolicyFromEnv(p AdmissionPolicy) AdmissionPolicy {
	if envEnabled("FAK_GATEWAY_PREFILL_BUDGET") && p.PrefillTokenBudget <= 0 {
		if p.TokenBudget > 0 {
			p.PrefillTokenBudget = p.TokenBudget / 2
		} else {
			p.PrefillTokenBudget = 4096
		}
	}
	return p
}

func newGatewayPairRouter(fleet *ReplicaDispatch) *PairRouter {
	pr := NewPairRouter()
	if fleet != nil {
		for _, r := range fleet.Replicas() {
			pr.Register(PairDevice{ID: r.Name, Healthy: true})
		}
	}
	return pr
}

func envEnabled(name string) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(name))) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

func walkHTTPPlanners(p agent.Planner, fn func(*agent.HTTPPlanner)) {
	if p == nil {
		return
	}
	if hp, ok := p.(*agent.HTTPPlanner); ok {
		fn(hp)
		return
	}
	if w, ok := p.(interface{ WalkPlanners(func(agent.Planner)) }); ok {
		w.WalkPlanners(func(child agent.Planner) {
			walkHTTPPlanners(child, fn)
		})
		return
	}
	if d, ok := p.(*DualPlanner); ok {
		walkHTTPPlanners(d.Proxy(), fn)
	}
}

func (s *Server) onUpstreamRetry(attempt, status int, wait time.Duration) {
	if s == nil {
		return
	}
	if s.metrics != nil {
		s.metrics.observeUpstreamRetry(wait)
	}
	if s.debugStatsf != nil {
		s.debugStatsf("fak-turn retry attempt=%d status=%d wait=%s", attempt, status, wait.Round(100*time.Millisecond))
	}
}

func (s *Server) onSoftProgressStall(stall agent.SoftProgressStall) {
	if s == nil {
		return
	}
	if s.metrics != nil {
		s.metrics.observeSoftProgressStall(stall)
	}
	s.writeSoftProgressStall(stall)
	if s.debugStatsf != nil {
		s.debugStatsf("fak-turn soft-no-progress elapsed=%s window=%s attempt=%d (turn continues; hard ceiling pending)",
			stall.ElapsedSinceProgress.Round(time.Second), stall.Window.Round(time.Second), stall.RetryAttempt)
	}
}

func (s *Server) onAuthRefresh(outcome string, attempt int) {
	if s == nil {
		return
	}
	if s.metrics != nil {
		s.metrics.observeUpstreamAuthRefresh(outcome)
	}
	if s.debugStatsf != nil {
		s.debugStatsf("fak-turn auth-refresh outcome=%s attempt=%d", outcome, attempt)
	}
}

func (s *Server) onForbiddenRetry(outcome string, attempt int) {
	if s == nil {
		return
	}
	if s.metrics != nil {
		s.metrics.observeUpstreamForbiddenRetry(outcome)
	}
	if s.debugStatsf != nil {
		s.debugStatsf("fak-turn forbidden-retry outcome=%s attempt=%d", outcome, attempt)
	}
}

func (s *Server) onAccountFailover(outcome string, attempt int) {
	if s == nil {
		return
	}
	if s.metrics != nil {
		s.metrics.observeUpstreamAccountFailover(outcome)
	}
	if s.debugStatsf != nil {
		s.debugStatsf("fak-turn account-failover outcome=%s attempt=%d", outcome, attempt)
	}
}

func newRouteLive(m *modelroute.Manifest) *modelroute.Live {
	if m == nil {
		return nil
	}
	return modelroute.NewLive(m)
}

func (s *Server) RouteLive() *modelroute.Live { return s.route }

func (s *Server) SetRouteWatcher(w *modelroute.Watcher) {
	s.routeWatcher.Store(w)
	s.ensureBuiltinComponentReloaders()
}

func (s *Server) currentRouteWatcher() *modelroute.Watcher { return s.routeWatcher.Load() }

func (s *Server) currentRoster() *modelroute.Roster {
	if s == nil {
		return nil
	}
	if r := s.rosterLive.Load(); r != nil {
		return r
	}
	return s.roster
}

func (s *Server) RouteRoster() *modelroute.Roster { return s.currentRoster() }

func (s *Server) SwapRouteRoster(r *modelroute.Roster) {
	if s == nil || r == nil {
		return
	}
	s.rosterLive.Store(r)
}

func (s *Server) RecordStartupPhase(name string, dur time.Duration, provenance string) {
	s.startup.phaseWithProvenance(name, dur, provenance)
}

func (s *Server) BeginChildStartup(at time.Time) { s.startup.beginChildStartup(at) }

func (s *Server) MarkChildUsable(at time.Time) { s.startup.markChildUsable(at) }

func (s *Server) MarkReady() {
	if s == nil {
		return
	}
	s.startup.markReady(time.Now())
}

func (s *Server) BoundAddr() string {
	if s == nil {
		return ""
	}
	if p := s.boundAddr.Load(); p != nil {
		return *p
	}
	return ""
}

func (s *Server) AdjudicationSummary() AdjudicationSummary {
	if s == nil {
		return AdjudicationSummary{ByReason: map[string]uint64{}}
	}
	sum := s.metrics.adjudicationSummary()
	sum.CompactionBudget = s.compactHistoryBudget
	return sum
}

func (s *Server) SetPolicyRuntime(pr *policy.Runtime) {
	if s == nil {
		return
	}
	s.policyRuntime = pr
}

func (s *Server) PolicyRuntime() *policy.Runtime {
	if s == nil {
		return nil
	}
	return s.policyRuntime
}

func (s *Server) KernelCounters() kernel.Counters {
	if s == nil {
		return kernel.Counters{}
	}
	return s.k.Counters()
}

func (s *Server) HarnessCoherenceSummary() HarnessCoherenceSummary {
	if s == nil {
		return HarnessCoherenceSummary{}
	}
	return s.metrics.harnessCoherenceSummary()
}

func (s *Server) AssumeSessionTurns() int {
	if s == nil {
		return 0
	}
	return s.assumeSessionTurns
}

func (s *Server) CompactHistoryBudget() int {
	if s == nil {
		return 0
	}
	return s.compactHistoryBudget
}

func (s *Server) ExposeProfile() string {
	if s == nil {
		return ""
	}
	return s.exposeProfile
}

func (s *Server) VCacheTurnsSnapshot() ([]vcacheobserve.Turn, bool) {
	if s == nil {
		return nil, false
	}
	turns, capped := s.metrics.vcacheTurnsSnapshot()
	attachVCacheContextEconomics(turns, s.compactHistoryBudget)
	return turns, capped
}

func (s *Server) SetModelLoadProfile(p *ModelLoadProfile) {
	if s == nil {
		return
	}
	s.modelLoadMu.Lock()
	s.modelLoad = p.clone()
	if s.modelLoad != nil {
		s.modelLoad.LoadID = randomHex(16)
		s.modelLoad.RecordedUnixMS = time.Now().UnixMilli()
		s.modelLoad.requestOrdinal = 0
	}
	s.modelLoadMu.Unlock()
}

func (s *Server) modelLoadProfile() *ModelLoadProfile {
	s.modelLoadMu.Lock()
	defer s.modelLoadMu.Unlock()
	return s.modelLoad.clone()
}
