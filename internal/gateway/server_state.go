package gateway

import (
	"context"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/auditreceipt"
	"github.com/anthony-chaudhary/fak/internal/bgloop"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/callavoid"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/enginecache"
	"github.com/anthony-chaudhary/fak/internal/guardrsi"
	"github.com/anthony-chaudhary/fak/internal/harnessversion"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/kv"
	"github.com/anthony-chaudhary/fak/internal/kvbudget"
	"github.com/anthony-chaudhary/fak/internal/macobs"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
	"github.com/anthony-chaudhary/fak/internal/policy"
	"github.com/anthony-chaudhary/fak/internal/researcharm"
	"github.com/anthony-chaudhary/fak/internal/rungobs"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/toolplugin"
	"github.com/anthony-chaudhary/fak/pkg/remotemaint"
	"github.com/anthony-chaudhary/fak/pkg/turncost"
)

// TraceResetResponse is the wire result of POST /v1/fak/trace/reset.
type TraceResetResponse struct {
	Reset   bool   `json:"reset"`
	TraceID string `json:"trace_id"`
}

type SessionState struct {
	TraceID          string                  `json:"trace_id"`
	Run              string                  `json:"run"`
	TokensUsed       int                     `json:"tokens_used,omitempty"`
	TokenUsage       int                     `json:"token_usage,omitempty"`
	Budget           SessionBudget           `json:"budget"`
	Priority         int                     `json:"priority"`
	Pace             SessionPace             `json:"pace"`
	Reason           string                  `json:"reason,omitempty"`
	ContinuationID   string                  `json:"continuation_id,omitempty"`
	ParentTrace      string                  `json:"parent_trace,omitempty"`
	Generation       int                     `json:"generation,omitempty"`
	CacheAffinity    SessionCacheAffinity    `json:"cache_affinity,omitempty,omitzero"`
	ResetTransaction SessionResetTransaction `json:"reset_transaction,omitempty,omitzero"`
	ProviderBoundary SessionProviderBoundary `json:"provider_boundary,omitempty,omitzero"`
	Assumptions      []SessionAssumption     `json:"assumptions,omitempty"`
	Time             SessionTime             `json:"time,omitempty,omitzero"`
	Throughput       SessionThroughput       `json:"throughput,omitempty,omitzero"`
	Activity         ActionCounts            `json:"activity,omitempty,omitzero"`
	Rev              uint64                  `json:"rev"`
}

type SessionTime struct {
	Bounded          bool  `json:"bounded,omitempty"`
	Exceeded         bool  `json:"exceeded,omitempty"`
	ElapsedSeconds   int64 `json:"elapsed_seconds,omitempty"`
	RemainingSeconds int64 `json:"remaining_seconds,omitempty"`
	LimitSeconds     int64 `json:"limit_seconds,omitempty"`
}

func (t SessionTime) IsZero() bool { return t == SessionTime{} }

type SessionAssumption struct {
	TraceID    string  `json:"trace_id,omitempty"`
	Key        string  `json:"key"`
	Statement  string  `json:"statement,omitempty"`
	Source     string  `json:"source"` // user_stated, inferred, queried, witnessed, stale, unknown
	Confidence float64 `json:"confidence,omitempty"`
	Expiry     string  `json:"expiry,omitempty"`
	SourceRef  string  `json:"source_ref,omitempty"`
}

type SessionCacheAffinity struct {
	Action      string `json:"action,omitempty"`
	AffinityKey string `json:"affinity_key,omitempty"`
	FromTraceID string `json:"from_trace_id,omitempty"`
	ToTraceID   string `json:"to_trace_id,omitempty"`
	Reason      string `json:"reason,omitempty"`
}

// IsZero reports whether the decision is absent, for json omitzero.
func (d SessionCacheAffinity) IsZero() bool {
	return d.Action == "" && d.AffinityKey == "" && d.FromTraceID == "" && d.ToTraceID == "" && d.Reason == ""
}

// SessionResetTransaction is the gateway wire form of session.ResetTransaction.
type SessionResetTransaction struct {
	Schema           string                    `json:"schema,omitempty"`
	OldTrace         string                    `json:"old_trace,omitempty"`
	NewTrace         string                    `json:"new_trace,omitempty"`
	SeedDigest       string                    `json:"seed_digest,omitempty"`
	Contributors     []string                  `json:"contributors,omitempty"`
	OmittedSpans     []SessionResetOmittedSpan `json:"omitted_spans,omitempty"`
	BudgetRearm      SessionResetBudgetRearm   `json:"budget_rearm,omitempty,omitzero"`
	WarmPrefixDigest string                    `json:"warm_prefix_digest,omitempty"`
}

type SessionProviderBoundary struct {
	Schema            string `json:"schema,omitempty"`
	Provider          string `json:"provider,omitempty"`
	Source            string `json:"source,omitempty"`
	PreviousTrace     string `json:"previous_trace,omitempty"`
	ProviderSessionID string `json:"provider_session_id,omitempty"`
}

// IsZero reports whether no provider boundary is attached.
func (b SessionProviderBoundary) IsZero() bool { return b == (SessionProviderBoundary{}) }

// IsZero reports whether no reset transaction was attached.
func (tx SessionResetTransaction) IsZero() bool {
	return tx.Schema == "" && tx.OldTrace == "" && tx.NewTrace == "" &&
		tx.SeedDigest == "" && len(tx.Contributors) == 0 && len(tx.OmittedSpans) == 0 &&
		tx.BudgetRearm == (SessionResetBudgetRearm{}) && tx.WarmPrefixDigest == ""
}

// SessionResetBudgetRearm records the fresh budget armed by a reset.
type SessionResetBudgetRearm struct {
	TurnsLeft         int `json:"turns_left"`
	TokensLeft        int `json:"tokens_left"`
	ContextTokensLeft int `json:"context_tokens_left,omitempty"`
	ContextTokensCap  int `json:"context_tokens_cap,omitempty"`
}

// SessionResetOmittedSpan is a payload-free pointer to an omitted source span.
type SessionResetOmittedSpan struct {
	Index  int    `json:"index"`
	Role   string `json:"role,omitempty"`
	Digest string `json:"digest"`
	Reason string `json:"reason,omitempty"`
}

type SessionBudget struct {
	TurnsLeft             int   `json:"turns_left"`
	TokensLeft            int   `json:"tokens_left"`
	ContextTokensLeft     int   `json:"context_tokens_left,omitempty"`
	ContextTokensCap      int   `json:"context_tokens_cap,omitempty"`
	ResidentContextTokens int   `json:"resident_context_tokens,omitempty"`
	SpendMicroCentsLeft   int64 `json:"spend_micro_cents_left,omitempty"`
	SpendMicroCentsCap    int64 `json:"spend_micro_cents_cap,omitempty"`
}

type SessionPace struct {
	MaxTokensPerTurn int `json:"max_tokens_per_turn"`
	MinTurnGapMs     int `json:"min_turn_gap_ms"`
}

type SessionWall struct {
	LimitNanos int64 `json:"limit_nanos"`
}

type SessionThroughput struct {
	ExpectedTokensPerSec float64 `json:"expected_tokens_per_sec,omitempty"`
	MinTokensPerSec      float64 `json:"min_tokens_per_sec,omitempty"`
	ObservedTokensPerSec float64 `json:"observed_tokens_per_sec,omitempty"`
}

type ActionCounts struct {
	Tools    int               `json:"tools,omitempty"`
	Execs    int               `json:"execs,omitempty"`
	Fail     int               `json:"fail,omitempty"`
	Effects  int               `json:"effects,omitempty"`
	Coverage *ActivityCoverage `json:"coverage,omitempty"`
}

const (
	ActivityCoverageUnavailable          = "unavailable"
	ActivityCoverageNativeSyscallResults = "native_syscall_results"
)

// ActivityCoverage bounds counters to retained observations, not session lifetime.
type ActivityCoverage struct {
	Tools         string `json:"tools"`
	Execs         string `json:"execs"`
	Fail          string `json:"fail"`
	Effects       string `json:"effects"`
	SinceUnixNano int64  `json:"since_unix_nano,omitempty"`
}

// IsZero reports whether no actions have been counted, for json omitzero.
func (a ActionCounts) IsZero() bool { return a == (ActionCounts{}) }

type SessionControlRequest struct {
	Run        string             `json:"run,omitempty"`        // verb "run": target run-state token
	Reason     string             `json:"reason,omitempty"`     // verb "run": reason token (closed vocabulary)
	Budget     *SessionBudget     `json:"budget,omitempty"`     // verb "budget", and the mid-flight "set-budget" (#2403)
	CallID     string             `json:"call_id,omitempty"`    // verb "drop-pending-call" (#2403): the one queued call to skip
	Pace       *SessionPace       `json:"pace,omitempty"`       // verb "pace"
	Priority   *int               `json:"priority,omitempty"`   // verb "priority"
	Wall       *SessionWall       `json:"wall,omitempty"`       // verb "wall" (#2762): wall-clock limit
	Throughput *SessionThroughput `json:"throughput,omitempty"` // verb "throughput" (#2762): expected rate + min floor
	IfRev      uint64             `json:"if_rev,omitempty"`     // optional CAS guard
}

type SessionObserveFunc func(context.Context, string) SessionState

type SessionControlFunc func(ctx context.Context, traceID, verb string, req SessionControlRequest) (SessionState, bool, error)

type SteerRequest struct {
	Text      string `json:"text"`
	Principal string `json:"principal,omitempty"`
	Class     string `json:"class,omitempty"`
	Query     *bool  `json:"query,omitempty"`
}

type SteerSessionFunc func(ctx context.Context, traceID, principal, text string) error

type RedirectRequest struct {
	ObjectiveID string `json:"objective_id,omitempty"`
	Goal        string `json:"goal"`
	Witness     string `json:"witness,omitempty"`
}

type RedirectSessionFunc func(ctx context.Context, traceID string, req RedirectRequest) error

type AddConstraintRequest struct {
	Kind   string `json:"kind"`
	Tool   string `json:"tool,omitempty"`
	Rule   string `json:"rule,omitempty"`
	Lane   string `json:"lane,omitempty"`
	Reason string `json:"reason,omitempty"`
}

type AddConstraintSessionFunc func(ctx context.Context, traceID string, req AddConstraintRequest) error

type SessionVerdict struct {
	Proceed   bool
	MaxTokens int
	MinGapMs  int
	State     SessionState
	Stop      bool
	Reason    string
}

type SessionDecideFunc func(ctx context.Context, traceID string) SessionVerdict

type StopGateResult struct {
	Satisfied bool
	Witness   string
}

type StopGateFunc func(ctx context.Context, traceID string) StopGateResult

type SessionUsage struct {
	PromptTokens             int   `json:"prompt_tokens,omitempty"`
	CompletionTokens         int   `json:"completion_tokens,omitempty"`
	ContextTokens            int   `json:"context_tokens,omitempty"`
	CacheReadInputTokens     int   `json:"cache_read_input_tokens,omitempty"`
	CacheCreationInputTokens int   `json:"cache_creation_input_tokens,omitempty"`
	DurationNanos            int64 `json:"duration_nanos,omitempty"`
}

type SessionDebitFunc func(ctx context.Context, traceID string, usage SessionUsage) SessionState

type ResetOnBudgetFunc func(ctx context.Context, trace string, messages []agent.Message) (newTrace string, seed []agent.Message, ok bool)

type BudgetExhaustedFunc func(ctx context.Context, st SessionState, messages []agent.Message)

type Server struct {
	usageLedger                  atomic.Pointer[UsageLedger]
	causalEmbeddings             *causalEmbeddingProvider
	embeddingsUpstream           *embeddingsUpstream
	embeddingsHashOptIn          bool
	prefixReuse                  prefixReuseAttribution
	redirectLimiters             atomic.Pointer[callavoid.ClassRedirectLimiter]
	workspaceAdmissionPermissive bool
	workspaceAdmissionMode       WorkspaceAdmissionMode
	toolGuardOff                 bool
	ctxPagingMode                string
	chatToolResultElideOff       bool
	sessionLane                  string
	featureCatalog               atomic.Pointer[FeatureCatalog]
	serveStatusProvider          func() ServeStatusSnapshot
	responsesContinuationOnce    sync.Once
	responsesContinuations       *responsesContinuationStore
	remoteMaintenanceMu          sync.RWMutex
	remoteMaintenanceAuthority   remotemaint.Authority

	nativeProgress            nativeProgressReplay
	k                         *kernel.Kernel
	toolPlugins               []toolplugin.Plugin
	toolPreferences           toolplugin.PreferenceLayers
	engineID                  string
	model                     string
	controlIngress            ControlIngress
	richDashboards            *richDashboardManager
	requireKey                string
	allowLAN                  bool
	readBearer                string
	policyRuntime             *policy.Runtime
	loopDepthRule             atomic.Pointer[policy.LoopDepthRule]
	defaultReasoningEffort    string
	keyset                    *keyset
	exposeUpstreamErrorDetail bool
	denialRecoveryOff         bool
	upstreamBadRequestNotify  func(detail string)
	upstreamFailureObserver   func(UpstreamFailureReceipt)
	version                   string
	httpDrainTimeout          time.Duration
	logf                      func(format string, args ...any)
	debugStatsf               func(format string, args ...any) // optional per-turn human debug sink (#793); nil = off
	turnCacheStatsMu          sync.Mutex
	turnCacheStats            turnCacheHistory // successful-turn cache economics rendered by fak-turn
	feed                      *coherenceFeed   // the cross-agent "what changed" feed (vdso coherence bus)
	sessionFeed               *sessionFeed     // the drive-state revision feed (#630; host-pushed via PublishSessionRevision)
	metrics                   *gatewayMetrics
	otlp                      *otlpExporter
	orgAudit                  *auditreceipt.Exporter
	liveIntegrity             *LiveIntegrityTap
	traceparentInvalid        uint64
	toolPages                 *ctxmmu.ToolPageTable
	metalMTPCoord             *model.MetalMTPCoordinator
	servedFailure             servedFailure // recent served-turn panic behind /healthz honesty (#2336); see served_failure.go
	traceSeq                  uint64        // mints a non-empty TraceID when the wire omits one (atomic)
	traceIdentity             string        // per-replica identity inside minted gw-* ids (#14445); fixed in New, empty on a bare Server
	reloadPolicy              PolicyReloadFunc
	rollbackPolicy            PolicyReloadFunc
	policyCanaryTurns         int
	policyCanaryMu            sync.Mutex
	policyCanaryRemaining     int
	policyCanaryConsecutive   int
	policyCanaryRollback      func()
	policyCanaryRolledBack    atomic.Bool
	observePolicy             PolicyObserveFunc
	resetTrace                TraceResetFunc
	observeTrace              TraceObserveFunc
	observeSession            SessionObserveFunc
	controlSession            SessionControlFunc
	steerSession              SteerSessionFunc
	redirectSession           RedirectSessionFunc
	addConstraintSession      AddConstraintSessionFunc
	listSessions              SessionListFunc
	trajctlMetrics            TrajctlMetricsFunc
	decideSession             SessionDecideFunc
	stopGate                  StopGateFunc
	debitSession              SessionDebitFunc
	table                     *session.Table
	scheduler                 *session.Scheduler
	pool                      *session.Pool
	sessionViews              *sessionViewRegistry
	kvEvictorMu               sync.RWMutex
	kvEvictor                 *IdleGatedEvictor
	resetOnBudget             ResetOnBudgetFunc
	budgetDrained             BudgetExhaustedFunc
	defaultTraceMu            sync.RWMutex
	defaultTraceID            string
	mcpSessionAuthEnabled     bool
	mcpSessionBearerDigest    [32]byte
	mcpAgentID                string

	warmup warmupGate

	startupDecode startupDecodeProbe

	agentWarm agentWarmGate

	decodeConfirm decodeConfirmState

	routeWatcher atomic.Pointer[modelroute.Watcher]
	components   ComponentRegistry

	policyReloads atomic.Int64

	boundAddr atomic.Pointer[string]

	loops *bgloop.Supervisor

	activity *sessionActivity

	startup *startupProfile
	// stopping is monotonic for this server's lifecycle and leaves boot timing intact.
	stopping    atomic.Bool
	modelLoadMu sync.Mutex
	modelLoad   *ModelLoadProfile

	// executionPolicy is the optional /healthz execution_policy block (SetExecutionPolicy).
	executionPolicy atomic.Pointer[ExecutionPolicyReport]

	endpointsMu       sync.Mutex
	endpointsProvider func() SessionEndpoints

	harnessSnapshotMu       sync.Mutex
	harnessSnapshotProvider func() SessionHarnessObservation

	sessionFleetMu       sync.Mutex
	sessionFleetProvider func() (SessionFleet, bool)

	accountRehomeMu sync.Mutex
	accountRehomeFn func(reason string) (AccountRehome, error)

	planner                    agent.Planner
	kvStatsMu                  sync.Mutex
	kvStatsCache               agent.KVMemoryStats
	kvStatsAt                  time.Time
	kvStatsValid               bool
	firstTokenWatchdog         func() time.Duration
	servedSide                 servingLocality
	upstream                   *servingLocality
	inKernelModelButChatIsMock bool
	engineCache                *enginecache.Client

	kvReclaimMu sync.RWMutex
	kvReclaimer KVResidencyReclaimer

	kvPressureMu       sync.RWMutex
	kvPressureProvider KVPressureCandidateProvider
	kvPressureSweeper  KVPressureSweeper

	ctxView *agent.CtxViewPlanner

	sessionPlannerMu sync.Mutex
	sessionPlanners  map[string]*agent.SessionPlanner

	ctxViewPendingMu sync.Mutex
	ctxViewPending   map[string]int

	resetHealthMu       sync.Mutex
	resetHealth         map[string]*sessionResetHealth
	coherenceResetArmed map[string]bool

	ctxValueMu sync.Mutex
	ctxValue   map[string]*sessionCtxValue

	researchArmsMu sync.RWMutex
	researchArms   *researcharm.Coordinator
	armAdmitWait   time.Duration

	ctxExpenseWarn    int
	ctxExpenseBlock   int
	ctxExpenseGate    bool
	ctxExpenseNotedMu sync.Mutex
	ctxExpenseNoted   map[string]struct{}

	compactionContractMu sync.Mutex
	compactionContract   map[string]*CompactionContract

	ctxRestoreMu sync.Mutex
	ctxRestore   map[string]*sessionCtxRestore

	traceOwnerMu sync.RWMutex
	traceOwner   map[string]string

	pagedRefMu    sync.RWMutex
	pagedRefOwner map[string]string

	tracePrincipalMu sync.RWMutex
	tracePrincipal   map[string]Principal

	leaseMu       sync.RWMutex
	sessionLeases map[string]sessionLease

	controlPlaneMu  sync.Mutex
	controlPlaneLog []ControlPlaneEvent

	turnSafetyMu sync.Mutex
	turnSafety   map[string]turnSafetyDelta

	pastCompactMu   sync.Mutex
	pastCompactRuns map[string]int

	placementMu    sync.Mutex
	placementFired map[string]bool

	livelockMu sync.Mutex
	livelock   *guardrsi.LivelockDetector

	resultLivelockMu       sync.Mutex
	resultLivelock         *guardrsi.LivelockDetector
	resultLivelockObserved map[string]map[string]struct{}
	resultLivelockRecorded map[string]map[string]struct{}
	fleetObsPathOverride   string
	fleetObsMu             sync.Mutex

	prunedToolDefsMu         sync.Mutex
	prunedToolDefs           map[string]map[string]struct{}
	notedPrunedToolProposals map[string]map[string]struct{}

	deferredToolDefsMu         sync.Mutex
	deferredToolDefs           map[string]map[string]struct{}
	notedDeferredToolProposals map[string]map[string]struct{}

	contextQueryAuditMu  sync.Mutex
	contextQueryAuditSeq uint64
	contextQueryAudit    []ContextQueryAuditRecord

	admitLedger admissionLedger

	originSeqMu     sync.Mutex
	originSeq       map[string]uint64
	originSeqByID   map[string]uint64
	originSeqNext   uint64
	adjudicationGen uint64

	resumeProj resumeProjMetrics

	observers *observerStratum

	guardRecoveryMu     sync.Mutex
	guardRecoveryPrompt string

	compactHistoryBudget int
	// positiveResidualSubstitution mirrors the default-off config gate.
	positiveResidualSubstitution bool
	autoCheckpoint               func(session, reason string)

	compactAnchorHead bool

	assumeSessionTurns int

	compactSolvencyFloorTokens int

	exposeProfile string

	modelPassthrough bool
	elideResultBytes int

	elideStaleReads bool

	cacheTTL1H atomic.Bool

	provider string

	prefixGuard bool

	contextEpoch *ContextEpochGate

	vcacheAnchor      bool
	vcacheCalibration *VCacheRuntimeCalibration

	toolFloorDenies func(toolName string) bool

	exposeAllow func(toolName string) bool

	deferMCPTools   bool
	disableMCPDefer bool
	mcpToolCeiling  int
	modelVision     bool

	capabilitiesReuse capabilitiesReuseCache

	deferColdTools bool

	systemBlockDrop func(block, name string) bool

	auditLog func(log a2aAuditLog)

	pinUpstreamCredential   bool
	anthropicModelTiers     map[string]string
	strictAnthropicModelMap bool

	cacheStream *cachemeta.StreamMetrics

	rungObs *rungobs.Observer

	route *modelroute.Live

	roster            *modelroute.Roster
	rosterLive        atomic.Pointer[modelroute.Roster]
	routeCircuitOnce  sync.Once
	routeCircuit      *routeCircuitTracker
	llamaSlotAffinity bool
	llamaSoftSlot     bool
	llamaSoftPolicy   string
	upstreamWindows   *upstreamWindowCache

	native            bool
	nativeMaxTurns    int
	nativeCodeCatalog []agent.ToolDef
	nativeSpeculate   bool
	midflight         midflightRuns
	vdsoProxyFill     bool

	maxAgeByTool map[string]time.Duration

	fleetMu        sync.Mutex
	fleet          *FleetMembership
	topologyShadow *topologyShadowController
	fleetMetrics   *FleetMembershipMetrics

	fleetRouter  *ReplicaDispatch
	pairRouter   *PairRouter
	channelSplit *ChannelSplit

	admissionMu  sync.RWMutex
	admissionCtl *AdmissionController

	warmupCapacity        *kvbudget.WarmupCapacity
	warmupBlockCapacity   *kvbudget.WarmupBlockCapacity
	warmupReserveFraction float64
	maxTotalTokens        int

	tokenRateGate *TokenRateGate

	principalTokenRates *PrincipalTokenRates

	requestRateGate *RequestRateGate

	inflightGate *InflightGate

	spendGovernor   *SpendGovernor
	spendScopeOf    func(trace string) ScopeKey
	spendPricing    CachePricing
	spendPricingSet bool

	memoryGovernorMu sync.RWMutex
	memoryGovernor   *macobs.MemoryGovernor

	preemptionMu      sync.RWMutex
	preemptionMetrics KVPreemptionMetricWriter

	nativePDMu      sync.RWMutex
	nativePDMetrics NativePDMetricsProvider

	nativeReceiptMetrics *nativeperf.ReceiptMetrics

	turnCost *turncost.Collector

	versionedConfig atomic.Pointer[VersionedScalarConfig]

	controlConfigMu sync.Mutex

	// controlSocketMu guards the optional local Unix domain socket listener for control IPC.
	controlSocketMu sync.Mutex
	controlSocket   *ControlSocketServer
	kvStore         kv.Store

	harnessRouterMu sync.RWMutex
	harnessRouter   *harnessversion.StickySessionRouter
}

// SetTable attaches or replaces the session table on Server.
func (s *Server) SetTable(tbl *session.Table) {
	if s == nil {
		return
	}
	s.table = tbl
	s.admissionMu.RLock()
	ctl := s.admissionCtl
	s.admissionMu.RUnlock()
	if ctl != nil {
		ctl.SetTable(tbl)
	}
}

// SetSequencer attaches or replaces the session scheduler on Server.
func (s *Server) SetSequencer(sched *session.Scheduler) {
	if s == nil {
		return
	}
	s.scheduler = sched
	s.admissionMu.RLock()
	ctl := s.admissionCtl
	s.admissionMu.RUnlock()
	if ctl != nil {
		ctl.SetSequencer(sched)
	}
}

// SetFleet attaches or replaces the session pool on Server.
func (s *Server) SetFleet(pool *session.Pool) {
	if s == nil {
		return
	}
	s.pool = pool
	s.admissionMu.RLock()
	ctl := s.admissionCtl
	s.admissionMu.RUnlock()
	if ctl != nil {
		ctl.SetFleet(pool)
	}
}

// SetHarnessRouter attaches or replaces the sub-harness runtime version router on Server.
func (s *Server) SetHarnessRouter(r *harnessversion.StickySessionRouter) {
	if s == nil {
		return
	}
	s.harnessRouterMu.Lock()
	s.harnessRouter = r
	s.harnessRouterMu.Unlock()
}

// HarnessRouter returns the sub-harness runtime version router configured on Server.
func (s *Server) HarnessRouter() *harnessversion.StickySessionRouter {
	if s == nil {
		return nil
	}
	s.harnessRouterMu.RLock()
	defer s.harnessRouterMu.RUnlock()
	return s.harnessRouter
}

// SetMemoryGovernor attaches or replaces the Apple Silicon zero-swap memory governor on Server (#12509).
func (s *Server) SetMemoryGovernor(g *macobs.MemoryGovernor) {
	if s == nil {
		return
	}
	s.memoryGovernorMu.Lock()
	s.memoryGovernor = g
	s.memoryGovernorMu.Unlock()
}

// MemoryGovernor returns the attached zero-swap memory governor on Server.
func (s *Server) MemoryGovernor() *macobs.MemoryGovernor {
	if s == nil {
		return nil
	}
	s.memoryGovernorMu.RLock()
	defer s.memoryGovernorMu.RUnlock()
	return s.memoryGovernor
}

// InflightRequests returns the number of HTTP requests currently in flight on Server.
func (s *Server) InflightRequests() int64 {
	if s == nil || s.metrics == nil {
		return 0
	}
	return atomic.LoadInt64(&s.metrics.inflight)
}

func (s *Server) redirectLimiter() *callavoid.ClassRedirectLimiter {
	if s == nil {
		return nil
	}
	if g := s.redirectLimiters.Load(); g != nil {
		return g
	}
	fresh := callavoid.NewClassRedirectLimiter(0)
	if s.redirectLimiters.CompareAndSwap(nil, fresh) {
		return fresh
	}
	return s.redirectLimiters.Load()
}
