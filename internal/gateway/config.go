package gateway

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/auditreceipt"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/harnessversion"
	"github.com/anthony-chaudhary/fak/internal/kv"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
	"github.com/anthony-chaudhary/fak/internal/policy"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
	"github.com/anthony-chaudhary/fak/internal/toolplugin"
)

type WorkspaceAdmissionMode string

const (
	WorkspaceAdmissionOpen       WorkspaceAdmissionMode = "open"
	WorkspaceAdmissionPermissive WorkspaceAdmissionMode = "permissive"
	WorkspaceAdmissionStrict     WorkspaceAdmissionMode = "strict"
)

// DefaultWorkspaceAdmissionMode is the shipped going-forward default.
const DefaultWorkspaceAdmissionMode = WorkspaceAdmissionOpen

func ParseWorkspaceAdmissionMode(v string) (WorkspaceAdmissionMode, error) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "":
		return "", nil
	case string(WorkspaceAdmissionOpen):
		return WorkspaceAdmissionOpen, nil
	case string(WorkspaceAdmissionPermissive):
		return WorkspaceAdmissionPermissive, nil
	case string(WorkspaceAdmissionStrict):
		return WorkspaceAdmissionStrict, nil
	default:
		return "", fmt.Errorf("invalid workspace admission mode %q: want open|permissive|strict", v)
	}
}

func ResolveWorkspaceAdmissionMode(cfg Config) WorkspaceAdmissionMode {
	if mode, err := ParseWorkspaceAdmissionMode(cfg.WorkspaceAdmission); err == nil && mode != "" {
		return mode
	}
	if cfg.WorkspaceAdmissionPermissive {
		return WorkspaceAdmissionPermissive
	}
	return DefaultWorkspaceAdmissionMode
}

const DefaultCompactHistoryBudget = 48000

const HeadlessCompactHistoryBudget = 96000

const DefaultVCacheAnchor = true

const DefaultAssumedSessionTurns = 50

const (
	headHorizonHeavyResidentFloor int64 = 60000
	headHorizonHeavyHeadroom            = 30
)

const (
	earlyFireBudgetFloorFrac = 0.33
	earlyFireRampTurns       = 25
)

const (
	DocumentedElideResultBytes = 16384
	DefaultElideResultBytes    = DocumentedElideResultBytes
)

const DefaultElideStaleReads = true

const DefaultDeferColdTools = true

// ControlIngress handles operator control requests admitted by the gateway.
type ControlIngress interface {
	ServeHTTP(http.ResponseWriter, *http.Request)
}

type Config struct {
	EmbeddingPooling             string
	EmbeddingsBackend            string
	Adjudicators                 []abi.Adjudicator
	WorkspaceAdmission           string
	WorkspaceAdmissionPermissive bool
	ToolGuard                    string
	LiveIntegrityMode            string
	LiveIntegrityObserver        func(LiveIntegrityReport)
	CtxPaging                    string
	ChatToolResultElide          string
	SessionLane                  string
	ControlIngress               ControlIngress
	RichDashboards               RichDashboardConfig
	// OTLPEndpoint enables bounded asynchronous OTLP/HTTP JSON trace export. Empty disables it.
	OTLPEndpoint      string
	OTLPQueueCapacity int
	OTLPTimeout       time.Duration
	// OrgAudit enables enrolled, privacy-screened adjudication receipts. Zero disables it.
	OrgAudit auditreceipt.Config
	EngineID string
	// Model is advertised by GET /v1/models and used as the upstream model id.
	Model                     string
	BaseURL                   string
	ReplicaBaseURLs           []string
	HedgePolicy               *HedgePolicy
	KVStore                   kv.Store
	Provider                  string
	APIKey                    string
	APIKeyFunc                func() string
	AccountFailoverFunc       func(reason string) (newCred string, ok bool)
	TransientTargetFunc       func(status int) (newCred string, ok bool)
	ExtraHeaders              map[string]string
	ExtraHeadersFunc          func() map[string]string
	ForceResponsesStream      bool
	StreamProgressTimeout     time.Duration
	StreamSoftProgressTimeout time.Duration
	LlamaSlotAffinity         bool
	LlamaSoftSlot             bool
	// LlamaSoftSlotPolicy is agent.SoftSlotPolicyLRU or agent.SoftSlotPolicyWait.
	LlamaSoftSlotPolicy      string
	FirstTokenWatchdog       time.Duration
	PinUpstreamCredential    bool
	AnthropicModelTiers      map[string]string
	StrictAnthropicModelMap  bool
	UpstreamResponseObserver func(status int, header http.Header)
	// UpstreamTransportErrorObserver reports only transient dial/read/EOF/reset failures.
	UpstreamTransportErrorObserver func(error)
	// UpstreamFailureObserver receives bounded origin-attributed failure receipts.
	UpstreamFailureObserver func(UpstreamFailureReceipt)
	EngineCacheEngine       string
	EngineCacheBaseURL      string
	EngineCacheAdminKey     string
	// EngineCacheIdleTimeout is SGLang's optional /flush_cache idle timeout.
	EngineCacheIdleTimeout time.Duration
	// DefaultReasoningEffort applies to chat and responses requests that set no
	// reasoning effort of their own. Empty leaves such requests unchanged.
	DefaultReasoningEffort      string
	EngineCacheRequireExactSpan bool
	InKernelModel               *model.Model
	NativeChatPlanner           agent.Planner
	ServeStatusProvider         func() ServeStatusSnapshot
	// Tokenizer is the BPE tokenizer the in-kernel chat planner encodes ChatML with.
	Tokenizer                 *tokenizer.Tokenizer
	InKernelQ4K               bool
	InKernelPlanner           agent.InKernelPlannerConfig
	LocalModelID              string
	Backend                   compute.Backend
	CPUOffloadExperts         bool
	Metal                     bool
	MetalMTP                  bool
	DisableMetalMTP           bool
	DisableVulkanMTP          bool
	SpeculativeMode           string
	DFlash2Target             *agent.DFlash2Target
	ExpertParallelRanks       int
	RequireKey                string
	AllowLAN                  bool
	ReadBearer                string
	KeyPrincipals             map[string]string
	ExposeUpstreamErrorDetail bool
	UpstreamBadRequestNotify  func(detail string)
	DenialRecoveryOff         bool
	// VDSO toggles the kernel's dedup fast path for fak_syscall.
	VDSO         bool
	Invalidation string
	// Version is surfaced in the MCP serverInfo handshake (default "dev").
	Version              string
	OutcomeStorePath     string
	HTTPDrainTimeout     time.Duration
	ReloadPolicy         PolicyReloadFunc
	RollbackPolicy       PolicyReloadFunc
	PolicyRuntime        *policy.Runtime
	PolicyCanaryTurns    int
	ObservePolicy        PolicyObserveFunc
	ReloadRoute          *modelroute.Watcher
	ResetTrace           TraceResetFunc
	ObserveTrace         TraceObserveFunc
	ObserveSession       SessionObserveFunc
	ControlSession       SessionControlFunc
	SteerSession         SteerSessionFunc
	RedirectSession      RedirectSessionFunc
	AddConstraintSession AddConstraintSessionFunc
	ListSessions         SessionListFunc
	// TrajctlMetrics projects bounded objective health onto /metrics. Nil is inert.
	TrajctlMetrics TrajctlMetricsFunc
	DecideSession  SessionDecideFunc

	// Table is the optional shared drive-state table for served sessions.
	Table *session.Table
	// Scheduler is the optional session scheduler.
	Scheduler *session.Scheduler
	// Pool is the optional fleet-wide token budget pool.
	Pool          *session.Pool
	HarnessRouter *harnessversion.StickySessionRouter

	SessionViewCapacity int

	// StopGate checks declared completion evidence at a model-final boundary. Nil disables it.
	StopGate                     StopGateFunc
	DebitSession                 SessionDebitFunc
	ResetOnBudget                ResetOnBudgetFunc
	OnBudgetExhausted            BudgetExhaustedFunc
	DefaultTraceID               string
	TraceIdentity                string
	MCPSessionBearer             string
	MCPAgentID                   string
	GuardRecoveryPrompt          string
	Logf                         func(format string, args ...any)
	DebugStatsf                  func(format string, args ...any)
	StartTime                    time.Time
	StartupPhases                []StartupPhase
	CtxViewBudget                int
	CompactHistoryBudget         int
	PositiveResidualSubstitution bool
	AutoCheckpoint               func(session, reason string)
	CtxExpenseWarnTokens         int
	CtxExpenseBlockTokens        int
	CtxExpenseGate               bool
	CompactAnchorHead            bool
	AssumeSessionTurns           int
	CompactSolvencyFloorTokens   int
	ElideResultBytes             int
	ModelPassthrough             bool
	ElideStaleReads              bool
	CacheTTL1H                   bool
	PrefixGuard                  bool
	VCacheAnchor                 bool
	VCacheCalibration            *VCacheRuntimeCalibration
	ToolFloorDenies              func(toolName string) bool

	ExposeTools                []string
	ExposeProfile              string
	DeferMCPTools              bool
	DisableMCPDefer            bool
	MCPToolCeiling             int
	ModelVision                bool
	DeferColdTools             bool
	RouteManifest              *modelroute.Manifest
	RouteAccounts              *modelroute.Roster
	Native                     bool
	NativeMaxTurns             int
	NativeCodeWorkspace        string        // optional root for the six kernel coding engines
	NativeExactAllowedCommands []string      // optional byte-exact additions to the focused Bash command set
	NativeMaxCommandTime       time.Duration // optional per-command Bash ceiling; zero preserves the code-tool default
	NativeSpeculate            bool          // opt-in effect-free coding speculation on native turns
	VDSOProxyFill              bool
	ToolPlugins                []toolplugin.Plugin
	ToolPreferences            toolplugin.PreferenceLayers

	ToolMaxAge map[string]time.Duration
}

const DefaultNativeMaxTurns = 16

type PolicyReloadFunc func(context.Context) (PolicyReloadResponse, error)

// PolicyReloadResponse is the wire result of POST /v1/fak/policy/reload.
type PolicyReloadResponse struct {
	Reloaded        bool   `json:"reloaded"`
	Source          string `json:"source,omitempty"`
	Summary         string `json:"summary,omitempty"`
	EffectiveDigest string `json:"effective_digest,omitempty"`
	RolledBack      bool   `json:"rolled_back,omitempty"`
	Rollback        func() `json:"-"`
}

type PolicyObserveFunc func(context.Context) (PolicyObservation, error)

type PolicyObservation struct {
	Source          string `json:"source,omitempty"`
	EffectiveDigest string `json:"effective_digest,omitempty"`
	Summary         string `json:"summary,omitempty"`
	ReloadCount     int64  `json:"reload_count"`
}

type RouteReloadResponse struct {
	Reloaded bool   `json:"reloaded"`
	Source   string `json:"source,omitempty"`  // the watched route-manifest path
	Changed  bool   `json:"changed,omitempty"` // file content differed from the installed policy
	Reloads  int64  `json:"reloads,omitempty"` // cumulative successful hot-swaps (after this reload)
	Rejects  int64  `json:"rejects,omitempty"` // cumulative rejected (malformed) reload attempts
}

type TraceResetFunc func(context.Context, string) error

type TraceObserveFunc func(context.Context, string) (level string, dangerous bool)

type TraceObserveResponse struct {
	TraceID   string `json:"trace_id"`
	Taint     string `json:"taint"`
	Dangerous bool   `json:"dangerous"`
}

// TraceResetRequest is the body of POST /v1/fak/trace/reset.
type TraceResetRequest struct {
	TraceID string `json:"trace_id"`
}
