package model

import (
	"errors"
	"fmt"
	"os"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

var (
	// ErrMetalMTPNilTarget is returned when MetalMTPCoordinator is passed a nil target session.
	ErrMetalMTPNilTarget = errors.New("model: MetalMTPCoordinator requires non-nil target session")

	// ErrMetalMTPTripwireDiverged is returned when greedy temperature-zero tripwire detects sampling divergence.
	ErrMetalMTPTripwireDiverged = errors.New("model: Metal MTP temperature-zero tripwire detected sampling divergence")

	// ErrMetalMTPNonFiniteLogits is returned when candidate verification encounters NaN or Inf logits.
	ErrMetalMTPNonFiniteLogits = errors.New("model: Metal MTP verification encountered non-finite logits")

	// ErrMetalMTPClosed is returned when operations are attempted on a closed coordinator.
	ErrMetalMTPClosed = errors.New("model: MetalMTPCoordinator session is closed")

	// ErrMetalMTPInvalidDraftDepth is returned when draft depth is outside supported bounds [1, 4].
	ErrMetalMTPInvalidDraftDepth = errors.New("model: Metal MTP draft depth must be between 1 and 4")

	// ErrMetalMTPDraftProfilerUnavailable reports that no coordinator-owned
	// Qwen3.8 MTP draft session exists. Injected drafters never expose a profiler.
	ErrMetalMTPDraftProfilerUnavailable = errors.New("model: coordinator-owned Metal MTP draft profiler is unavailable")

	// ErrMetalMTPDraftProfilerTargetAlias prevents target and draft execution
	// from being aggregated into one PhaseProfiler receipt.
	ErrMetalMTPDraftProfilerTargetAlias = errors.New("model: Metal MTP draft profiler must be distinct from target profiler")
)

// StepCostFn calculates or overrides step and target latencies or speedup for an adaptive governor observation.
type StepCostFn func(proposed, accepted int, base Qwen38AdaptiveStepObservation) Qwen38AdaptiveStepObservation

// MetalMTPConfig configures the in-kernel Metal MTP draft-verify-rollback execution loop.
type MetalMTPConfig struct {
	// DraftDepth is the speculative draft depth K (1..4, default 4).
	DraftDepth int `json:"draft_depth"`

	// MinAcceptanceRate is the threshold (default 0.50) below which the coordinator smoothly
	// falls back to serial autoregressive decode without dropping or corrupting the session.
	MinAcceptanceRate float64 `json:"min_acceptance_rate"`

	// WindowSize is the rolling evaluation window size in tokens (default 32).
	WindowSize int `json:"window_size"`

	// EnforceGreedyTripwire enforces temperature=0.0 and repeat_penalty=1.0 during speculative
	// verification passes to protect draft token acceptance from sampling distortion.
	EnforceGreedyTripwire bool `json:"enforce_greedy_tripwire"`

	// FallbackToSerial enables fail-closed fallback to unassisted serial decode.
	FallbackToSerial bool `json:"fallback_to_serial"`

	// Adaptive enables dynamic adaptive draft depth auto-tuning via Qwen38MTPAdaptiveDepthGovernor.
	Adaptive bool `json:"adaptive"`

	// AdaptiveConfig specifies custom configuration for the adaptive depth governor.
	AdaptiveConfig *Qwen38AdaptiveConfig `json:"adaptive_config,omitempty"`

	// costRule attaches an optional modeled-cost rule to the adaptive
	// depth governor so per-row keep/more and round EMA accounting price from
	// measured verify costs instead of wall clock.
	costRule *DraftDepthRule
}

// DefaultMetalMTPConfig returns production defaults for the Metal MTP execution loop.
func DefaultMetalMTPConfig() MetalMTPConfig {
	return MetalMTPConfig{
		DraftDepth:            4,
		MinAcceptanceRate:     0.50,
		WindowSize:            32,
		EnforceGreedyTripwire: true,
		FallbackToSerial:      true,
	}
}

// MetalMTPAcceptanceStats reports runtime metrics for the MTP speculative loop.
type MetalMTPAcceptanceStats struct {
	TotalProposed   int     `json:"total_proposed"`
	TotalAccepted   int     `json:"total_accepted"`
	TotalRollbacks  int     `json:"total_rollbacks"`
	WindowProposed  int     `json:"window_proposed"`
	WindowAccepted  int     `json:"window_accepted"`
	RollingRate     float64 `json:"rolling_acceptance_rate"`
	LifetimeRate    float64 `json:"lifetime_acceptance_rate"`
	InFallback      bool    `json:"in_fallback"`
	FallbackReason  string  `json:"fallback_reason,omitempty"`
	TripwireTripped bool    `json:"tripwire_tripped"`
	TripwireReason  string  `json:"tripwire_reason,omitempty"`
	CommittedPages  int     `json:"committed_pages"`
	FreedPages      int     `json:"freed_pages"`
	TotalGenerated  int     `json:"total_generated"`

	// Adaptive depth auto-tuning state
	ActiveDraftDepth int                         `json:"active_draft_depth,omitempty"`
	AdaptiveReceipt  *Qwen38AdaptiveDepthReceipt `json:"adaptive_receipt,omitempty"`
	DowngradeReason  Qwen38MTPDowngradeReason    `json:"downgrade_reason,omitempty"`
}

// MetalMTPTargetVerificationReceipt couples the generic target-verification
// accounting with the exact admitted Metal panel and its state transaction.
type MetalMTPTargetVerificationReceipt struct {
	TargetVerificationReceipt
	Panel *Qwen35MetalMTPVerifyPanelReceipt `json:"panel,omitempty"`
}

// MetalMTPDraftPhaseProfilerReceipt is an immutable readback from the profiler
// attached to the coordinator-owned Qwen3.8 MTP draft Session. The two embedded
// receipts remain independently schema-validated by their owning packages.
type MetalMTPDraftPhaseProfilerReceipt struct {
	MetalFallback  MetalFallbackReceipt       `json:"metal_fallback"`
	MetalExecution metalgemm.ExecutionReceipt `json:"metal_execution"`
}

// MTPCheckpointRecorder records speculative candidate draft tokens and atomic page commit/rollback.
type MTPCheckpointRecorder interface {
	RecordMTPDraft(sessionID string, tokens []int32) error
	CommitMTPDraft(sessionID string, accepted int) (int, int, error)
	RollbackMTPDraft(sessionID string) (int, error)
}

// MTPDraftTracker records speculative candidate draft tokens, depth, and page state.
type MTPDraftTracker struct {
	DraftDepth       int     `json:"draft_depth"`
	DraftTokens      []int32 `json:"draft_tokens"`
	AcceptedCount    int     `json:"accepted_count"`
	RollbackOccurred bool    `json:"rollback_occurred"`
	AllocatedPages   int     `json:"allocated_pages"`
	CommittedPages   int     `json:"committed_pages"`
	FreedPages       int     `json:"freed_pages"`
}

// RecordDraft registers candidate draft tokens.
func (s *MTPDraftTracker) RecordDraft(tokens []int32) {
	s.DraftDepth = len(tokens)
	s.DraftTokens = append([]int32(nil), tokens...)
	s.AcceptedCount = 0
	s.RollbackOccurred = false
	s.AllocatedPages += len(tokens)
}

// CommitDraft atomically commits accepted draft tokens and tracks freed pages.
func (s *MTPDraftTracker) CommitDraft(accepted int) (committedPages int, freedPages int, err error) {
	if accepted < 0 || accepted > len(s.DraftTokens) {
		return 0, 0, fmt.Errorf("model: accepted %d outside range [0, %d]", accepted, len(s.DraftTokens))
	}
	s.AcceptedCount = accepted
	s.RollbackOccurred = accepted < len(s.DraftTokens)
	s.CommittedPages += accepted
	freed := len(s.DraftTokens) - accepted
	s.FreedPages += freed
	return accepted, freed, nil
}

// RollbackDraft frees all speculative draft pages.
func (s *MTPDraftTracker) RollbackDraft() (freedPages int, err error) {
	_, freed, err := s.CommitDraft(0)
	return freed, err
}

// MetalMTPCoordinator coordinates resident MTP candidate proposal generation,
// wide-M Metal verification dispatch, atomic Context-MMU page commit/rollback,
// and greedy temperature-zero tripwires into an autonomous speculative decode loop.
type MetalMTPCoordinator struct {
	mu           sync.Mutex
	generationMu sync.Mutex

	target   *Session
	cfg      MetalMTPConfig
	drafter  ProposalGenerator
	draftSes *Qwen35MTPDraftSession
	// draftProfiler is a coordinator configuration, not the target profiler. It
	// survives replacement of an owned draft session and is rebound to the new
	// Qwen35MTPForward.draft Session before that session executes.
	draftProfiler *PhaseProfiler

	// Adaptive depth governance
	governor       *Qwen38MTPAdaptiveDepthGovernor
	draftDepthCtrl *AdaptiveDraftDepthController
	draftModules   *AdaptiveDraftModuleRegistry
	replayRing     *AdaptiveDraftReplayRing
	sdSchedule     *DynamicSDSchedule
	specBackoff    SpeculationBackoff
	stepCostFn     StepCostFn
	targetLatency  time.Duration

	// Context-MMU state
	checkpointMgr MTPCheckpointRecorder
	sessionID     string
	draftState    *MTPDraftTracker

	// Rolling acceptance monitoring (32-token window)
	windowOutcomes []bool
	windowHead     int
	totalProposed  int
	totalAccepted  int
	totalRollbacks int

	// Most recent target verification transaction. This diagnostic receipt keeps
	// one-operation panel execution distinguishable from an honest K-step target
	// decode downgrade.
	lastTargetVerification MetalMTPTargetVerificationReceipt
	hasTargetVerification  bool

	// Fallback state
	inFallback     bool
	fallbackReason string

	// Tripwire state
	tripwireTripped bool
	tripwireReason  string

	totalGenerated int
	closed         bool
}

// NewMetalMTPCoordinator constructs a new MetalMTPCoordinator.
func NewMetalMTPCoordinator(target *Session, cfgs ...MetalMTPConfig) (*MetalMTPCoordinator, error) {
	cfg := DefaultMetalMTPConfig()
	if len(cfgs) > 0 {
		cfg = cfgs[0]
		if cfg.DraftDepth != 0 && (cfg.DraftDepth < 1 || cfg.DraftDepth > 4) {
			return nil, ErrMetalMTPInvalidDraftDepth
		}
	}
	if cfg.DraftDepth <= 0 {
		cfg.DraftDepth = 4
	}

	if cfg.WindowSize <= 0 {
		cfg.WindowSize = 32
	}
	if cfg.MinAcceptanceRate <= 0 {
		cfg.MinAcceptanceRate = 0.50
	}

	c := &MetalMTPCoordinator{
		target:         target,
		cfg:            cfg,
		draftModules:   NewAdaptiveDraftModuleRegistry(),
		draftState:     &MTPDraftTracker{DraftDepth: cfg.DraftDepth},
		windowOutcomes: make([]bool, 0, cfg.WindowSize),
	}
	if os.Getenv("FAK_MODEL_ADAPTIVE_DRAFT_DEPTH") == "1" {
		c.draftDepthCtrl = &AdaptiveDraftDepthController{MaxDepth: cfg.DraftDepth}
	}
	if os.Getenv("FAK_MODEL_MTP_REPLAY") != "0" {
		c.replayRing = NewAdaptiveDraftReplayRing(64)
	}
	if os.Getenv("FAK_MODEL_DYNAMIC_SD_SCHEDULE") == "1" && cfg.DraftDepth > 0 {
		if sched, err := NewDynamicSDSchedule([]SDSchedulePoint{{BatchSize: 1, K: cfg.DraftDepth}}, 64, cfg.DraftDepth); err == nil {
			c.sdSchedule = &sched
		}
	}

	if cfg.Adaptive || cfg.AdaptiveConfig != nil {
		adCfg := DefaultQwen38AdaptiveConfig()
		if cfg.AdaptiveConfig != nil {
			adCfg = *cfg.AdaptiveConfig
		}
		if cfg.DraftDepth > 0 && cfg.AdaptiveConfig == nil {
			adCfg.MaxDepth = cfg.DraftDepth
		}
		gov, err := NewQwen38MTPAdaptiveDepthGovernor(adCfg)
		if err == nil {
			if cfg.costRule != nil {
				gov.SetCostRule(cfg.costRule)
			}
			c.governor = gov
			c.draftState.DraftDepth = gov.CurrentDepth()
		}
	}

	if target != nil {
		target.captureTargetHidden = true
		c.ensureDrafterLocked()
	}

	return c, nil
}

// NewMetalMTPCoordinator binds an in-kernel Metal MTP draft-verify-rollback coordinator to this session.
func (s *Session) NewMetalMTPCoordinator(cfgs ...MetalMTPConfig) (*MetalMTPCoordinator, error) {
	return NewMetalMTPCoordinator(s, cfgs...)
}

// NewMetalMTPCoordinator constructs a MetalMTPCoordinator bound to the model and session.
func (m *Model) NewMetalMTPCoordinator(s *Session, cfgs ...MetalMTPConfig) (*MetalMTPCoordinator, error) {
	if s == nil {
		s = m.NewSession()
	}
	return NewMetalMTPCoordinator(s, cfgs...)
}

func (c *MetalMTPCoordinator) ensureDrafterLocked() {
	if c.drafter != nil {
		c.rebindDraftPhaseProfilerLocked()
		return
	}
	if c.target == nil || c.target.M == nil {
		return
	}
	c.target.captureTargetHidden = true
	if c.target.Cache == nil {
		c.target.Cache = NewKVCache(c.target.M.Cfg)
	}
	if c.target.M.Cfg.IsQwen35Hybrid() || (c.target.M.Cfg.isQwen35TextFamily() && c.target.M.Cfg.NumMTPLayers() > 0) {
		ds, err := NewQwen35MTPDraftSession(c.target, c.cfg.DraftDepth)
		if err == nil {
			c.draftSes = ds
			c.drafter = NewMTPProposalGenerator(ds)
			c.rebindDraftPhaseProfilerLocked()
		}
	}
}

func (c *MetalMTPCoordinator) rebindDraftPhaseProfilerLocked() {
	if c == nil || c.draftSes == nil {
		return
	}
	ds := c.draftSes
	// Reset the owned session to its native default before deciding whether the
	// stored profiler remains admissible for the current target.
	ds.step = qwen35MTPForwardFeedback
	if ds.forward != nil && ds.forward.draft != nil {
		ds.forward.draft.PhaseProfiler = nil
	}
	profiler := c.draftProfiler
	if profiler == nil || c.target == nil || c.target.PhaseProfiler == profiler || ds.forward == nil || ds.forward.draft == nil {
		return
	}
	ds.forward.draft.PhaseProfiler = profiler
	// A draft session can recreate its Qwen35MTPForward when the committed
	// prefix diverges. Reattach immediately before every native feedback step so
	// that the replacement draft Session keeps the coordinator's profiler.
	ds.step = func(forward *Qwen35MTPForward, pos int, priorHidden, embedding []float32) ([]float32, []float32, error) {
		if forward != nil && forward.draft != nil {
			forward.draft.PhaseProfiler = profiler
		}
		return qwen35MTPForwardFeedback(forward, pos, priorHidden, embedding)
	}
}

func (c *MetalMTPCoordinator) boundDraftPhaseProfilerLocked() (*PhaseProfiler, error) {
	if c.draftSes == nil || c.draftSes.forward == nil || c.draftSes.forward.draft == nil || c.draftProfiler == nil {
		return nil, ErrMetalMTPDraftProfilerUnavailable
	}
	if c.target != nil && c.target.PhaseProfiler == c.draftProfiler {
		return nil, ErrMetalMTPDraftProfilerTargetAlias
	}
	if c.draftSes.forward.draft.PhaseProfiler != c.draftProfiler {
		return nil, ErrMetalMTPDraftProfilerUnavailable
	}
	return c.draftProfiler, nil
}

// SetDraftPhaseProfiler installs a profiler only on the coordinator-owned MTP
// draft Session. It rejects injected drafters, nil profilers, and the target's
// profiler, and reapplies the profiler whenever the owned drafter is rebound.
func (c *MetalMTPCoordinator) SetDraftPhaseProfiler(profiler *PhaseProfiler) error {
	if c == nil {
		return ErrMetalMTPDraftProfilerUnavailable
	}
	c.generationMu.Lock()
	defer c.generationMu.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return ErrMetalMTPClosed
	}
	if profiler == nil {
		return ErrMetalMTPDraftProfilerUnavailable
	}
	c.ensureDrafterLocked()
	if c.draftSes == nil || c.draftSes.forward == nil || c.draftSes.forward.draft == nil {
		return ErrMetalMTPDraftProfilerUnavailable
	}
	if c.target != nil && c.target.PhaseProfiler == profiler {
		return ErrMetalMTPDraftProfilerTargetAlias
	}
	c.draftProfiler = profiler
	c.rebindDraftPhaseProfilerLocked()
	_, err := c.boundDraftPhaseProfilerLocked()
	return err
}

// DraftPhaseProfilerReceipt safely snapshots the actual profiler currently
// attached to the internally owned draft Session. It waits for active
// generation before reading the profiler's otherwise single-owner state.
func (c *MetalMTPCoordinator) DraftPhaseProfilerReceipt() (MetalMTPDraftPhaseProfilerReceipt, error) {
	if c == nil {
		return MetalMTPDraftPhaseProfilerReceipt{}, ErrMetalMTPDraftProfilerUnavailable
	}
	c.generationMu.Lock()
	defer c.generationMu.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return MetalMTPDraftPhaseProfilerReceipt{}, ErrMetalMTPClosed
	}
	profiler, err := c.boundDraftPhaseProfilerLocked()
	if err != nil {
		return MetalMTPDraftPhaseProfilerReceipt{}, err
	}
	receipt := MetalMTPDraftPhaseProfilerReceipt{}
	receipt.MetalFallback, err = profiler.MetalFallbackReceipt()
	execution, executionErr := profiler.MetalExecutionReceipt()
	receipt.MetalExecution = execution
	if readErr := errors.Join(err, executionErr); readErr != nil {
		return receipt, fmt.Errorf("model: read Metal MTP draft profiler receipt: %w", readErr)
	}
	return receipt, nil
}

// SetDrafter injects an explicit ProposalGenerator (e.g. resident MTP, sidecar, or test mock).
func (c *MetalMTPCoordinator) SetDrafter(p ProposalGenerator) {
	c.generationMu.Lock()
	defer c.generationMu.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return
	}
	if c.draftSes != nil {
		c.draftSes.Close()
		c.draftSes = nil
	}
	c.drafter = p
}

// setDraftDepthCostRule attaches (or detaches) a modeled draft-depth cost rule
// on the coordinator's adaptive governor. No-op when adaptive depth is disabled.
func (c *MetalMTPCoordinator) setDraftDepthCostRule(rule *DraftDepthRule) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.governor == nil {
		return
	}
	c.governor.SetCostRule(rule)
}

// draftDepthCostRule returns the modeled draft-depth cost rule attached to the
// coordinator's adaptive governor, or nil when unset or adaptive mode is off.
func (c *MetalMTPCoordinator) draftDepthCostRule() *DraftDepthRule {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.governor == nil {
		return nil
	}
	return c.governor.CostRule()
}

// SetMMU wires a Context-MMU CheckpointManager and session identifier.
func (c *MetalMTPCoordinator) SetMMU(cm MTPCheckpointRecorder, sessionID string) {
	c.generationMu.Lock()
	defer c.generationMu.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return
	}
	c.checkpointMgr = cm
	c.sessionID = sessionID
}

// TargetSession returns the underlying target model session.
func (c *MetalMTPCoordinator) TargetSession() *Session {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.target
}

// SetTargetSession updates the target model session.
func (c *MetalMTPCoordinator) SetTargetSession(s *Session) {
	c.generationMu.Lock()
	defer c.generationMu.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return
	}
	// draftSes is present only for the coordinator-created drafter. It is bound
	// to target hidden history and therefore must never survive a request target
	// switch. An injected drafter has no draftSes owner and is intentionally
	// preserved across switches.
	if c.draftSes != nil {
		c.draftSes.Close()
		c.draftSes = nil
		c.drafter = nil
	}
	c.draftState = &MTPDraftTracker{DraftDepth: c.cfg.DraftDepth}
	c.target = s
	c.lastTargetVerification = MetalMTPTargetVerificationReceipt{}
	c.hasTargetVerification = false
	if s != nil {
		s.captureTargetHidden = true
		c.ensureDrafterLocked()
	}
}

// Config returns the coordinator's active configuration.
func (c *MetalMTPCoordinator) Config() MetalMTPConfig {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cfg
}

// Close releases the coordinator and any underlying draft session resources.
func (c *MetalMTPCoordinator) Close() error {
	c.generationMu.Lock()
	defer c.generationMu.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return nil
	}
	c.closed = true

	if c.draftState != nil {
		_, _ = c.draftState.RollbackDraft()
	}
	if c.draftSes != nil {
		c.draftSes.Close()
		c.draftSes = nil
	}
	c.draftProfiler = nil
	c.checkpointMgr = nil
	c.sessionID = ""
	return nil
}

// CurrentDraftDepth returns the currently adjudicated speculative draft depth K (0..MaxDepth).
func (c *MetalMTPCoordinator) CurrentDraftDepth() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.governor != nil {
		return c.governor.CurrentDepth()
	}
	if c.inFallback {
		return 0
	}
	return c.cfg.DraftDepth
}

// AdaptiveGovernor returns the currently configured adaptive depth governor, or nil if none.
func (c *MetalMTPCoordinator) AdaptiveGovernor() *Qwen38MTPAdaptiveDepthGovernor {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.governor
}

// SetAdaptiveGovernor binds an adaptive depth governor to dynamically control draft depth K.
func (c *MetalMTPCoordinator) SetAdaptiveGovernor(gov *Qwen38MTPAdaptiveDepthGovernor) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.governor = gov
	if gov != nil && c.draftState != nil {
		c.draftState.DraftDepth = gov.CurrentDepth()
	}
}

// SetStepCostFn registers a custom cost function for deterministic testing or profiling.
func (c *MetalMTPCoordinator) SetStepCostFn(fn StepCostFn) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.stepCostFn = fn
}

// SetTargetLatency sets the baseline serial target decode latency for speedup calculations.
func (c *MetalMTPCoordinator) SetTargetLatency(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.targetLatency = d
}

// DowngradeReason reports the typed downgrade reason (e.g. Qwen38MTPNetLatencyRegressed on target-only escape).
func (c *MetalMTPCoordinator) DowngradeReason() Qwen38MTPDowngradeReason {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.governor != nil {
		return c.governor.DowngradeReason()
	}
	if c.inFallback {
		return Qwen38MTPNetLatencyRegressed
	}
	return Qwen38MTPEligible
}

// Engine reports the active execution engine (Qwen38EngineMTP or Qwen38EngineTargetDecode).
func (c *MetalMTPCoordinator) Engine() Qwen38MTPEngine {
	c.mu.Lock()
	defer c.mu.Unlock()
	if (c.governor != nil && c.governor.CurrentDepth() == 0) || c.inFallback {
		return Qwen38EngineTargetDecode
	}
	return Qwen38EngineMTP
}
