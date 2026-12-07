package modelengine

// nativesched.go â€” native continuous batching for the in-kernel engine lifecycle.
//
// NativeScheduler admits many requests, then a SINGLE scheduler loop advances all live
// non-Q4_K lanes with one model.BatchSession StepBatch call per iteration: the shared
// weight-stream move that continuous batching exists to make. It dynamically admits new
// requests between decode steps, retires finished/cancelled lanes immediately, fans each
// token into that lane's own stream, and drops the lane's KV-bearing Session on terminal.
//
// Honest scope. This is the native in-kernel syscall scheduler, not a vLLM-class
// multi-tenant serving scheduler: paged-KV pressure relief, priority/fairness admission,
// and SLA p99 policy live in the gateway admission/preemption leaves that consume this
// seam. Resident Q4_K decode is preserved by falling back to per-lane Session.Step because
// BatchSession does not yet implement the Q4_K kernel.

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/dispatchtick"
	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/kvmmu"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelperfobs"
	"github.com/anthony-chaudhary/fak/internal/radixkv"

	"github.com/anthony-chaudhary/fak/internal/refutil"
)

var errSchedClosed = errors.New("modelengine: native scheduler closed")

// prefillDrainPerInterval is the number of waiting lanes one prefill-interval
// window drains: exactly one release step per window, and a release step
// advances one prefill lane. A waiting queue deeper than that outruns the
// interval's drain, so the engine records itself capacity-bound and stops
// throttling (the vLLM prefill_capacity_bound escape, scheduler.py:1562-1564).
const prefillDrainPerInterval = 1

// ErrNativePromptExceedsKVCapacity reports a request whose prompt alone can
// never fit the configured native paged-KV budget. Callers may use errors.Is.
var ErrNativePromptExceedsKVCapacity = errors.New("modelengine: prompt exceeds native KV capacity")

// ErrNativeBatchSequenceNotActive reports a proposed decode batch whose
// sequence id is not a member of the scheduler's active set. Callers may use
// errors.Is; BatchSequenceError names the first offending sequence.
var ErrNativeBatchSequenceNotActive = errors.New("modelengine: batch sequence is not in the active set")

// BatchSequenceError identifies the first proposed-batch sequence id outside
// the scheduler's active set, carrying the offending admission UID
// (schedLane.seqNo). It matches ErrNativeBatchSequenceNotActive via errors.Is.
type BatchSequenceError struct {
	SeqNo int64
}

func (e *BatchSequenceError) Error() string {
	return fmt.Sprintf("modelengine: batch sequence %d is not in the active set", e.SeqNo)
}

// Unwrap matches every BatchSequenceError against ErrNativeBatchSequenceNotActive
// so callers can use errors.Is on the sentinel.
func (e *BatchSequenceError) Unwrap() error { return ErrNativeBatchSequenceNotActive }

type nativeAllocationStatus uint8

const (
	nativeAllocationOK nativeAllocationStatus = iota
	nativeAllocationLater
	nativeAllocationNever
)

//
// Adapted from TensorRT-LLM's unified KV cache manager, which centralizes block
// (page) ownership, per-request reservations, and storage-layout identity in a
// single resource manager instead of scattered per-path caches:
// NVIDIA/TensorRT-LLM tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py
// AFFILIATES). Go concept adaptation, not copied upstream code. This packet
// introduces the interface and ledger behind the scheduler's call sites; it
// does not migrate the admission/prefill bookkeeping yet.

// NativeKVLayoutVersion numbers the paged-KV block layout generation a manager
// was opened under. Every acquire and release is stamped with the version its
// caller believes current; a mismatch means the caller holds state from before
// a layout change and must be refused rather than mixed into the live pool.
type NativeKVLayoutVersion uint32

// NativeKVLayoutV1 is the first native paged-KV layout: one uniform block size
// for every layer, blocks addressed by dense integer ids.
const NativeKVLayoutV1 NativeKVLayoutVersion = 1

// ErrNativeKVLayoutMismatch reports an acquire or release presented under a
// layout version different from the one the manager was opened with. Callers
// may use errors.Is.
var ErrNativeKVLayoutMismatch = errors.New("modelengine: native KV layout mismatch")

// ErrNativeKVExhausted reports an acquire that would exceed the manager's fixed
// block budget. Callers may use errors.Is.
var ErrNativeKVExhausted = errors.New("modelengine: native KV blocks exhausted")

// NativeKVManager is the unified paged-KV block ledger: one owner of the block
// pool, its versioned layout, and every per-owner reservation. Admission and
// prefill ask the manager for blocks instead of keeping scattered per-path
// caches. All methods are safe for concurrent use.
type NativeKVManager interface {
	// Acquire reserves n blocks for owner and returns the granted block ids
	// plus the manager's layout version. It fails with
	// ErrNativeKVLayoutMismatch when want differs from the manager's layout
	// version and with ErrNativeKVExhausted when the pool cannot cover n.
	// Re-acquiring an owner extends its reservation.
	Acquire(owner string, n int, want NativeKVLayoutVersion) ([]int, NativeKVLayoutVersion, error)
	// Release returns owner's whole reservation to the pool. It fails with
	// ErrNativeKVLayoutMismatch when got differs from the manager's layout
	// version, leaving the reservation intact. Releasing an unknown owner is
	// an idempotent no-op.
	Release(owner string, got NativeKVLayoutVersion) error
	// Layout reports the manager's current layout version.
	Layout() NativeKVLayoutVersion
	// Used reports how many blocks live owners currently hold.
	Used() int
	// Free reports how many blocks are idle in the pool.
	Free() int
}

// SelectNativeKVManager applies the native scheduler's manager-selection rule:
// the unified paged manager always owns the block pool; a non-positive capacity
// selects its zero-budget form, which refuses every acquire with
// ErrNativeKVExhausted until a later packet sizes the pool.
func SelectNativeKVManager(capacity int, layout NativeKVLayoutVersion) NativeKVManager {
	return NewNativePagedKVManager(capacity, layout)
}

// NewNativePagedKVManager opens a unified paged-KV manager over capacity blocks
// (ids 0..capacity-1) under layout version layout. A non-positive capacity
// yields a zero-budget manager whose acquires all fail with
// ErrNativeKVExhausted. Grants come out ascending from the low end of the pool,
// and releases push blocks back so a re-grant round-trips the exact ids.
func NewNativePagedKVManager(capacity int, layout NativeKVLayoutVersion) *nativePagedKVManager {
	if capacity < 0 {
		capacity = 0
	}
	m := &nativePagedKVManager{cap: capacity, layout: layout, owners: make(map[string][]int)}
	for i := capacity - 1; i >= 0; i-- {
		m.free = append(m.free, i)
	}
	return m
}

// nativePagedKVManager is the default NativeKVManager: a fixed pool of block
// ids doled out from a free stack, with per-owner reservations tracked so
// Release returns exactly what Acquire granted.
type nativePagedKVManager struct {
	mu     sync.Mutex
	cap    int
	layout NativeKVLayoutVersion
	free   []int // idle block ids, top of stack last
	owners map[string][]int
	used   int
}

func (m *nativePagedKVManager) Acquire(owner string, n int, want NativeKVLayoutVersion) ([]int, NativeKVLayoutVersion, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if want != m.layout {
		return nil, m.layout, ErrNativeKVLayoutMismatch
	}
	if n <= 0 {
		return nil, m.layout, nil
	}
	if m.used+n > m.cap {
		return nil, m.layout, ErrNativeKVExhausted
	}
	blocks := make([]int, n)
	for i := range blocks {
		top := len(m.free) - 1
		blocks[i] = m.free[top]
		m.free = m.free[:top]
	}
	m.owners[owner] = append(m.owners[owner], blocks...)
	m.used += n
	return blocks, m.layout, nil
}

func (m *nativePagedKVManager) Release(owner string, got NativeKVLayoutVersion) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if got != m.layout {
		return ErrNativeKVLayoutMismatch
	}
	blocks, ok := m.owners[owner]
	if !ok {
		return nil
	}
	delete(m.owners, owner)
	// Push back reversed so the next grant of the same count recovers the
	// original ascending ids: the pool round-trips.
	for i := len(blocks) - 1; i >= 0; i-- {
		m.free = append(m.free, blocks[i])
	}
	m.used -= len(blocks)
	return nil
}

func (m *nativePagedKVManager) Layout() NativeKVLayoutVersion {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.layout
}

func (m *nativePagedKVManager) Used() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.used
}

func (m *nativePagedKVManager) Free() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.cap - m.used
}

type schedPrepare struct {
	prompt []int
	tok    NLTokenizer
	q4k    bool
}

type schedPrepareFunc func(context.Context, *abi.ToolCall, *model.Model) schedPrepare

func defaultSchedPrepare(ctx context.Context, c *abi.ToolCall, m *model.Model) schedPrepare {
	return schedPrepare{prompt: tokenize(c.Tool, refutil.Bytes(ctx, c.Args), m.Cfg.VocabSize)}
}

// NativeScheduler is the continuous-batching LifecycleEngine used by the registered
// in-kernel Engine and by tests that register it under a separate id.
type NativeScheduler struct {
	m       *model.Model
	prepare schedPrepareFunc
	now     func() time.Time
	// modelName is fixed by the owning Engine before the scheduler is published.
	// Empty preserves the Default identity fallback for standalone schedulers.
	modelName string

	cachePhaseLatency modelperfobs.CachePhaseLatencyRecorder

	mu sync.Mutex
	// waiting holds admitted-but-not-yet-running lanes (the WAITING queue); lanes
	// holds the RUNNING set the per-iteration StepBatch advances. Admit enqueues into
	// waiting; run() promotes waiting->lanes between steps, EDF when deadlines exist
	// and otherwise FIFO, up to maxRunning.
	waiting []*schedLane
	lanes   []*schedLane
	// maxQueuedReqs / maxQueuedTokens bound the waiting queue at enqueue (vLLM
	// Rust-frontend queue bounds, PR #3339); 0 disables a bound, the pre-bound
	// behaviour. Set through SetQueueBounds; read under mu.
	maxQueuedReqs, maxQueuedTokens int
	// explicitOffload gates model prefetch; set only from explicit config.
	explicitOffload bool
	// maxRunning caps the running set; 0 = unbounded (every admitted lane runs at once,
	// the pre-queue behaviour). A positive cap is the BARE structural admission knob the
	// issue scopes ("the bare admit/evict loop and queues it sits on") â€” NOT a priority/
	// fairness/KV-budget policy, which is the sibling issue's job.
	maxRunning       int
	maxTokensPerStep int
	promotionPicker  PromotionPicker
	sessionAffinity  map[string]int
	// longPrefillTokenThreshold caps a lone long prefill's per-step advance
	// while other requests are queued (waiting or preempted); 0 disables it.
	// Guarded by mu; set before publication like maxTokensPerStep.
	longPrefillTokenThreshold int
	// maxObservedRunning is the high-water mark of the running set, written only by the
	// run goroutine under mu. It lets a witness assert the waiting queue actually gated
	// (peak == maxRunning) without racing on a live concurrency count.
	maxObservedRunning   int
	maxObservedKVBlocks  int
	sharedBatchSteps     uint64
	sharedPanels         uint64
	sharedMACs           uint64
	q4kGateUpOutputSlab  bool
	residentQ4K          bool
	metalQ4K             bool
	sessionProfiler      func(NativeSessionLifecycle) *model.PhaseProfiler
	captureQwenState     bool
	qwenStateReceipts    []model.Qwen35MetalStateIdentityReceipt
	qwenPrefillTokens    int
	packedPrefillEnabled bool                 // compile-selected serving lane; fixed before publication
	packedPrefillStats   PackedPrefillReceipt // guarded by mu
	qwenPrefillCap       *residentQ4KPrefillCapability
	closed               bool

	// preemption is disabled until MaxBlocks is set. When enabled it treats MaxBlocks as
	// the live paged-KV block budget and preempts running lanes at scheduler boundaries
	// when the running set exceeds that budget.
	preemption         NativePreemptionPolicy
	hostSwapLimitBytes int64 // protected by mu; zero retains legacy unbounded host swap
	preempted          []*schedLane
	seqNo              int64
	preemptRound       int64
	preemptStats       NativePreemptionStats

	// In-batch cold-prefix dedup (fak#1914). prefixFlights coalesces concurrent cold
	// admissions whose prompts share a prefix so only one prefill leader runs the shared
	// GEMM; twins adopt its KV. inBatchDedup is the opt-in switch (default false keeps
	// the historical per-lane prefill byte-for-byte). prefixFlightsMu guards lazy init
	// only; inBatchDedup and inBatchDedupStats are guarded by mu.
	// Prefix state belongs to this scheduler, including admissions that are
	// still acquiring their owner when Close returns. Never detach it at Close.
	prefixStateMu sync.RWMutex
	prefixState   *nativePrefixState

	// LoRA slot-cache currency, adapted from llama.cpp's slot reset: the server
	// compares the global adapter configuration and resets slots whose cached
	// prompt was produced under a previous one, because a prefix hit installed
	// from cache replays KV and logits that only the producing adapters justify.
	// loraAdapters is the last-applied global adapter list and loraGeneration
	// bumps once per genuine change; both are guarded by mu (not prefixStateMu).
	// A genuine change invalidates every recorded prefix hit so affected lanes
	// cold-prefill under the new adapters instead of consuming stale KV.
	loraAdapters   []string
	loraGeneration uint64
	wds            atomic.Pointer[model.WeightDeltaSource]

	prefixFlights     *radixkv.PrefixFlightGroup
	prefixFlightsMu   sync.Mutex
	inBatchDedup      bool
	inBatchDedupStats InBatchPrefixDedupStats
	// prefillFlightHook is an unexported test witness; nil in production.
	prefillFlightHook func()

	coupler *WorkerCoupler

	// fwd is the forward-pass slot (Continual Engine phase 0): every decode
	// step loads the live generation once, before its forward call, so the
	// whole step runs on one generation. Initialized with the default
	// (pre-slot) impl; a hot swap never changes this pointer.
	fwd *ForwardSlot

	// elastic is the FAK_NATIVE_KV_ELASTIC_BLOCKS block ledger; nil (default) is off.
	// Set once before the scheduler is published.
	elastic *nativeElasticLedger

	// Spec admission padding, adapted from vLLM's pad_spec_decode (source pin in
	// the commit body). With specPadK > 0, a waiting lane promoted into a
	// spec-carrying decode step reserves specPadK placeholder draft slots so its
	// first decode step rides the same fixed-shape panel as the resident
	// 1+specPadK lanes; a step whose token budget cannot carry the padded cost
	// holds the lane in waiting instead of admitting a short row off the
	// captured bucket. Zero (the default) keeps historical admission
	// byte-for-byte. Guarded by mu; written by SetSpecAdmissionPad, read only
	// by the executor.
	specPadK int
	// specAdmissionPads/specAdmissionPadSlots count pad_spec_decode reservations
	// made at admission time: one reservation per padded promotion, plus the
	// placeholder draft slots it reserved. Guarded by mu; written only by the
	// executor.
	specAdmissionPads     uint64
	specAdmissionPadSlots uint64

	// sessionDecorator decorates every lane session this scheduler mints (fresh
	// and restored) before use â€” e.g. binding the device backend a P/D decode
	// role resolved. Set once before the first Admit; nil keeps the historical
	// session shape byte-for-byte.
	sessionDecorator func(*model.Session)

	// skipDrafts* carries the vLLM skip_drafts/_drafts_unused adaptation: the
	// per-execution verdicts that tell the MTP self-speculation path to propose
	// K=0 drafts on steps whose drafts are SURE to be unused. Counters are
	// guarded by mu; the observer, when set, is invoked outside it, in
	// execution order.
	skipDraftsObserver       func(SkipDraftsDecision)
	skipDraftsSteps          uint64
	skipDraftsSkipped        uint64
	skipDraftsPrefillChunks  uint64
	skipDraftsTerminalTokens uint64

	wake    chan struct{} // buffered(1): Admit/Close nudge an idle loop
	started sync.Once
	stopped chan struct{}

	runStarted bool

	// executor serializes lane mutation between the ordinary scheduler goroutine and
	// Complete callers that donate their blocked drain to advancing scheduler work.
	// The goroutine remains the fallback whenever donation is disabled or no Complete
	// drain is waiting.
	executor          sync.Mutex
	drainDonation     bool
	overlapScheduling bool
	blockedDrains     int
	donatedIterations uint64
	iteration         uint64

	// Local prefill cadence (vLLM prefill_schedule_interval port, ADAPT): hold
	// prefill to every Nth engine step so decode runs in longer uninterrupted
	// stretches. prefillInterval <= 1 keeps today's mixed-step order bit-for-bit.
	// lastPrefillStep is the executed-step index of the last prefill-carrying
	// step, armed at -prefillInterval so the first step is never gated;
	// executedSteps counts iterations that scheduled tokens; prefillCapacityBound
	// records a backed-up engine whose waiting queue outruns one interval's
	// drain, which stops throttling so the queue cannot grow without bound. All
	// four are written only by runIteration under mu.
	prefillInterval      int
	lastPrefillStep      int
	executedSteps        int
	prefillCapacityBound bool

	// Deferred KV block frees fence (vLLM deferred_frees, Apache-2.0):
	// blocks touched by an in-flight step enter deferredFreeFIFO keyed by
	// fenceSeq and are released in reverse-within-entry order once
	// processedStepSeq >= fenceSeq (or flushed on Close). Disabled by default
	// so historical synchronous tests preserve immediate release.
	deferredFreesEnabled bool
	launchedStepSeq      uint64
	processedStepSeq     uint64
	deferredFreeFIFO     []deferredFreeEntry
	deferredFreeStats    DeferredFreeStats

	// Async output-placeholder scheduling (vLLM AsyncScheduler, Apache-2.0):
	// opt-in double-buffered staging that overlaps step N+1 forward with
	// step N host-side sampling/publication, tracking -1 placeholders until
	// outputs resolve, trimming stop-truncated tails, and retiring both steps
	// cleanly on Close.
	asyncScheduling           bool
	asyncStages               [2]asyncStepStage
	asyncPubActive            bool
	asyncPubCurrent           *asyncStepStage
	asyncPubPending           *asyncStepStage
	asyncPubDone              chan struct{}
	asyncSlotCh               chan struct{}
	asyncStepsOverlapped      uint64
	asyncPlaceholdersStaged   uint64
	asyncPlaceholdersResolved uint64
	asyncStopTruncations      uint64

	closeSession       func(*model.Session)
	observeNativeEvent func(nativeSchedulerEvent)
	beforeModelExecute func(nativeSchedulerEventKind, *schedLane)

	// recorder receives the per-iteration native scheduler boundary (cohort size,
	// decode step, prefill, queue depth) as fak_engine_* metrics. It defaults to
	// enginestep.Default; a zero-value NativeScheduler leaves it nil and every
	// Observe* call is a no-op (enginestep guards a nil receiver). It is unexported
	// so production callers cannot redirect the process recorder; in-package tests
	// inject a private recorder instead of mutating enginestep.Default.
	recorder *enginestep.Recorder

	kvLoadBookkeeper   *KVLoadBookkeeper
	transferAdmission  *TransferAdmission
	stepLatencyHist    *LatencyHistogram
	inferStats         *InferStatsRegistry
	lastDecodeBucket   int
	lastStepMeta       *StepMetaSnapshot
	lastMixedStepSplit MixedStepSplit
	lastMoENoOp        bool
}

// NativeSessionLifecycle identifies whether a scheduler-created model session is
// the initial owner or a readmitted owner rebuilt around restored KV state.
type NativeSessionLifecycle string

const (
	NativeSessionFresh    NativeSessionLifecycle = "fresh"
	NativeSessionRestored NativeSessionLifecycle = "restored"
)

// SetMaxRunning bounds how many admitted lanes run concurrently; the rest wait in the
// waiting queue and are promoted by deadline, or FIFO without deadlines, as slots free. n<=0 means
// unbounded (the default). Set it before the first Admit; it is read by the run loop.
func (s *NativeScheduler) SetMaxRunning(n int) {
	s.mu.Lock()
	s.maxRunning = n
	s.mu.Unlock()
	s.signal()
}

// SetWorkerCoupler installs a custom or reconfigured worker coupler on this scheduler.
func (s *NativeScheduler) SetWorkerCoupler(c *WorkerCoupler) {
	s.mu.Lock()
	s.coupler = c
	s.mu.Unlock()
}

// WorkerCoupler returns the active worker coupler.
func (s *NativeScheduler) WorkerCoupler() *WorkerCoupler {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.coupler
}

// SetSessionDecorator installs the per-lane session decorator applied to every
// fresh and restored lane session before use. Set it before the first Admit;
// like the profiler hook it is read lock-free at mint time, so a post-boot
// write cannot silently change the shape of already-minted sessions. nil
// clears the decorator.
func (s *NativeScheduler) SetSessionDecorator(d func(*model.Session)) {
	s.mu.Lock()
	s.sessionDecorator = d
	s.mu.Unlock()
}

// WorkerCouplingStats returns telemetry for this scheduler's worker coupler.
func (s *NativeScheduler) WorkerCouplingStats() WorkerCouplingStats {
	coupler := s.WorkerCoupler()
	if coupler == nil {
		return WorkerCouplingStats{}
	}
	return coupler.Stats()
}

// WriteWorkerCouplingMetrics renders Prometheus-format metrics for the worker coupler.
func (s *NativeScheduler) WriteWorkerCouplingMetrics(b *strings.Builder) {
	coupler := s.WorkerCoupler()
	if coupler != nil {
		coupler.WriteMetrics(b)
	}
}

// SetQ4KGateUpOutputSlab selects the explicit session-owned slab for Q4_K lanes.
// Set it before Admit; applying it to every session constructor keeps preemption
// restore and ordinary admission behavior identical.
func (s *NativeScheduler) SetQ4KGateUpOutputSlab(enabled bool) {
	s.mu.Lock()
	s.q4kGateUpOutputSlab = enabled
	s.mu.Unlock()
}

// SetResidentQ4K selects the scheduler-owned resident Q4_K lane and optionally
// its fak-native Metal backend. Set it before Admit. Restored sessions inherit the
// same ownership; readmission never changes engine or backend.
func (s *NativeScheduler) SetResidentQ4K(metal bool) {
	s.mu.Lock()
	s.residentQ4K = true
	s.metalQ4K = metal
	s.mu.Unlock()
}

// SetSessionProfilerFactory attaches an existing model phase/Metal profiler to
// every fresh and restored session. It is an opt-in witness seam; nil is the
// allocation-free production default.
func (s *NativeScheduler) SetSessionProfilerFactory(factory func(NativeSessionLifecycle) *model.PhaseProfiler) {
	s.mu.Lock()
	s.sessionProfiler = factory
	s.mu.Unlock()
}

// EnableQwen35MetalStateIdentityCapture opts exact P32 Qwen Metal admissions
// into the model-owned state-digest receipt. Unsupported sessions fail Admit
// rather than silently omitting the requested witness.
func (s *NativeScheduler) EnableQwen35MetalStateIdentityCapture() {
	s.mu.Lock()
	s.captureQwenState = true
	s.mu.Unlock()
}

// Qwen35MetalStateIdentityReceipts returns independent copies captured after
// fresh P32 prefills and before any scheduler preemption.
func (s *NativeScheduler) Qwen35MetalStateIdentityReceipts() []model.Qwen35MetalStateIdentityReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]model.Qwen35MetalStateIdentityReceipt, len(s.qwenStateReceipts))
	for i, receipt := range s.qwenStateReceipts {
		out[i] = receipt
		out[i].States = append([]model.Qwen35MetalStateDigest(nil), receipt.States...)
	}
	return out
}

// MaxObservedRunning reports the peak running-set size the loop reached â€” the witness
// that a maxRunning cap actually gated admission (peak == cap), or that an uncapped
// scheduler co-batched every lane (peak == #admitted). Safe to read after draining.
func (s *NativeScheduler) MaxObservedRunning() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.maxObservedRunning
}

// ActiveLanes reports the live lane population: non-terminal lanes across the
// WAITING, RUNNING, and preempted sets. The P/D gateway router reads it as the
// peer load counter behind fewest-active-lanes selection; zero means no work
// is queued or running on this scheduler.
func (s *NativeScheduler) ActiveLanes() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, ln := range s.lanes {
		if !ln.terminal {
			n++
		}
	}
	for _, ln := range s.waiting {
		if !ln.terminal {
			n++
		}
	}
	for _, ln := range s.preempted {
		if !ln.terminal {
			n++
		}
	}
	return n
}

// MaxObservedKVBlocks reports the peak live paged-KV block estimate observed
// before pressure enforcement. It proves the ON arm crossed its configured
// budget rather than merely carrying a nonzero swap counter.
func (s *NativeScheduler) MaxObservedKVBlocks() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.maxObservedKVBlocks
}

// SharedWorkReceipt reports model work that actually crossed a shared BatchSession
// panel. Running-set size alone is admission evidence; nonzero Panels and MACs are
// the execution receipt that one set of weights served at least two live lanes.
type SharedWorkReceipt struct {
	Steps  uint64
	Panels uint64
	MACs   uint64
}

// CachePhaseLatencyReceipt reports fak-native KV-bearing prefill/decode latency
// with a bounded pipeline-phase label and a reconciling unlabeled total.
func (s *NativeScheduler) CachePhaseLatencyReceipt() modelperfobs.CachePhaseLatencyReceipt {
	return s.cachePhaseLatency.Receipt()
}

func (s *NativeScheduler) SharedWorkReceipt() SharedWorkReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	return SharedWorkReceipt{
		Steps:  s.sharedBatchSteps,
		Panels: s.sharedPanels,
		MACs:   s.sharedMACs,
	}
}

// SetLoRAAdapters applies the global LoRA adapter configuration to the
// scheduler's prefix-cache currency. A configuration that differs from the
// last-applied one bumps the LoRA generation and invalidates every recorded
// prefix hit, so a lane that would have consumed cached KV or logits produced
// under the previous adapters cold-prefills instead (llama.cpp slot reset:
// common/server.cpp compares the global adapter list per request and resets
// slots whose cached prompt predates the change). Re-applying the identical
// configuration is a no-op that preserves recorded hits. Adapter loading is
// untouched; the shared radix tree's entries are not yet generation-keyed, so
// only the recorded per-slot hits are invalidated here.
func (s *NativeScheduler) SetLoRAAdapters(adapters []string) {
	s.mu.Lock()
	changed := !slices.Equal(s.loraAdapters, adapters)
	if changed {
		s.loraAdapters = append([]string(nil), adapters...)
		s.loraGeneration++
	}
	s.mu.Unlock()
	if changed {
		s.invalidateRecordedPrefixHits()
	}
}

// ErrNoWeightDeltaSource is returned when ApplyWeightDelta or RevertWeightDelta
// is called on a scheduler without an attached WeightDeltaSource.
var ErrNoWeightDeltaSource = errors.New("modelengine: no weight delta source attached")

// SetWeightDeltaSource attaches wds to the scheduler and underlying model and
// invalidates any recorded prefix hits that fail CheckSpanEpoch under the new source.
func (s *NativeScheduler) SetWeightDeltaSource(wds *model.WeightDeltaSource) {
	if s == nil {
		return
	}
	s.wds.Store(wds)
	if s.m != nil {
		s.m.SetWeightDeltaSource(wds)
	}
	s.invalidateStalePrefixHitsByEpoch()
}

// WeightDeltaSource returns the attached WeightDeltaSource, if any.
func (s *NativeScheduler) WeightDeltaSource() *model.WeightDeltaSource {
	if s == nil {
		return nil
	}
	return s.wds.Load()
}

// WeightEpoch returns the live weight-epoch stamp from the attached
// WeightDeltaSource, or the model's base weight epoch when no delta source is set.
func (s *NativeScheduler) WeightEpoch() model.WeightEpochStamp {
	if s == nil {
		return model.WeightEpochStamp{}
	}
	if wds := s.wds.Load(); wds != nil {
		return wds.Stamp()
	}
	if s.m != nil {
		return s.m.WeightEpoch()
	}
	return model.WeightEpochStamp{}
}

func (s *NativeScheduler) checkSpanEpoch(stamped model.WeightEpochStamp) error {
	if s == nil {
		return nil
	}
	if wds := s.wds.Load(); wds != nil {
		return kvmmu.CheckSpanEpoch(stamped, wds.Stamp(), wds.DeclarationsSince(stamped.Generation))
	}
	if s.m != nil && stamped != (model.WeightEpochStamp{}) {
		return kvmmu.CheckSpanEpoch(stamped, s.m.WeightEpoch(), nil)
	}
	return nil
}

// ApplyWeightDelta applies d to the attached WeightDeltaSource and invalidates
// any recorded prefix hits whose stamped epoch is no longer compatible.
func (s *NativeScheduler) ApplyWeightDelta(d model.WeightDelta) (model.WeightDeltaReceipt, error) {
	wds := s.wds.Load()
	if wds == nil {
		return model.WeightDeltaReceipt{}, ErrNoWeightDeltaSource
	}
	rec, err := wds.Apply(d)
	if err != nil {
		return rec, err
	}
	s.invalidateStalePrefixHitsByEpoch()
	return rec, nil
}

// RevertWeightDelta reverts the most recent delta on the attached WeightDeltaSource
// and invalidates any recorded prefix hits that fail CheckSpanEpoch.
func (s *NativeScheduler) RevertWeightDelta() (model.WeightDeltaReceipt, error) {
	wds := s.wds.Load()
	if wds == nil {
		return model.WeightDeltaReceipt{}, ErrNoWeightDeltaSource
	}
	rec, err := wds.Revert()
	if err != nil {
		return rec, err
	}
	s.invalidateStalePrefixHitsByEpoch()
	return rec, nil
}

func (s *NativeScheduler) invalidateStalePrefixHitsByEpoch() {
	st := s.getPrefixState()
	if st == nil {
		return
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	released := make(map[*prefixHitInfo]struct{})
	releaseIfStale := func(info *prefixHitInfo) bool {
		if info == nil || !info.hasWeightEpoch {
			return false
		}
		if err := s.checkSpanEpoch(info.weightEpoch); err == nil {
			return false
		}
		if _, seen := released[info]; !seen {
			released[info] = struct{}{}
			if info.boundary != nil && info.ownerTree != nil {
				info.ownerTree.Done(info.boundary)
				info.boundary = nil
			}
		}
		return true
	}
	for sess, info := range st.holderLookups {
		if releaseIfStale(info) {
			delete(st.holderLookups, sess)
		}
	}
	for ln, info := range st.laneLookups {
		if releaseIfStale(info) {
			delete(st.laneLookups, ln)
		}
	}
}

// LoRAGeneration reports the current LoRA configuration generation: bumped
// exactly once per genuine global adapter-config change and stable across
// identical re-application.
func (s *NativeScheduler) LoRAGeneration() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loraGeneration
}

// invalidateRecordedPrefixHits releases every recorded prefix-hit boundary
// lease and drops the per-session and per-lane hit records, so the next
// prefill iteration cold-prefills instead of consuming KV produced under a
// superseded LoRA configuration. Lane hits alias their holder's record, so
// each distinct record is released exactly once; this mirrors the per-session
// cleanup in clearPrefixLookup at scheduler scope.
func (s *NativeScheduler) invalidateRecordedPrefixHits() {
	st := s.getPrefixState()
	if st == nil {
		return
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	released := make(map[*prefixHitInfo]struct{}, len(st.holderLookups)+len(st.laneLookups))
	for _, info := range st.holderLookups {
		if info == nil {
			continue
		}
		if _, seen := released[info]; seen {
			continue
		}
		released[info] = struct{}{}
		if info.boundary != nil && info.ownerTree != nil {
			info.ownerTree.Done(info.boundary)
			info.boundary = nil
		}
	}
	for _, info := range st.laneLookups {
		if info == nil {
			continue
		}
		if _, seen := released[info]; seen {
			continue
		}
		released[info] = struct{}{}
		if info.boundary != nil && info.ownerTree != nil {
			info.ownerTree.Done(info.boundary)
			info.boundary = nil
		}
	}
	st.holderLookups = make(map[*model.Session]*prefixHitInfo)
	st.laneLookups = make(map[*schedLane]*prefixHitInfo)
}

// SpecAdmissionPadReceipt reports pad_spec_decode admission activity: how many
// promotions reserved placeholder draft slots and how many slots were reserved
// in total. All-zero means no padded admission ever ran.
type SpecAdmissionPadReceipt struct {
	Pads  uint64
	Slots uint64
}

func (s *NativeScheduler) SpecAdmissionPadReceipt() SpecAdmissionPadReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	return SpecAdmissionPadReceipt{Pads: s.specAdmissionPads, Slots: s.specAdmissionPadSlots}
}

// SkipDraftsReason is the closed vocabulary for a skip=true verdict: why the
// drafts a drafter would stage after the step are SURE to be unused.
type SkipDraftsReason string

const (
	// SkipDraftsPrefillChunk marks a prefill execution that ran only
	// non-final chunks: every scheduled lane sampled nothing, so no next
	// decode step exists to verify drafts against.
	SkipDraftsPrefillChunk SkipDraftsReason = "prefill_chunk"
	// SkipDraftsTerminalToken marks a step after which every scheduled lane
	// left without a draft-consuming next step: each lane either retired or
	// staged its last output token (EOS observed, or the genTokens cap
	// reached even if every draft rejects). Stop tokens and strings cannot
	// be known in advance, so no other ground earns skip=true.
	SkipDraftsTerminalToken SkipDraftsReason = "terminal_token"
)

// SkipDraftsDecision is one completed model execution's skip-drafts verdict.
// Skip=true tells the MTP self-speculation path to propose K=0 drafts: the
// drafts it would stage after this execution are SURE to be unused, so the
// drafter forward and the draft KV writes it would make are skipped entirely.
// Acceptance accounting of previously staged drafts is unaffected.
type SkipDraftsDecision struct {
	Iteration uint64
	Skip      bool
	Reason    SkipDraftsReason // zero when Skip is false
}

// SkipDraftsReceipt counts skip-drafts verdicts since scheduler construction.
// Steps counts every prefill/decode phase that produced a verdict; Skipped
// counts the skip=true subset, split by the closed reason vocabulary.
type SkipDraftsReceipt struct {
	Steps          uint64
	Skipped        uint64
	PrefillChunks  uint64
	TerminalTokens uint64
}

// SetSkipDraftsObserver installs the per-execution verdict sink the MTP
// self-speculation path consumes to skip the drafter forward (K=0 drafts).
// Verdicts arrive in execution order, outside the scheduler mutex. Nil
// (default) keeps the scheduler allocation-free; in-package tests inject a
// witness instead.
func (s *NativeScheduler) SetSkipDraftsObserver(obs func(SkipDraftsDecision)) {
	s.mu.Lock()
	s.skipDraftsObserver = obs
	s.mu.Unlock()
}

// SkipDraftsReceipt reports the skip-drafts verdict ledger.
func (s *NativeScheduler) SkipDraftsReceipt() SkipDraftsReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	return SkipDraftsReceipt{
		Steps:          s.skipDraftsSteps,
		Skipped:        s.skipDraftsSkipped,
		PrefillChunks:  s.skipDraftsPrefillChunks,
		TerminalTokens: s.skipDraftsTerminalTokens,
	}
}

// laneDraftsUnusedLocked reports whether drafts proposed after the execution
// that just completed are SURE to be unused for this lane. Adaptation of
// vLLM's _drafts_unused predicate (vllm/v1/core/sched/scheduler.py:483-525,
// with the can_skip_drafts gate :311-315 @ae065918, Apache-2.0): drafts are
// verified in the lane's next decode step, and that step either never samples
// (a non-final prefill chunk, num_computed+num_new < num_tokens) or publishes
// the lane's last output token. Caller holds s.mu.
func (s *NativeScheduler) laneDraftsUnusedLocked(ln *schedLane, prefillPhase bool) (bool, SkipDraftsReason) {
	if ln.terminal {
		return true, SkipDraftsTerminalToken
	}
	if prefillPhase {
		// Still PREFILLING after its chunk: the cursor sits short of the
		// prompt tail, so the step sampled nothing. A lane that transitioned
		// to DECODE (final chunk, or a full prefix-cache hit that consumed
		// the whole prompt without a forward) keeps its draft opportunity in
		// the decode phase and reports not-unused here â€” conservative, never
		// a missed skip.
		return ln.state == schedLanePrefilling, SkipDraftsPrefillChunk
	}
	// Decode phase: the step's sampled token is the freshly staged deferred
	// token; done marks the last output token (EOS or the genTokens cap).
	return ln.deferredToken != nil && ln.deferredToken.done, SkipDraftsTerminalToken
}

// noteStepSkipDrafts evaluates and records the skip-drafts verdict for one
// completed model execution over its scheduled lane set. prefillPhase marks
// an execution that carried only prefill chunks; otherwise it is a decode
// step. The verdict is the AND over scheduled lanes of
// laneDraftsUnusedLocked â€” vLLM proposes K=0 drafts only when the predicate
// holds for EVERY scheduled request (scheduler.py:1528-1530 per-request OR
// into drafts_needed, :1693 skip_drafts=not drafts_needed @ae065918).
// Caller must not hold s.mu; the observer, when set, is invoked outside it.
func (s *NativeScheduler) noteStepSkipDrafts(iteration uint64, prefillPhase bool, lanes []*schedLane) {
	if len(lanes) == 0 {
		return
	}
	s.mu.Lock()
	skip := true
	var reason SkipDraftsReason
	for _, ln := range lanes {
		unused, r := s.laneDraftsUnusedLocked(ln, prefillPhase)
		if !unused {
			skip = false
			reason = "" // a keep-drafts verdict carries no reason
			break
		}
		if reason == "" {
			reason = r
		}
	}
	s.skipDraftsSteps++
	if skip {
		s.skipDraftsSkipped++
		switch reason {
		case SkipDraftsPrefillChunk:
			s.skipDraftsPrefillChunks++
		case SkipDraftsTerminalToken:
			s.skipDraftsTerminalTokens++
		}
	}
	obs := s.skipDraftsObserver
	s.mu.Unlock()
	if obs != nil {
		obs(SkipDraftsDecision{Iteration: iteration, Skip: skip, Reason: reason})
	}
}

// noteQwenPrefillSkipDrafts records the verdict for the qwen bounded-prefill
// route once advanceQwenPrefill returns. The chunk counts as executed only
// when the lane's cursor actually advanced (budget-starved steps yield
// unchanged; error paths finish the lane without moving it), so no verdict
// is minted for a step that ran no forward. Caller must not hold s.mu.
func (s *NativeScheduler) noteQwenPrefillSkipDrafts(iteration uint64, ln *schedLane, cursorBefore int) {
	s.mu.Lock()
	advanced := ln.promptCursor > cursorBefore
	s.mu.Unlock()
	if advanced {
		s.noteStepSkipDrafts(iteration, true, []*schedLane{ln})
	}
}

// notePackedPrefillSkipDrafts records the verdict for a packed-prefill
// execution over the lanes whose cursors advanced; declined batches move no
// cursor and mint no verdict. cursors parallels candidates. Caller must not
// hold s.mu.
func (s *NativeScheduler) notePackedPrefillSkipDrafts(iteration uint64, candidates []*schedLane, cursors []int) {
	s.mu.Lock()
	advanced := make([]*schedLane, 0, len(candidates))
	for i, ln := range candidates {
		if ln.promptCursor > cursors[i] {
			advanced = append(advanced, ln)
		}
	}
	s.mu.Unlock()
	s.noteStepSkipDrafts(iteration, true, advanced)
}

// NewNativeScheduler builds a scheduler over an already-constructed model (a real
// export or model.NewSynthetic). It is deliberately NOT auto-registered as a second
// kernel engine id; the registered "inkernel" Engine owns its own scheduler.
func NewNativeScheduler(m *model.Model) *NativeScheduler {
	return newNativeScheduler(m, nil)
}

func newNativeScheduler(m *model.Model, prepare schedPrepareFunc) *NativeScheduler {
	if prepare == nil {
		prepare = defaultSchedPrepare
	}
	s := &NativeScheduler{
		m:                 m,
		prepare:           prepare,
		now:               time.Now,
		wake:              make(chan struct{}, 1),
		stopped:           make(chan struct{}),
		drainDonation:     true,
		overlapScheduling: false,
		coupler:           NewDefaultWorkerCoupler(),
		fwd:               NewForwardSlot(DefaultForwardImpl()),
		closeSession:      func(sess *model.Session) { sess.Close() },
		recorder:          enginestep.Default,
		stepLatencyHist:   NewLatencyHistogram("modelengine_step_latency_us", "Native scheduler step latency in microseconds", nil, nil),
		inferStats:        NewInferStatsRegistry(),
	}
	if m != nil && (m.Q4KCount() > 0 || m.Q2Count() > 0) {
		s.qwenPrefillCap = &residentQ4KPrefillCapability{model: m}
		if m.Q2Count() > 0 {
			// A PQ2-only Bonsai checkpoint has no Q4_K weights, but its packed
			// matmuls require the same resident session kernel and Qwen hybrid
			// prefill route. Select that lane from model-owned residency even
			// when the caller did not set the historical Q4K intent flag.
			s.residentQ4K = true
		}
	}
	return s
}

// SetDrainDonation selects whether a blocked Complete drain may execute native
// scheduler iterations while it awaits its own tokens. Enabled by default. Disable
// it before the first Admit to retain the scheduler-goroutine-only oracle/fallback.
func (s *NativeScheduler) SetDrainDonation(enabled bool) {
	s.mu.Lock()
	s.drainDonation = enabled
	s.mu.Unlock()
	s.signal()
}

// SetOverlapScheduling controls deferred-token outbox isolation/buffering for
// newly admitted lanes (sizing each lane's token outbox to its decode budget
// rather than capacity 1 so delayed consumers do not stall concurrent batching
// across single-node C=1..64 lanes). This is distinct from SetAsyncScheduling,
// which enables the opt-in 1-step-lag double-buffered forward/publication
// pipeline with -1 output placeholders. NewNativeScheduler starts false
// (historical capacity-1 outbox), while Engine/applyNativeServeKnobs enables it
// by default unless FAK_NATIVE_OVERLAP_SCHEDULING=0.
func (s *NativeScheduler) SetOverlapScheduling(enabled bool) {
	s.mu.Lock()
	s.overlapScheduling = enabled
	s.mu.Unlock()
	s.signal()
}

// OverlapScheduling reports whether deferred-token outbox isolation/buffering
// is enabled for newly admitted lanes.
func (s *NativeScheduler) OverlapScheduling() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.overlapScheduling
}

// DrainDonationReceipt is the execution witness for await-caller donation. Each
// iteration represents native scheduler work executed by a blocked Complete caller,
// not by a substitute engine or runtime.
type DrainDonationReceipt struct {
	Iterations uint64
}

func (s *NativeScheduler) DrainDonationReceipt() DrainDonationReceipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	return DrainDonationReceipt{Iterations: s.donatedIterations}
}

// Caps advertises the lifecycle seam (so a consumer negotiates streaming/cancel
// without a type assertion) plus the scheduler's own id token.
func (s *NativeScheduler) Caps() []abi.Capability {
	return []abi.Capability{"engine.native-sched", "engine.continuous-batching", abi.EngineLifecycleCap}
}

// WeightBearing declares that the native scheduler runs model-forwards.
func (s *NativeScheduler) WeightBearing() bool { return true }

// Admit registers one request. By default it preserves the historical synchronous
// prefill-before-enqueue path. A qualification-selected dense host packed lane or
// an explicitly enabled, supported Qwen Q4_K lane instead
// enters WAITING in PREFILLING state and lets runIteration advance one bounded prompt
// chunk before returning to decode work. A surviving lane's output remains independent
// of promotion timing because each lane owns its KV and decode state.
// Optional c.Meta["priority"] is a signed decimal integer (lower is more important),
// captured at admission. Missing, malformed, or out-of-range values default to 0.
// Priority is metadata only; it does not change promotion or preemption policy.
func (s *NativeScheduler) Admit(ctx context.Context, c *abi.ToolCall) (abi.EngineRequest, error) {
	return s.AdmitWithHint(ctx, c, dispatchtick.WaveHint{})
}

func (s *NativeScheduler) AdmitWithHint(ctx context.Context, c *abi.ToolCall, hint dispatchtick.WaveHint) (abi.EngineRequest, error) {
	s.mu.Lock()
	closed := s.closed
	s.mu.Unlock()
	if closed {
		return nil, errSchedClosed
	}
	return s.admitPrepared(ctx, c, hint, s.prepare(ctx, c, s.m))
}

// AdmitTokenIDs admits one exact token sequence through the ordinary native
// scheduler lifecycle. It exists for modelbench and deterministic engine
// witnesses that must bind exact artifact token IDs instead of byte tokenization.
func (s *NativeScheduler) AdmitTokenIDs(ctx context.Context, name string, prompt []int) (abi.EngineRequest, error) {
	call := &abi.ToolCall{Tool: name}
	return s.admitPrepared(ctx, call, dispatchtick.WaveHint{}, schedPrepare{prompt: append([]int(nil), prompt...)})
}

// ValidateBatchSequences checks a caller-composed decode batch against the
// scheduler's active set BEFORE dispatch: every sequence id must belong to a
// non-terminal lane this scheduler admitted â€” running (lanes), waiting, or
// preempted. The first unknown sequence in input order is refused with a
// BatchSequenceError, and no slot, queue, counter, or session state changes on
// refusal. Known sequences pass in their given order; the check reorders
// nothing and assigns no slots.
//
// llama_batch_allocr::init at pinned revision
// allocated set is refused before the allocator touches slot state instead of
// corrupting it. Concept adaptation, not copied code: the upstream guard
// protects per-token sequence-set bookkeeping; here the active set is the
// scheduler's live lane population keyed by the stable admission UID
// (schedLane.seqNo).
func (s *NativeScheduler) ValidateBatchSequences(seqNos []int64) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	active := make(map[int64]struct{}, len(s.lanes)+len(s.waiting)+len(s.preempted))
	for _, ln := range s.lanes {
		if !ln.terminal {
			active[ln.seqNo] = struct{}{}
		}
	}
	for _, ln := range s.waiting {
		if !ln.terminal {
			active[ln.seqNo] = struct{}{}
		}
	}
	for _, ln := range s.preempted {
		if !ln.terminal {
			active[ln.seqNo] = struct{}{}
		}
	}
	for _, seqNo := range seqNos {
		if _, ok := active[seqNo]; !ok {
			return &BatchSequenceError{SeqNo: seqNo}
		}
	}
	return nil
}

func (s *NativeScheduler) admitPrepared(ctx context.Context, c *abi.ToolCall, hint dispatchtick.WaveHint, prep schedPrepare) (request abi.EngineRequest, admissionErr error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, errSchedClosed
	}
	overlap := s.overlapScheduling
	ta := s.transferAdmission
	s.mu.Unlock()

	if strings.TrimSpace(c.Meta["swa_bounded_replay"]) == "1" || os.Getenv("FAK_MODELENGINE_SWA_REPLAY") == "1" {
		if err := SwaBoundedReplayGate(SwaBoundedReplayConfig{
			PromptLogprobs:   strings.TrimSpace(c.Meta["prompt_logprobs"]) == "1",
			PrefillCudaGraph: strings.TrimSpace(c.Meta["prefill_cuda_graph"]) == "1",
			DPAttention:      strings.TrimSpace(c.Meta["dp_attention"]) == "1",
		}); err != nil {
			return nil, err
		}
	}

	var transferExecSlot, transferSlot bool
	if ta != nil {
		dec := ta.TryAdmit(TransferRequest{
			ID:            c.Tool,
			NeedsTransfer: strings.TrimSpace(c.Meta["kv_transfer"]) == "1",
		})
		if dec.Verdict == cachemeta.AdmissionDefer {
			return nil, ErrTransferAdmissionDeferred
		}
		transferExecSlot = dec.ExecutionSlot
		transferSlot = dec.TransferSlot
	}

	prompt := prep.prompt
	if len(prompt) == 0 {
		prompt = []int{0}
	}
	q4k := prep.q4k || s.residentQ4K
	kvReuseHits, kvPinned, kvPinUntil := nativeKVBMHintsFromMeta(c.Meta)
	priority, err := strconv.Atoi(strings.TrimSpace(c.Meta["priority"]))
	if err != nil {
		priority = 0
	}
	var kvCont *kvContinuation
	if nativeEnvOn("FAK_MODELENGINE_KV_CONTINUATION") {
		if h, herr := strconv.ParseUint(strings.TrimSpace(c.Meta["kv_continuation_handle"]), 10, 64); herr == nil && h > 0 {
			if d, derr := strconv.Atoi(strings.TrimSpace(c.Meta["kv_continuation_depth"])); derr == nil && d > 0 {
				kvCont = &kvContinuation{Handle: h, Depth: d}
			}
		}
	}

	cctx, cancel := context.WithCancel(ctx)
	ln := &schedLane{
		sched:            s,
		ctx:              cctx,
		cancel:           cancel,
		tool:             c.Tool,
		prompt:           append([]int(nil), prompt...),
		putCtx:           ctx,
		tok:              prep.tok,
		q4k:              q4k,
		prefillQ4K:       prep.q4k,
		kvReuseHits:      kvReuseHits,
		kvPinned:         kvPinned,
		kvPinUntil:       kvPinUntil,
		kvCont:           kvCont,
		tokens:           newNativeRequestOutboxForLane(overlap, 0),
		done:             make(chan struct{}),
		hint:             hint,
		priority:         priority,
		transferExecSlot: transferExecSlot,
		transferSlot:     transferSlot,
	}

	defer func() {
		if admissionErr != nil {
			s.releaseLaneBookkeeping(ln)
			cancel()
		}
	}()

	s.mu.Lock()
	if err := s.queueBoundsRejectLocked(len(prompt)); err != nil {
		s.mu.Unlock()
		return nil, err
	}
	if s.qwenPrefillTokens >= nativeQwenPrefillMinChunkTokens &&
		prep.q4k &&
		q4k &&
		s.qwenPrefillCap != nil &&
		s.qwenPrefillCap.model == s.m &&
		nativeQwenResidentAppendEligible(s.m.Cfg, len(prompt)) {
		ln.prefillChunkTokens = s.qwenPrefillTokens
	}
	if s.packedPrefillCandidateLocked(ln) {
		ln.packedPrefill = true
		ln.prefillChunkTokens = model.PackedPrefillMaxTokens
	}
	capacityGateEnabled := s.effectiveMaxRunningLocked() > 0 && s.preemptionEnabledLocked()
	if capacityGateEnabled {
		allocation := s.canMaterializeLaneLocked(ln)
		if allocation == nativeAllocationNever {
			s.mu.Unlock()
			return nil, ErrNativePromptExceedsKVCapacity
		}
		deferredAhead := len(s.preempted) > 0
		for _, waitingLane := range s.waiting {
			if !waitingLane.materializing && waitingLane.sess == nil {
				deferredAhead = true
			}
		}
		deferMaterialization := deferredAhead || allocation == nativeAllocationLater
		if deferMaterialization {
			if s.closed {
				s.mu.Unlock()
				return nil, errSchedClosed
			}
			if err := ctx.Err(); err != nil {
				s.mu.Unlock()
				return nil, err
			}
			s.seqNo++
			ln.seqNo = s.seqNo
			s.enqueueNewWaitingLocked(ln)
			materializationPending := false
			for _, waitingLane := range s.waiting {
				if waitingLane.materializing {
					materializationPending = true
					break
				}
			}
			s.mu.Unlock()
			if !materializationPending {
				s.started.Do(func() {
					s.mu.Lock()
					s.runStarted = true
					s.mu.Unlock()
					go s.run()
				})
			}
			s.signal()
			return ln, nil
		}
		ln.materializing = true
		s.seqNo++
		ln.seqNo = s.seqNo
		s.enqueueNewWaitingLocked(ln)
		s.mu.Unlock()

		candidate := *ln
		initializationErr := s.initializeLaneExecution(&candidate)
		s.mu.Lock()
		removeReservation := func() {
			for index, waitingLane := range s.waiting {
				if waitingLane == ln {
					s.waiting = append(s.waiting[:index], s.waiting[index+1:]...)
					return
				}
			}
		}
		switch {
		case initializationErr != nil:
			removeReservation()
		case s.closed:
			removeReservation()
			s.closeLaneSession(candidate.sess)
			initializationErr = errSchedClosed
		case ctx.Err() != nil:
			removeReservation()
			s.closeLaneSession(candidate.sess)
			initializationErr = ctx.Err()
		default:
			switch s.canMaterializeLaneLocked(ln) {
			case nativeAllocationNever:
				removeReservation()
				s.closeLaneSession(candidate.sess)
				initializationErr = ErrNativePromptExceedsKVCapacity
			case nativeAllocationLater:
				s.closeLaneSession(candidate.sess)
				ln.materializing = false
			default:
				ln.sess = candidate.sess
				ln.logits = candidate.logits
				ln.state = candidate.state
				ln.promptCursor = candidate.promptCursor
				ln.promptLen = candidate.promptLen
				ln.prefillChunkTokens = candidate.prefillChunkTokens
				ln.packedPrefill = candidate.packedPrefill
				ln.materializing = false
			}
		}
		waitingRemains := len(s.waiting) > 0
		s.mu.Unlock()
		if initializationErr != nil {
			if waitingRemains {
				s.started.Do(func() {
					s.mu.Lock()
					s.runStarted = true
					s.mu.Unlock()
					go s.run()
				})
				s.signal()
			}
			return nil, initializationErr
		}
		s.started.Do(func() {
			s.mu.Lock()
			s.runStarted = true
			s.mu.Unlock()
			go s.run()
		})
		s.signal()
		return ln, nil
	}
	s.mu.Unlock()

	if err := s.initializeLaneExecution(ln); err != nil {
		return nil, err
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		// A shutdown that began during synchronous prefill has already retired the
		// run loop; publishing this lane would orphan its request and KV-bearing
		// session. Reject it and release the freshly created session exactly once.
		s.closeLaneSession(ln.sess)
		return nil, errSchedClosed
	}
	if err := ctx.Err(); err != nil {
		s.mu.Unlock()
		s.closeLaneSession(ln.sess)
		return nil, err
	}
	s.seqNo++
	ln.seqNo = s.seqNo
	s.enqueueNewWaitingLocked(ln)
	s.mu.Unlock()

	s.started.Do(func() {
		s.mu.Lock()
		s.runStarted = true
		s.mu.Unlock()
		go s.run()
	})
	s.signal()
	return ln, nil
}

// enqueueNewWaitingLocked publishes a fresh lane's first queue entry. The
// timestamp belongs to this transition, not request arrival or synchronous
// prefill before enqueue. Caller holds mu; requeues must not call this helper.
func (s *NativeScheduler) enqueueNewWaitingLocked(ln *schedLane) {
	if s.recorder != nil {
		ln.queueEnteredAt = s.now()
		ln.queueWaitPending = true
	}
	if bookkeeper := s.kvLoadBookkeeper; bookkeeper != nil && ln.kvLoadOwner == nil {
		reqID := fmt.Sprintf("lane-%d", ln.seqNo)
		if err := bookkeeper.StartLoad(reqID, max(1, nativePromptBlocks(len(ln.prompt), nativeKVDefaultBlockTokens))); err == nil {
			ln.kvLoadOwner = bookkeeper
			ln.kvLoadReqID = reqID
		}
	}
	s.waiting = append(s.waiting, ln)
}

func (s *NativeScheduler) initializeLaneExecution(ln *schedLane) error {
	prefillTokens, restoredDepth := planKVContinuation(nativeEnvOn("FAK_MODELENGINE_KV_CONTINUATION"), ln.kvCont, len(ln.prompt))
	if restoredDepth > 0 && prefillTokens >= 0 {
		ln.kvReuseHits += restoredDepth
	}
	sess := s.newLaneSession(ln.q4k, NativeSessionFresh)
	if s.captureQwenState {
		if err := sess.EnableQwen35MetalStateIdentityReceipt(ln.prompt); err != nil {
			sess.Close()
			return err
		}
	}
	prefillChunkTokens := s.qwenPrefillChunkBudget(schedPrepare{prompt: ln.prompt, tok: ln.tok, q4k: ln.prefillQ4K}, sess, len(ln.prompt))
	if ln.packedPrefill {
		if sess.PackedPrefillEligible() {
			prefillChunkTokens = model.PackedPrefillMaxTokens
		} else {
			ln.packedPrefill = false
		}
	}
	state := schedLaneDecode
	promptCursor := len(ln.prompt)
	promptLen := len(ln.prompt)
	var logits []float32
	if prefillChunkTokens == 0 {
		if s.inBatchDedupEligible(sess, ln.prompt) {
			var err error
			logits, err = s.prefillCoalesced(ln.ctx, sess, ln.prompt)
			if err != nil {
				s.closeLaneSession(sess)
				return err
			}
		} else {
			logits = s.coldPrefillSync(sess, ln.prompt)
		}
		if s.captureQwenState {
			executed, err := sess.FinalizeQwen35MetalStateIdentityReceipt()
			if err != nil || !executed {
				sess.Close()
				if err == nil {
					err = errors.New("modelengine: Qwen Metal state identity was not executed")
				}
				return err
			}
			receipt, ok := sess.Qwen35MetalStateIdentityReceipt()
			if !ok {
				sess.Close()
				return errors.New("modelengine: Qwen Metal state identity receipt unavailable")
			}
			s.mu.Lock()
			s.qwenStateReceipts = append(s.qwenStateReceipts, receipt)
			s.mu.Unlock()
		}
	} else {
		state = schedLanePrefilling
		promptCursor = 0
		promptLen = 0
	}
	ln.sess = sess
	ln.logits = logits
	ln.state = state
	ln.promptCursor = promptCursor
	ln.promptLen = promptLen
	ln.prefillChunkTokens = prefillChunkTokens
	s.elastic.laneStarted(ln, len(ln.prompt))
	return nil
}

// Complete is the one-shot shim every LifecycleEngine offers so it also satisfies
// the bare EngineDriver: admit, drain the stream, return the assembled turn.
func (s *NativeScheduler) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	donate := s.beginBlockedDrain()
	if donate {
		defer s.endBlockedDrain()
	}
	req, err := s.Admit(ctx, c)
	if err != nil {
		return nil, err
	}
	if donate {
		s.drainWithDonation(req.Tokens())
	} else {
		for range req.Tokens() {
		}
	}
	res, err := req.Result()
	if err != nil {
		return nil, err
	}
	if res != nil && res.Call == nil {
		res.Call = c
	}
	return res, nil
}

// Close aborts every outstanding request and stops the scheduler. It cancels each
// live lane's context so the run loop unblocks â€” even a lane wedged on an undrained
// send â€” and exits once the lanes retire, so a non-draining consumer can no longer
// leak the loop. Idempotent. A host that wants in-flight requests to FINISH rather
// than abort must drain them before calling Close.
func (s *NativeScheduler) Close() {
	s.mu.Lock()
	s.closed = true
	for _, ln := range s.lanes {
		ln.cancel() // unblock a lane wedged on an undrained send so run() can exit
	}
	for _, ln := range s.waiting {
		ln.cancel() // a never-promoted waiting lane is aborted too, so run() can exit
	}
	for _, ln := range s.preempted {
		ln.cancel() // a swapped/recompute-held lane is aborted too
	}
	if s.asyncPubPending != nil {
		for _, e := range s.asyncPubPending.entries {
			if e != nil {
				e.truncated = true
			}
		}
	}
	if !s.asyncPubActive {
		s.flushDeferredFreesLocked()
	}
	s.notifyAsyncSlotLocked()
	s.mu.Unlock()
	s.signal()
}

// CloseAndWait closes the scheduler and waits until its loop has retired every
// terminal lane. A scheduler that never admitted work is already stopped.
func (s *NativeScheduler) CloseAndWait(ctx context.Context) error {
	s.Close()
	s.mu.Lock()
	runStarted := s.runStarted
	pubActive := s.asyncPubActive
	pubDone := s.asyncPubDone
	s.mu.Unlock()
	if pubActive && pubDone != nil {
		select {
		case <-pubDone:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if !runStarted {
		return nil
	}
	select {
	case <-s.stopped:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *NativeScheduler) signal() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (s *NativeScheduler) effectiveMaxRunningLocked() int {
	if s.coupler != nil {
		return s.coupler.CoupledMaxRunning(s.maxRunning)
	}
	return s.maxRunning
}

func nativePromptBlocks(promptTokens, blockTokens int) int {
	if promptTokens <= 0 {
		promptTokens = 1
	}
	if blockTokens <= 0 {
		blockTokens = 1
	}
	return 1 + (promptTokens-1)/blockTokens
}

func (s *NativeScheduler) lanePromptBlocksLocked(ln *schedLane) int {
	if ln == nil {
		return 0
	}
	return nativePromptBlocks(len(ln.prompt), s.blockTokensLocked())
}

// canMaterializeLaneLocked combines the scheduler's state-slot and paged-KV
// capacity checks. Preempted lanes are intentionally absent: their resident KV
// has already been swapped or dropped. The candidate is excluded from existing
// reservations so this works both before enqueue and during promotion rechecks.
func (s *NativeScheduler) canMaterializeLaneLocked(candidate *schedLane) nativeAllocationStatus {
	maxRun := s.effectiveMaxRunningLocked()
	if maxRun <= 0 {
		return nativeAllocationOK
	}
	need := s.lanePromptBlocksLocked(candidate)
	if s.preemption.Mode == NativePreemptRecompute && need > s.preemption.MaxBlocks {
		return nativeAllocationNever
	}

	stateReservations := 0
	reservedBlocks := 0
	seen := make(map[*schedLane]struct{}, len(s.lanes)+len(s.waiting))
	reserve := func(ln *schedLane) {
		if ln == nil || ln == candidate || ln.terminal {
			return
		}
		if _, duplicate := seen[ln]; duplicate {
			return
		}
		seen[ln] = struct{}{}
		stateReservations++
		blocks := s.laneKVBlocksLocked(ln)
		if ln.numOutputPlaceholders > 0 {
			if withPlaceholders := s.laneKVBlocksWithPlaceholdersLocked(ln); withPlaceholders > blocks {
				blocks = withPlaceholders
			}
		}
		if ln.materializing || ln.sess == nil || (ln.packedPrefill && ln.state == schedLanePrefilling) {
			// Selected empty/partial packed owners retain their full prompt reservation
			// until DECODE; resident bytes alone undercount unfinished growth.
			blocks = s.lanePromptBlocksLocked(ln)
		}
		reservedBlocks += blocks
	}
	for _, ln := range s.lanes {
		reserve(ln)
	}
	for _, ln := range s.waiting {
		if ln.materializing || ln.sess != nil {
			reserve(ln)
		}
	}
	if nativeEnvBool("FAK_MODELENGINE_ATOMIC_KV_ADMISSION", true) {
		maxBlocks := max(need, reservedBlocks+need)
		freeBlocks := need
		if s.preemption.Mode == NativePreemptRecompute {
			maxBlocks = s.preemption.MaxBlocks
			freeBlocks = s.preemption.MaxBlocks - reservedBlocks
		}
		dec, err := PlanCoherentPromptAdmission(DPAdmissionRequest{
			PromptTokens:     len(candidate.prompt),
			NeededBlocks:     need,
			FreeBlocks:       freeBlocks,
			MaxBlocks:        maxBlocks,
			NeededStateSlots: 1,
			FreeStateSlots:   maxRun - stateReservations,
			MaxStateSlots:    maxRun,
		})
		if err != nil {
			return nativeAllocationNever
		}
		if dec.Defer {
			return nativeAllocationLater
		}
		return nativeAllocationOK
	}
	if maxRun > 0 && stateReservations >= maxRun {
		return nativeAllocationLater
	}
	// Swap policies deliberately materialize overlapping lanes, then relieve
	// pressure through their configured backing store. Recompute has no backing
	// allocation, so it uses the hard prompt-capacity decision.
	if s.preemption.Mode != NativePreemptRecompute {
		return nativeAllocationOK
	}
	if reservedBlocks > s.preemption.MaxBlocks-need {
		return nativeAllocationLater
	}
	return nativeAllocationOK
}

// SetMaxTokensPerStep bounds the tokens one scheduler step may spend: every running
// decode lane costs 1 and a prefilling lane costs its next prompt chunk. Waiting lanes
// that do not fit the remaining budget are skipped, not blocking later lanes that do.
// n<=0 disables the budget (the default; promotion is then gated by maxRunning only).
func (s *NativeScheduler) SetMaxTokensPerStep(n int) {
	s.mu.Lock()
	s.maxTokensPerStep = n
	s.mu.Unlock()
	s.signal()
}

// SetSpecAdmissionPad arms vLLM's pad_spec_decode admission padding
// reserves k placeholder draft slots, so its first decode step rides the same
// fixed-shape panel as the resident 1+k lanes; a step whose token budget cannot
// carry the padded cost holds the lane in waiting rather than admitting a short
// row off the captured bucket. k <= 0 disables the pad (the default). Set it
// before the first Admit.
func (s *NativeScheduler) SetSpecAdmissionPad(k int) {
	if k < 0 {
		k = 0
	}
	s.mu.Lock()
	s.specPadK = k
	s.mu.Unlock()
	s.signal()
}

// SetPrefillInterval holds prefill to every Nth engine step so decode runs in
// longer uninterrupted stretches (vLLM local prefill cadence). n<=1 disables
// the hold and keeps today's mixed-step order bit-for-bit. A deferred step
// carries no prefill at all, including chunks of an already-admitted prompt,
// so a long prompt can take up to N times as many steps to finish prefilling.
// Set it before the first Admit; the run loop reads it each iteration.
func (s *NativeScheduler) SetPrefillInterval(n int) {
	if n < 1 {
		n = 1
	}
	s.mu.Lock()
	s.prefillInterval = n
	s.lastPrefillStep = -n
	s.mu.Unlock()
}

// SetLongPrefillTokenThreshold arms the cross-request fairness cap on a lone
// long prefill: while other requests are queued (waiting or preempted), that
// prefill advances at most n prompt tokens per scheduler step. The clamp lands
// on the step's chunk without touching the p0-prefill-budget resumable
// chunking: the admission-time nominal chunk is restored after each step, and
// the clamped cursor simply resumes next step. n<=0 disables the cap (the
// default). A positive n below the resident minimum chunk is refused and
// leaves the cap disabled rather than starving the lane into sub-minimum
// chunks. Source: vllm-project/vllm, vllm/config/scheduler.py:79-90 and
// vllm/v1/core/sched/scheduler.py:728-742, revision
// Adapted for Fak as idiomatic Go (no upstream code blocks copied): only the
// queued-others trigger and the min(chunk, threshold) clamp are ported; the
// adaptive fair-share floor arrives with the serve-knob wiring leaf.
func (s *NativeScheduler) SetLongPrefillTokenThreshold(n int) error {
	if n > 0 && n < nativeQwenPrefillMinChunkTokens {
		s.mu.Lock()
		s.longPrefillTokenThreshold = 0
		s.mu.Unlock()
		return fmt.Errorf("modelengine: long prefill token threshold %d is below resident minimum %d", n, nativeQwenPrefillMinChunkTokens)
	}
	if n < 0 {
		n = 0
	}
	s.mu.Lock()
	s.longPrefillTokenThreshold = n
	s.mu.Unlock()
	s.signal()
	return nil
}

// longPrefillStepCapLocked reports this step's cross-request fairness cap for
// the running prefill lane: the armed threshold while other requests are
// queued (waiting or preempted), zero when nobody waits or the cap is
// disabled. Caller holds s.mu.
func (s *NativeScheduler) longPrefillStepCapLocked() int {
	if s.longPrefillTokenThreshold <= 0 || len(s.waiting)+len(s.preempted) == 0 {
		return 0
	}
	return s.longPrefillTokenThreshold
}

// clampLongPrefillStep bounds one prefill step's chunk to the cross-request
// fairness cap by temporarily lowering the lane's nominal chunk for the
// duration of a single advanceQwenPrefill call, and returns the values needed
// to undo it. The admission-time nominal survives the resume, so the
// p0-prefill-budget resumable chunking keeps its own economics and the
// clamped cursor resumes from where the clamped chunk stopped - no token
// dropped or replayed. A cap below the resident minimum chunk floors at the
// minimum so the lane stays live instead of tripping the not-decode-ready
// guard. limit<=0 or a nominal already within the cap leaves the lane
// untouched. Caller holds the executor lock; the brief s.mu takes fence the
// shared queue and lane-field access against Admit-side publishers.
func (s *NativeScheduler) clampLongPrefillStep(ln *schedLane, limit int) (orig, clamped int) {
	orig = ln.prefillChunkTokens
	if limit <= 0 || orig <= limit {
		return orig, orig
	}
	if limit < nativeQwenPrefillMinChunkTokens {
		limit = nativeQwenPrefillMinChunkTokens
	}
	if orig <= limit {
		return orig, orig
	}
	s.mu.Lock()
	ln.prefillChunkTokens = limit
	s.mu.Unlock()
	return orig, limit
}

// restoreLongPrefillStep undoes clampLongPrefillStep once the step's model
// call has published its cursor, restoring the admission-time nominal
// unconditionally: the clamp never permanently alters the lane's chunk plan.
// For a lane that left PREFILLING this step - a final clamped chunk, or a
// full prefix hit's explicit zero - the field is inert afterwards: every
// reader (laneStepTokens, the prefill advance, dedup donor/twin matching)
// gates on schedLanePrefilling before consulting it. No-op when the clamp
// left the lane untouched. Caller holds the executor lock.
func (s *NativeScheduler) restoreLongPrefillStep(ln *schedLane, orig, clamped int) {
	if clamped == orig {
		return
	}
	s.mu.Lock()
	ln.prefillChunkTokens = orig
	s.mu.Unlock()
}

// laneStepTokens is a lane's per-step token cost under maxTokensPerStep.
func laneStepTokens(ln *schedLane) int {
	if ln.state != schedLanePrefilling && (ln.sess != nil || ln.prefillChunkTokens == 0) {
		return 1
	}
	chunk := len(ln.prompt) - ln.promptCursor
	if ln.prefillChunkTokens > 0 && ln.prefillChunkTokens < chunk {
		chunk = ln.prefillChunkTokens
	}
	if chunk < 1 {
		return 1
	}
	return chunk
}

// specStepCarriesLocked reports whether this step is a spec-carrying decode step
// for pad_spec_decode purposes: at least one running lane has computed context
// (materialized and decoding), and no running lane still prefills a chunk this
// step. Caller holds s.mu.
func (s *NativeScheduler) specStepCarriesLocked() bool {
	carrying := false
	for _, ln := range s.lanes {
		switch ln.state {
		case schedLanePrefilling:
			return false // a prefill chunk rides this step: not a pure decode step
		case schedLaneDecode:
			if ln.sess != nil {
				carrying = true
			}
		}
	}
	return carrying
}

// specStepPanelLocked returns the fixed per-row token shape a spec-carrying
// decode step rides: 1 target token plus specPadK draft slots for every row,
// residents and padded newcomers alike. ok=false when the step is not a
// spec-carrying decode step. Caller holds s.mu.
func (s *NativeScheduler) specStepPanelLocked() (int, bool) {
	if s.specPadK <= 0 || !s.specStepCarriesLocked() {
		return 0, false
	}
	return 1 + s.specPadK, true
}

// ErrNativeQueueBound is the sentinel every queue-bound rejection unwraps to.
var ErrNativeQueueBound = errors.New("modelengine: native scheduler queue bound exceeded")

// NativeQueueBoundError is the typed rejection returned at enqueue once the
// waiting queue holds max requests or tokens.
type NativeQueueBoundError struct {
	Reason string // "requests" or "tokens"
	Limit  int
	Queued int // queued before the rejected request, plus that request for tokens
}

func (e *NativeQueueBoundError) Error() string {
	return ErrNativeQueueBound.Error() + ": " + e.Reason + " " + strconv.Itoa(e.Queued) + " > limit " + strconv.Itoa(e.Limit)
}

func (e *NativeQueueBoundError) Unwrap() error { return ErrNativeQueueBound }

// SetQueueBounds bounds the waiting queue at admission: reqs caps queued
// requests, tokens caps queued prompt tokens including the new request. A
// value <= 0 disables that bound (the default, today's behaviour). Running
// lanes and preemption are untouched.
func (s *NativeScheduler) SetQueueBounds(reqs, tokens int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.maxQueuedReqs, s.maxQueuedTokens = max(reqs, 0), max(tokens, 0)
}

// queueBoundsRejectLocked reports the typed rejection for a new request of
// promptTokens, or nil when admitted. Caller holds mu.
func (s *NativeScheduler) queueBoundsRejectLocked(promptTokens int) error {
	if s.maxQueuedReqs > 0 && len(s.waiting) >= s.maxQueuedReqs {
		return &NativeQueueBoundError{Reason: "requests", Limit: s.maxQueuedReqs, Queued: len(s.waiting) + 1}
	}
	if s.maxQueuedTokens > 0 {
		queued := promptTokens
		for _, ln := range s.waiting {
			queued += len(ln.prompt)
		}
		if queued > s.maxQueuedTokens {
			return &NativeQueueBoundError{Reason: "tokens", Limit: s.maxQueuedTokens, Queued: queued}
		}
	}
	return nil
}

// kvResumeMerge orders the lanes of one resume step (vLLM offloading-scheduler
// same-step resume guard, PR #3338). With a resume active and preserveNew set,
// restored lanes come first and the same-step arrivals are re-admitted after
// them, so none is dropped; with preserveNew unset the arrivals are lost, the
// defect the guard exists to prevent. With no resume active the arrivals keep
// their order untouched.
func kvResumeMerge(restored, arrivals []*schedLane, resumeActive, preserveNew bool) []*schedLane {
	if !resumeActive {
		return append([]*schedLane(nil), arrivals...)
	}
	out := append([]*schedLane(nil), restored...)
	if preserveNew {
		out = append(out, arrivals...)
	}
	return out
}

// kvContinuation is a waiting lane's carried KV handle: Handle names the saved
// KV and Depth is how many prompt tokens it covers.
type kvContinuation struct {
	Handle uint64
	Depth  int
}

// planKVContinuation decides how many prompt tokens a waiting lane must
// prefill (vLLM generate-input KV continuation, PR #3337). Disabled (the
// default) or without a valid handle it recomputes the whole prompt, today's
// path; with a valid handle (nonzero, depth within the prompt) it restores the
// handle's depth and prefills only the tail.
func planKVContinuation(enabled bool, c *kvContinuation, promptTokens int) (prefillTokens, restoredDepth int) {
	if !enabled || c == nil || c.Handle == 0 || c.Depth <= 0 || c.Depth > promptTokens {
		return promptTokens, 0
	}
	return promptTokens - c.Depth, c.Depth
}

// holdDecodePromotion reports whether decode promotion must wait because one
// uncapped prefill chunk is the only prefill running (vLLM lone-prefill-chunk
// guard, PR #3335): letting later decodes jump ahead of it starves it. A
// capped chunk (prefillChunkTokens > 0) never holds decodes, and the guard is
// a no-op when disabled.
func holdDecodePromotion(enabled bool, running []*schedLane) bool {
	if !enabled {
		return false
	}
	var lone *schedLane
	for _, ln := range running {
		if ln.state != schedLanePrefilling {
			continue
		}
		if lone != nil {
			return false
		}
		lone = ln
	}
	return lone != nil && lone.prefillChunkTokens <= 0
}

// SetExplicitOffload records that layerwise offload was explicitly requested
// by config (SGLang explicit-DiT-offload prefetch gate, PR #3331). The flag is
// threaded from config once and is never touched by warmup, so it persists
// across it. The default (false) keeps prefetch off.
func (s *NativeScheduler) SetExplicitOffload(on bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.explicitOffload = on
}

var ErrTransferAdmissionDeferred = errors.New("modelengine: transfer admission deferred")

func (s *NativeScheduler) EnableKVLoadBookkeeping(poolSize int) error {
	bk, err := NewKVLoadBookkeeper(poolSize)
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.kvLoadBookkeeper = bk
	s.mu.Unlock()
	return nil
}

func (s *NativeScheduler) KVLoadAggregates() (KVLoadAggregates, bool) {
	s.mu.Lock()
	bk := s.kvLoadBookkeeper
	s.mu.Unlock()
	if bk == nil {
		return KVLoadAggregates{}, false
	}
	return bk.Aggregates(), true
}

func (s *NativeScheduler) SetTransferAdmission(executionSlots, transferSlots int) error {
	ta, err := NewTransferAdmission(executionSlots, transferSlots)
	if err != nil {
		return err
	}
	s.mu.Lock()
	if current := s.transferAdmission; current != nil {
		current.mu.Lock()
		current.execCap, current.transferCap = executionSlots, transferSlots
		current.mu.Unlock()
	} else {
		s.transferAdmission = ta
	}
	s.mu.Unlock()
	return nil
}

func (s *NativeScheduler) TransferAdmissionStats() (TransferAdmissionStats, bool) {
	s.mu.Lock()
	ta := s.transferAdmission
	s.mu.Unlock()
	if ta == nil {
		return TransferAdmissionStats{}, false
	}
	return ta.Stats(), true
}

func (s *NativeScheduler) releaseLaneBookkeeping(ln *schedLane) {
	if ln == nil {
		return
	}
	if bookkeeper := ln.kvLoadOwner; bookkeeper != nil {
		_ = bookkeeper.FinishLoad(ln.kvLoadReqID)
		_ = bookkeeper.ReleaseLoad(ln.kvLoadReqID)
		ln.kvLoadOwner = nil
		ln.kvLoadReqID = ""
	}
	if ln.transferSlot {
		s.transferAdmission.ReleaseTransfer()
		ln.transferSlot = false
	}
	if ln.transferExecSlot {
		s.transferAdmission.ReleaseExecution()
		ln.transferExecSlot = false
	}
}

// prefetchAfterWarmup reports whether model prefetch applies: only when
// offload was explicitly requested and compile warmup has finished. Warmup
// itself is unchanged; it only supplies warmedUp.
func (s *NativeScheduler) prefetchAfterWarmup(warmedUp bool) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.explicitOffload && warmedUp
}

// NativeSchedulerMetrics is the counter snapshot the gateway serves on its
// existing metrics endpoint (SGLang scheduler /metrics exposure, #43942). It
// adds no HTTP server; the gateway renders these three numbers.
type NativeSchedulerMetrics struct {
	Waiting    int // lanes admitted but not yet running
	Running    int // lanes in the running set
	QueueDepth int // waiting plus preempted lanes
}

// MetricsSnapshot returns the current queue and run counts under one lock so
// the three numbers are mutually consistent and a scrape never blocks decode
// longer than that critical section.
func (s *NativeScheduler) MetricsSnapshot() NativeSchedulerMetrics {
	s.mu.Lock()
	defer s.mu.Unlock()
	return NativeSchedulerMetrics{
		Waiting:    len(s.waiting),
		Running:    len(s.lanes),
		QueueDepth: len(s.waiting) + len(s.preempted),
	}
}

func (s *NativeScheduler) stepLatencySnapshot() LatencyHistogramSnapshot {
	if s == nil || s.stepLatencyHist == nil {
		return LatencyHistogramSnapshot{}
	}
	return s.stepLatencyHist.Collect()
}

func (s *NativeScheduler) inferStatsSnapshot() []ModelInferStatsSnapshot {
	if s == nil || s.inferStats == nil {
		return nil
	}
	return s.inferStats.Snapshot()
}

// nativePrefixKey is a prefix-cache key that carries the LoRA adapter
// generation it was built under (llama.cpp per-entry LoRA settings tracking,
// PR #3324), so identical prompt bytes under different adapters never hit.
type nativePrefixKey struct {
	AdapterGen uint64
	Prompt     string
}

func nativePrefixCacheKey(adapterGen uint64, prompt []int) nativePrefixKey {
	var b strings.Builder
	for i, tok := range prompt {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(tok))
	}
	return nativePrefixKey{AdapterGen: adapterGen, Prompt: b.String()}
}

// DPPhase represents the collective execution phase agreed upon across all
// data-parallel ranks so no rank's local queue choice desynchronizes the group.
type DPPhase uint8

const (
	DPPhaseIdle DPPhase = iota
	DPPhasePrefill
	DPPhaseDecode
)

func (p DPPhase) String() string {
	switch p {
	case DPPhasePrefill:
		return "prefill"
	case DPPhaseDecode:
		return "decode"
	default:
		return "idle"
	}
}

// DPRankVote is one data-parallel rank's local queue state submitted to the
// collective phase vote.
type DPRankVote struct {
	Rank              int
	HasWaitingPrefill bool
	HasRunningDecode  bool
	WaitingTokens     int
	RunningTokens     int
}

// VoteDPPhase selects a single coherent phase across all DP ranks: if any rank
// has waiting prefill work, the collective steps prefill together; otherwise if
// any rank has running decode work, the collective steps decode; otherwise idle.
func VoteDPPhase(votes []DPRankVote) DPPhase {
	hasDecode := false
	for _, v := range votes {
		if v.HasWaitingPrefill {
			return DPPhasePrefill
		}
		if v.HasRunningDecode {
			hasDecode = true
		}
	}
	if hasDecode {
		return DPPhaseDecode
	}
	return DPPhaseIdle
}

// ErrDPImpossibleAllocation is returned when a request's block or state slot
// requirement exceeds the rank's total capacity and can never fit.
var ErrDPImpossibleAllocation = errors.New("modelengine: request exceeds total block or state capacity")

// ImageSpan marks a half-open token range [Start, End) belonging to one
// multimodal image input that must never be split across prefill chunks.
type ImageSpan struct {
	Start int
	End   int
}

// DPAdmissionRequest describes a prompt admission candidate together with both
// block and per-sequence state slot capacity so admission is decided atomically.
type DPAdmissionRequest struct {
	RequestID           string
	PromptTokens        int
	PrefetchedTokens    int
	PartiallyPrefetched bool
	TokenBudget         int
	MaxChunkTokens      int
	ImageSpans          []ImageSpan
	NeededBlocks        int
	FreeBlocks          int
	MaxBlocks           int
	NeededStateSlots    int
	FreeStateSlots      int
	MaxStateSlots       int
}

// DPAdmissionDecision records the atomic block+state admission verdict and the
// image-span-aligned token chunk to schedule.
type DPAdmissionDecision struct {
	Admitted         bool
	Defer            bool
	ChunkStart       int
	ChunkEnd         int
	AdmitTokens      int
	ReservedBlocks   int
	ReservedStates   int
	AdjustedForImage bool
	HeadPriority     bool
}

// PlanCoherentPromptAdmission checks block and state capacity as one atomic
// admission decision, rejects impossible allocations, adjusts chunk boundaries
// so no ImageSpan is split, and marks partially prefetched requests for head
// continuation priority.
func PlanCoherentPromptAdmission(req DPAdmissionRequest) (DPAdmissionDecision, error) {
	if req.PromptTokens < 0 || req.PrefetchedTokens < 0 || req.PrefetchedTokens > req.PromptTokens {
		return DPAdmissionDecision{}, fmt.Errorf("modelengine: invalid prompt/prefetched bounds (%d/%d)", req.PrefetchedTokens, req.PromptTokens)
	}
	if req.NeededBlocks > req.MaxBlocks || req.NeededStateSlots > req.MaxStateSlots {
		return DPAdmissionDecision{}, ErrDPImpossibleAllocation
	}
	if req.NeededBlocks > req.FreeBlocks || req.NeededStateSlots > req.FreeStateSlots {
		return DPAdmissionDecision{
			Admitted:     false,
			Defer:        true,
			HeadPriority: req.PartiallyPrefetched,
		}, nil
	}

	start := req.PrefetchedTokens
	remaining := req.PromptTokens - start
	if remaining == 0 {
		return DPAdmissionDecision{
			Admitted:       true,
			ChunkStart:     start,
			ChunkEnd:       start,
			AdmitTokens:    0,
			ReservedBlocks: req.NeededBlocks,
			ReservedStates: req.NeededStateSlots,
			HeadPriority:   req.PartiallyPrefetched,
		}, nil
	}

	budget := req.TokenBudget
	if budget <= 0 || budget > remaining {
		budget = remaining
	}
	maxChunk := req.MaxChunkTokens
	if maxChunk <= 0 {
		maxChunk = remaining
	}
	if budget > maxChunk {
		budget = maxChunk
	}

	end := start + budget
	adjusted := false
	for _, span := range req.ImageSpans {
		if span.End <= span.Start {
			continue
		}
		if span.Start < end && end < span.End {
			if span.Start > start {
				end = span.Start
				adjusted = true
			} else if span.End <= start+maxChunk {
				end = span.End
				adjusted = true
			} else {
				return DPAdmissionDecision{}, ErrDPImpossibleAllocation
			}
		}
	}
	if end <= start {
		return DPAdmissionDecision{}, ErrDPImpossibleAllocation
	}

	return DPAdmissionDecision{
		Admitted:         true,
		ChunkStart:       start,
		ChunkEnd:         end,
		AdmitTokens:      end - start,
		ReservedBlocks:   req.NeededBlocks,
		ReservedStates:   req.NeededStateSlots,
		AdjustedForImage: adjusted,
		HeadPriority:     req.PartiallyPrefetched,
	}, nil
}

// SortDPWaitingQueue orders waiting admission requests so partially prefetched
// requests stay at the head for continuation while preserving relative order.
func SortDPWaitingQueue(reqs []DPAdmissionRequest) []DPAdmissionRequest {
	out := slices.Clone(reqs)
	slices.SortStableFunc(out, func(a, b DPAdmissionRequest) int {
		if a.PartiallyPrefetched == b.PartiallyPrefetched {
			return 0
		}
		if a.PartiallyPrefetched {
			return -1
		}
		return 1
	})
	return out
}

// ContextTier defines a prefill worker pool's context-length bucket and
// remaining compute quota.
type ContextTier struct {
	Name         string
	MaxTokens    int
	ComputeQuota int64
}

// PrefillWorkerLoad describes one prefill worker's tier assignment and load.
type PrefillWorkerLoad struct {
	WorkerID      string
	Tier          ContextTier
	QueuedTokens  int64
	ActivePrefill int
}

// SelectPrefillWorker picks the least-loaded prefill worker whose context-length
// tier fits promptTokens and whose remaining compute quota covers the request.
func SelectPrefillWorker(workers []PrefillWorkerLoad, promptTokens int, computeCost int64) (PrefillWorkerLoad, bool) {
	var best PrefillWorkerLoad
	found := false
	for _, w := range workers {
		if promptTokens > w.Tier.MaxTokens {
			continue
		}
		if w.QueuedTokens+computeCost > w.Tier.ComputeQuota {
			continue
		}
		if !found || w.Tier.MaxTokens < best.Tier.MaxTokens ||
			(w.Tier.MaxTokens == best.Tier.MaxTokens && (w.QueuedTokens < best.QueuedTokens ||
				(w.QueuedTokens == best.QueuedTokens && w.ActivePrefill < best.ActivePrefill))) {
			best = w
			found = true
		}
	}
	return best, found
}

// DecodeWorkerLoad describes one decode worker's active request count and total
// resident KV token length for joint P/D load balancing.
type DecodeWorkerLoad struct {
	WorkerID       string
	ActiveRequests int
	MaxRequests    int
	TotalKVTokens  int64
	MaxKVTokens    int64
}

// SelectDecodeWorker balances both active request count and total KV length,
// selecting the worker with capacity that minimizes normalized combined load.
func SelectDecodeWorker(workers []DecodeWorkerLoad, requestKVTokens int64) (DecodeWorkerLoad, bool) {
	var best DecodeWorkerLoad
	bestScore := 0.0
	found := false
	for _, w := range workers {
		if w.MaxRequests <= 0 || w.MaxKVTokens <= 0 {
			continue
		}
		if w.ActiveRequests+1 > w.MaxRequests || w.TotalKVTokens+requestKVTokens > w.MaxKVTokens {
			continue
		}
		reqFrac := float64(w.ActiveRequests) / float64(w.MaxRequests)
		kvFrac := float64(w.TotalKVTokens) / float64(w.MaxKVTokens)
		score := reqFrac + kvFrac
		if !found || score < bestScore {
			best = w
			bestScore = score
			found = true
		}
	}
	return best, found
}
