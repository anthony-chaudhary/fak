package agent

// inkernel_planner.go ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the in-kernel chat Planner. When fak serve boots with a
// preloaded GGUF model (modelengine.Preload / PreloadQ4K) and a tokenizer, and no
// upstream --base-url, this planner drives BOTH /v1/chat/completions and
// /v1/messages (they share s.planner.Complete) from the model fused into the
// kernel ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â real ChatML chat through internal/tokenizer, not the byte-tokenized
// dispatch demo in modelengine.Complete.
//
// The decode recipe is the proven cmd/fakchat hybrid path: render ChatML ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ Encode
// ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ Session.Prefill ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ argmax/temperature sample ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ Session.Step ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ Decode, stopping
// on <|im_end|>/<|endoftext|>. fakchat's end-to-end coherent chat (Qwen2.5-1.5B/7B,
// FAK-NATIVE-CHAT-RESULTS.md) is the witness that this recipe produces real text;
// this file factors it into a Planner so the gateway can serve it on both wires.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"log"
	"math/rand"
	randv2 "math/rand/v2"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

// InKernelPlanner is an agent.Planner backed by the in-kernel model. One Complete
// call renders the transcript as ChatML, runs a real Prefill + decode over the
// kernel-owned session cache, and returns the assistant's text. It does not itself
// emit structured tool calls ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the gateway's adjudication layer still runs on
// whatever the caller proposed.
type InKernelPlanner struct {
	dflash2                *DFlash2Target
	dflash2Tree            *dflash2TreeStream
	artifacts              any
	m                      *model.Model
	tok                    *tokenizer.Tokenizer
	promptEncodeMemo       tokenizer.EncodeMemo
	modelID                string
	q4k                    bool            // resident-Q4_K load: decode runs Session.Q4K (SDOT int8 GEMV)
	quant                  bool            // Q8_0 decode/prefill path (the served default); tests flip it to exercise the proven f32 reuse path
	backend                compute.Backend // non-nil ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ decode runs through the device HAL (e.g. CUDA) instead of the CPU session
	metal                  bool            // Apple-Silicon metalgemm GPU forward on the CPU session (s.Metal); engaged ONLY when backend==nil (the CPU-session seam). No-op on non-Metal builds.
	cpuOffloadExperts      bool            // with a backend, keep MoE experts host-resident while dense/attention use the device
	requireDeviceExecution bool
	deviceOnlyBypass       string
	deviceOnlyBypassHolder atomic.Pointer[model.Session]
	// kvPrecision is the realized storage tier installed on every session this planner
	// builds (model.KVPrecisionFP32 default; Q8_0 for the dense mixed layout). Fixed at
	// construction from InKernelPlannerConfig.KVPrecision.
	kvPrecision model.KVPrecision
	// kvPrecisionFallback records why a requested 16-bit device tier fell back to f32
	// at construction ("" when the request was realized as asked).
	kvPrecisionFallback string
	// kvPrecisionErr is ValidateKVPrecision's construction-time verdict for the
	// resolved tier; non-nil refuses every request with a typed *KVPrecisionUnrealizedError.
	kvPrecisionErr error
	// reasoningParser is the named reasoning-parser selector resolved once from
	// FAK_INKERNEL_REASONING_PARSER (reasoning.go). It is the registry's live
	// consumer: the post-decode split runs through this function value instead of
	// calling splitReasoning directly, so the name an operator selects is the
	// segmentation actually applied. Unset resolves to splitReasoning, byte-for-byte
	// the historical behavior.
	reasoningParserOnce    sync.Once
	reasoningParser        ReasoningParser
	reasoningParserQwenTag bool
	// reasoningParserErr is the resolution verdict for an unknown selector; non-nil
	// refuses every request with a typed *UnknownReasoningParserError.
	reasoningParserErr error
	// expertSpill is the resolved graded expert placement (`--n-cpu-moe`, #5612) this planner
	// installs on every session it builds: how many MoE layers spill to host and how many device
	// bytes the routed-expert ring may hold. nil ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the default and every planner that was never
	// given a grade ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â leaves placement exactly as cpuOffloadExperts alone decided it. Resolved once
	// by SetExpertSpill (inkernel_expert_spill.go), never per request.
	expertSpill *model.ExpertSpillPlacement
	// contextTokens is the runtime ceiling; zero delegates to MaxPositionEmbeddings.
	contextTokens int
	maxNew        int
	temp          float64
	seed          int64
	// seedExplicit records an operator-set FAK_INKERNEL_SEED. Seedless sampled
	// requests then take successive streams derived from seed, so a fresh planner
	// replays a run; otherwise each one draws fresh entropy.
	seedExplicit bool
	seedRequests atomic.Uint64
	// decodeTraceNow is an injectable monotonic clock used only by explicitly
	// traced requests. nil selects time.Now; the default path never reads it.
	decodeTraceNow func() time.Time
	// qwenQ4KPrefillChunkTokens and its typed parse error are resolved once at
	// construction. The error is request-gated to the exact resident hybrid path,
	// so an unrelated model remains byte-for-byte on its historical forward.
	qwenQ4KPrefillChunkTokens int
	// qwenQ4KPrefillChunkExplicit records that the operator enabled the existing
	// chunk-size experiment. Only that setting is capped to the device's widest
	// single-allocation token panel; the unset default remains historical.
	qwenQ4KPrefillChunkExplicit  bool
	qwenQ4KPrefillChunkConfigErr *model.InKernelQwenQ4KPrefillChunkConfigError
	qwen35MetalGDNSequence       bool
	q4kGateUpOutputSlab          bool
	denseGPULayers               int
	qwen35MetalGDNExecuted       atomic.Bool
	// weightResidency memoizes the resident-weight byte split for /healthz (fak#13567).
	weightResidency      inKernelWeightResidencyCache
	compactHistoryBudget int
	elideStaleReads      bool
	deferColdTools       bool
	restoreStash         func(trace, id, excerpt string, body []byte)

	// prefillQ4KGEMM is the last request's observed Q4_K prefill GEMM route
	// (model.Session.Q4KPrefillGEMMObservation), reported as gemm= on the
	// inkernel_chat summary line (#13694). It holds a string; empty means unobserved.
	prefillQ4KGEMM atomic.Value

	// hostStages is the current turn's host-stage window, reported as host= on
	// a device-backed inkernel_chat summary line.
	hostStages inKernelHostStageWindow

	// tree is the process-scoped RadixAttention prefix cache (internal/radixkv): the
	// multi-thousand-token static system+tool-schema prefix is prefilled once and the
	// next turn REUSES its KV, prefilling only the divergent suffix ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the candidate-#13
	// win, bit-identical to a full recompute (proven in internal/model's KV-prefix-reuse
	// rung). nil disables reuse (every turn full-prefills, the pre-#13 behavior); the
	// device-HAL path (backend != nil) never reuses (the reuse clone is a CPU session).
	// mu guards every tree access ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the gateway can drive Complete concurrently, and the
	// tree is shared mutable state (radixkv itself is deliberately lock-free).
	//
	// MEMORY NOTE: radixkv stores the FULL-prefix KV per node, so a long single growing
	// conversation accumulates nested KV clones (see radixkv's Tokens-vs-PrefixTokens
	// note). InKernelPlannerConfig.RadixBudgetTokens sets the edge-token budget
	// (negative = unbounded, the historical default ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the maximal-reuse regime the
	// witnesses measure; zero derives one context window), and
	// FAK_NATIVE_KV_VICTIM_RULE=cost-aware selects the KVBM victim rule for budget pressure.
	// Operators serving long sessions should set a budget; bounding the deep-chain
	// footprint is tracked.
	mu         sync.Mutex
	tree       *radixkv.Tree
	scopedTree *radixkv.ScopedTree
	// radixHostL2 is the host-DRAM L2 KV reserve resolved for tree at construction.
	radixHostL2 InKernelRadixHostL2
	// radixLocalSSD is the local-SSD KV overflow budget resolved for tree at construction;
	// zero when the tier is off (CPU-only planner, unknown disk capacity, or operator 0).
	radixLocalSSD InKernelRadixLocalSSD
	// pagedPrefix is the device planner's paged prefix page ledger
	// (inkernel_paged_prefix.go); nil on a CPU planner or with FAK_INKERNEL_PAGED_PREFIX=off.
	pagedPrefix *inKernelPagedPrefixLedger
	// prefixFlights bridges the cold lookup-to-admission gap for concurrent
	// plain-CPU requests. Its zero value is ready for constructor and bare-test
	// planners alike; persistent ownership remains in tree/scopedTree.
	prefixFlights radixkv.PrefixFlightGroup

	// radixAttrMu guards the opt-in cold-prefill-tax attribution ledger
	// (inkernel_radix_attribution.go). It is its own mutex, never shared with mu:
	// the ledger is written at admission seams that already hold or release mu,
	// and folding it into mu would couple observation to the hot lock. Disarmed
	// (the default) every seam pays one bool read and nothing else.
	radixAttrMu   sync.Mutex
	radixDebug    bool
	radixDebugLog bool
	radixAttr     RadixAttribution
	// radixOffLockAdmit selects the off-lock payload-clone admission fast path on
	// the unscoped CPU seam (ticket prefill-radix-cold-prefill-tax-20261108): the
	// O(prefix-bytes) session-cache clone runs outside mu, validated by a
	// re-lookup before attach. DEFAULT ON; tests flip it to witness parity against
	// the historical fully-locked section.
	radixOffLockAdmit bool

	// devMu serializes the WHOLE device forward pass (Prefill + the decode loop) when a
	// backend or native Metal is wired. These accelerators have one shared command stream and
	// model-level buffers. The CUDA backend's Go-side cudaMu makes
	// each INDIVIDUAL op atomic ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â but NOT a whole multi-op forward. Two Complete calls driven
	// concurrently by the gateway would interleave their per-token op sequences on that shared
	// device state and stomp each other's activation/KV buffers, faulting the kernel with an
	// illegal memory access that then poisons the CUDA context for every later request until a
	// process restart (observed live on an L4: a 2-way concurrent burst took the GPU serve down
	// with thousands of sticky cuda_kernels.cu illegal-access errors). The plain CPU path is
	// already session-local per turn and guards only its shared tree with p.mu, so devMu leaves
	// it untouched.
	// This serializes concurrent device requests into safe queuing ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â correct for a single-stream
	// device ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â instead of crashing; batched multi-user device decode is the separate throughput
	// follow-up (internal/model/batch.go), not a correctness fix.
	devMu inKernelDeviceGate

	// concurrencyProfile is an OPT-IN phase-timeline recorder for the device
	// fan-out cell (issue #1589). Its zero value is nil, so a planner that never
	// opts in is byte-for-byte unaffected: the admit / forwardEnter / forwardExit
	// calls are all nil-receiver-safe. When set, it localizes the serialization
	// layer (devMu vs. concurrent-unfused) with a witnessing timeline instead of
	// a guessed mechanism.
	concurrencyProfile *concurrencyProfiler

	coalesceMu           sync.Mutex
	coalesceReady        []*inKernelCoalesceRequest
	coalesceRunning      bool
	coalesceReadyHook    func()
	coalesceBatchHook    func(int)
	coalesceSharedHook   func(panels int, macs int64)
	coalesceCohortID     atomic.Uint64
	coalesceGap          time.Duration
	coalesceMaxWait      time.Duration
	coalesceClock        cohortbatch.Clock
	coalesceNotify       chan struct{}
	coalesceGenericDense bool
	// genericDenseCohort is the model-owned continuous-batching engine selected by
	// the explicit generic-dense opt-in. nil preserves the historical planner
	// coalescer and every default-off serve byte-for-byte.
	genericDenseCohort    *model.CohortEngine
	genericDenseCohortErr error

	reqMemMu      sync.Mutex
	lastReqMemory RequestMemoryStats

	// nativePhaseMu guards nativePhaseLog, the bounded most-recent-observation-per-trace-id
	// ledger behind NativePhaseReporter (#13120). It is deliberately its OWN mutex rather than
	// sharing reqMemMu: the request-memory plan is written once per request admission, while a
	// phase observation is written at each phase boundary, so folding them would couple two
	// unrelated lock orderings on the serve hot path. The map is capped and evicts oldest-first
	// so a long-lived serve cannot grow it without bound.
	nativePhaseMu  sync.Mutex
	nativePhaseLog map[string]NativePhaseObservation
	nativePhaseSeq []string
	// moeResidencyState is the serve-scoped fold of every request's activated-expert residency
	// (R6/#5617, inkernel_moe_residency.go). It is embedded because the ring lives on a session
	// this planner builds and closes PER REQUEST, so without a planner-scoped ledger the whole
	// ladder's accounting is destroyed at each teardown and no serve surface can see it.
	moeResidencyState
	// planLedgerDiffState is the once-per-serve first-prefill planner-vs-allocation-ledger
	// diff (inkernel_plan_ledger_diff.go). Observability only.
	planLedgerDiffState

	// inKernelTurnTaxState is the per-turn cache-decision ledger (#1538, inkernel_turntax.go),
	// embedded for the same reason as moeResidencyState directly above: the decision is taken
	// inside a session this planner builds and closes PER REQUEST, so planner-scoped storage is
	// the only place it survives that teardown. Its zero value is a usable empty ledger, so
	// every constructor ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â including a bare &InKernelPlanner{ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦} ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â records from its first turn.
	inKernelTurnTaxState

	oomRetryMu sync.Mutex
	oomRetry   map[string]*inKernelOOMRetryClassStats

	pressureTrimMu sync.Mutex
	pressureTrim   map[requestPressureTrimKey]*requestPressureTrimStats

	deviceBudgetMu      sync.Mutex
	deviceReservedBytes int64

	// hostBudget is the armed host-session memory ceiling (#13267, inkernel_host_budget.go):
	// nil keeps the historical unbounded host path; SetHostMemoryBudget arms it.
	hostBudgetMu sync.Mutex
	hostBudget   *hostMemoryBudget
	// Outstanding session/beam charges survive ceiling replacement and disarming.
	hostReservedBytes int64

	// kvSpanEvict gates the model-side KV-quarantine eviction BRIDGE (internal/kvmmu)
	// on the live serve path (issue #579). When on, a tool-result QUARANTINE drives a
	// real model.KVCache.Evict of the result's K/V span over a fresh model.Session built
	// from the loaded model ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the bit-exact re-RoPE + renumber the kvmmu witnesses prove,
	// now fired by a live request instead of only a synthetic-model unit test. DEFAULT OFF
	// (FAK_INKERNEL_KVMMU=on opts in); off it is an inert no-op, so the served path is
	// byte-for-byte the pre-bridge behavior. It is independent of and additive to the
	// radixkv prefix-cache eviction above ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â that drops a reusable PREFIX node; this evicts
	// the per-session SPAN and is the model-independent KV-MMU floor.
	kvSpanEvict bool

	// batchDecode routes a request's decode through the continuous-batch
	// BatchSession.StepBatchActive machinery (as a batch of one on the resident chat serve)
	// instead of the serial Session.Step loop. It is the OPT-IN wiring seam
	// (FAK_INKERNEL_BATCH=on) that lets a future cross-request coalescer co-batch concurrent
	// chat turns onto the shared weight stream. DEFAULT OFF: unset, the decode path is the
	// byte-identical pre-seam serial loop, and even ON at B=1 StepBatchActive is exactly
	// Seqs[0].Step, so the served tokens are unchanged ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the batched glm_moe_dsa GEMM that
	// yields throughput is the separate, box-gated lever, not this flag.
	batchDecode bool
	// batchSerialPerLaneNS is the planner-level per-token decode-step floor in
	// nanoseconds: a ratcheting MIN over timed serial steps AND healthy batched
	// steps (both folded as wall/lanes), seeded by the first cohort episode's
	// calibration step and refreshed by serial probes. The cohort batched->serial
	// degradation policy (inkernel_batch_health.go) budgets batched steps'
	// per-token cost against it.
	batchSerialPerLaneNS atomic.Int64
	// batchSeedSamples counts the per-token samples folded into
	// batchSerialPerLaneNS while the calibration window (batchStepSeedSamples)
	// is open: the window folds as MAX so one warmup micro-forward or one
	// backlog-drained step cannot alone define the floor.
	batchSeedSamples atomic.Int32
	// batchSeedCalibrating records that the calibration window opened on the
	// first fold into an unknown floor; a preset floor never opens it.
	batchSeedCalibrating atomic.Bool
	// v41EngramLookAhead is an explicit serial-only construction setting.
	v41EngramLookAhead bool

	// kvPrefixEverAdmitted is the #3391 first-prefill latch: false until a reuse-enabled
	// turn has admitted its prompt into the radix tree (generateReused step 3). While
	// false, a turn's prompt tokens are booked as INELIGIBLE in the cacheobs hit-rate
	// denominator ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â nothing has been admitted, so nothing could match: the always-cold
	// first prefill the raw ratio unfairly counts against the cache. Deliberately one-way
	// and planner-scoped (matching the tree's scope): a tree later evicted back to empty
	// keeps counting prompts as eligible, and on the multi-tenant scoped tree a tenant's
	// own cold first prefill after another tenant warmed the latch counts as eligible too
	// ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â both over-count the denominator, which can only UNDER-state the filtered ratio,
	// never inflate it (the same honest-conservative direction as cacheobs's clamps).
	kvPrefixEverAdmitted atomic.Bool

	speculativeEngine *model.SpeculativeEngine
	specDraftDepth    int
	vulkanMTP         bool
	// specSessionCloseHook, when non-nil, observes the live reused-speculative
	// target session immediately before it is closed at the end of
	// generateReusedSpeculative. It exists so package tests can witness the
	// resident KV state after a round terminates early (the boundary-state
	// parity regression for #12422 defect 3) without exporting the per-request
	// session. nil on the served path is a literal no-op.
	specSessionCloseHook func(*model.Session)
	// vulkanMTPDraftFactory is request-scoped: each invocation binds one draft
	// cache to the live target session used by that request. Tests in this
	// package replace it to witness lifecycle behavior without Vulkan hardware.
	vulkanMTPDraftFactory func(*model.Session, int) (model.ProposalGenerator, func(), error)

	metalMTPMu          sync.Mutex
	metalMTPCoordinator *model.MetalMTPCoordinator
	// mtpExplicitOverride records that a coordinator was installed through the
	// pre-existing explicit API (SetMetalMTPCoordinator), which remains an
	// operator escape hatch. A coordinator installed by EnableMetalMTP without a
	// canary manager is NOT an override and stays fail-closed.
	mtpExplicitOverride bool
	mtpCanaryMu         sync.RWMutex
	mtpCanaryManager    *model.Qwen38MTPCanaryManager
	mtpCanaryRequest    model.Qwen38CanaryRequest
	mtpKillSwitch       *model.Qwen38MTPKillSwitch
	mtpCanaryResult     model.Qwen38CanaryDecision

	// warmState is the planner-owned startup KV-cache warm lifecycle (CW-27, the
	// InKernelWarmState type below). It owns the bounded single-profile coalescing slot,
	// the in-flight warm cancellation, and the idempotent release of the abstract
	// residency claim handed over by the later warm API. Its zero value is a usable
	// idle state, so every constructor ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â including a bare &InKernelPlanner{} ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â can
	// begin a startup warm with no initialization step to forget.
	warmState InKernelWarmState

	// cachePopulate marks the CW-03 (#13351) cache-POPULATE execution purpose for the
	// duration of one prime: generateReusedContextWithBias reads it once and returns at
	// the step-3b seam, after full-state admission and before any decode. It is set and
	// cleared by primeCacheStateOnce, so an ordinary demand turn never observes it true.
	cachePopulate bool

	// Cache-populate purpose observation taps (nil on the served path: a literal
	// no-op). They are bound onto the decodeLane a prime would have to construct, and
	// fired at the exact sample and token-emit seams, so a regression that let a prime
	// reach decode would trip them. They observe only; they never change output.
	cachePrimeSamplerHook func()
	cachePrimeEmitHook    func()

	// warmInputs carries the stable inputs a WarmPrefixSpec was derived from (CW-04,
	// #13344), so WarmPrefix can re-encode the descriptor's exact stable token boundary
	// without re-reading prompt text. It is set at the startup seam via
	// SetWarmPrefixInputs, where descriptor + inputs are both in hand; a planner with no
	// carrier refuses a warm closed rather than guessing the boundary. Guarded by mu
	// alongside every other planner-owned warm field.
	warmInputs *warmInputsCarrier
	// warmDisk fixes the local restart-cache policy and loaded artifact identity.
	// Empty config selects the bounded per-user default; an empty model digest
	// declines persistence because a filename is not a model-byte identity.
	deepSeekV41ChatProfile string              // immutable construction-time prompt contract
	nativeChatTemplate     *NativeChatTemplate // immutable, explicit text renderer
	warmDiskConfig         WarmDiskConfig
	warmDiskModelIdentity  string
	warmDiskCapture        bool
	warmDiskCaptureBudget  int64
	warmDiskCaptured       *model.PrefixSnapshot
	warmDiskCapturedTokens []int
	warmDiskCapturedLogits []float32
	warmDiskCapturedScope  radixkv.CacheIdentity

	// auxWarm / auxWarmSet carry the OPTIONAL auxiliary-cache warming config (CW-12,
	// #13340): the recorded expert profile, the V4.1 Engram prefix and the startup
	// reserve. They are inert until SetAuxWarmConfig is called, so a planner that never
	// opts in warms only KV and leaves WarmReceipt.Aux nil. Guarded by mu.
	auxWarm    AuxWarmConfig
	auxWarmSet bool
	// auxAdapter is the narrow override seam the warm orchestrator calls for optional
	// auxiliary warming; nil selects the planner's own model (the real adapter retained
	// for real requests). It exists so a witness can inject a counting fake without
	// building a checkpoint tier or an Engram stage; the served path never sets it.
	auxAdapter auxWarmAdapter

	// warmClaim carries the OPTIONAL bounded-residency startup claim config (CW-06,
	// #13341): the spare byte/token quota and the TTL. It is inert until
	// SetWarmClaimConfig is called, so a planner that never opts in warms exactly as
	// CW-04 did and leaves WarmReceipt.Claim nil. Guarded by mu.
	warmClaim    radixkv.StartupClaimConfig
	warmClaimSet bool
	// warmClaimCache is the lazily built bounded-residency boundary over p.tree. It
	// SHARES p.mu as its locker (the same ScopedTree discipline), so claim
	// acquisition/validation/release serialize with every other tree access and can
	// never race a demand path. Nil until the first claim-bearing warm. Guarded by mu.
	warmClaimCache *radixkv.StartupCache
	warmClaimNow   func() time.Time
	// warmClaimHandle is the currently bound startup claim (CW-06, #13341). It is the
	// finite residency handle the last successful warm acquired; the lifecycle's
	// BindRelease callback owns releasing it on Complete/Release. Guarded by mu.
	warmClaimHandle radixkv.StartupClaim
	// warmClaimScope / warmClaimScopeSet record the authenticated cache scope the bound
	// startup claim was acquired under (CW-16, #13336), so the first-demand handoff can
	// refuse to hand a different tenant's (or agent's) prepared prefix to a request that
	// did not ask for it. Inert until the first claim-bearing warm. Guarded by mu.
	warmClaimScope    radixkv.CacheIdentity
	warmClaimScopeSet bool

	// incrementalContext is the OPTIONAL composed set of independently refreshable
	// system-context sources (inkernel_incremental.go). nil ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the default and every
	// planner that never calls SetIncrementalContext ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â leaves the historical planner
	// byte-for-byte inert. ctxSnapshot is the durable comparison state advanced on each
	// applied update; ctxMu guards both fields so a concurrent reconcile cannot race a
	// snapshot advance.
	incrementalContext *IncrementalContext
	ctxSnapshot        ContextSnapshot
	// ctxLayerMemo is the OPTIONAL per-session Source/Registry/Snapshot layer memo
	// (inkernel_incremental.go). nil ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the default and every planner that never calls
	// SetContextLayerMemo ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â leaves RenderIncrementalContext on the historical full
	// rebuild. It is guarded by ctxMu alongside the registry fields above; its own
	// internal state is guarded by the memo's own mutex.
	ctxLayerMemo     *ContextLayerMemo
	lastContextStats ContextLayerStats
	ctxMu            sync.Mutex
}

type inKernelOOMRetryClassStats struct {
	attempts        uint64
	successes       uint64
	failures        uint64
	lastFailedBytes uint64
	lastSite        string
}

type requestPressureTrimKey struct {
	scope  string
	class  string
	reason string
}

type requestPressureTrimStats struct {
	attempts        uint64
	trimmed         uint64
	noHooks         uint64
	resolved        uint64
	lastWantBytes   uint64
	lastBudgetBytes uint64
	lastMarginBytes int64
}

// Model reports the model id (for /v1/models provenance + the planner seam).
func (p *InKernelPlanner) Model() string { return p.modelID }

// NativeDecodeTraceSupported declares that this planner owns the token-commit
// seam used by NativeDecodeTrace. It performs no model work.
func (p *InKernelPlanner) NativeDecodeTraceSupported() bool { return true }

// nativePhaseTraceID returns the request trace id the planner binds a native-phase
// observation to. It reads the gateway's request trace id from the typed context key the
// served path stamps (WithRequestTraceID), falling back to the legacy plain-string
// "trace_id" key the restore stash historically used. It is empty when the request carried
// none ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â the observation then keys the empty bucket rather than fabricating an id (#13120).
func nativePhaseTraceID(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	if id := RequestTraceID(ctx); id != "" {
		return id
	}
	if v := ctx.Value("trace_id"); v != nil {
		if s, ok := v.(string); ok {
			return s
		}
	}
	return ""
}

// ValidateSamplingSeed checks route support before a streaming response commits.
func (p *InKernelPlanner) ValidateSamplingSeed(seed *int64) error {
	if seed != nil && p.dflash2 != nil {
		return ErrSeedUnsupported
	}
	return nil
}

// nextSeedlessSampleSeed gives one seedless sampled request its own RNG stream.
// Adapted from DeepInfer's seedless sampling-seed rule (Apache-2.0,
// deepseek-ai/DeepInfer at 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01); no
// upstream source is copied.
func (p *InKernelPlanner) nextSeedlessSampleSeed() int64 {
	if !p.seedExplicit {
		return int64(randv2.Uint64())
	}
	n := p.seedRequests.Add(1) - 1
	return int64(model.SplitMix64(uint64(p.seed) + n*model.SplitMixConstant))
}

// requestSampleSeed seeds one decode's planner RNG. A greedy or request-keyed
// decode never draws from it, so only a seedless sampled decode consumes a stream.
func (p *InKernelPlanner) requestSampleSeed(ctx context.Context, temp float64) int64 {
	if seed, ok := nativeSeedlessSampleSeedFromContext(ctx); ok {
		return seed
	}
	if _, keyed := nativeTargetSampleSeedFromContext(ctx); keyed || temp <= 0 {
		return p.seed
	}
	return p.nextSeedlessSampleSeed()
}

// genericDenseCohortSampler lifts the ordinary served sampling controls into one
// request-local CohortEngine callback. A completely unmodified greedy request
// returns nil so the model engine's mixed greedy/sampled contract remains real,
// rather than labelling every row sampled while merely calling argmax.
func (p *InKernelPlanner) genericDenseCohortSampler(ctx context.Context, promptTokens int, temp, topP float64, topK int, logitBias model.LogitBias, freqPenalty, presPenalty float64) func([]float32) (int, error) {
	minP := nativeMinPFromContext(ctx)
	if temp <= 0 && topP == 0 && topK <= 0 && minP == 0 && len(logitBias) == 0 && freqPenalty == 0 && presPenalty == 0 {
		return nil
	}
	rng := rand.New(rand.NewSource(p.requestSampleSeed(ctx, temp)))
	targetSampleKey, targetSampleKeyed := nativeTargetSampleSeedFromContext(ctx)
	var counts []int32
	var sampling samplerWorkspace
	generated := 0
	return func(logits []float32) (int, error) {
		if counts == nil && (freqPenalty != 0 || presPenalty != 0) {
			counts = make([]int32, len(logits))
		}
		var next int
		if targetSampleKeyed && temp > 0 {
			coin := model.KeyedUniform64(targetSampleKey, model.DomainTargetSample, promptTokens+generated)
			next = sampleLogitsWithPenaltyCoreWS(logits, temp, topP, topK, minP, logitBias, freqPenalty, presPenalty, counts, nil, coin, true, &sampling)
		} else {
			next = sampleLogitsWithPenaltyCoreWS(logits, temp, topP, topK, minP, logitBias, freqPenalty, presPenalty, counts, rng, 0, false, &sampling)
		}
		if sampling.nonFinite {
			return 0, ErrNonFiniteLogits
		}
		if counts != nil && next >= 0 && next < len(counts) {
			counts[next]++
		}
		generated++
		return next, nil
	}
}

// validateNativeSamplingParams refuses sampling fields the native decode lanes
// cannot honor, before any model work or stream commit.
func validateNativeSamplingParams(sp SampleParams) error {
	if sp.MinP != nil && !(*sp.MinP >= 0 && *sp.MinP <= 1) {
		return ErrNativeMinPUnsupported
	}
	return nil
}

// validateV41EngramLookAhead refuses incompatible explicit configuration before
// any forward or output. It never disables an existing batch/speculative route.
func (p *InKernelPlanner) validateV41EngramLookAhead() error {
	if !p.v41EngramLookAhead {
		return nil
	}
	if p.m == nil || !p.m.Cfg.IsDeepSeekV41() || !p.m.V41EngramAttached() {
		return fmt.Errorf("%w: Engram look-ahead requires an attached V4.1 model", model.ErrV41NativeUnsupported)
	}
	if p.batchDecode {
		return fmt.Errorf("%w: Engram look-ahead requires explicit serial decode (FAK_INKERNEL_BATCH=off for serve)", model.ErrV41NativeUnsupported)
	}
	if p.dflash2 != nil || p.speculativeEngine != nil || p.vulkanMTP || p.vulkanMTPDraftFactory != nil || p.MetalMTPCoordinator() != nil || p.m.ExpertParallelRanks() > 1 || p.m.IsExpertParallelRankLocal() {
		return fmt.Errorf("%w: Engram look-ahead does not support speculative, DFlash2 or expert-parallel execution", model.ErrV41NativeUnsupported)
	}
	return nil
}

func (p *InKernelPlanner) Complete(ctx context.Context, messages []Message, tools []ToolDef, opts ...SampleOpt) (comp *Completion, err error) {
	if p != nil && p.genericDenseCohortErr != nil {
		return nil, p.genericDenseCohortErr
	}
	if err := p.validateV41EngramLookAhead(); err != nil {
		return nil, err
	}
	if err := p.validateReasoningParser(); err != nil {
		return nil, err
	}
	offered := offeredToolsFor(ctx, tools)
	defer func() { err = p.executionDeadlineError(ctx, err) }()
	sp := applySampleOpts(opts...)
	return p.completeResolvedNative(ctx, messages, tools, sp, offered, &ctx, &err, opts...)
}

// completeResolvedNative consumes the ordinary invocation's resolved controls.
// It does not detach inputs, prepare another replica or grant cache credit.
// Publish the final context and named error on every unwind before Complete's
// existing deadline defer runs. That defer observes both mutable variables;
// normal-return assignments alone would lose their state on panic or Goexit.
func resolveInKernelTemperature(plannerTemp float64, sp SampleParams) float64 {
	if sp.Temperature != nil {
		return *sp.Temperature
	}
	if plannerTemp == 0 && sp.InheritUpstreamTemperature {
		return defaultInheritedTemperature
	}
	return plannerTemp
}

func (p *InKernelPlanner) completeResolvedNative(ctx context.Context, messages []Message, tools []ToolDef, sp SampleParams, offered OfferedTools, callerCtx *context.Context, callerErr *error, opts ...SampleOpt) (comp *Completion, err error) {
	defer func() { *callerCtx, *callerErr = ctx, err }()

	if sp.NativeBeamSearch != nil {
		return p.completeNativeBeamSearch(ctx, messages, tools, sp, opts...)
	}
	ctx, structured, err := p.resolveNativeConstraints(ctx, sp, tools)
	if err != nil {
		return nil, err
	}
	return recoverDeviceCall(func() (comp *Completion, err error) {
		defer enginestep.Default.RequestStart()()
		releaseDFlash2Domain, domainErr := p.acquireDFlash2Domain(ctx)
		if domainErr != nil {
			return nil, domainErr
		}
		defer releaseDFlash2Domain()
		if err := p.validateNativeRuntimePreconditions(sp); err != nil {
			return nil, err
		}
		if observer := sp.DecodeTokenObserver; observer != nil {
			delivered := &atomic.Bool{}
			ctx = context.WithValue(ctx, inKernelObserverDeliveryContextKey{}, delivered)
			sp.DecodeTokenObserver = func(piece, raw string) {
				delivered.Store(true)
				observer(piece, raw)
			}
		}
		var requestStarted time.Time
		if sp.NativeInferenceReceipt {
			if _, _, err := p.nativeSelectionIdentity(); err != nil {
				return nil, &model.NativeInferenceReceiptUnsupportedError{Reason: err.Error()}
			}
			requestStarted = time.Now()
		}
		sampling, err := p.resolveNativeSamplingConfig(sp)
		if err != nil {
			return nil, err
		}
		if sp.Seed == nil && sampling.temp > 0 {
			ctx = withNativeSeedlessSampleSeed(ctx, p.nextSeedlessSampleSeed())
		}
		prepared, err := p.preparePrompt(ctx, messages, tools, sp, opts...)
		if err != nil {
			return nil, err
		}
		if prepared.multimodal != nil && sp.NativeInferenceReceipt {
			return nil, &model.NativeInferenceReceiptUnsupportedError{Reason: "multimodal prompt contains embedding rows rather than token ids"}
		}
		messages, tools = prepared.messages, prepared.tools
		chat, ids, maxNew := prepared.rendered, prepared.ids, prepared.maxNew
		ctx, err = p.withNativeVisionPrefill(ctx, prepared)
		if err != nil {
			return nil, err
		}
		ctx = withInKernelSharedPrefixBoundary(ctx, prepared.sharedBoundary)
		promptTokens := prepared.promptTokens()
		requestedMaxNew := maxNew
		if maxNew, err = p.clampMaxNewForContext(promptTokens, maxNew); err != nil {
			return nil, err
		}
		stops := StopIDs(p.tok, p.m.Cfg)
		if p.dflash2 != nil {
			stops = dflash2StopIDs(p.tok, p.m.Cfg)
		}
		ctx, thinking, startInSpan, err := p.armNativeThinking(ctx, sp, messages, chat, maxNew, requestedMaxNew, stops, &structured)
		if err != nil {
			return nil, err
		}
		em := newNativeTokenEmitter(p.tok, sp, structured)
		complete := false
		coalesced := prepared.multimodal == nil && p.dflash2 == nil && (p.coalescesQwenDecode() || p.genericDenseCohort == nil && p.coalescesGenericDenseDecode())
		coalesceKind := inKernelCoalesceQwen
		if !coalesced && p.batchDecode && p.backend != nil && p.m.Cfg.IsDeepSeekV41() &&
			p.speculativeEngine == nil && !p.vulkanMTP && p.vulkanMTPDraftFactory == nil && p.MetalMTPCoordinator() == nil {
			eligibility, admissionErr := p.m.AcquireV41BatchEligibility(ctx, p.backend, 4)
			if admissionErr != nil {
				return nil, admissionErr
			}
			defer func() { eligibility.FinishCompleted(&err, complete) }()
			if eligibility.Eligible() {
				coalesced, coalesceKind = true, inKernelCoalesceV41
			}
		}

		comp, err = p.runAndBuildNativeCompletion(
			ctx, sp, prepared, messages, tools, offered, ids, maxNew, promptTokens,
			sampling, stops, structured, thinking, startInSpan, em,
			coalesced, coalesceKind, requestStarted,
		)
		complete = true
		return comp, err
	})
}

type nativeSamplingConfig struct {
	temp        float64
	topP        float64
	topK        int
	logitBias   model.LogitBias
	freqPenalty float64
	presPenalty float64
}

func (p *InKernelPlanner) resolveNativeConstraints(ctx context.Context, sp SampleParams, tools []ToolDef) (context.Context, *nativeStructuredConstraint, error) {
	if err := p.ValidateSamplingSeed(sp.Seed); err != nil {
		return ctx, nil, err
	}
	if err := refuseNativeGuidedCarriers(sp.GuidedDecode); err != nil {
		return ctx, nil, err
	}
	if err := validateNativeSamplingParams(sp); err != nil {
		return ctx, nil, err
	}
	ctx = withNativeTargetSampleSeed(ctx, sp.Seed)
	ctx = withNativeMinP(ctx, sp.MinP)
	structured, err := p.newNativeRequestConstraint(sp, nil)
	if err != nil {
		return ctx, nil, err
	}
	if structured == nil {
		structured = p.newNativeForcedToolConstraint(sp, tools)
	}
	if structured != nil {
		if sp.NativeInferenceReceipt {
			return ctx, nil, fmt.Errorf("%w: %w", ErrNativeStructuredUnsupported, &model.NativeInferenceReceiptUnsupportedError{Reason: "structured output masks model logits"})
		}
		if len(tools) > 0 && !structured.forcedTool {
			return ctx, nil, fmt.Errorf("%w: structured output with tools", ErrNativeStructuredUnsupported)
		}
		if p.dflash2 != nil {
			return ctx, nil, fmt.Errorf("%w: dflash2 decode", ErrNativeStructuredUnsupported)
		}
		ctx = context.WithValue(ctx, nativeStructuredConstraintContextKey{}, structured)
	}
	return ctx, structured, nil
}

func (p *InKernelPlanner) validateNativeRuntimePreconditions(sp SampleParams) error {
	if p.kvPrecisionErr != nil {
		return p.kvPrecisionErr
	}
	if p.qwenQ4KPrefillChunkTarget() && p.qwenQ4KPrefillChunkConfigErr != nil {
		return p.qwenQ4KPrefillChunkConfigErr
	}
	if p.qwenQ4KPrefillChunkExplicit && p.qwenQ4KPrefillChunkTarget() {
		if _, capacityErr := p.deviceBoundedQwenQ4KPrefillChunkTokens(); capacityErr != nil {
			return capacityErr
		}
	}
	if sp.NativeDecodeTokenIDs && !sp.DecodeTrace {
		return fmt.Errorf("native decode token IDs require a decode trace")
	}
	return nil
}

func (p *InKernelPlanner) resolveNativeSamplingConfig(sp SampleParams) (nativeSamplingConfig, error) {
	temp := resolveInKernelTemperature(p.temp, sp)
	topP := nativeTopP(sp.TopP)
	if sp.Temperature == nil && sp.InheritUpstreamTemperature && p.temp == 0 && p.m.Cfg.IsInkling2Loop() && sp.TopP == nil {
		topP = Inkling2DefaultTopP
	}
	topK := 0
	if sp.TopK != nil {
		topK = *sp.TopK
	}
	var logitBias model.LogitBias
	if len(sp.LogitBias) > 0 {
		logitBias = model.LogitBias(sp.LogitBias)
	}
	var freqPenalty, presPenalty float64
	if sp.FrequencyPenalty != nil {
		freqPenalty = *sp.FrequencyPenalty
	}
	if sp.PresencePenalty != nil {
		presPenalty = *sp.PresencePenalty
	}
	if sp.NativeInferenceReceipt && (temp != 0 || (sp.TopP != nil && *sp.TopP != 0) || topK > 0 || (sp.MinP != nil && *sp.MinP != 0) || len(logitBias) > 0 || freqPenalty != 0 || presPenalty != 0) {
		return nativeSamplingConfig{}, &model.NativeInferenceReceiptUnsupportedError{Reason: "requires greedy sampling over unmodified logits"}
	}
	if err := p.validateDFlash2Request(sp, temp, freqPenalty, presPenalty); err != nil {
		return nativeSamplingConfig{}, err
	}
	return nativeSamplingConfig{
		temp:        temp,
		topP:        topP,
		topK:        topK,
		logitBias:   logitBias,
		freqPenalty: freqPenalty,
		presPenalty: presPenalty,
	}, nil
}

func (p *InKernelPlanner) armNativeThinking(
	ctx context.Context,
	sp SampleParams,
	messages []Message,
	chat string,
	maxNew, requestedMaxNew int,
	stops map[int]bool,
	structured **nativeStructuredConstraint,
) (context.Context, *nativeThinkingConstraint, bool, error) {
	var turnContext []TurnAssessment
	if ta, ok := AssessTranscriptTurn(messages); ok {
		turnContext = append(turnContext, ta)
	}
	effectiveBudget := ResolveEffortBudget(sp.ReasoningEffort, sp.ThinkingBudget, turnContext...)
	if maxNew < requestedMaxNew {
		effectiveBudget = clampThinkingBudgetToOutput(effectiveBudget, maxNew)
	}
	(*structured).capGrammarBudgetCeiling(maxNew)
	startInSpan := strings.HasSuffix(chat, qwenThinkAssistantSeed)
	if *structured != nil && (effectiveBudget > 0 || startInSpan) {
		if err := (*structured).armReasoning(p, startInSpan, stops); err != nil {
			if !(*structured).forcedTool {
				return ctx, nil, startInSpan, err
			}
			*structured = nil
			ctx = context.WithValue(ctx, nativeStructuredConstraintContextKey{}, *structured)
		}
	}
	if p.dflash2 != nil && effectiveBudget > 0 {
		return ctx, nil, startInSpan, errors.New("dflash2: thinking constraints are not supported")
	}
	if effectiveBudget <= 0 {
		return ctx, nil, startInSpan, nil
	}
	if sp.NativeInferenceReceipt {
		return ctx, nil, startInSpan, &model.NativeInferenceReceiptUnsupportedError{Reason: "thinking budget constrains token selection"}
	}
	thinking, err := p.newNativeThinkingConstraint(effectiveBudget, startInSpan, stops)
	if err != nil {
		return ctx, nil, startInSpan, err
	}
	thinking.spanByToken = (*structured).reasoningArmed()
	ctx = context.WithValue(ctx, nativeThinkingConstraintContextKey{}, thinking)
	return ctx, thinking, startInSpan, nil
}

type nativeTokenEmitter struct {
	tok                    *tokenizer.Tokenizer
	sp                     SampleParams
	structured             *nativeStructuredConstraint
	sb                     strings.Builder
	scanner                *incrementalStopScanner
	cycle                  tokenCycleBreaker
	structuredContentStart int
}

func newNativeTokenEmitter(tok *tokenizer.Tokenizer, sp SampleParams, structured *nativeStructuredConstraint) *nativeTokenEmitter {
	maxStop := 0
	for _, s := range sp.Stop {
		if s != "" && len(s) > maxStop {
			maxStop = len(s)
		}
	}
	return &nativeTokenEmitter{
		tok:                    tok,
		sp:                     sp,
		structured:             structured,
		scanner:                newIncrementalStopScanner(maxStop, sp.Stop),
		structuredContentStart: -1,
	}
}

func (e *nativeTokenEmitter) emit(next int) bool {
	if piece, derr := e.tok.Decode([]int{next}); derr == nil {
		e.sb.WriteString(piece)
		visible := true
		if e.structured.takeReasoningClosed() {
			e.structuredContentStart, visible = e.sb.Len(), false
		} else if e.structured.reasoningActive() {
			visible = false
		}
		if e.sp.DecodeTokenObserver != nil && visible {
			e.sp.DecodeTokenObserver(piece, "")
		}
		if !visible {
			return false
		}
		if e.scanner.appendPiece(piece) {
			kept := e.sb.String()[:e.sb.Len()-e.scanner.trim]
			e.sb.Reset()
			e.sb.WriteString(kept)
			return true
		}
		if !e.sp.NativeInferenceReceipt && e.structured == nil && e.cycle.push(next) {
			return true
		}
	} else if !e.sp.NativeInferenceReceipt && e.structured == nil && e.cycle.push(next) {
		return true
	}
	return false
}

func (p *InKernelPlanner) runAndBuildNativeCompletion(
	ctx context.Context,
	sp SampleParams,
	prepared preparedPrompt,
	messages []Message,
	tools []ToolDef,
	offered OfferedTools,
	ids []int,
	maxNew, promptTokens int,
	sampling nativeSamplingConfig,
	stops map[int]bool,
	structured *nativeStructuredConstraint,
	thinking *nativeThinkingConstraint,
	startInSpan bool,
	em *nativeTokenEmitter,
	coalesced bool,
	coalesceKind inKernelCoalesceKind,
	requestStarted time.Time,
) (*Completion, error) {
	if p.requiresDeviceSerialization() && !coalesced {
		phase := p.concurrencyProfile.admit()
		deviceWait := time.Now()
		var releaseDevice func()
		var lockErr error
		ctx, releaseDevice, lockErr = p.acquireDeviceForwardTurn(ctx)
		if lockErr != nil {
			enginestep.Default.ObservePhase(enginestep.PhaseDeviceWait, time.Since(deviceWait))
			return nil, lockErr
		}
		enginestep.Default.ObservePhase(enginestep.PhaseDeviceWait, time.Since(deviceWait))
		p.concurrencyProfile.forwardEnter(phase, true)
		defer func() {
			p.concurrencyProfile.forwardExit(phase)
			releaseDevice()
		}()
		if err := p.refuseOversizeRequest(promptTokens, maxNew); err != nil {
			return nil, err
		}
		ctx = withPromptPanelHeadroom(ctx, p.promptPanelHeadroomGrantBytes(promptTokens, maxNew))
	} else if p.concurrencyProfile != nil {
		phase := p.concurrencyProfile.admit()
		p.concurrencyProfile.forwardEnter(phase, false)
		defer p.concurrencyProfile.forwardExit(phase)
	}
	if coalesced {
		releaseDeviceMemory, err := p.admitCoalescedDeviceMemory(promptTokens, maxNew)
		if err != nil {
			return nil, err
		}
		defer releaseDeviceMemory()
	}
	var releaseHostMemory func()
	var hostErr error
	ctx, releaseHostMemory, hostErr = p.admitHostMemory(ctx, promptTokens, maxNew)
	if hostErr != nil {
		return nil, hostErr
	}
	defer releaseHostMemory()

	measurement := p.newNativeInferenceMeasurement(sp, maxNew, requestStarted)
	generate := func(runCtx context.Context) (inKernelGenerateResult, error) {
		if p.genericDenseCohort != nil && measurement == nil && prepared.multimodal == nil &&
			structured == nil && thinking == nil && p.dflash2 == nil && p.speculativeEngine == nil &&
			!p.vulkanMTP && p.vulkanMTPDraftFactory == nil && p.MetalMTPCoordinator() == nil {
			sample := p.genericDenseCohortSampler(runCtx, len(ids), sampling.temp, sampling.topP, sampling.topK, sampling.logitBias, sampling.freqPenalty, sampling.presPenalty)
			generation, err := p.genericDenseCohort.Generate(runCtx, model.CohortRequest{
				Prompt:    ids,
				MaxTokens: maxNew,
				Stops:     stops,
				Sample:    sample,
			}, func(next int) bool { return !em.emit(next) })
			return inKernelGenerateResult{
				gen:       generation.Generated,
				promptTok: len(ids),
				prefillS:  generation.PrefillSeconds,
				decodeS:   generation.DecodeSeconds,
				stopped:   generation.Stopped,
			}, err
		}
		if p.dflash2 != nil {
			return p.generateDFlash2(runCtx, ids, maxNew, func(tokens []int) (dflash2StopPreview, error) {
				return previewDFlash2Stop(tokens, stops, em.scanner, p.tok.Decode)
			}, func(plan dflash2StopPreview) error {
				for _, piece := range plan.pieces {
					if err := runCtx.Err(); err != nil {
						return err
					}
					em.sb.WriteString(piece)
					if sp.DecodeTokenObserver != nil {
						sp.DecodeTokenObserver(piece, "")
					}
				}
				if plan.trim > 0 {
					text := em.sb.String()
					if plan.trim > len(text) {
						return errors.New("dflash2: invalid committed stop trim")
					}
					text = text[:len(text)-plan.trim]
					em.sb.Reset()
					em.sb.WriteString(text)
				}
				em.scanner = plan.scanner
				return runCtx.Err()
			})
		}
		return p.generateReusedWithOOMRetry(runCtx, ids, maxNew, sampling.temp, sampling.topP, sampling.topK, sampling.logitBias, sampling.freqPenalty, sampling.presPenalty, stops, em.emit, func() {
			em.sb.Reset()
			em.structuredContentStart = -1
			em.scanner.reset()
			em.cycle.reset()
			if thinking != nil {
				thinking.reset()
			}
			if structured != nil {
				structured.reset()
			}
			if measurement != nil {
				measurement.reset()
			}
		}, measurement)
	}
	var genRes inKernelGenerateResult
	var err error
	p.hostStages.begin()
	if coalesced {
		genRes, err = p.runCoalescedGenerateKind(ctx, generate, coalesceKind)
	} else {
		genRes, err = generate(ctx)
	}
	if err != nil {
		p.recordNativePhase(nativePhaseTraceID(ctx), NativePhaseTerminal, time.Now(), 0, false)
		if genRes.vulkanMTP != nil || genRes.specCost != nil {
			return &Completion{Model: p.modelID, VulkanMTP: genRes.vulkanMTP, NativeDecode: newNativeDecodeSummary(genRes)}, err
		}
		return nil, err
	}
	return p.buildNativeCompletion(ctx, sp, prepared, messages, tools, offered, structured, thinking, startInSpan, em, genRes, measurement)
}

func (p *InKernelPlanner) newNativeInferenceMeasurement(sp SampleParams, maxNew int, requestStarted time.Time) *nativeInferenceMeasurement {
	if !(sp.NativeInferenceReceipt || (sp.DecodeTrace && sp.DecodeTokenObserver == nil) || sp.NativeDecodeTokenIDs || sp.NativeDecodeTopLogprobs > 0) {
		return nil
	}
	m := &nativeInferenceMeasurement{
		startedAt:             requestStarted,
		inferenceDisabled:     !sp.NativeInferenceReceipt,
		decodeTokenIDsEnabled: sp.NativeDecodeTokenIDs,
		topLogprobsK:          sp.NativeDecodeTopLogprobs,
	}
	if sp.NativeDecodeTokenIDs {
		m.decodeTokenIDs = make([]int, 0, maxNew)
	}
	if sp.NativeInferenceReceipt {
		m.cudaImmutableWeightUploadsBefore, m.cudaImmutableWeightUploadsAvailable = cudaImmutableWeightUploadSnapshot(p.backend)
	}
	if sp.DecodeTrace {
		m.traceNow = p.decodeTraceNow
		if m.traceNow == nil {
			m.traceNow = time.Now
		}
	}
	return m
}

func (p *InKernelPlanner) buildNativeCompletion(
	ctx context.Context,
	sp SampleParams,
	prepared preparedPrompt,
	messages []Message,
	tools []ToolDef,
	offered OfferedTools,
	structured *nativeStructuredConstraint,
	thinking *nativeThinkingConstraint,
	startInSpan bool,
	em *nativeTokenEmitter,
	genRes inKernelGenerateResult,
	measurement *nativeInferenceMeasurement,
) (*Completion, error) {
	gen, promptTok, matched, prefillS, decodeS, stopped := genRes.gen, genRes.promptTok, genRes.matched, genRes.prefillS, genRes.decodeS, genRes.stopped
	observeNativeCompaction(ctx, prepared.nativeCompaction)
	finishReason := "length"
	if stopped || em.cycle.broken {
		finishReason = "stop"
	}
	if em.cycle.broken {
		log.Printf("inkernel planner: intra-turn token cycle broken (model=%s, period=%d, repeats=%d, generated=%d)", p.modelID, em.cycle.period, tokenCycleMinRepeats, gen)
	}
	computed := promptTok - matched
	prefTPS := 0.0
	if prefillS > 0 {
		prefTPS = float64(computed) / prefillS
	}
	decTPS, _ := nativeDecodeRate(gen, decodeS)
	q8kern, q8fused := model.Q8DecodeKernel()
	q8fusedMark := ""
	if q8fused {
		q8fusedMark = "+fused"
	}
	if p.dflash2 == nil {
		p.logExecutionSummary(q8kern, q8fusedMark, promptTok, genRes.cacheable, matched, computed, prefillS, prefTPS, gen, decodeS, decTPS, inKernelCohortReceiptClause(genRes.batchReceipt))
	}
	eligibleTok := p.kvPrefixEligiblePromptTokens(promptTok)
	p.noteKVPrefixAdmitted()
	tenant := ""
	if owner, scoped := prefixCacheIdentityFromContext(ctx); scoped {
		tenant = owner.Tenant
	}
	if !IsBootProbe(ctx) {
		cacheobs.Default.ObserveLabeled(cacheobs.Labels{Model: p.modelID, Tenant: tenant}, promptTok, genRes.cacheable, matched, eligibleTok)
		localHit, externalHit := matched, 0
		if genRes.sourceTier == radixkv.SnapshotTierRemoteL3 {
			localHit, externalHit = 0, matched
		}
		cacheobs.Default.ObserveBySource(cacheobs.SourceLocalHit, localHit)
		cacheobs.Default.ObserveBySource(cacheobs.SourceExternalTransfer, externalHit)
		cacheobs.Default.ObserveBySource(cacheobs.SourceLocalCompute, promptTok-matched)
	}
	compReuseEntry := cachemeta.FromProviderCache(cachemeta.ProviderCache{Provider: "fak-inkernel", ModelID: p.modelID, PromptTokens: int64(promptTok), CachedTokens: int64(matched)})
	if sp.DecodeTokenObserver != nil {
		sp.DecodeTokenObserver("", em.sb.String())
	}
	reasoning, content := splitNativeCompletionOutput(p, sp, structured, thinking, startInSpan, em.sb.String(), em.structuredContentStart)
	comp := &Completion{
		Model:         p.modelID,
		Message:       Message{Role: "assistant", Content: content, ReasoningContent: reasoning},
		FinishReason:  finishReason,
		ProviderCache: &compReuseEntry,
		Usage: Usage{
			PromptTokens:            promptTok,
			CompletionTokens:        gen,
			TotalTokens:             promptTok + gen,
			PromptTokensDetails:     &UsageTokenDetails{CachedTokens: matched},
			CompletionTokensDetails: nativeReasoningTokenDetails(p.tok, reasoning, gen),
		},
		VulkanMTP:    genRes.vulkanMTP,
		Timings:      NewTimings(promptTok, matched, gen, prefillS, decodeS),
		NativeDecode: newNativeDecodeSummary(genRes),
	}
	populateReasoningTokensUsage(comp, p.tok)
	if p.dflash2 != nil {
		comp.Timings = nil
		comp.NativeDecode = &NativeDecodeSummary{Path: NativeDecodePathSpeculative}
	}
	if structured != nil && comp.NativeDecode != nil {
		comp.NativeDecode.StructuredMask = structured.timingSummary()
	}
	if sp.NativeInferenceReceipt {
		accounting := p.nativeCacheAccountingFor(nativeCacheAccountingFacts{
			promptTokens:    promptTok,
			cacheableTokens: genRes.cacheable,
			matchedTokens:   matched,
			sourceTier:      genRes.sourceTier,
			prefillSecs:     prefillS,
			generated:       gen,
		})
		receipt := p.buildNativeInferenceReceipt(measurement, prefillS, decodeS, accounting)
		if err := validateNativeInferenceReceiptForwardCoverage(p.m.Cfg, receipt); err != nil {
			return nil, err
		}
		renderedSum := sha256.Sum256([]byte(prepared.rendered))
		receipt.PromptTokenIDs = append([]int(nil), prepared.ids...)
		receipt.TokenizerID = p.tok.Identity()
		receipt.RendererID = p.promptRendererID(sp)
		receipt.RenderedSHA256 = hex.EncodeToString(renderedSum[:])
		comp.NativeInference = receipt
	}
	if genRes.batchReceipt.CohortID != 0 {
		receipt := genRes.batchReceipt
		comp.InKernelBatch = &receipt
	}
	if sp.DecodeTrace && measurement != nil {
		events := make([]NativeDecodeTraceEvent, len(measurement.traceEvents))
		copy(events, measurement.traceEvents)
		comp.DecodeTrace = &NativeDecodeTrace{
			Schema: NativeDecodeTraceSchema,
			Engine: NativeDecodeTraceEngine,
			Events: events,
		}
	}
	if sp.NativeDecodeTokenIDs && measurement != nil {
		comp.NativeDecodeTokenIDs = &NativeDecodeTokenIDs{
			Schema:   NativeDecodeTokenIDsSchema,
			Engine:   NativeDecodeTokenIDsEngine,
			TokenIDs: append([]int(nil), measurement.decodeTokenIDs...),
		}
	}
	if sp.NativeDecodeTopLogprobs > 0 && measurement != nil {
		var decode func([]int) (string, error)
		if p.tok != nil {
			decode = p.tok.Decode
		}
		comp.NativeDecodeTopLogprobs = buildNativeDecodeTopLogprobs(measurement, decode)
	}
	if structured == nil || structured.forcedTool {
		comp = normalizeInKernelToolCalls(comp, offered, sp.ToolChoice, tools, messages)
	}
	return comp, nil
}

func splitNativeCompletionOutput(
	p *InKernelPlanner,
	sp SampleParams,
	structured *nativeStructuredConstraint,
	thinking *nativeThinkingConstraint,
	startInSpan bool,
	raw string,
	structuredContentStart int,
) (string, string) {
	if structured != nil {
		return structured.splitOutput(raw, structuredContentStart)
	}
	if p.m.Cfg.IsInkling2Loop() {
		return SplitInkling2Output(raw)
	}
	reasoning, content := splitNativeBudgetReasoningWith(p.reasoningParserFor(), raw, thinking != nil && startInSpan)
	if startInSpan && thinking == nil && !sp.RawPrompt && p.reasoningParserQwenTag && content == raw {
		reasoning, content = strings.TrimSpace(raw), ""
	}
	for strings.Contains(content, thinkClose) {
		idx := strings.Index(content, thinkClose)
		residual := strings.TrimSpace(content[:idx])
		if strings.HasPrefix(strings.ToLower(residual), thinkOpen) {
			residual = residual[len(thinkOpen):]
		}
		residual = strings.TrimSpace(residual)
		if residual != "" {
			if reasoning != "" {
				reasoning = strings.TrimSpace(reasoning + "\n" + residual)
			} else {
				reasoning = residual
			}
		}
		content = strings.TrimSpace(content[idx+len(thinkClose):])
	}
	if thinking != nil && thinking.forced {
		content = StripReasoning(content)
	}
	return reasoning, content
}

func (p *InKernelPlanner) requiresDeviceSerialization() bool {
	return p != nil && (p.backend != nil || p.metal)
}

type turnComputeOverrideKey struct{}

func withTurnComputeOverride(ctx context.Context, be compute.Backend) context.Context {
	if be == nil {
		return ctx
	}
	return context.WithValue(ctx, turnComputeOverrideKey{}, be)
}

func (p *InKernelPlanner) turnCompute(ctx context.Context) compute.Backend {
	if ctx != nil {
		if be, ok := ctx.Value(turnComputeOverrideKey{}).(compute.Backend); ok && be != nil {
			return be
		}
	}
	if p == nil {
		return nil
	}
	return p.backend
}

// acquireDeviceForwardTurn acquires one forward permit on p.devMu. When p.devMu
// admits multiple concurrent forwards and p.backend implements
// compute.ConcurrentStreamProvider with Caps().ConcurrentStreams, it binds an
// independent session stream to the returned context (#13986).
func (p *InKernelPlanner) acquireDeviceForwardTurn(ctx context.Context) (context.Context, func(), error) {
	p.devMu.setCap(deviceForwardLimit(p.backend))
	if err := p.devMu.LockContext(ctx); err != nil {
		return ctx, nil, err
	}
	var closeStream func()
	if p.devMu.Cap() > 1 {
		if provider, ok := p.backend.(compute.ConcurrentStreamProvider); ok && p.backend.Caps().ConcurrentStreams {
			streamBackend, closer, err := provider.NewStream()
			if err != nil {
				p.devMu.Unlock()
				return ctx, nil, err
			}
			closeStream = closer
			ctx = withTurnComputeOverride(ctx, streamBackend)
		}
	}
	release := func() {
		if closeStream != nil {
			closeStream()
		}
		p.devMu.Unlock()
	}
	return ctx, release, nil
}
