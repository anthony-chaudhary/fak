// Package modelengine wires the in-kernel model (internal/model) into the kernel
// as a registered abi.EngineDriver under the id "inkernel".
//
// Until now internal/model was a proven-correct forward-pass runtime with NO seam
// into the dispatch path: internal/agent and internal/engine never imported it, so
// `fak run`/`fak agent` could only dispatch a tool call to the mock or an HTTP
// upstream — never to the model fused into the kernel. This package closes that
// gap with the SAME mechanism every other backend uses: a driver that implements
// EngineDriver and registers itself from init(), so selecting it is one
// `--engine inkernel` flag (or one blank-import line), never a kernel edit.
//
// What "completing a tool call on the in-kernel model" means here: the driver
// materializes the call's argument bytes, tokenizes them into a bounded prompt, and
// runs a REAL greedy decode over kernel-owned per-request KV caches. Concurrent
// calls are admitted into the native continuous-batching scheduler, which advances
// live lanes with model.BatchSession StepBatch when that path is supported. The
// result payload carries the generated token ids + token accounting.
//
// Weights: by default the driver runs a small DETERMINISTIC synthetic checkpoint
// (model.NewSynthetic) so the engine works on a CI box with no model export and a
// test is reproducible — the same honesty stance the KV-quarantine bridge takes
// (its wiring is proven on a synthetic model; the numerics are proven separately by
// the HF oracle in internal/model). Point FAK_MODEL_DIR at a real export to load
// genuine weights (model.Load); the dispatch path is identical either way.
//
// The model is built LAZILY on the first Complete (guarded by sync.Once) so merely
// blank-importing this package — which every binary does via internal/registrations
// — costs nothing at startup; the synthetic checkpoint is only constructed if a
// call is actually routed to "inkernel".
package modelengine

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/kvbudget"
	"github.com/anthony-chaudhary/fak/internal/model"

	"github.com/anthony-chaudhary/fak/internal/refutil"
)

// EngineID is the registered id the kernel selects this backend by.
const EngineID = "inkernel"

// NLTokenizer is the OPTIONAL natural-language tokenizer the in-kernel engine uses
// to turn a tool call's arguments into a real NL prompt (Encode) and to turn the
// generated token ids back into decoded TEXT (Decode), instead of the zero-dependency
// byte-level default. The `fak serve|run|guard --gguf` boot installs the GGUF's
// embedded BPE tokenizer here via SetTokenizer (resolveServeTokenizer); a
// *tokenizer.Tokenizer satisfies it. When it is nil — the CI default with no model
// export — the engine keeps the byte-level path verbatim, so the synthetic-vs-real
// split stays exactly as it is for weights. This closes issue #463's named gap: the
// /v1/fak/syscall route returns decoded text, not raw token ids, once a real
// tokenizer is configured.
type NLTokenizer interface {
	Encode(text string) ([]int, error)
	Decode(ids []int) (string, error)
}

// genTokens is how many tokens a single tool-call completion decodes. Small: the
// engine demonstrates the live in-kernel decode loop, it is not a chat surface.
const genTokens = 16

// maxPromptTokens caps the byte-tokenized prompt length so a large argument blob
// cannot make one adjudicated call run an unbounded prefill.
const maxPromptTokens = 64

// Engine is the in-kernel-model EngineDriver. The model is constructed lazily.
type Engine struct {
	once                sync.Once
	m                   *model.Model
	isSynthetic         bool
	modelName           string
	cfg                 model.Config
	q4k                 bool // resident-Q4_K preload: Complete routes the dispatch decode through Session.Q4K
	q4kGateUpOutputSlab bool
	// inBatchDedup arms cross-agent in-flight coalescing of a shared cold prefill
	// prefix (fak#1914). Set at boot alongside q4kGateUpOutputSlab and read once
	// inside nativeScheduler, so a post-boot write cannot silently widen a live
	// decision. Unset (or an unset FAK_NATIVE_IN_BATCH_PREFIX_DEDUP) keeps the
	// historical per-lane prefill byte-for-byte.
	inBatchDedup bool
	schedOnce    sync.Once
	sched        *NativeScheduler
	coupler      *WorkerCoupler
	kvEnvErr     error // written once inside schedOnce

	// tok is the OPTIONAL NL tokenizer (nil = byte-level default). Set ONCE at boot via
	// SetTokenizer, before the server accepts requests, then read-only on the dispatch
	// path — the same set-at-boot-then-read contract q4k uses (no lock needed).
	tok NLTokenizer
}

// New returns an Engine backed by the default synthetic config. The model itself
// is not built until the first Complete (or an explicit warmup in a test).
func New() *Engine { return &Engine{cfg: SyntheticConfig()} }

// SyntheticConfig is the small, valid, deterministic checkpoint shape the engine
// runs when no real export is configured. VocabSize 256 makes the byte->token map
// total (every input byte is a valid token id).
func SyntheticConfig() model.Config {
	return model.Config{
		HiddenSize:        64,
		NumLayers:         3,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           16,
		IntermediateSize:  128,
		VocabSize:         256,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		EOSTokenID:        -1, // never early-stop: a tool completion decodes a fixed length
	}
}

// model builds (once) and returns the backing model. If FAK_MODEL_DIR names a real
// export it is loaded; otherwise the synthetic checkpoint is used. A load failure
// falls back to synthetic rather than wedging the engine (the dispatch path is the
// same; only the weights differ).
func (e *Engine) model() *model.Model {
	e.once.Do(func() {
		if dir := os.Getenv("FAK_MODEL_DIR"); dir != "" {
			if m, err := model.Load(dir); err == nil {
				e.m, e.cfg = m, m.Cfg
				e.modelName = "smollm2-inkernel"
				e.isSynthetic = false
				return
			}
		}
		e.m = model.NewSynthetic(e.cfg)
		e.modelName = "smollm2-synthetic"
		e.isSynthetic = true
	})
	return e.m
}

// ModelName returns the honest identity of the backing weights:
// "smollm2-synthetic" when using synthetic in-memory weights,
// or "smollm2-inkernel" when real/preloaded weights were installed (#10664).
func (e *Engine) ModelName() string {
	if e == nil {
		return "smollm2-synthetic"
	}
	e.model()
	if e.isSynthetic {
		return "smollm2-synthetic"
	}
	if e.modelName != "" {
		return e.modelName
	}
	return "smollm2-inkernel"
}

// Preload installs an already-constructed model as this engine's backing weights,
// claiming the once-guard so the lazy synthetic/FAK_MODEL_DIR path never runs. The
// host calls it at boot (fak serve --gguf) so the heavy weight load is part of the
// measured startup sequence rather than a lazy cost paid on the first request. The
// FIRST caller wins; a later Preload or lazy model() is a no-op.
func (e *Engine) Preload(m *model.Model) {
	if e == nil || m == nil {
		return
	}
	e.once.Do(func() {
		e.m, e.cfg = m, m.Cfg
		e.modelName = "smollm2-inkernel"
		e.isSynthetic = false
	})
}

// Preload installs preloaded weights on the registered Default engine.
func Preload(m *model.Model) { Default.Preload(m) }

// PreloadQ4K installs a resident-Q4_K-constructed model and flags the engine so
// Complete routes the dispatch decode through the Q4_K kernel (Session.Q4K=true),
// the path P1/P2 shipped for Qwen3.6-27B (NEON SDOT int8 decode GEMV). It mirrors
// the FAK_Q4K branch in cmd/fakchat and cmd/q4kdiag: the same loader, the same
// session flags. The once-guard means a plain Preload already claimed by an earlier
// caller makes this a no-op — the host picks ONE preload path at boot.
func (e *Engine) PreloadQ4K(m *model.Model) {
	if e == nil || m == nil {
		return
	}
	e.once.Do(func() {
		e.m, e.cfg = m, m.Cfg
		e.q4k = true
		e.modelName = "smollm2-inkernel"
		e.isSynthetic = false
	})
}

// PreloadQ4K installs preloaded resident-Q4_K weights on the registered Default engine.
func PreloadQ4K(m *model.Model) { Default.PreloadQ4K(m) }

// SetQ4KGateUpOutputSlab explicitly selects the session-owned Q4_K gate/up
// output slab for every subsequent native scheduler session.
func (e *Engine) SetQ4KGateUpOutputSlab(enabled bool) {
	if e == nil {
		return
	}
	e.q4kGateUpOutputSlab = enabled
}

// SetQ4KGateUpOutputSlab configures the registered Default engine.
func SetQ4KGateUpOutputSlab(enabled bool) { Default.SetQ4KGateUpOutputSlab(enabled) }

// SetInBatchPrefixDedup arms cross-agent in-flight coalescing of a shared cold
// prefill prefix (fak#1914): concurrent admissions whose prompts share a token
// prefix run ONE shared prefill pass and the twins adopt the leader's KV instead
// of each paying its own. Set it at boot, before the first Admit — like
// q4kGateUpOutputSlab it is read once when nativeScheduler builds the scheduler,
// so a post-boot write is ignored rather than widening a live decision. Default
// is off, which leaves the historical per-lane prefill byte-for-byte.
func (e *Engine) SetInBatchPrefixDedup(enabled bool) {
	if e == nil {
		return
	}
	e.inBatchDedup = enabled
}

// SetInBatchPrefixDedup arms in-batch cold-prefix coalescing on the registered
// Default engine — the production in-kernel Engine.
func SetInBatchPrefixDedup(enabled bool) { Default.SetInBatchPrefixDedup(enabled) }

// InBatchPrefixDedupCounters reads the registered Default engine's live coalescing
// counters (leaders, followers, coalesced prefills, exact and prefix reuses). All
// zero both when the path is armed-but-idle and when it was never armed, so pair a
// read with InBatchPrefixDedupArmed to tell the two apart.
func InBatchPrefixDedupCounters() InBatchPrefixDedupStats {
	return Default.InBatchPrefixDedupCounters()
}

// InBatchPrefixDedupArmed reports whether the registered Default engine's scheduler
// actually has the coalescing path armed, i.e. whether FAK_NATIVE_IN_BATCH_PREFIX_DEDUP
// or an explicit SetInBatchPrefixDedup reached Engine.nativeScheduler.
func InBatchPrefixDedupArmed() bool { return Default.InBatchPrefixDedupArmed() }

// InBatchPrefixDedupCounters reads this engine's live coalescing counters.
func (e *Engine) InBatchPrefixDedupCounters() InBatchPrefixDedupStats {
	if e == nil {
		return InBatchPrefixDedupStats{}
	}
	return e.nativeScheduler().InBatchPrefixDedupStats()
}

// InBatchPrefixDedupArmed reports whether this engine's scheduler has the coalescing
// path armed. It is the receipt an operator needs to tell "armed but idle" from
// "never armed": the counters read all-zero in both cases.
func (e *Engine) InBatchPrefixDedupArmed() bool {
	if e == nil {
		return false
	}
	return e.nativeScheduler().InBatchPrefixDedupArmed()
}

// SetTokenizer arms the in-kernel engine with a real NL tokenizer so the dispatch
// path NL-tokenizes a call's arguments (instead of byte-tokenizing them) and
// detokenizes the generated ids back to TEXT in the result payload. Call it at boot,
// before serving — it is a plain field write read lock-free on the request path. A
// nil tokenizer leaves the byte-level default intact; the LAST non-nil caller wins.
func (e *Engine) SetTokenizer(t NLTokenizer) {
	if e == nil || t == nil {
		return
	}
	e.tok = t
}

// SetTokenizer arms the registered Default engine's NL tokenizer.
func SetTokenizer(t NLTokenizer) { Default.SetTokenizer(t) }

// Caps advertises the in-kernel engine capability AND the lifecycle seam
// (EngineLifecycleCap) the Engine implements via Admit, so a consumer can negotiate
// streaming/cancel without a type assertion. A worker that doesn't know either cap
// simply never negotiates it; the engine is still selectable by id.
func (e *Engine) Caps() []abi.Capability {
	return []abi.Capability{"engine.inkernel", "engine.continuous-batching", abi.EngineLifecycleCap}
}

// WeightBearing declares that the in-kernel engine runs a model-forward.
func (e *Engine) WeightBearing() bool { return true }

// Complete runs the call's arguments through a real in-kernel-model decode and
// returns the generated tokens as the result. This is the EngineDriver seam: the
// kernel folds adjudication at Submit, then dispatches an ALLOWED call here at Reap.
//
// It is now a thin one-shot shim OVER the native scheduler lifecycle (Admit): it
// drains the per-step token stream and returns the assembled turn. The decode, the
// payload, and the Meta remain byte-identical to the pre-scheduler path for one
// request, while overlapping requests share the scheduler's StepBatch loop.
func (e *Engine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	req, err := e.Admit(ctx, c)
	if err != nil {
		return nil, err
	}
	for range req.Tokens() { // one-shot caller wants only the finished turn; drain the stream
	}
	res, err := req.Result()
	if err != nil {
		return nil, err
	}
	if res != nil && res.Call == nil {
		res.Call = c // preserve the pre-shim Result.Call binding
	}
	return res, nil
}

// nativeScheduler returns the process-local continuous-batching scheduler that backs this
// Engine. The prepare hook reads Engine fields at admit time so the scheduler preserves the
// boot-selected tokenizer and resident-Q4_K mode without widening the public ABI.
func (e *Engine) nativeScheduler() *NativeScheduler {
	e.schedOnce.Do(func() {
		sched := newNativeScheduler(e.model(), func(ctx context.Context, c *abi.ToolCall, m *model.Model) schedPrepare {
			args := refutil.Bytes(ctx, c.Args)
			return schedPrepare{
				prompt: e.buildPrompt(c.Tool, args, m.Cfg.VocabSize),
				tok:    e.tok,
				q4k:    e.q4k,
			}
		})
		sched.modelName = e.ModelName()
		// Explicit qualification build only; ordinary Engine.Admit uses the same
		// capability-gated scheduler, with no new environment/configuration key.
		sched.packedPrefillEnabled = nativePackedPrefillSelected
		sched.SetQ4KGateUpOutputSlab(e.q4kGateUpOutputSlab)
		sched.SetMaxRunning(nativeMaxRunningFromEnv())
		// Arm cross-agent in-flight coalescing of a shared cold prefill prefix
		// (fak#1914). Until this line existed the dedup switch had no production
		// setter at all, so inBatchDedup stayed false in every real engine and the
		// coalesced branch was unreachable from any serving entrypoint even though
		// every mechanism test passed. Either surface (the boot field or the env)
		// arms it; default off keeps the per-lane prefill unchanged.
		sched.SetInBatchPrefixDedup(e.inBatchDedup || nativeInBatchPrefixDedupFromEnv())
		// Arm the bounded, resumable prefill ceiling on the serving admission path.
		// The mechanism (SetQwenPrefillMaxTokensPerIteration / qwenPrefillChunkBudget /
		// advanceQwenPrefill) existed but was unreachable from production: only tests
		// set it, so every production admission took qwenPrefillChunkBudget's
		// sub-threshold early return and prefilled whole inside one scheduler
		// iteration. Arming here is a no-op for an unsupported model — the chunk
		// budget re-checks residency qualification and returns 0 — so non-resident
		// engines keep the synchronous admission path unchanged.
		if sched.qwenPrefillCap != nil {
			// nativeServingPrefillTokensPerIteration is a fixed constant >= the
			// resident minimum, so the setter cannot refuse it: this error return is
			// statically unreachable. Ignore it rather than panic so a future constant
			// edit below the minimum degrades to the setter's documented zero-disable
			// (synchronous admission) instead of crashing a serving process.
			_ = sched.SetQwenPrefillMaxTokensPerIteration(nativeServingPrefillTokensPerIteration)
		}
		p, kvEnvErr := nativePreemptionPolicyFromEnvChecked(nativeKVFreeBytesProbeFromEnv(), nativeKVBytesPerToken(e.model().Cfg))
		if kvEnvErr != nil {
			e.kvEnvErr = kvEnvErr
			fmt.Fprintln(nativeEnvNotice, "[fak] "+NativeKVEnvNotice(kvEnvErr))
		}
		if p.MaxBlocks > 0 {
			sched.SetKVPreemptionPolicy(p)
		}
		// Env-selected ports (fak-private#3630); off unless explicitly set, except
		// the per-step token budget (default-armed from the model's declared context
		// window when unset) and overlap outbox scheduling (default true unless
		// FAK_NATIVE_OVERLAP_SCHEDULING=0).
		applyNativeServeKnobs(sched, p.BlockTokens)
		if e.coupler != nil {
			sched.SetWorkerCoupler(e.coupler)
		}
		e.sched = sched
	})
	return e.sched
}

// SetWorkerCoupler installs a custom or reconfigured worker coupler on this engine.
func (e *Engine) SetWorkerCoupler(c *WorkerCoupler) {
	if e == nil {
		return
	}
	e.coupler = c
	if e.sched != nil {
		e.sched.SetWorkerCoupler(c)
	}
}

// WorkerCoupler returns this engine's active worker coupler.
func (e *Engine) WorkerCoupler() *WorkerCoupler {
	if e == nil {
		return nil
	}
	return e.nativeScheduler().WorkerCoupler()
}

// WorkerCouplingStats reads this engine's live worker coupling state.
func (e *Engine) WorkerCouplingStats() WorkerCouplingStats {
	if e == nil {
		return WorkerCouplingStats{}
	}
	return e.nativeScheduler().WorkerCouplingStats()
}

// SchedulerMetrics returns the native scheduler's queue and run counts.
func (e *Engine) SchedulerMetrics() NativeSchedulerMetrics {
	if e == nil {
		return NativeSchedulerMetrics{}
	}
	return e.nativeScheduler().MetricsSnapshot()
}

// SetWorkerCouplingConfig reconfigures the live worker coupling configuration.
func (e *Engine) SetWorkerCouplingConfig(p WorkerCouplingConfig) {
	if e == nil {
		return
	}
	c := e.WorkerCoupler()
	if c != nil {
		c.SetConfig(p)
	}
}

// WriteWorkerCouplingMetrics renders Prometheus metrics for this engine's worker coupler.
func (e *Engine) WriteWorkerCouplingMetrics(b *strings.Builder) {
	if e == nil {
		return
	}
	e.nativeScheduler().WriteWorkerCouplingMetrics(b)
}

// SetWorkerCoupler updates the package Default engine worker coupler.
func SetWorkerCoupler(c *WorkerCoupler) { Default.SetWorkerCoupler(c) }

// DefaultWorkerCoupler reads the package Default engine's active worker coupler.
func DefaultWorkerCoupler() *WorkerCoupler { return Default.WorkerCoupler() }

// DefaultWorkerCouplingStats reads the package Default engine's live worker coupling state.
func DefaultWorkerCouplingStats() WorkerCouplingStats { return Default.WorkerCouplingStats() }

// SetWorkerCouplingConfig updates the package Default engine worker coupling configuration.
func SetWorkerCouplingConfig(p WorkerCouplingConfig) { Default.SetWorkerCouplingConfig(p) }

// WriteWorkerCouplingMetrics renders Prometheus metrics for the package Default engine.
func WriteWorkerCouplingMetrics(b *strings.Builder) { Default.WriteWorkerCouplingMetrics(b) }

// SetKVPreemptionPolicy reconfigures this engine's live native scheduler. If the
// scheduler has not started yet, this initializes the env-backed scheduler first.
func (e *Engine) SetKVPreemptionPolicy(p NativePreemptionPolicy) {
	e.nativeScheduler().SetKVPreemptionPolicy(p)
}

// SetMaxRunning reconfigures this engine's live native scheduler concurrency cap.
// n <= 0 restores the scheduler's unbounded default.
func (e *Engine) SetMaxRunning(n int) { e.nativeScheduler().SetMaxRunning(n) }

// KVPreemptionStats reads this engine's live preemption state.
func (e *Engine) KVPreemptionStats() NativePreemptionStats {
	return e.nativeScheduler().KVPreemptionStats()
}

// KVPreemptionEnvErr returns the malformed FAK_NATIVE_KV_* capacity values the
// native scheduler ignored when it was built, or nil. Every joined error is a
// *NativeKVEnvError matching ErrNativeKVEnvInvalid.
func (e *Engine) KVPreemptionEnvErr() error {
	if e == nil {
		return nil
	}
	e.nativeScheduler()
	return e.kvEnvErr
}

// ForwardSlot returns this engine's forward-pass slot (Continual Engine phase
// 0), the atomic indirection every decode step loads before its forward call.
// It is nil-safe like the other Engine accessors: a nil engine yields nil, and
// the scheduler's slot is always initialized with the default impl.
func (e *Engine) ForwardSlot() *ForwardSlot {
	if e == nil {
		return nil
	}
	return e.nativeScheduler().fwd
}

// SetKVPreemptionPolicy updates the package Default engine.
func SetKVPreemptionPolicy(p NativePreemptionPolicy) { Default.SetKVPreemptionPolicy(p) }

// SetMaxRunning updates the package Default engine.
func SetMaxRunning(n int) { Default.SetMaxRunning(n) }

// KVPreemptionStats reads the package Default engine's live preemption state.
func KVPreemptionStats() NativePreemptionStats { return Default.KVPreemptionStats() }

// nativeInBatchPrefixDedupFromEnv resolves the production on-switch for cross-agent
// in-flight cold-prefix coalescing (fak#1914) from FAK_NATIVE_IN_BATCH_PREFIX_DEDUP,
// matching the FAK_NATIVE_* env surface the other scheduler controls already use. Only
// an explicit affirmative token arms it; an unset, empty, or unrecognized value leaves
// the historical per-lane prefill in place, so a typo degrades to today's behaviour
// instead of silently widening what a serving process coalesces.
func nativeInBatchPrefixDedupFromEnv() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_NATIVE_IN_BATCH_PREFIX_DEDUP"))) {
	case "1", "on", "true", "yes", "enable", "enabled":
		return true
	default:
		return false
	}
}

func nativeMaxRunningFromEnv() int {
	raw := os.Getenv("FAK_NATIVE_MAX_RUNNING")
	if raw == "" {
		return 0
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n <= 0 {
		return 0
	}
	return n
}

// nativeKVFreeBytesProbe reports the device bytes free for the paged KV pool.
// Nil, or a false report, leaves MaxBlocks unsized so preemption stays off.
var nativeKVFreeBytesProbe func() (uint64, bool)

// nativeKVDefaultUtilization is vLLM's default gpu_memory_utilization
// (vllm/v1/worker/gpu_worker.py:528-643@975dca5, Apache-2.0).
const nativeKVDefaultUtilization = 0.9

const nativeKVDefaultBlockTokens = 16

func nativeKVBytesPerToken(cfg model.Config) uint64 {
	return uint64(math.Ceil(cfg.KVCacheShape().KVBytesPerToken(kvbudget.F32)))
}

func nativePreemptionPolicyFromEnv() NativePreemptionPolicy {
	return nativePreemptionPolicyFromEnvWithProbe(nil, 0)
}

// nativePreemptionPolicyFromEnvWithProbe sizes MaxBlocks from measured free
// memory only when FAK_NATIVE_KV_MAX_BLOCKS is unset; an explicit value,
// including 0, always wins.
func nativePreemptionPolicyFromEnvWithProbe(probe func() (uint64, bool), kvBytesPerToken uint64) NativePreemptionPolicy {
	p, _ := nativePreemptionPolicyFromEnvChecked(probe, kvBytesPerToken)
	return p
}

// ErrNativeKVEnvInvalid marks a FAK_NATIVE_KV_* capacity value that the
// native scheduler ignored.
var ErrNativeKVEnvInvalid = errors.New("modelengine: invalid native KV env")

// NativeKVEnvError names one ignored FAK_NATIVE_KV_* capacity value.
type NativeKVEnvError struct {
	Name  string
	Value string
}

func (e *NativeKVEnvError) Error() string {
	want := "a non-negative integer"
	if e.Name == "FAK_NATIVE_KV_PREEMPT_MODE" {
		want = "recompute-or-swap:<positive finite bytes-per-token>"
	}
	return fmt.Sprintf("%v: %s=%q (want %s; ignored, %s)", ErrNativeKVEnvInvalid, e.Name, e.Value, want, nativeKVEnvFallback(e.Name))
}

func (e *NativeKVEnvError) Unwrap() error { return ErrNativeKVEnvInvalid }

func nativeKVEnvFallback(name string) string {
	switch name {
	case "FAK_NATIVE_KV_MAX_BLOCKS":
		return "KV preemption stays off"
	case "FAK_NATIVE_KV_BLOCK_TOKENS":
		return fmt.Sprintf("blocks stay %d tokens", nativeKVDefaultBlockTokens)
	case "FAK_NATIVE_KV_PREEMPT_MODE":
		return "recompute is selected"
	}
	return "default kept"
}

// NativeKVEnvNotice renders a KVPreemptionEnvErr result as one operator line.
func NativeKVEnvNotice(err error) string {
	if err == nil {
		return ""
	}
	return strings.ReplaceAll(err.Error(), "\n", "; ")
}

var nativeEnvNotice io.Writer = os.Stderr

// nativeKVEnvCount keeps the historical ignore-and-disable result for a bad
// value (0, untrimmed) and only adds the typed error.
func nativeKVEnvCount(name, raw string) (int, error) {
	if raw == "" {
		return 0, nil
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		return 0, &NativeKVEnvError{Name: name, Value: raw}
	}
	return n, nil
}

func nativePreemptionPolicyFromEnvChecked(probe func() (uint64, bool), kvBytesPerToken uint64) (NativePreemptionPolicy, error) {
	p := NativePreemptionPolicy{Mode: NativePreemptSwap}
	var blockErr, maxErr, modeErr error
	p.BlockTokens, blockErr = nativeKVEnvCount("FAK_NATIVE_KV_BLOCK_TOKENS", os.Getenv("FAK_NATIVE_KV_BLOCK_TOKENS"))
	rawMax := os.Getenv("FAK_NATIVE_KV_MAX_BLOCKS")
	p.MaxBlocks, maxErr = nativeKVEnvCount("FAK_NATIVE_KV_MAX_BLOCKS", rawMax)
	if rawMax == "" && probe != nil {
		if free, ok := probe(); ok {
			blockTokens := p.BlockTokens
			if blockTokens <= 0 {
				blockTokens = nativeKVDefaultBlockTokens
			}
			if n, err := kvbudget.DeriveMaxBlocks(free, 0, nativeKVDefaultUtilization, uint64(blockTokens)*kvBytesPerToken); err == nil {
				p.MaxBlocks = n
			}
		}
	}
	rawMode := os.Getenv("FAK_NATIVE_KV_PREEMPT_MODE")
	mode := strings.ToLower(strings.TrimSpace(rawMode))
	switch mode {
	case "", "swap", "swap-to-host":
		p.Mode = NativePreemptSwap
	case "recompute":
		p.Mode = NativePreemptRecompute
	default:
		if strings.HasPrefix(mode, "recompute-or-swap") {
			// The threshold is the maximum exact serialized bytes acceptable per
			// token that recompute would replay. One byte-cost unit makes the
			// policy's comparison read directly in bytes/token.
			p.Mode = NativePreemptRecompute
			v, err := strconv.ParseFloat(strings.TrimPrefix(mode, "recompute-or-swap:"), 64)
			if !strings.HasPrefix(mode, "recompute-or-swap:") || err != nil || !nativePositiveFinite(v) {
				modeErr = &NativeKVEnvError{Name: "FAK_NATIVE_KV_PREEMPT_MODE", Value: rawMode}
				break
			}
			p.DemoteBeforeDrop = true
			p.TierRestoreCostPerByte = 1
			p.RecomputeCostPerToken = v
		}
	}
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_NATIVE_KV_VICTIM_RULE"))) {
	case "", "most-recent", "newest":
		p.VictimRule = NativePreemptVictimMostRecent
	case "cost-aware", "cost", "kvbm":
		p.VictimRule = NativePreemptVictimCostAware
	case "lowest-priority", "priority":
		p.VictimRule = NativePreemptVictimLowestPriority
	}
	return p, errors.Join(blockErr, maxErr, modeErr)
}

// buildPrompt turns a tool name + argument bytes into a bounded prompt of token ids,
// using the NL tokenizer when one is armed (SetTokenizer) and the byte-level map
// otherwise. The NL path encodes "<tool> <args>" so distinct tools still yield distinct
// prompts, the same property the byte path has. It falls back to the byte map if the
// tokenizer errors, yields nothing, or emits an id outside the model's vocab (a
// tokenizer/model mismatch must never crash prefill) — so the NL path is purely
// additive and the byte default is preserved exactly when tok is nil.
func (e *Engine) buildPrompt(tool string, args []byte, vocab int) []int {
	return buildPipelinePrompt(e.tok, tool, args, vocab)
}

// idsWithinVocab reports whether every id is a valid index under a vocab of size
// vocab — the mismatch guard buildPrompt uses before handing NL ids to prefill.
func idsWithinVocab(ids []int, vocab int) bool {
	if vocab <= 0 {
		return false
	}
	for _, id := range ids {
		if id < 0 || id >= vocab {
			return false
		}
	}
	return true
}

// tokenize turns a tool name + argument bytes into a bounded prompt of token ids.
// There is no NL tokenizer in-tree (the model is proven at the tensor layer, not
// against a vocab), so this is a deterministic byte-level map: every byte is a
// valid id under a VocabSize>=256 checkpoint. The tool name is folded in first so
// distinct tools yield distinct prompts. An empty call still yields one token, so
// Generate always has a prefix to decode from.
func tokenize(tool string, args []byte, vocab int) []int {
	if vocab <= 0 {
		vocab = 256
	}
	ids := make([]int, 0, maxPromptTokens)
	for i := 0; i < len(tool) && len(ids) < maxPromptTokens; i++ {
		ids = append(ids, int(tool[i])%vocab)
	}
	for i := 0; i < len(args) && len(ids) < maxPromptTokens; i++ {
		ids = append(ids, int(args[i])%vocab)
	}
	if len(ids) == 0 {
		ids = append(ids, 0)
	}
	return ids
}

// refBytes materializes a Ref through the active resolver (mirrors engine.refBytes).

// putBytes stores result bytes via the active resolver, returning an inline Ref as
// a last resort so a missing backend never drops the payload.
func putBytes(ctx context.Context, b []byte) abi.Ref {
	if res := abi.ActiveResolver(); res != nil {
		if ref, err := res.Put(ctx, b); err == nil {
			return ref
		}
	}
	return abi.Ref{Kind: abi.RefInline, Inline: b, Len: int64(len(b))}
}

// Default is the registered instance.
var Default = New()

func init() {
	abi.RegisterEngine(EngineID, Default)
	abi.RegisterCapability("engine.inkernel")
	abi.RegisterCapability("engine.continuous-batching")
	// Register the in-process model.Session adapter as the default KV-MMU enforcement
	// backend (the existing model->abi seam this package already owns). The KV-MMU
	// (internal/kvmmu) enforces its quarantine through whatever KVBackend is registered;
	// this is the in-process default (last-wins), so a remote/zero-copy KV backend can
	// override it by blank-import order with no kvmmu edit. Capability "kvbackend.v1"
	// advertises the seam to negotiation.
	abi.RegisterKVBackend(model.KVBackendFor)
	abi.RegisterCapability("kvbackend.v1")
}
