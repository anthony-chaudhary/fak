// Package model is the in-kernel inference core: a pure-Go forward pass over a
// single small open-source model (SmolLM2-135M / Qwen2.5-0.5B), with the KV cache
// as a first-class Go data structure the kernel OWNS. This is the deepest fusion
// the goal asks for — the model runs INSIDE the kernel address space, so the
// context-MMU, vDSO, and blob store stop being metaphors-over-HTTP and become real
// operations on real attention state.
//
// Correctness is not asserted; it is PROVEN. internal/model/export_oracle.py dumps,
// from HuggingFace transformers (the witness we did not author), the per-layer
// hidden states, logits, and greedy continuation for fixed token-id prompts; the
// oracle test reproduces every one of them to f32 tolerance. A bug in any rung is
// localized because the comparison is layer-by-layer, not just end-to-end.
//
// This file is the weights loader: it maps the flat f32 blob + manifest produced by
// export_oracle.py into zero-copy []float32 tensor views.
package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sync"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// windowLo is the read-time SWA mask, expressed as a lower-bound START INDEX into the
// in-order key rows. pos[] holds each cached key's ABSOLUTE position (pos[j] == j when
// no eviction has happened; after an Evict it is the compacted contiguous run); qpos is
// the query's absolute position; W is the window (windowForLayer). It returns the first
// key index lo such that every key in [lo, nPos) is inside the window
// (pos[j] >= qpos-W+1), so callers iterate j from lo instead of 0.
//
// W < 0 (the default) returns 0 — the full-causal path, with NO change to which keys are
// visited — so the non-SWA reduction is byte-for-byte the pre-SWA loop. Because pos[] is
// monotonically non-decreasing, the visible keys are always a contiguous suffix; a window
// can only ever DROP the oldest keys, never reorder the survivors, so the in-order softmax
// + V accumulation over [lo, nPos) is the same arithmetic restricted to a sub-range.
func windowLo(pos []int, nPos, qpos, W int) int {
	if W < 0 {
		return 0
	}
	lower := qpos - W + 1
	if lower <= 0 {
		return 0
	}
	lo := 0
	for lo < nPos && pos[lo] < lower {
		lo++
	}
	return lo
}

// windowLoContig is windowLo for a CONTIGUOUS cache (pos[j] == j for every row), which
// is the invariant on every prefill path: a prior Evict renumbers pos[i]=i and prefill
// always appends at Cache.Len(), so the row index equals the absolute position. The
// window lower bound max(0, qpos-W+1) is then directly the start index, with no pos[]
// scan. W < 0 returns 0 (full causal, no change). nPos clamps the bound into range.
func windowLoContig(nPos, qpos, W int) int {
	if W < 0 {
		return 0
	}
	lo := qpos - W + 1
	if lo <= 0 {
		return 0
	}
	if lo > nPos {
		lo = nPos
	}
	return lo
}

// windowLoStep is windowLo for the single-token cached decode paths, where the query's
// own K row has ALREADY been appended to the cache (so there are nPos key rows) but its
// absolute position has NOT yet been appended to priorPos (priorPos covers only the
// nPos-1 earlier keys; the query, at key index nPos-1, sits at absolute position qpos).
// W < 0 returns 0 (full causal, no change). Since the query is always inside its own
// window, only the priorPos prefix can be dropped.
func windowLoStep(priorPos []int, nPos, qpos, W int) int {
	if W < 0 {
		return 0
	}
	lower := qpos - W + 1
	if lower <= 0 {
		return 0
	}
	lo := 0
	for lo < len(priorPos) && lo < nPos && priorPos[lo] < lower {
		lo++
	}
	return lo
}

const layerNameCacheLayers = 256

var layerPrefixes = func() (p [layerNameCacheLayers]string) {
	for l := range p {
		p[l] = "model.layers." + itoa(l) + "."
	}
	return p
}()

func layerPrefix(layer int) string {
	if layer >= 0 && layer < layerNameCacheLayers {
		return layerPrefixes[layer]
	}
	return "model.layers." + itoa(layer) + "."
}

type layerNameKey struct {
	layer  int
	suffix string
}

const layerNameCacheMax = 1 << 16

// layerNames interns layerName results: decode resolves dozens of per-layer tensor
// names every step, and concatenating them was the largest per-step allocation site.
var layerNames struct {
	mu sync.RWMutex
	m  map[layerNameKey]string
}

type tensorLookupKind uint8

const (
	tensorLookupLayerName tensorLookupKind = iota
	tensorLookupManifest
	tensorLookupPresence
)

// tensorLookupProbe is a test-only observer of layerName, Model.tensor and
// Model.has calls.
var tensorLookupProbe func(tensorLookupKind)

func layerName(layer int, suffix string) string {
	if tensorLookupProbe != nil {
		tensorLookupProbe(tensorLookupLayerName)
	}
	k := layerNameKey{layer, suffix}
	layerNames.mu.RLock()
	name, ok := layerNames.m[k]
	layerNames.mu.RUnlock()
	if ok {
		return name
	}
	name = layerPrefix(layer) + suffix
	layerNames.mu.Lock()
	if layerNames.m == nil {
		layerNames.m = make(map[layerNameKey]string)
	}
	if len(layerNames.m) < layerNameCacheMax {
		layerNames.m[layerNameKey{layer, name[len(name)-len(suffix):]}] = name
	}
	layerNames.mu.Unlock()
	return name
}

func (m *Model) attentionNorms(layer int) normWeights {
	preName := layerName(layer, "input_layernorm.weight")
	var pre, preBias []float32
	if m.has(preName) {
		pre = m.tensor(preName)
		preBias = m.tensorOptional(layerName(layer, "input_layernorm.bias"))
	}
	post := pre
	postBias := preBias
	if name := layerName(layer, "post_attention_layernorm.weight"); m.has(name) {
		post = m.tensor(name)
		postBias = m.tensorOptional(layerName(layer, "post_attention_layernorm.bias"))
	}
	if pre == nil {
		pre = post
		preBias = postBias
	}
	if pre == nil {
		pre = m.tensor(preName)
	}
	return normWeights{pre: pre, preBias: preBias, post: post, postBias: postBias}
}

func (m *Model) mlpNorms(layer int) normWeights {
	preName := layerName(layer, "post_attention_layernorm.weight")
	preBiasName := layerName(layer, "post_attention_layernorm.bias")
	if name := layerName(layer, "pre_feedforward_layernorm.weight"); m.has(name) {
		preName = name
		preBiasName = layerName(layer, "pre_feedforward_layernorm.bias")
	}
	pre := m.tensor(preName)
	preBias := m.tensorOptional(preBiasName)
	post := pre
	postBias := preBias
	if name := layerName(layer, "post_feedforward_layernorm.weight"); m.has(name) {
		post = m.tensor(name)
		postBias = m.tensorOptional(layerName(layer, "post_feedforward_layernorm.bias"))
	}
	return normWeights{pre: pre, preBias: preBias, post: post, postBias: postBias}
}

func (m *Model) parallelMLPNorms(layer int, shared normWeights) normWeights {
	if m.has(layerName(layer, "post_attention_layernorm.weight")) {
		return m.mlpNorms(layer)
	}
	return shared
}

type tensorMeta struct {
	Dtype  string `json:"dtype"`
	Shape  []int  `json:"shape"`
	Offset int    `json:"offset"`
	Nbytes int    `json:"nbytes"`
}

// NamedTensorF32 is a loader-neutral f32 tensor payload. Source-format leaves such as GGUF
// use this to build the same packed raw+manifest representation as the native fak export.
type NamedTensorF32 struct {
	Name  string
	Shape []int
	Data  []float32
}

// Model is a loaded checkpoint: the config, the tensor manifest, and the raw
// little-endian f32 bytes of every weight, kept in one buffer so a tensor view is
// a zero-copy reinterpretation, not a copy.
type Model struct {
	// Immutable loader receipt; absent for unauthenticated acquisition.
	authenticatedArtifact *AuthenticatedArtifactIdentity
	Cfg                   Config
	fp4                   *v41FP4Holder
	manifest              map[string]tensorMeta
	raw                   []byte // all tensors, f32 LE, at the manifest offsets

	// v41Hybrid is the static hybrid placement state (v41_hybrid_serve.go); nil unless the
	// loader installs it under FAK_V41_STATIC_PLACEMENT=1.
	v41Hybrid *v41HybridServeState

	// q8w holds the optional Q8_0-quantized copy of the matmul weights, built once by
	// Quantize() or on-demand by q8(), and consumed only by the opt-in quantized forward
	// path (quant.go / quant_forward.go). nil unless quantization was requested; the f32
	// path never reads it.
	q8w       map[string]*q8Tensor
	q8layers  []q8Layer
	q8head    *q8Tensor
	quantized bool

	// q4w holds the optional resident int4 (Q4_0-style) copy of the matmul weights, built
	// once by QuantizeQ4() and consumed only by the opt-in int4 forward path (quant_q4.go).
	// It is the decode-bandwidth lever for the in-kernel Qwen3.6 engine: int4 streams
	// ~1.8× fewer bytes/token than Q8_0 (see QWEN36-NATIVE-PERF-PLAN-2026-06-19.md). nil
	// unless QuantizeQ4 ran; the f32/Q8 paths never read it.
	q4w    map[string]*q4Tensor
	q4head *q4Tensor // pinned at QuantizeQ4 time; headName() can shift once q8w is freed

	// q4kw holds the optional resident Q4_K (k-quant super-block) copy of the matmul
	// weights, built once by QuantizeQ4K() straight from the GGUF payload (no f32 round
	// trip) and consumed only by the opt-in resident-Q4_K forward path (quant_q4k.go). It
	// is the load+decode+memory lever for QWEN36-NATIVE-PERF-PLAN P1: raw Q4_K streams
	// 0.5625 B/weight (fewer than Q8_0's 1.125 or q4w's 0.625), needs no q8w co-residency,
	// and matches the llama.cpp q4_k_m artifact. nil unless QuantizeQ4K ran; the f32/Q8/Q4_0
	// paths never read it.
	q4kw    map[string]*q4kTensor
	q4khead *q4kTensor // pinned when lm_head is held raw in q4kw; headName() can't see q4kw
	// q4kResidency owns the once-only streamed upload evidence for this model. Keeping the state
	// on the model gives it the same lifetime without a global pointer-key retention map.
	q4kResidency *q4kResidencyState
	// fileWeightBytes is the loaded file's weight payload size (SetFileWeightBytes), the
	// denominator of the resident-vs-file receipt (resident_bytes.go).
	fileWeightBytes int64

	// numaInterleaveLabel caches the verdict of the last ApplyDecodeNUMAInterleave call
	// (#4974) so a later NUMAInterleaveLabel() — e.g. a decode-witness RESULT line — can
	// report the same placement decision without re-walking the resident weight regions.
	// "" ⇒ ApplyDecodeNUMAInterleave has not run on this model yet.
	numaInterleaveLabel string

	// numa owns the NUMA weight replication and barrier-free schedule state.
	numa *numaModelState

	// kqw holds the optional resident Q5_K/Q6_K (k-quant super-block) copy of MoE EXPERT
	// matmul weights, built straight from the GGUF payload (no f32 round trip) for GLM-5.2's
	// mixed-quant UD-Q4_K_M experts and consumed on the host expert seam (residentMatRows ->
	// kQuantMatRows; quant_kquant.go). It is the load-time twin of q4kw for the non-Q4_K
	// experts. nil unless such experts loaded; the f32/Q8/Q4_K paths never read it.
	kqw map[string]*kQuantTensor

	// denseResidentBoundBytes is the declared bounded streamed-dense host working set (0 =
	// unbounded). It is set by QuantBuilder.SetDenseResidentBound from the loader's
	// WithStreamedDenseQ4KWorkingSet decision (#13253) and is the model-level ceiling the shared
	// denseResidentLedger enforces over memoized lazy dense materialization.
	denseResidentBoundBytes int64

	// denseResidentLedger is the model-wide retention accounting for memoized lazy dense
	// materialization, created lazily by denseLedger() only when denseResidentBoundBytes > 0 so
	// the default-off path allocates nothing. See dense_residency_bound.go.
	denseResidentLedger *denseResidentLedger

	// expertCheckpoint is the R5/#5616 tier BELOW the bounded device ring: the per-expert range
	// reader that serves a routed-expert weight ABSENT from q4kw/kqw by faulting exactly that
	// expert's stride out of the fused checkpoint slab. nil unless a loader attached one
	// (SetExpertCheckpoint), and then every routed expert resolves from the resident stores exactly
	// as before — this is an added tier, not a replacement.
	expertCheckpoint *ExpertCheckpointTier
	weightCloser     *weightCloserState
	// hostExpertPacked selects the packed host GEMV for tier-faulted V4.1
	// decode experts (v41_host_expert_packed.go). Zero keeps the f32 triple.
	hostExpertPacked hostExpertPackedConfig
	// presolvedExpertSpill is the graded placement presolved BEFORE the load (SetExpertSpillPlacement).
	// A streamed model has no resident expert stores for ResolveExpertSpillPlacement to walk, so
	// the serve sizes N from the checkpoint index first, loads the tier with that grade, and hands
	// the resolved plan here. nil on every model that was not loaded with a graded placement.
	presolvedExpertSpill *ExpertSpillPlacement

	// v41PrefillFaultBandwidth is the declared routed-expert fault bandwidth (bytes/second) the
	// V4.1 prefill first-token gate may project against, in B/s. 0 (the default) leaves the gate
	// inert so a prefill runs byte-for-byte as before; > 0 lets the prefill path refuse UP FRONT
	// (typed ErrV41PrefillLatency) when the projected first-token latency cannot clear the caller's
	// watchdog window. See v41_prefill_latency_gate.go (fak#13294).
	v41PrefillFaultBandwidth int64
	// v41PrefillFirstTokenWindow is the first-token watchdog window (seconds) the prefill gate must
	// clear. 0 (the default) means no window was declared and the gate never refuses.
	v41PrefillFirstTokenWindow float64

	// q2w holds the optional resident ternary Q2_0 copy of matmul weights, fed the raw
	// GGUF group-128 blocks straight from the loader and consumed by q2MatRows.
	q2w map[string]*q2Tensor
	// prism is the optional Bonsai-2 signed Hadamard activation contract. Only
	// weights explicitly named by the GGUF declaration consume rotated inputs.
	prism *prismHadamardState
	// qwen35TiledOutProj names the GDN out_proj weights held in their native GGUF bytes with
	// the GGUF tiled input-column order; their consumers tile the core first.
	qwen35TiledOutProj map[string]struct{}
	// awqw holds the optional resident AWQ (Activation-aware Weight Quantization) 4-bit
	// copy of the matmul weights, populated by LoadAWQ straight from an AutoAWQ
	// safetensors export and consumed only by the opt-in AWQ path (awq.go). nil unless
	// an AWQ checkpoint was loaded; the f32/Q8/Q4 paths never read it.
	awqw map[string]*awqTensor

	// awqg holds the REAL AutoAWQ group-wise asymmetric 4-bit copy of the matmul
	// weights (per-group scales + 4-bit zeros), populated by LoadAWQ when the export
	// is a genuine qweight/qzeros/scales triple — the format real Llama-2/3 & Qwen2
	// AWQ checkpoints ship. Consumed only by the opt-in AWQ path (awq_group.go); nil
	// unless such a checkpoint was loaded. See awqw for the simplified symmetric stub.
	awqg map[string]*awqGroupTensor

	// gptqw holds optional resident GPTQ weight-only tensors loaded from AutoGPTQ /
	// GPTQModel qweight/qzeros/scales triples. It is consumed only by Session.GPTQ via
	// residentMatRows; the f32/Q8/Q4/Q4_K paths never read it.
	gptqw map[string]*gptqTensor
	// nvfp4w holds resident ModelOpt NVFP4 projections (LoadModelOptNVFP4Dir),
	// served through compute.MatMulNVFP4 by residentMatRowsBase.
	nvfp4w map[string]*nvfp4Weight

	// MLA holds the DeepSeek V2/V3 Multi-head Latent Attention projection geometry
	// when this model uses the MLA kvLayout (issue #25). It is nil for Llama/Qwen
	// models, which keep the default standard per-head kvLayout unchanged — so adding
	// this field does not touch the proven Llama path. modelLayout() consults it to
	// pick standardKVLayout (MLA==nil) vs mlaKVLayout (MLA!=nil).
	MLA *MLAConfig

	// Vision holds the retained CLIP/ViT image-tower weights when a VLM's vision
	// source is loaded (an mmproj GGUF or an inline model.visual.* safetensors set),
	// mirroring MLA as a dedicated sub-struct for a stack the text forward never
	// reads. It is nil for every text-only model — the unchanged default — so the
	// proven decoder path is byte-for-byte untouched. The vision encoder (#4030)
	// consumes it; only a load with RetainVision set (the --mmproj flag, #4032) ever
	// populates it. See vision.go.
	Vision *VisionTower
	// sourceDir anchors V4 lazy expert/index range reads to the admitted snapshot.
	sourceDir string

	// v4ExpertOwners is the per-(Model, Backend) registry of shared V4 routed-expert runtime
	// owners (fak#13479), built lazily by v4ExpertOwnerFor. Sessions attach and detach; each
	// owner is freed exactly once by CloseWeights at model-weight teardown. nil until the first
	// V4 session attaches, so non-V4 models allocate nothing.
	v4ExpertOwners map[compute.Backend]*v4ExpertOwner

	// sharedExpertRings is the per-(Model, Backend) routed-expert ring a serve enables with
	// EnableSharedExpertRing. Sessions on that backend attach at construction and detach at
	// Close; CloseWeights frees each ring once. nil until enabled.
	sharedExpertRings map[compute.Backend]*SharedExpertRing

	// Q2KEmbedding holds the optional resident Q2_K embedding table for native row gathering.
	// When populated, embedRows() refuses whole-table expansion, while native row gathering
	// paths (TokenEmbedding, embedRowsInto, HAL upload) dequantize rows on demand.
	Q2KEmbedding *Q2KEmbedding

	// attnObs is the optional attention-mass witness (#852). nil by default — the
	// unobserved forward pass is byte-identical and allocation-identical. When set via
	// SetAttnObserver, the named attention seams emit a COPY of their post-softmax
	// weights at the softmax seam (emission only; the math is untouched). See
	// attn_observer.go.
	attnObs AttnObserver

	// expertRouteObs is the optional routed-expert touch witness (#4233). nil is the
	// production default, so ordinary routing performs no extra allocation or accounting.
	// The observer is diagnostic only and never changes a pick or eviction policy.
	expertRouteObs ExpertRouteObserver
	// expertRouteEventObs is the positional twin of expertRouteObs: (layer, token,
	// phase, experts) per router decision. See expert_route_trace.go.
	expertRouteEventObs ExpertRouteEventObserver

	// routeObs is the optional per-token MoE expert-routing witness (#2623), the routing
	// analogue of attnObs (#852): when set via SetRouteObserver, route()/glmRoute() emit a
	// COPY of each token's top-k (expert, gate-weight) picks. nil by default — the
	// unobserved forward pass is byte-identical and allocation-identical (emission only,
	// the routing math is untouched). See route_observer.go. Unlike expertRouteObs (which
	// carries expert ids only, for residency replay), routeObs carries the gate weights the
	// per-span expert_hist descriptor needs. routePos is the position, within the sequence
	// chunk the current forward pass processes, of the token whose picks are being emitted;
	// mlpSeq stamps it before each per-token FFN apply and route() reads it. It is only
	// meaningful while routeObs is set (mlpSeq only writes it then), so the off path never
	// touches it.
	routeObs RouteObserver
	routePos int

	// metalObs is the process-wide observability tally for the Metal/CPU routing decision
	// (#12875): a live per-route CPU-fallback count plus the last-observed device-resident
	// Q8/Q6_K weight counts. It exists so /healthz and the startup stamp can report what
	// decode ACTUALLY did at request time instead of replaying a frozen pre-prefill snapshot.
	// It is pure observation — no routing math, kernel selection, or numerics read it — and is
	// lock-free on the hot path (atomic adds), so an unobserved serve is byte- and
	// allocation-identical. Created lazily by metalLive(); see metal_observability.go.
	metalObs *metalLiveState

	// lora is the optional set of active LoRA adapters applied dynamically at the
	// named-projection seam (#291). nil by default — residentMatRows is then
	// byte-identical and allocation-identical. When set via SetLoRA, each named
	// projection adds its active adapters' low-rank delta after the base matvec
	// (decode-time apply, no merged weight copy). See lora.go.
	lora *LoRASet

	// wds is the optional weight-delta layer fronting this model's weight funnel
	// (weightdelta.go): typed, CAS-named, reversible weight-state mutations carrying
	// a monotonic weight-epoch for KV-span accounting. nil by default — WeightEpoch
	// then reports generation 0 over the base-state digest and nothing else changes.
	// Installed explicitly via SetWeightDeltaSource; see weightdelta.go.
	wds *WeightDeltaSource

	// epRanks is the expert-parallel rank count for the routed MoE FFN: the number of
	// expert shards the per-token MoE delta is reduced across (expert_parallel.go). 0/1
	// keep the live forward on the monolith glmMoeFFN (the no-op default — nothing
	// changes for an existing serve); >1 routes routed-expert picks through glmMoeEPFFN,
	// which reduces the per-rank residual partials with one AllReduceSum. The reduction
	// runs through the Collective the serve wires: LocalCollective (single-box, bit-exact)
	// until the device NCCL CollectiveBackend lands, at which point the same plan reduces
	// experts resident across real GPUs. Set via SetExpertParallelRanks from the serve
	// flag; the EP arithmetic is bit-exact vs the monolith at ranks=1 (expert_parallel_test.go).
	epRanks int

	// epColl is the Collective the live decode EP path reduces the per-rank expert partials
	// through (glmMoeEPFFN -> expertParallelGLMMoEDelta). nil keeps the single-box, bit-exact
	// LocalCollective default (an existing serve, or a box with no device collective). The
	// serve sets it to a BackendCollective wrapping the device CollectiveBackend (NCCL) when
	// --expert-parallel N>1 runs on a multi-GPU box, so the decode reduction the serve REQUIRED
	// a device collective for (serve.go's Caps().Collective gate) actually flows across the
	// GPUs instead of being computed host-side. On cpu-ref a BackendCollective is byte-identical
	// to LocalCollective (collective_bridge_test.go), so wiring it changes no host-tested bytes;
	// on NCCL the same call issues a real cross-GPU all-reduce. Set via SetExpertParallelCollective.
	epColl Collective

	// epRank + epRankSet identify THIS process's expert-parallel rank in a SHARDED (multi-
	// process) EP serve, where each rank loaded ONLY its expert band (ggufload.WithExpertShard)
	// and so holds only plan.Shards[epRank]'s experts. When epRankSet, the live MoE forward
	// computes only this rank's band partial (expertParallelRankLocalGLMMoEDelta) and reduces it
	// across the process group through epColl (a distCommCollective) — the residency win #971
	// needs, since no single process holds the full expert set. When epRankSet is FALSE (the
	// default — the setter is never called), the forward keeps the single-process all-band path
	// (expertParallelPartials on a full model), so every existing serve and every bit-exact EP
	// test is byte-for-byte unchanged. epRank is an explicit-flag sentinel, NOT epRank==0: rank 0
	// is a valid sharded rank, so presence must be tracked by epRankSet, not by a zero value.
	// Set via SetExpertParallelRank from the serve's FAK_EP_RANK.
	epRank    int
	epRankSet bool

	// epCoord is rank 0's coordinated-decode driver in a SHARDED EP serve (#4835). When set,
	// every Prefill/Step on this model's sessions first broadcasts the forward it is about to
	// run to the follower ranks, so ONE request produces one tokenize/sample on rank 0 and N
	// local expert contributions — replacing the HTTP mirror that ran the whole request N
	// times. nil (the default, and every non-sharded serve) leaves the forward entry points
	// byte-identical: the hook reads this one nil field and returns. Set via
	// SetEPDecodeCoordinator; follower ranks run RunEPFollower instead and never set it.
	epCoord *EPDecodeCoordinator

	// v41Roles memoizes the DeepSeek V4.1 shared KV/index execution schedule for
	// the model's config (v41_attention.go). The schedule is a pure function of
	// the config, so it is resolved once on first forward and reused. nil until
	// then; the field is never written by a caller and never consulted off the
	// V4.1 path, so every non-V4.1 model is byte-identical with it present (#12896).
	v41Roles map[int]V41AttentionRole

	// v41ExpertsAdmitted holds the inputs of the last successful routed-expert
	// admission loop, so a decode step on unchanged stores skips the per-expert
	// name walk. It is an atomically accessed *v41ExpertAdmitKey; a plain pointer
	// keeps Model copyable.
	v41ExpertsAdmitted unsafe.Pointer

	// v41NameTab is the atomically accessed *v41NameTable of per-layer V4.1
	// tensor names (v41_layer_handles.go). v41NamesOff keeps every name on
	// layerName; tests use it as the reference path.
	v41NameTab  unsafe.Pointer
	v41NamesOff bool
}

// newModel assembles a Model from a built manifest + packed f32 blob, applying
// source-format tensor aliases and then the load-time fused-tensor split
// (Phi qkv_proj / gate_up_proj -> separate q/k/v / gate/up component views)
// before the model is handed to the forward pass. It is the single construction
// point every loader funnels through, so the split rule is applied uniformly and
// exactly once. On a Llama-shaped checkpoint with no aliases and no fused tensor,
// both steps are no-ops, so this path stays bit-identical for non-Phi models.
func newModel(cfg Config, man map[string]tensorMeta, raw []byte) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	if cfg.IsDeepSeekV4() {
		if err := AdmitDeepSeekV4Config(cfg); err != nil {
			return nil, err
		}
	}
	if err := materializeQwen35Tensors(cfg, man); err != nil {
		return nil, err
	}
	if err := validateQwen35MTPLoadArtifact(cfg, man, raw); err != nil {
		return nil, err
	}
	// Segregate the retained inline vision tower (model.visual.*) into Model.Vision
	// BEFORE any other pass sees it, so the decoder manifest below holds only text
	// weights. Only reached when RetainVision is set (the --mmproj flag, #4032);
	// materializeQwen35Tensors drops model.visual.* otherwise, so this is nil for a
	// default text load and the proven decoder path is unchanged.
	var vision *VisionTower
	if RetainVision {
		vt, err := extractQwen35VisionTower(man, raw)
		if err != nil {
			return nil, err
		}
		vision = vt
	}
	if err := materializeTensorAliases(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeGPTNeoXTensors(cfg, man, &raw); err != nil {
		return nil, err
	}
	if err := materializeFalconTensors(cfg, man, &raw); err != nil {
		return nil, err
	}
	if err := materializeMPTTensors(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeMixtralBlockSparseTensors(cfg, man); err != nil {
		return nil, err
	}
	// #934: refuse an unrecognized Gated-DeltaNet/SSM hybrid (fused attn_qkv +
	// per-layer linear_attn/ssm_* core, no self_attn.q_proj) with a typed,
	// named load-time error instead of letting the standard forward panic on a
	// missing self_attn.q_proj.weight mid-request. Must run before
	// splitFusedProjections so the operator gets the arch refusal rather than a
	// misleading fused-tensor row-count mismatch from the GDN in_proj.
	// GLM-5.3-Flash (glm5_next) admits BEFORE this scan: its native forward
	// (glm5next_forward.go) owns the family, so a checkpoint that passes the
	// engine-manifest check loads instead of dying in the generic hybrid
	// refusal; one that does not fails closed with named missing tensors.
	if cfg.GLM5Next {
		if err := validateGLM5NextManifestFor(cfg, man); err != nil {
			return nil, fmt.Errorf("model: glm5_next admission refused: %w", err)
		}
		if err := validateGLM5NextEngineManifest(cfg, man); err != nil {
			return nil, err
		}
	} else if err := refuseUnsupportedHybridArch(cfg, man); err != nil {
		return nil, err
	}
	// Refuse the two Falcon variants whose fused-qkv layout the contiguous split
	// below does not implement (Falcon-40B/180B new_decoder_architecture, and
	// Falcon-RW). Both carry the SAME total row count as the contiguous cut, so
	// splitFusedProjections cannot catch them and would load them silently wrong;
	// this must therefore run before it. See falcon_variant.go.
	if err := refuseUnsupportedFalconVariant(cfg, man); err != nil {
		return nil, err
	}
	if err := splitFusedProjections(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeGPTOSSTensors(cfg, man, &raw); err != nil {
		return nil, err
	}
	if err := splitBatchedMoEExperts(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeMiniMaxSharedExperts(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeNanbeigeSharedWeights(cfg, man); err != nil {
		return nil, err
	}
	m := &Model{Cfg: cfg, manifest: man, raw: raw, Vision: vision}
	recordHostWeightResidency(m)
	return m, nil
}

// Load reads a directory produced by export_oracle.py (config.json, manifest.json,
// weights.f32).
func Load(dir string) (*Model, error) {
	var cfg Config
	if err := readJSON(filepath.Join(dir, "config.json"), &cfg); err != nil {
		return nil, fmt.Errorf("config: %w", err)
	}
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	var man map[string]tensorMeta
	if err := readJSON(filepath.Join(dir, "manifest.json"), &man); err != nil {
		return nil, fmt.Errorf("manifest: %w", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "weights.f32"))
	if err != nil {
		return nil, fmt.Errorf("weights: %w", err)
	}
	if err := validateNativeManifest(man, raw); err != nil {
		return nil, err
	}
	// export_oracle.py writes HF tensors verbatim, so this is an HF-layout checkpoint and
	// takes the same rotary re-layout as the safetensors loaders (cohere_rotary.go).
	return newHFCheckpointModel(cfg, man, raw)
}

// NewFromF32Tensors packs decoded source-format tensors into the same little-endian f32
// raw+manifest layout that Load and LoadSafetensors produce.
func NewFromF32Tensors(cfg Config, tensors []NamedTensorF32) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	man := make(map[string]tensorMeta, len(tensors))
	var raw []byte
	off := 0
	for _, t := range tensors {
		t.Name = v41SourceTensorName(cfg, t.Name)
		if t.Name == "" {
			return nil, fmt.Errorf("model: empty tensor name")
		}
		if _, ok := man[t.Name]; ok {
			return nil, fmt.Errorf("model: duplicate tensor %s", t.Name)
		}
		elems, err := tensorShapeElems(t.Name, t.Shape)
		if err != nil {
			return nil, err
		}
		if elems != len(t.Data) {
			return nil, fmt.Errorf("model: tensor %s has %d values, shape wants %d", t.Name, len(t.Data), elems)
		}
		nbytes := len(t.Data) * 4
		if nbytes/4 != len(t.Data) || off > math.MaxInt-nbytes {
			return nil, fmt.Errorf("model: tensor %s byte size overflows int", t.Name)
		}
		start := len(raw)
		raw = append(raw, make([]byte, nbytes)...)
		for i, v := range t.Data {
			binary.LittleEndian.PutUint32(raw[start+i*4:], math.Float32bits(v))
		}
		shape := append([]int(nil), t.Shape...)
		man[t.Name] = tensorMeta{Dtype: "f32", Shape: shape, Offset: off, Nbytes: nbytes}
		off += nbytes
	}
	return newModel(cfg, man, raw)
}

func tensorShapeElems(name string, shape []int) (int, error) {
	if len(shape) == 0 {
		return 0, fmt.Errorf("model: tensor %s has no dimensions", name)
	}
	n := 1
	for _, d := range shape {
		if d <= 0 {
			return 0, fmt.Errorf("model: tensor %s has invalid dimension %d", name, d)
		}
		if n > math.MaxInt/d {
			return 0, fmt.Errorf("model: tensor %s element count overflows int", name)
		}
		n *= d
	}
	return n, nil
}

// manifestTensor returns a zero-copy []float32 view of the named tensor inside raw, the
// blob its manifest indexes. The blob is little-endian f32 and amd64 is little-endian, so
// the bytes reinterpret directly. A missing name is a load-time contract break, not a
// runtime condition, so it panics; owner prefixes the message ("" for the decoder's own
// weights, "vision tower " for the encoder's) to keep the two crashes distinguishable.
func manifestTensor(manifest map[string]tensorMeta, raw []byte, owner, name string) []float32 {
	meta, ok := manifest[name]
	if !ok {
		panic("model: " + owner + "missing tensor " + name)
	}
	if meta.Nbytes == 0 {
		return nil // an empty view may start at EOF, including an empty blob
	}
	n := meta.Nbytes / 4
	return unsafe.Slice((*float32)(unsafe.Pointer(&raw[meta.Offset])), n)
}

// tensor returns a zero-copy []float32 view of a named weight.
func (m *Model) tensor(name string) []float32 {
	if tensorLookupProbe != nil {
		tensorLookupProbe(tensorLookupManifest)
	}
	return manifestTensor(m.manifest, m.raw, "", name)
}

// has reports whether a tensor is present (e.g. q/k/v bias only exist on Qwen2).
func (m *Model) has(name string) bool {
	if tensorLookupProbe != nil {
		tensorLookupProbe(tensorLookupPresence)
	}
	_, ok := m.manifest[name]
	return ok
}

// hasWeight reports whether a matmul weight is resident in ANY of the stores a
// quantized serve uses: the f32 manifest, the Q8_0 store (q8w), or the raw-resident
// Q4_K store (q4kw). m.has alone only sees the f32 manifest, so on a lean-Q8 or
// resident-Q4_K model (the cuda serve path) a router/dense-MLP weight that was
// quantized at load is invisible to it. ffnForLayer's dense-vs-MoE dispatch keys on
// the PRESENCE of a layer's router (mlp.gate.weight) vs its dense MLP
// (mlp.gate_proj.weight); keying that on m.has would mis-route every layer in a
// quantized model (the weights live in q8w/q4kw), sending a dense first-k layer
// down the MoE path whose router mul then panics in glmDsaWeightHAL. hasWeight is
// the residency-complete presence check that dispatch must use.
func (m *Model) hasWeight(name string) bool {
	if m.has(name) {
		return true
	}
	if name == "model.embed_tokens.weight" && m.Q2KEmbedding != nil {
		return true
	}
	if m.q8w != nil {
		if _, ok := m.q8w[name]; ok {
			return true
		}
	}
	if m.q4kw != nil {
		if _, ok := m.q4kw[name]; ok {
			return true
		}
	}
	if m.kqw != nil {
		if _, ok := m.kqw[name]; ok {
			return true
		}
	}
	if m.q2w != nil {
		if _, ok := m.q2w[name]; ok {
			return true
		}
	}
	if m.gptqw != nil {
		if _, ok := m.gptqw[name]; ok {
			return true
		}
	}
	if m.nvfp4w != nil {
		if _, ok := m.nvfp4w[name]; ok {
			return true
		}
	}
	return false
}

func (m *Model) tensorOptional(name string) []float32 {
	if m.has(name) {
		return m.tensor(name)
	}
	return nil
}

func (m *Model) finalNorm(x []float32) []float32 {
	return normCfg(x, m.tensor("model.norm.weight"), m.tensorOptional("model.norm.bias"), float32(m.Cfg.RMSNormEps), m.Cfg)
}

// embedRows returns the [vocab, hidden] embedding matrix, which is also the tied
// LM-head matrix when TieWordEmbeddings.
func (m *Model) embedRows() []float32 {
	if m.Q2KEmbedding != nil {
		panic(ErrPackedEmbeddingWholeTableRefused)
	}
	return m.tensor("model.embed_tokens.weight")
}

// HasQ2KEmbedding reports whether the model retains a packed Q2_K embedding table.
func (m *Model) HasQ2KEmbedding() bool { return m != nil && m.Q2KEmbedding != nil }

// HasF32 reports whether a named float32 manifest tensor is present.
func (m *Model) HasF32(name string) bool { return m != nil && m.has(name) }

// residentShape returns the [out, in] shape of a named matmul weight resolved
// from whichever store actually carries it: the f32 manifest first, then the
// resident quant stores (q8w/q4w/q4kw/kqw/q2w/gptqw). It returns false when the
// weight is resident in no store. This is the residency-complete twin of
// hasWeight: a caller that must gate on a weight's shape (e.g. the V4.1 forward
// admission) cannot read m.manifest alone, because a quantized serve keeps the
// weight in a store with no manifest entry. A 1-D manifest tensor (norm/bias)
// reports ok=false because it has no [out, in] matmul geometry.
func (m *Model) residentShape(name string) (out, in int, ok bool) {
	if meta, present := m.manifest[name]; present {
		if len(meta.Shape) != 2 {
			return 0, 0, false
		}
		return meta.Shape[0], meta.Shape[1], true
	}
	if qt := m.q8w[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.q4w[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.q4kw[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.kqw[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.q2w[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.gptqw[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.nvfp4w[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if m.v41PackedWKVPresent(name) {
		return 512, 5120, true
	}
	return 0, 0, false
}

// residentHeadName resolves the LM-head tensor name against the store that
// carries it, so a head resident only as a quantized tensor is found instead of
// falling through to the tied-embedding key. It extends headName() (manifest +
// q8w) to the raw-resident stores the V4.1 Q2_K artifact uses (kqw, q4kw, q2w),
// which is what makes the untied quantized output.weight reachable (#13254).
func (m *Model) residentHeadName() string {
	if m.has("lm_head.weight") {
		return "lm_head.weight"
	}
	if m.q8w["lm_head.weight"] != nil ||
		m.q4w["lm_head.weight"] != nil ||
		m.q4kw["lm_head.weight"] != nil ||
		m.kqw["lm_head.weight"] != nil ||
		m.q2w["lm_head.weight"] != nil ||
		m.gptqw["lm_head.weight"] != nil ||
		m.nvfp4w["lm_head.weight"] != nil {
		return "lm_head.weight"
	}
	return "model.embed_tokens.weight"
}

// lmHead returns the [vocab, hidden] output projection. Tied -> the embedding.
func (m *Model) lmHead() []float32 {
	if m.has("lm_head.weight") {
		return m.tensor("lm_head.weight")
	}
	return m.embedRows()
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}
