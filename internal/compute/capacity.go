package compute

import (
	"math"
	"strconv"
	"strings"
	"sync"
)

// capacity.go — the eighth assumption the HAL lifts, at the type level.
//
// internal/compute/compute.go neutralizes SEVEN hardware-SHAPE assumptions (dtype
// monoculture, host-pointer aliasing, x86 build-tag dispatch, synchronous return,
// goroutine parallelism, row-major layout, eager full-RAM residency). All seven describe
// what a device LOOKS like. None describes the one thing every accelerator actually runs
// out of: finite, exhaustible memory. The forward loop, and the layers above it, have no
// way to ASK a backend "how much memory do you have, and will this fit?" — so today a
// device that is too small does not refuse, it PANICS mid-allocation (cuda/metal dalloc),
// and capacity numbers a backend already holds (CUDA totalGlobalMem, Vulkan device-local
// heap size) used to stay outside the HAL contract. Caps.DeviceMemory says only that resident tensors are
// NOT host-addressable (a SHAPE fact); it does not say how MUCH device memory exists.
//
// DeviceCapacity is the eighth lift: the REPORT half of the hardware-capacity bridge. A
// backend that can probe its own ceiling implements it; the helpers below let any caller
// ask the question without knowing the concrete backend, and — critically — they FAIL
// OPEN. A backend that cannot answer (the pure-Go cpu-ref floor, a wasm target, a device
// whose driver does not expose a memory query) reports known=false, and the fit check
// returns FitUnknown ("proceed"), never FitTooBig. So adding the capability never blocks
// a path that worked before; it only lets a backend that KNOWS its limit turn a downstream
// OOM panic into an answerable, typed pre-check.
//
// Honest scope, in the grain of the HAL doc: this lifts the capability into the type
// system, the same way the other seven are lifted "even though only the CPU reference is
// implemented today." It does NOT itself enforce a fit before load, nor spill a span when
// a tier fills — that is the rest of the bridge: a backend reports pressure HERE, the
// cachemeta placement plane (PlanPlacement / TierPressure, already built and tested) plans
// the demote-not-evict move, and an engine adapter performs it. Those planks are tracked
// in docs/explainers/hardware-limits-and-capacity.md; this file ships the first one, the
// one a backend can satisfy from a number it already reads.

// FreeUnknown is the sentinel a DeviceCapacity returns for `free` when the total ceiling is
// known but the currently-allocatable bytes are not probeable or a backend-specific query
// failed. It is negative so it can never be mistaken for a real free-byte count;
// FitsOnDevice falls back to the total ceiling when it sees it (conservative: it treats the
// whole device as the budget rather than guessing).
const FreeUnknown int64 = -1

const maxInt64Uint64 = uint64(1<<63 - 1)

func uint64ToCapInt64(v uint64) int64 {
	if v > maxInt64Uint64 {
		return int64(maxInt64Uint64)
	}
	return int64(v)
}

// MemoryClass names the pool or purpose behind a capacity request. The byte-only
// FitsOnDevice helper remains for legacy callers, but a MemoryPlan preserves the
// distinction operators actually need when a node refuses a request: weights,
// KV-cache residency, DDR/DRAM cache, offload staging, and per-op scratchpad are
// different remedies even when they all consume bytes from the same finite device.
type MemoryClass string

const (
	MemoryUnknown      MemoryClass = "unknown"
	MemoryWeights      MemoryClass = "weights"
	MemoryKVCache      MemoryClass = "kv_cache"
	MemoryDDRCache     MemoryClass = "ddr_cache"
	MemoryOffload      MemoryClass = "offload"
	MemoryScratchpad   MemoryClass = "scratchpad"
	MemoryActivation   MemoryClass = "activation"
	MemorySignalBuffer MemoryClass = "signal_buffer"
)

// MemoryScope says which finite pool a demand consumes. Empty scope means device for backward
// compatibility with older MemoryDemand literals and with the HAL fit checks: a demand must opt
// into host scope before RefuseMemoryPlanIfTooBig stops counting it against device capacity.
type MemoryScope string

const (
	MemoryScopeDevice MemoryScope = "device"
	MemoryScopeHost   MemoryScope = "host"
)

// MemoryDemand is one classed demand in a fit check. Detail is optional human
// context ("gguf-q4k-load", "decode logits", "kv prefill window"); it is never
// parsed by policy code.
type MemoryDemand struct {
	Class       MemoryClass
	Bytes       int64
	Detail      string
	Scope       MemoryScope
	DType       string // optional bounded dtype/storage label ("f32", "q8_0", "mixed"); empty = unknown/not applicable
	EpochDigest string
}

// MemoryPlan is the classed form of "will this fit?" A plan can hold several
// simultaneous demands against one backend capacity: e.g. weights + expected KV +
// scratch. It is intentionally pure data so loaders can build it from headers
// before allocating.
type MemoryPlan []MemoryDemand

// EpochDigest reports the hardware epoch digest associated with this plan, if any.
func (p MemoryPlan) EpochDigest() string {
	for _, d := range p {
		if d.EpochDigest != "" {
			return d.EpochDigest
		}
	}
	return ""
}

// WithEpochDigest returns a copy of the plan with the given epoch digest assigned
// to all demands.
func (p MemoryPlan) WithEpochDigest(digest string) MemoryPlan {
	if p == nil {
		return nil
	}
	out := make(MemoryPlan, len(p))
	for i, d := range p {
		d.EpochDigest = digest
		out[i] = d
	}
	return out
}

// EstimateKVStoreBytes reports the resident bytes required by the compute.KVStore
// layout for tokens cached at once. The HAL KV contract stores three rows per cached
// position per layer: pre-RoPE K (for exact re-positioning on evict), post-RoPE K, and V.
// cfg.Precision (kvprecision.go) selects the dtype + per-row cost of those rows — the F32
// default is three f32 rows; the denser q8 tier quantizes the two attended rows to q8_0 and
// keeps the pre-RoPE K row f32 so evict stays exact. Invalid or incomplete geometry returns
// 0 so callers can fail open when a config does not carry enough evidence for a cache plan.
// cfg.WindowPerLayer, when a layer's window actually bites at this token count, replaces
// the flat NumLayers x tokens layer-slot count with the per-layer sum — see
// windowCappedPositions.
func EstimateKVStoreBytes(cfg KVConfig, tokens int) int64 {
	elemsPerRow := saturatingMulInt64(int64(cfg.NumKVHeads), int64(cfg.HeadDim))
	perTokenPerLayer := cfg.Precision.perTokenPerLayerBytes(elemsPerRow)
	if positions := cfg.windowCappedPositions(tokens); positions >= 0 {
		return saturatingMulInt64(positions, perTokenPerLayer)
	}
	return saturatingMulInt64(int64(cfg.NumLayers), int64(tokens), perTokenPerLayer)
}

// windowCappedPositions is the total token-slots a KV store keeps resident across every
// layer when cfg declares a per-layer attention window: a windowed layer holds
// min(window, tokens) positions (a position older than its window is provably never
// attended to again), a full-attention layer holds all `tokens`.
//
// It returns -1 — "no layer's window bites here" — whenever the answer would equal the
// uniform NumLayers x tokens product, so EstimateKVStoreBytes takes its ORIGINAL
// expression untouched in that case. That is a bit-identity guarantee, not an
// optimization: a config with no window, a window wider than the context, or a window
// slice the caller left nil must produce byte-for-byte the number it produced before this
// path existed, at every precision tier. Layers past the end of WindowPerLayer are read as
// full attention, matching the non-positive "no window" spelling of the entries themselves.
func (cfg KVConfig) windowCappedPositions(tokens int) int64 {
	if tokens <= 0 || cfg.NumLayers <= 0 || len(cfg.WindowPerLayer) == 0 {
		return -1
	}
	total, capped := int64(0), false
	for l := 0; l < cfg.NumLayers; l++ {
		slots := int64(tokens)
		if l < len(cfg.WindowPerLayer) {
			if w := cfg.WindowPerLayer[l]; w > 0 && int64(w) < slots {
				slots, capped = int64(w), true
			}
		}
		total = saturatingAddInt64(total, slots)
	}
	if !capped {
		return -1
	}
	return total
}

// EstimateKVStoreMemoryPlan is the classed form of EstimateKVStoreBytes. The demand's DType
// reflects the tier (f32, or "mixed" for the q8 tier's f32-Kraw + q8_0-K/V layout).
func EstimateKVStoreMemoryPlan(cfg KVConfig, tokens int) MemoryPlan {
	bytes := EstimateKVStoreBytes(cfg, tokens)
	if bytes <= 0 {
		return nil
	}
	return MemoryPlan{{Class: MemoryKVCache, Bytes: bytes, Detail: "hal-kv-store", DType: cfg.Precision.StorageLabel()}}
}

// TransformerScratchConfig is the geometry needed to conservatively plan the f32 transient
// buffers used by the model HAL token path. It is intentionally architecture-small: it names
// only the dimensions that shape the common decoder block buffers.
type TransformerScratchConfig struct {
	HiddenSize       int
	IntermediateSize int
	VocabSize        int
	NumLayers        int
	NumHeads         int
	NumKVHeads       int
	HeadDim          int
	IncludeLogits    bool
}

// EstimateHALTransientMemoryPlan returns classed f32 activation/scratchpad demands for one
// token through the generic HAL path. It is a conservative token-boundary estimate: device
// backends recycle transient op outputs after the token, so this counts the unfused outputs that
// may coexist during a decode step. Incomplete geometry omits the unsupported demand rather than
// inventing a number, preserving the fail-open contract used by the other fit helpers.
func EstimateHALTransientMemoryPlan(cfg TransformerScratchConfig) MemoryPlan {
	var plan MemoryPlan
	if activation := EstimateHALActivationBytes(cfg); activation > 0 {
		plan = append(plan, MemoryDemand{Class: MemoryActivation, Bytes: activation, Detail: "hal-token-activation", DType: F32.String()})
	}
	if scratch := EstimateHALScratchpadBytes(cfg); scratch > 0 {
		plan = append(plan, MemoryDemand{Class: MemoryScratchpad, Bytes: scratch, Detail: "hal-token-scratch", DType: F32.String()})
	}
	return plan
}

// EstimateHALActivationBytes reports the per-token residual plus optional full-logits f32
// output. The served public Step/Prefill contract still materializes full logits for callers
// that request them, even when weights are Q8-resident.
func EstimateHALActivationBytes(cfg TransformerScratchConfig) int64 {
	if cfg.HiddenSize <= 0 {
		return 0
	}
	elems := int64(cfg.HiddenSize)
	if cfg.IncludeLogits && cfg.VocabSize > 0 {
		elems = saturatingAddInt64(elems, int64(cfg.VocabSize))
	}
	return saturatingMulInt64(elems, 4) // f32 bytes
}

// EstimateHALScratchpadBytes reports a conservative per-token sum of f32 transient op outputs
// for the unfused HAL chain: norms, Q/K/V projections, RoPE K copy, attention output, residual
// projection temps, FFN gate/up/SwiGLU, FFN down temp, and final norm. Fused backends may allocate
// less; this number is for safe admission, not a backend-specific profiler.
func EstimateHALScratchpadBytes(cfg TransformerScratchConfig) int64 {
	if cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 || cfg.NumLayers <= 0 ||
		cfg.NumHeads <= 0 || cfg.NumKVHeads <= 0 || cfg.HeadDim <= 0 {
		return 0
	}
	h := int64(cfg.HiddenSize)
	i := int64(cfg.IntermediateSize)
	q := saturatingMulInt64(int64(cfg.NumHeads), int64(cfg.HeadDim))
	kv := saturatingMulInt64(int64(cfg.NumKVHeads), int64(cfg.HeadDim))
	if q <= 0 || kv <= 0 {
		return 0
	}
	perLayerElems := saturatingSumInt64(
		h,  // input RMSNorm
		q,  // q projection
		kv, // raw k projection
		kv, // v projection
		kv, // RoPE k copy for non-AppendKVRoPE backends
		q,  // attention output
		h,  // attention o_proj temp
		h,  // post-attention RMSNorm
		i,  // FFN gate projection
		i,  // FFN up projection
		i,  // SwiGLU output
		h,  // FFN down projection temp
	)
	elems := saturatingAddInt64(saturatingMulInt64(int64(cfg.NumLayers), perLayerElems), h) // final norm
	return saturatingMulInt64(elems, 4)                                                     // f32 bytes
}

// PromptPanelRowBytes is the peak device scratch one prompt-panel row holds while a layer runs:
// the f32 residual row, one layer's f32 per-row transients (input norm, Q/K/V, RoPE copies of Q
// and K, attention context, o_proj, post-attention norm, gate/up/SwiGLU, down), and the int8
// activation codes plus f32 block scales the per-row Q8_0 GEMM quantizes the widest input into.
// Incomplete geometry returns 0.
func PromptPanelRowBytes(cfg TransformerScratchConfig) int64 {
	if cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 || cfg.NumHeads <= 0 || cfg.NumKVHeads <= 0 || cfg.HeadDim <= 0 {
		return 0
	}
	h, i := int64(cfg.HiddenSize), int64(cfg.IntermediateSize)
	q := saturatingMulInt64(int64(cfg.NumHeads), int64(cfg.HeadDim))
	kv := saturatingMulInt64(int64(cfg.NumKVHeads), int64(cfg.HeadDim))
	elems := saturatingSumInt64(
		saturatingMulInt64(5, h),  // residual, input norm, o_proj, post-attention norm, down
		saturatingMulInt64(3, q),  // Q, rotated Q, attention context
		saturatingMulInt64(3, kv), // raw K, rotated K, V
		saturatingMulInt64(3, i),  // gate, up, SwiGLU
	)
	widest := max(h, q, i)
	quant := saturatingAddInt64(widest, saturatingMulInt64(widest/32, 4))
	return saturatingAddInt64(saturatingMulInt64(elems, 4), quant)
}

// PromptPanelChunkTokens sizes one prompt-panel chunk so its peak scratch fits the per-token
// transient demand EstimateHALTransientMemoryPlan already prices, capped at maxTokens. A
// panel chunk therefore never needs memory the context fit did not admit. Incomplete geometry
// returns 1.
func PromptPanelChunkTokens(cfg TransformerScratchConfig, maxTokens int) int {
	return PromptPanelChunkTokensWithHeadroom(cfg, maxTokens, 0)
}

// PromptPanelChunkTokensWithHeadroom is PromptPanelChunkTokens with headroomBytes of
// already-admitted panel scratch added to the transient budget. The headroom must come from a
// fit that priced it (PromptPanelHeadroomDemand); a non-positive headroom is the plain chunk.
func PromptPanelChunkTokensWithHeadroom(cfg TransformerScratchConfig, maxTokens int, headroomBytes int64) int {
	row := PromptPanelRowBytes(cfg)
	budget := EstimateHALTransientMemoryPlan(cfg).Total()
	if maxTokens < 1 || row <= 0 || budget <= 0 {
		return 1
	}
	if headroomBytes > 0 {
		budget = saturatingAddInt64(budget, headroomBytes)
	}
	n := budget / row
	if n < 1 {
		return 1
	}
	if n > int64(maxTokens) {
		return maxTokens
	}
	return int(n)
}

// PromptPanelHeadroomDemand prices the prompt-panel rows a promptTokens-long prefill could run
// beyond the transient-only chunk, given availBytes of device budget the rest of the request
// plan leaves unclaimed. The demand's bytes, passed back as PromptPanelChunkTokensWithHeadroom's
// headroom, yield exactly the priced chunk. It returns nil when the spare budget buys no extra
// row, so a plan with no headroom stays byte-for-byte unchanged.
func PromptPanelHeadroomDemand(cfg TransformerScratchConfig, maxTokens, promptTokens int, availBytes int64) MemoryPlan {
	row := PromptPanelRowBytes(cfg)
	budget := EstimateHALTransientMemoryPlan(cfg).Total()
	if maxTokens < 1 || promptTokens < 1 || row <= 0 || budget <= 0 || availBytes <= 0 {
		return nil
	}
	base := PromptPanelChunkTokens(cfg, maxTokens)
	want := int64(min(maxTokens, promptTokens))
	if n := saturatingAddInt64(budget, availBytes) / row; n < want {
		want = n
	}
	if want <= int64(base) {
		return nil
	}
	bytes := saturatingMulInt64(want, row) - budget
	if bytes <= 0 {
		return nil
	}
	return MemoryPlan{{Class: MemoryScratchpad, Bytes: bytes, Detail: "prompt-panel-headroom", Scope: MemoryScopeDevice, DType: F32.String()}}
}

// DequantGEMMScratchRows is the activation row count at which the CUDA quantized GEMM
// switches from the per-row kernel to the P>=128 dequant + fp16 cuBLAS arm
// (fcuda_q8_matmul_f32 / fcuda_q4k_matmul_f32): below it no dequant scratch is allocated.
const DequantGEMMScratchRows = 128

// DequantScratchBytes reports the peak device scratch one P>=128 quantized GEMM holds for an
// out x in weight: the f32 dequant copy plus one fp16 weight half of the compensated cuBLAS
// arm. It mirrors cudaDequantScratch (cuda_prompt_panel.go) — the allocation whose miss is
// the typed mid-prefill OOM admission must price before launch (raider-fak-arm-oom-20261028).
func DequantScratchBytes(out, in int64) int64 {
	return saturatingMulInt64(out, in, int64(F32.Bytes()+F16.Bytes()))
}

// DequantScratchDemand prices the worst-case P>=128 dequant + fp16 GEMM scratch
// over the decoder-block GEMMs (q/k/v/o projections and gate/up/down) as one device-scope
// scratchpad demand: the largest out x in product among hidden x intermediate, hidden x q,
// and hidden x kv, times the f32 + fp16 weight-copy bytes. Incomplete geometry returns nil so
// the caller's plan stays byte-for-byte unchanged (the fail-open contract every fit helper
// uses); a calculator result alone grants no allocation or hardware readiness.
func DequantScratchDemand(cfg TransformerScratchConfig) MemoryPlan {
	if cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 || cfg.NumHeads <= 0 || cfg.NumKVHeads <= 0 || cfg.HeadDim <= 0 {
		return nil
	}
	width := int64(cfg.IntermediateSize)
	if q := saturatingMulInt64(int64(cfg.NumHeads), int64(cfg.HeadDim)); q > width {
		width = q
	}
	if kv := saturatingMulInt64(int64(cfg.NumKVHeads), int64(cfg.HeadDim)); kv > width {
		width = kv
	}
	bytes := DequantScratchBytes(int64(cfg.HiddenSize), width)
	if bytes <= 0 {
		return nil
	}
	return MemoryPlan{{Class: MemoryScratchpad, Bytes: bytes, Detail: "cuda-prefill-dequant-scratch", Scope: MemoryScopeDevice, DType: "f32+fp16"}}
}

// ExpertParallelLargestBandExperts reports how many experts the BUSIEST rank holds when
// numExperts experts are tiled across `ranks` near-even contiguous bands (the
// model.ExpertParallelPlan / NewTPPlan tiling): ceil(numExperts/ranks). The per-card residency
// fit must clear THIS band, not the average — a node fits an EP-N serve only if its tightest card
// holds the largest band. ranks is clamped to [1, numExperts] (matching ExpertParallelPlan, where
// a rank with no experts is rejected); numExperts<=0 returns 0 (not an MoE config).
func ExpertParallelLargestBandExperts(numExperts, ranks int) int {
	if numExperts <= 0 {
		return 0
	}
	if ranks < 1 {
		ranks = 1
	}
	if ranks > numExperts {
		ranks = numExperts
	}
	return (numExperts + ranks - 1) / ranks
}

// ExpertParallelPerRankWeightBytes is the resident WEIGHT bytes the busiest rank of an
// expert-parallel (EP) serve holds: the replicated non-expert weights (dense FFN + attention +
// router + embeddings — every rank holds the full set, EP shards only the experts) PLUS the
// largest expert band's bytes (totalExpertWeightBytes scaled by the busiest band's share of the
// experts). At ranks=1 it is the whole model (replicated + all experts); as ranks grow the expert
// term shrinks ~1/ranks while the replicated term stays fixed — the exact shape of the EP capacity
// table (why 8×80GB holds GLM-5.2 by EP-8 but a smaller N would not). ranks is clamped to
// [1, numExperts]. Saturating arithmetic, so an overflow can only make the estimate MORE
// conservative (never wrap to a small, falsely-fitting number).
func ExpertParallelPerRankWeightBytes(replicatedWeightBytes, totalExpertWeightBytes int64, numExperts, ranks int) int64 {
	if replicatedWeightBytes < 0 {
		replicatedWeightBytes = 0
	}
	if totalExpertWeightBytes < 0 {
		totalExpertWeightBytes = 0
	}
	band := ExpertParallelLargestBandExperts(numExperts, ranks)
	if band <= 0 || numExperts <= 0 {
		// Not an MoE config (no experts to shard): the whole weight set is replicated per rank.
		return saturatingAddInt64(replicatedWeightBytes, totalExpertWeightBytes)
	}
	// per-rank expert bytes = totalExpertWeightBytes * band / numExperts (busiest card). Multiply
	// before the divide so the integer rounding lands on the band SHARE, not the per-expert size.
	perRankExpert := saturatingMulInt64(totalExpertWeightBytes, int64(band)) / int64(numExperts)
	return saturatingAddInt64(replicatedWeightBytes, perRankExpert)
}

// ExpertParallelPerRankPlan is the classed PER-RANK MemoryPlan for an expert-parallel serve: the
// busiest rank's resident weights (ExpertParallelPerRankWeightBytes) plus any per-rank extra
// demands the caller supplies (KV cache, activation/scratch — EP does NOT shard these; each rank
// runs the full attention + dense path replicated, so they are per-rank constants). Feed it to
// FitsMemoryPlan / RefuseMemoryPlanIfTooBig against the PER-GPU device backend to turn an
// impossible `--expert-parallel N` (e.g. a 434 GiB model at N=4 → ~118 GiB/card > 80 GiB) into a
// typed pre-load refusal instead of an OOM that surfaces only minutes into the weight load. It
// fails OPEN on a backend whose capacity is unknown (cpu-ref, a non-probing device), like every
// other fit helper here. perRankExtra's positive demands are copied through verbatim.
func ExpertParallelPerRankPlan(replicatedWeightBytes, totalExpertWeightBytes int64, numExperts, ranks int, perRankExtra MemoryPlan) MemoryPlan {
	plan := MemoryPlan{}
	if w := ExpertParallelPerRankWeightBytes(replicatedWeightBytes, totalExpertWeightBytes, numExperts, ranks); w > 0 {
		plan = append(plan, MemoryDemand{Class: MemoryWeights, Bytes: w, Detail: "ep-per-rank-weights", DType: "mixed"})
	}
	for _, d := range perRankExtra {
		if d.Bytes > 0 {
			plan = append(plan, d)
		}
	}
	return plan
}

// RuntimeExtraPolicy names the conservative backing slack applied to a
// Qwen3.8 runtime-extras estimate. A policy must be explicit so an integration
// site cannot silently pick a cheap one: an unknown/empty policy is a typed
// capacity-unknown, never an implicit zero-slack plan.
type RuntimeExtraPolicy string

const (
	// RuntimeExtraPolicyNone is the exact logical-byte count: no slice-growth or
	// allocation-rounding slack. It is the declared floor for fixtures that pin
	// exact byte math, not the production reservation default.
	RuntimeExtraPolicyNone RuntimeExtraPolicy = "none"
	// RuntimeExtraPolicyConservative is the production reservation default: it
	// applies a named 2/1 slack (slice growth + allocation rounding) to the
	// retained-history host payload.
	RuntimeExtraPolicyConservative RuntimeExtraPolicy = "conservative"
)

// retainedHistoryRowMetadataBudget / retainedHistoryTokenMetadataBudget are the fixed
// per-row and per-token host metadata terms the retained MTP hidden-history path
// carries alongside the float32 rows (row slice headers plus per-token lineage).
const (
	retainedHistoryRowMetadataBudget   = 24
	retainedHistoryTokenMetadataBudget = 8
)

// Qwen35RuntimeExtraConfig names the explicit inputs of a Qwen3.8 runtime-extras
// reservation: the loaded geometry, the actual prompt/output bound, the Vulkan
// prefill panel's simultaneous width, and the retained-MTP-history mode. Every
// field is supplied by the caller from authoritative geometry — nothing is inferred
// from a runtime side effect, and a caller that cannot bound a required input must
// leave it zero so the estimator returns a typed capacity-unknown rather than a
// silently cheap plan.
type Qwen35RuntimeExtraConfig struct {
	// HiddenWidth is the residual width whose f32 rows the retained history stores.
	HiddenWidth int
	// PlannedTokens is the actual P+O bound the caller will run at.
	PlannedTokens int
	// PanelTokens is the effective simultaneous width of the Vulkan prefill panel
	// (the parked per-layer live set at peak). Zero means the caller has not bound
	// it and no panel term may be produced.
	PanelTokens int

	// RetainedHistory enables the optional retained-MTP-target-history term.
	RetainedHistory bool
	// FullHistoryCopies is the count of coexisting full hidden histories: 3 when a
	// full-prompt cache snapshot participates, 2 without it. Only read when
	// RetainedHistory is true.
	FullHistoryCopies int
	// CheckpointTokens is the partial verification/rollback checkpoint row count;
	// zero when absent. Only read when RetainedHistory is true.
	CheckpointTokens int
	// Policy names the backing slack. Empty/unknown => capacity-unknown.
	Policy RuntimeExtraPolicy

	// AlreadyPricedHALTransientBytes is the HAL transient/scratch already present in
	// the caller's base plan for the SAME overlapping scope. It is only subtracted
	// from the panel term (never from host history bytes), and only to the extent
	// the panel peak exceeds it.
	AlreadyPricedHALTransientBytes int64
}

// ErrRuntimeExtraCapacityUnknown is returned when a required bound or a named
// backing-slack policy is missing. Taxonomy is closed: a missing bound is
// capacity-unknown, not a zero-byte success.
type RuntimeExtraCapacityUnknownError struct {
	Missing string
}

func (e *RuntimeExtraCapacityUnknownError) Error() string {
	return "runtime extras capacity unknown: " + e.Missing
}

// EstimateQwen35RuntimeExtraMemoryPlan prices the two Qwen3.8 runtime terms the
// existing context plan omits: the simultaneous Vulkan prefill-panel peak (device
// scope) and the optional retained-MTP target-hidden history (host scope).
//
// It is a PURE, overflow-safe reservation estimate beside the other capacity
// functions. It deliberately does NOT recount KV, GDN/conv, resident weights or
// generic token scratch already represented in the caller's plan: the panel term
// is reduced by AlreadyPricedHALTransientBytes so integration cannot double count
// overlapping decode/prefill scratch, and the retained-history term is host-scoped
// so it never inflates a device demand.
//
// Invariants:
//  1. The base plan is preserved: with no panel peak above the already-priced
//     transient and retained history disabled, the returned plan is empty.
//  2. The panel peak follows the simultaneous panel width, never the whole-prompt
//     width.
//  3. Disabled retained history contributes zero; enabled history includes
//     coexisting copies, checkpoint rows, metadata and the named backing slack.
//  4. Invalid/overflowing geometry and a missing required bound or policy return
//     an explicit error — never a silently cheap zero-byte plan.
//  5. Scope is preserved: panel is device, retained history is host; a calculator
//     result alone grants no allocation or hardware readiness.
func EstimateQwen35RuntimeExtraMemoryPlan(cfg Qwen35RuntimeExtraConfig) (MemoryPlan, error) {
	if cfg.HiddenWidth <= 0 {
		return nil, &RuntimeExtraCapacityUnknownError{Missing: "hidden width"}
	}
	if cfg.PlannedTokens <= 0 {
		return nil, &RuntimeExtraCapacityUnknownError{Missing: "planned tokens (P+O)"}
	}
	switch cfg.Policy {
	case RuntimeExtraPolicyNone, RuntimeExtraPolicyConservative:
	default:
		return nil, &RuntimeExtraCapacityUnknownError{Missing: "named backing-slack policy"}
	}

	var plan MemoryPlan

	// Panel peak: only the simultaneous live set, and only the excess over scratch
	// the caller already priced for the same scope.
	if cfg.PanelTokens > 0 {
		if cfg.PanelTokens > cfg.PlannedTokens {
			return nil, &RuntimeExtraCapacityUnknownError{Missing: "panel width exceeds planned tokens"}
		}
		panelBytes := saturatingMulInt64(int64(cfg.PanelTokens), int64(cfg.HiddenWidth), 4)
		if panelBytes == maxInt64Cap {
			return nil, &RuntimeExtraCapacityUnknownError{Missing: "panel peak overflows int64"}
		}
		additional := panelBytes - cfg.AlreadyPricedHALTransientBytes
		if additional > 0 {
			plan = append(plan, MemoryDemand{
				Class:  MemoryScratchpad,
				Bytes:  additional,
				Detail: "qwen35-vulkan-prefill-panel-additional",
				Scope:  MemoryScopeDevice,
				DType:  F32.String(),
			})
		}
	} else {
		return nil, &RuntimeExtraCapacityUnknownError{Missing: "prefill panel width"}
	}

	// Retained MTP target-hidden history (host scope).
	if cfg.RetainedHistory {
		if cfg.FullHistoryCopies < 2 {
			return nil, &RuntimeExtraCapacityUnknownError{Missing: "full-history copy count (>=2)"}
		}
		if cfg.CheckpointTokens < 0 {
			return nil, &RuntimeExtraCapacityUnknownError{Missing: "checkpoint token count"}
		}
		perRow := saturatingAddInt64(saturatingMulInt64(int64(cfg.HiddenWidth), 4), retainedHistoryRowMetadataBudget)
		rows := saturatingAddInt64(
			saturatingMulInt64(int64(cfg.FullHistoryCopies), int64(cfg.PlannedTokens)),
			int64(cfg.CheckpointTokens),
		)
		logical := saturatingAddInt64(saturatingMulInt64(rows, perRow), int64(cfg.CheckpointTokens)*retainedHistoryTokenMetadataBudget)
		if logical == maxInt64Cap {
			return nil, &RuntimeExtraCapacityUnknownError{Missing: "retained history overflows int64"}
		}
		bytes := logical
		if cfg.Policy == RuntimeExtraPolicyConservative {
			bytes = saturatingMulInt64(logical, 2)
			if bytes == maxInt64Cap {
				return nil, &RuntimeExtraCapacityUnknownError{Missing: "retained history slack overflows int64"}
			}
		}
		if bytes > 0 {
			plan = append(plan, MemoryDemand{
				Class:  MemoryActivation,
				Bytes:  bytes,
				Detail: "qwen35-mtp-retained-hidden-history",
				Scope:  MemoryScopeHost,
				DType:  F32.String(),
			})
		}
	}

	return plan, nil
}

// maxInt64Cap mirrors the saturating helpers' ceiling so callers can detect a
// saturated (overflowing) estimate and refuse rather than trust it.
const maxInt64Cap = int64(^uint64(0) >> 1)

func saturatingAddInt64(vals ...int64) int64 {
	const maxInt64 = int64(^uint64(0) >> 1)
	var acc int64
	for _, v := range vals {
		if v <= 0 {
			continue
		}
		if acc > maxInt64-v {
			return maxInt64
		}
		acc += v
	}
	return acc
}

func saturatingSumInt64(vals ...int64) int64 {
	return saturatingAddInt64(vals...)
}

func saturatingMulInt64(vals ...int64) int64 {
	const maxInt64 = int64(^uint64(0) >> 1)
	acc := int64(1)
	for _, v := range vals {
		if v <= 0 {
			return 0
		}
		if acc > maxInt64/v {
			return maxInt64
		}
		acc *= v
	}
	return acc
}

// Total returns the non-negative bytes requested by the plan, saturating at int64
// max on overflow so an impossible plan can only become more conservative.
func (p MemoryPlan) Total() int64 {
	return p.totalWhere(func(MemoryDemand) bool { return true })
}

// DeviceTotal returns the bytes in the plan that consume device capacity. Host-scoped
// demands remain in the plan for visibility but do not make a device fit check reject a
// valid offload placement.
func (p MemoryPlan) DeviceTotal() int64 {
	return p.totalWhere(func(d MemoryDemand) bool { return d.DeviceScoped() })
}

// HostTotal returns the bytes in the plan that consume host-side capacity. These demands
// are visible even when the backend cannot report host capacity; in that case the fit check
// fails open rather than pretending host RAM is bounded by the device ceiling.
func (p MemoryPlan) HostTotal() int64 {
	return p.totalWhere(func(d MemoryDemand) bool { return d.ScopeOrDefault() == MemoryScopeHost })
}

func (p MemoryPlan) totalWhere(include func(MemoryDemand) bool) int64 {
	const maxInt64 = int64(^uint64(0) >> 1)
	var total int64
	for _, d := range p {
		if d.Bytes <= 0 || !include(d) {
			continue
		}
		if total > maxInt64-d.Bytes {
			return maxInt64
		}
		total += d.Bytes
	}
	return total
}

func (d MemoryDemand) DeviceScoped() bool {
	return d.Scope == "" || d.Scope == MemoryScopeDevice
}

func (d MemoryDemand) ScopeOrDefault() MemoryScope {
	if d.Scope == "" {
		return MemoryScopeDevice
	}
	return d.Scope
}

// ByClass folds the plan into byte totals per MemoryClass. Negative and zero
// demands are ignored, matching Total.
func (p MemoryPlan) ByClass() map[MemoryClass]int64 {
	out := map[MemoryClass]int64{}
	for _, d := range p {
		if d.Bytes <= 0 {
			continue
		}
		class := d.Class
		if class == "" {
			class = MemoryUnknown
		}
		out[class] += d.Bytes
	}
	return out
}

func cloneMemoryPlan(p MemoryPlan) MemoryPlan {
	if len(p) == 0 {
		return nil
	}
	out := make(MemoryPlan, len(p))
	copy(out, p)
	return out
}

// DeviceCapacity is the OPTIONAL capability a Backend implements to report the finite size
// of the memory it owns. It is discovered the same way every other optional HAL capability
// is (CollectiveBackend, DSASparseBackend): a caller type-asserts the Backend for it and
// cross-checks Caps().CapacityProbe, falling back to "unknown" when it is absent. The CPU
// reference does NOT implement it — host RAM is implicit, and probing it would need the
// syscalls the reference deliberately avoids to stay stdlib-only and wasm-clean — so the
// portable floor correctly reports its capacity as unknown.
type DeviceCapacity interface {
	Backend
	// DeviceMemory reports the device's memory ceiling and current headroom.
	//
	//   known == false : the backend cannot probe its capacity. total/free are
	//                    meaningless; callers MUST treat capacity as unknown and proceed
	//                    (the fail-open contract). This is the portable-floor answer.
	//   known == true  : total > 0 is the hard ceiling in bytes. free is the currently
	//                    allocatable bytes, or FreeUnknown when total is known but free is
	//                    not yet probeable.
	DeviceMemory() (total, free int64, known bool)
}

// HostCapacity is the OPTIONAL companion to DeviceCapacity for host-scoped memory
// demands: CPU-offloaded expert weights, DDR/DRAM cache tiers, and host staging pools.
// Like DeviceCapacity it is trusted only when Caps().HostCapacityProbe is also set, so a
// backend cannot half-advertise a probe. Unknown host capacity fails open.
type HostCapacity interface {
	Backend
	// HostMemory reports the host-side memory ceiling and current headroom available to
	// this backend. FreeUnknown has the same meaning as DeviceMemory.
	HostMemory() (total, free int64, known bool)
}

// FitVerdict is the typed outcome of a capacity pre-check — the answerable form of the
// question a downstream cuda/metal dalloc answers today only by panicking.
type FitVerdict uint8

const (
	// FitUnknown: capacity is not probeable on this backend. Proceed — this is the
	// fail-open verdict that keeps the portable floor and any non-reporting backend
	// working exactly as before the capability existed.
	FitUnknown FitVerdict = iota
	// FitOK: the request fits within the known (headroom-adjusted) budget.
	FitOK
	// FitTooBig: the backend KNOWS the request exceeds its ceiling. A caller can refuse
	// with a sizing message BEFORE the allocation that would otherwise panic.
	FitTooBig
)

// EpochDigest reports the hardware epoch digest associated with this verdict.
func (f FitVerdict) EpochDigest() string {
	return ""
}

// String renders the verdict for logs and refusal messages.
func (f FitVerdict) String() string {
	switch f {
	case FitOK:
		return "ok"
	case FitTooBig:
		return "too_big"
	default:
		return "unknown"
	}
}

// DeviceMemoryInfo reports (total, free, known) for ANY backend, hiding the type-assert.
// It returns known=false unless b both implements DeviceCapacity AND advertises
// Caps().CapacityProbe — the two-part discovery idiom the rest of the HAL uses (the cap
// is the cheap pre-check; the interface is the source of truth, and requiring both means a
// backend cannot half-advertise). A non-reporting backend yields (0, FreeUnknown, false).
func DeviceMemoryInfo(b Backend) (total, free int64, known bool) {
	if b == nil {
		return 0, FreeUnknown, false
	}
	dc, ok := b.(DeviceCapacity)
	if !ok || !b.Caps().CapacityProbe {
		return 0, FreeUnknown, false
	}
	return dc.DeviceMemory()
}

// DeviceCeiling is the OPTIONAL capability a Backend implements to report the STABLE
// device-local capacity its bytes are destined for, as distinct from the VOLATILE free
// headroom DeviceCapacity reports. On a Strix Halo the device-local heap is 84.28 GiB while
// the VK_EXT_memory_budget free reading swings with live VRAM pressure, so a 63.22 GiB
// device-destined dense transit is refused at one reading and admitted - then kernel-OOM-killed
// mid-staging - at another (fak#13186). A device-destined weight-residency plan must be sized
// against the ceiling it lands in, keeping the volatile budget only as the runtime guard for
// the live allocation. Callers discover it the same two-part way as DeviceCapacity (type-assert
// plus Caps().CapacityProbe), so a non-reporting backend falls back byte-for-byte to the
// volatile DeviceMemory() reading.
type DeviceCeiling interface {
	Backend
	// DeviceLocalCeiling reports the immutable device-local capacity in bytes, or known=false
	// when the backend cannot report a stable ceiling. It never returns a volatile headroom.
	DeviceLocalCeiling() (ceiling int64, known bool)
}

// DeviceCeilingInfo reports the STABLE device-local capacity for ANY backend, hiding the
// type-assert. It follows DeviceMemoryInfo's two-part discovery contract (interface plus
// Caps().CapacityProbe) and returns known=false for a nil or non-reporting backend, so callers
// keep the fail-open path and can fall back to the volatile DeviceMemoryInfo reading.
func DeviceCeilingInfo(b Backend) (ceiling int64, known bool) {
	if b == nil {
		return 0, false
	}
	dc, ok := b.(DeviceCeiling)
	if !ok || !b.Caps().CapacityProbe {
		return 0, false
	}
	return dc.DeviceLocalCeiling()
}

// HostMemoryInfo reports host-side capacity for host-scoped memory demands. It follows
// the same two-part discovery contract as DeviceMemoryInfo: interface plus explicit cap
// flag, otherwise unknown/fail-open.
func HostMemoryInfo(b Backend) (total, free int64, known bool) {
	if b == nil {
		return 0, FreeUnknown, false
	}
	hc, ok := b.(HostCapacity)
	if !ok || !b.Caps().HostCapacityProbe {
		return 0, FreeUnknown, false
	}
	return hc.HostMemory()
}

// HostSystemMemoryInfo reports process-host physical memory without requiring a backend.
// It is for host-scoped local caches owned by the process rather than by a HAL backend;
// unsupported platforms return known=false, preserving the fail-open capacity contract.
func HostSystemMemoryInfo() (total, free int64, known bool) {
	return hostSystemMemory()
}

// hostMemoryProbeKnown reports whether this host's memory can be probed at all.
// It is fixed for the process, so Caps reads it once instead of parsing
// /proc/meminfo on every call from the decode path.
var hostMemoryProbeKnown = sync.OnceValue(func() bool {
	_, _, known := hostSystemMemory()
	return known
})

// HostSystemMemory reports process-host physical memory without requiring a backend.
// It is an alias for HostSystemMemoryInfo.
func HostSystemMemory() (total, free int64, known bool) {
	return hostSystemMemory()
}

// DiskInfo reports filesystem total/free bytes for path without requiring a backend.
// It is for disk-tier cache placement against real free space; unsupported platforms or
// inaccessible paths return known=false, preserving the fail-open capacity contract.
func DiskInfo(path string) (total, free int64, known bool) {
	return diskInfo(path)
}

const (
	// DefaultDeviceHeadroomFraction is the canonical fraction of device memory reserved for
	// unmodeled activations, GEMM scratch, and driver pool slack.
	DefaultDeviceHeadroomFraction = 0.15
	// DefaultDeviceHeadroomFloorBytes is the minimum absolute device reserve (1 GiB) so small
	// GPUs do not see their safety margin vanish as a pure percentage.
	DefaultDeviceHeadroomFloorBytes int64 = 1 << 30
	// DefaultHostHeadroomFraction is the canonical fraction of host memory reserved for
	// load-peak overshoot, OS page-cache jitter, and runtime allocations.
	DefaultHostHeadroomFraction = 0.15
	// DefaultHostHeadroomFloorBytes is the minimum absolute host reserve (16 GiB) so offload
	// plans never push the host into critical memory pressure.
	DefaultHostHeadroomFloorBytes int64 = 16 << 30
)

// BudgetAfterHeadroom applies a fit-check headroom fraction to a raw byte budget, reserving that
// fraction for the demands NOT in the checked plan (KV, activations, per-op scratch). A headroom
// outside (0,1) — or a non-positive budget — is returned unchanged. It is the one place the
// headroom arithmetic lives, so the load-time fit checks and the #1046 context auto-sizer (which
// must derive a context that PROVABLY passes the same check) compute byte-identical budgets.
func BudgetAfterHeadroom(budget int64, headroom float64) int64 {
	if budget > 0 && headroom > 0 && headroom < 1 {
		scaled := float64(budget) * (1 - headroom)
		if scaled >= float64(math.MaxInt64) {
			return budget
		}
		return int64(scaled)
	}
	return budget
}

// BudgetAfterHeadroomFloor applies headroom to budget while enforcing a minimum absolute reserve
// of floorBytes. If budget <= 0 or the reserve consumes the entire budget, it returns 0 (never
// negative).
func BudgetAfterHeadroomFloor(budget int64, headroom float64, floorBytes int64) int64 {
	if budget <= 0 {
		return 0
	}
	var reserve int64
	if headroom > 0 && headroom < 1 {
		reserve = budget - BudgetAfterHeadroom(budget, headroom)
	}
	if floorBytes > reserve {
		reserve = floorBytes
	}
	if reserve >= budget {
		return 0
	}
	return budget - reserve
}

// LiveBudgetBase computes the raw budget base from a (total, free, ownResident, known) capacity
// snapshot. When live free is known, ownResident is added back (because the driver/OS free reading
// already excludes this process's resident bytes) and clamped to total so re-checks do not
// double-subtract own residency. Unknown capacity returns 0 (fail-open callers treat <=0 as
// unprobeable); FreeUnknown (<0) falls back conservatively to total.
func LiveBudgetBase(total, free, ownResident int64, known bool) int64 {
	if !known || total <= 0 {
		return 0
	}
	if free < 0 {
		return total
	}
	own := max(ownResident, 0)
	if free > math.MaxInt64-own {
		return total
	}
	base := free + own
	if base > total {
		return total
	}
	return base
}

func fitsWithinReportedMemory(total, free int64, known bool, wantBytes int64, headroom float64) (verdict FitVerdict, avail int64) {
	if wantBytes <= 0 {
		return FitOK, 0
	}
	if !known || total <= 0 {
		return FitUnknown, 0
	}
	budget := free
	if budget < 0 { // FreeUnknown -> fall back to the total ceiling, conservatively
		budget = total
	}
	budget = BudgetAfterHeadroom(budget, headroom)
	if wantBytes <= budget {
		return FitOK, budget
	}
	return FitTooBig, budget
}

// FitsOnDevice answers whether wantBytes can be placed on b's device without exhausting it
// — turning a would-be OOM panic into a typed pre-check. It FAILS OPEN: a backend whose
// capacity is unknown yields FitUnknown (proceed), never FitTooBig, so this never blocks
// the portable floor or a device that cannot report. It fails CLOSED (FitTooBig) only when
// the backend KNOWS the request exceeds its budget.
//
// headroom in [0,1) reserves that fraction of the budget for the bytes that do NOT pass
// through this single check — the KV cache, activations, and per-op scratch — so a model
// that exactly fills weights does not leave zero room to run. A headroom outside [0,1) is
// ignored (treated as 0). The returned avail is the budget the verdict was computed
// against (headroom-applied), so a caller can build a "needs W, have A" message.
//
// When free is FreeUnknown but total is known, the budget is the total ceiling: the check
// can still catch a model that does not fit the WHOLE device, just not one that fits the
// device but not the current free headroom (that needs a live backend-specific
// free-memory probe).
func FitsOnDevice(b Backend, wantBytes int64, headroom float64) (verdict FitVerdict, avail int64) {
	total, free, known := DeviceMemoryInfo(b)
	return FitsCapacity(total, free, known, wantBytes, headroom)
}

// FitsCapacity answers the device-fit question against a REGISTERED or
// previously-measured capacity snapshot instead of probing a live backend.
// It is the offline twin of FitsOnDevice: same verdicts, same fail-open
// contract (known=false yields FitUnknown, never FitTooBig), and the same
// headroom semantics, so a plan checked against a registry row or a saved
// probe is byte-identical to the live check. free may be FreeUnknown to fall
// back to the total ceiling; that is the form an offline machine-fit check
// uses when only the card's registered capacity (an M-GiB card) is known.
func FitsCapacity(total, free int64, known bool, wantBytes int64, headroom float64) (verdict FitVerdict, avail int64) {
	return fitsWithinReportedMemory(total, free, known, wantBytes, headroom)
}

// FitsOnHost answers the same fit question for host-scoped demands. It is intentionally
// opt-in and fail-open: a backend must implement HostCapacity and advertise
// Caps().HostCapacityProbe before host-scoped offload/DDR bytes can refuse a plan.
func FitsOnHost(b Backend, wantBytes int64, headroom float64) (verdict FitVerdict, avail int64) {
	total, free, known := HostMemoryInfo(b)
	return fitsWithinReportedMemory(total, free, known, wantBytes, headroom)
}

// FitsMemoryPlan is FitsOnDevice for a classed memory plan. The verdict is still
// fail-open, but it now checks the demand's scope: device-scoped bytes against the device
// probe, and host-scoped bytes against the host probe only when the backend advertises one.
// Demand classes survive into the FitError and operator surfaces instead of being lost.
func FitsMemoryPlan(b Backend, plan MemoryPlan, headroom float64) (verdict FitVerdict, avail int64) {
	_, verdict, avail, _ = fitsMemoryPlanByScope(b, plan, headroom)
	return verdict, avail
}

func fitsMemoryPlanByScope(b Backend, plan MemoryPlan, headroom float64) (scope MemoryScope, verdict FitVerdict, avail int64, want int64) {
	total, free, known := DeviceMemoryInfo(b)
	return fitsMemoryPlanByScopeWithDevice(b, plan, headroom, total, free, known)
}

// fitsMemoryPlanByScopeWithDevice is fitsMemoryPlanByScope with an INJECTED device snapshot:
// the caller supplies the (total, free, known) already measured instead of re-probing the live
// device. Host-scoped demands still consult the backend, unchanged. This is the scoped core the
// reported-device refusal shares, so a plan sized against one probe is judged against that same
// probe rather than a later, independently-read one.
func fitsMemoryPlanByScopeWithDevice(b Backend, plan MemoryPlan, headroom float64, devTotal, devFree int64, devKnown bool) (scope MemoryScope, verdict FitVerdict, avail int64, want int64) {
	deviceWant := plan.DeviceTotal()
	deviceVerdict, deviceAvail := fitsWithinReportedMemory(devTotal, devFree, devKnown, deviceWant, headroom)
	if deviceVerdict == FitTooBig {
		return MemoryScopeDevice, deviceVerdict, deviceAvail, deviceWant
	}
	hostWant := plan.HostTotal()
	hostVerdict, hostAvail := FitsOnHost(b, hostWant, headroom)
	if hostVerdict == FitTooBig {
		return MemoryScopeHost, hostVerdict, hostAvail, hostWant
	}
	if deviceVerdict == FitUnknown {
		return MemoryScopeDevice, deviceVerdict, deviceAvail, deviceWant
	}
	if hostVerdict == FitUnknown {
		return MemoryScopeHost, hostVerdict, hostAvail, hostWant
	}
	return MemoryScopeDevice, FitOK, deviceAvail, deviceWant
}

// FitError is the typed refusal RefuseIfTooBig returns when a capacity-reporting backend
// KNOWS the requested bytes exceed its device — the answerable form of the allocation that
// would otherwise panic (cuda/metal dalloc) mid-load. It carries the sizing so a caller can
// surface "needs ~W, device has ~A" before a byte is allocated.
//
// It is returned ONLY for FitTooBig. A backend whose capacity is unknown (the pure-Go cpu-ref
// floor, a device that cannot probe) never produces one — RefuseIfTooBig returns nil there, so
// the portable floor and any non-reporting backend load exactly as before the capability added
// this refusal (the fail-open contract from DeviceCapacity, docs/explainers/hardware-limits-
// and-capacity.md Plank 5).
type FitError struct {
	Verdict     FitVerdict // always FitTooBig
	Want        int64      // bytes the caller asked to place in Scope
	Avail       int64      // headroom-adjusted budget the verdict was computed against
	Demands     MemoryPlan // optional classed breakdown of Want
	Scope       MemoryScope
	EpochDigest string
	// SuggestedArms is an optional closed-vocabulary list of offload arms that could admit this
	// request at a lower tier. It is populated ONLY by the serve preflight admission funnel
	// (cmd/fak refuseIfTooBigOnDevice), from data already in scope there; every other producer
	// leaves it empty, so a non-empty slice proves the serve preflight named the arms. The names
	// are advisory: they never change which plan is refused or admitted, and machine-facing code
	// asserts this slice (or errors.Is on the sentinel), never the Error() prose.
	SuggestedArms []string
}

func (e *FitError) Error() string {
	subject := "model"
	if len(e.Demands) > 0 {
		subject = "memory plan " + memoryPlanSummary(e.Demands)
	}
	scope := e.Scope
	if scope == "" {
		scope = MemoryScopeDevice
	}
	msg := "compute: " + subject + " needs " + memSize(e.Want) + ", " + string(scope) + " has " + memSize(e.Avail) +
		" (FitTooBig: request exceeds the reported " + string(scope) + " capacity; capacity pre-check turned a would-be OOM into a typed refusal)"
	if len(e.SuggestedArms) > 0 {
		msg += "; viable offload arm(s): " + strings.Join(e.SuggestedArms, ", ")
	}
	return msg
}

func memoryPlanSummary(plan MemoryPlan) string {
	type key struct {
		class MemoryClass
		scope MemoryScope
	}
	byClassScope := map[key]int64{}
	for _, d := range plan {
		if d.Bytes <= 0 {
			continue
		}
		class := d.Class
		if class == "" {
			class = MemoryUnknown
		}
		byClassScope[key{class: class, scope: d.ScopeOrDefault()}] += d.Bytes
	}
	if len(byClassScope) == 0 {
		return "{}"
	}
	order := []MemoryClass{
		MemoryWeights,
		MemoryKVCache,
		MemoryDDRCache,
		MemoryOffload,
		MemoryScratchpad,
		MemoryActivation,
		MemorySignalBuffer,
		MemoryUnknown,
	}
	seen := map[key]bool{}
	parts := make([]string, 0, len(byClassScope))
	for _, class := range order {
		for _, scope := range []MemoryScope{MemoryScopeDevice, MemoryScopeHost} {
			k := key{class: class, scope: scope}
			if b, ok := byClassScope[k]; ok {
				parts = append(parts, memoryPlanSummaryLabel(class, scope)+"="+memSize(b))
				seen[k] = true
			}
		}
	}
	for k, b := range byClassScope {
		if !seen[k] {
			parts = append(parts, memoryPlanSummaryLabel(k.class, k.scope)+"="+memSize(b))
		}
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

func memoryPlanSummaryLabel(class MemoryClass, scope MemoryScope) string {
	if scope == MemoryScopeHost {
		return string(class) + "(host)"
	}
	return string(class)
}

// memSize renders a byte count in the largest binary unit that keeps at least one of it, so a
// refusal message reads "needs ~4.13 GiB" / "device has ~1.00 MiB" rather than a bare integer.
// It is for human-facing refusal strings only; the exact bytes live on the FitError fields.
func memSize(b int64) string {
	switch {
	case b >= 1<<30:
		return strconv.FormatFloat(float64(b)/float64(1<<30), 'f', 2, 64) + " GiB"
	case b >= 1<<20:
		return strconv.FormatFloat(float64(b)/float64(1<<20), 'f', 2, 64) + " MiB"
	case b >= 1<<10:
		return strconv.FormatFloat(float64(b)/float64(1<<10), 'f', 2, 64) + " KiB"
	default:
		return strconv.FormatInt(b, 10) + " B"
	}
}

// RefuseIfTooBig turns FitsOnDevice's verdict into a typed, fail-open admission decision: it
// returns a *FitError (with the "needs ~W, device has ~A" sizing) ONLY when b knows the
// request exceeds its ceiling (FitTooBig), and nil otherwise — FitOK obviously, and CRUCIALLY
// FitUnknown (a backend that cannot probe, i.e. the cpu-ref floor), so wiring this into a load
// path never blocks a path that worked before. It is the load-time half of the capacity bridge
// (docs/explainers/hardware-limits-and-capacity.md Plank 5): call it with a pre-load
// weight-footprint estimate before the make/append that would otherwise OOM-panic, and a
// capacity-reporting backend turns "too big" into an answerable refusal instead of a panic.
func RefuseIfTooBig(b Backend, wantBytes int64, headroom float64) error {
	verdict, avail := FitsOnDevice(b, wantBytes, headroom)
	if verdict != FitTooBig {
		return nil
	}
	var epochDigest string
	if ep, ok := BackendCurrentEpoch(b); ok {
		epochDigest = ep.Digest
	}
	return &FitError{Verdict: verdict, Want: wantBytes, Avail: avail, Scope: MemoryScopeDevice, EpochDigest: epochDigest}
}

// RefuseMemoryPlanIfTooBig is the class-preserving form of RefuseIfTooBig. It
// returns a FitError only for a known-too-small backend; unknown-capacity backends
// still fail open. The error carries both the total bytes and the original classed
// plan so a caller can render targeted remedies instead of a generic OOM.
func RefuseMemoryPlanIfTooBig(b Backend, plan MemoryPlan, headroom float64) error {
	scope, verdict, avail, want := fitsMemoryPlanByScope(b, plan, headroom)
	if verdict != FitTooBig {
		return nil
	}
	epochDigest := plan.EpochDigest()
	if epochDigest == "" {
		if ep, ok := BackendCurrentEpoch(b); ok {
			epochDigest = ep.Digest
		}
	}
	return &FitError{Verdict: verdict, Want: want, Avail: avail, Demands: cloneMemoryPlan(plan), Scope: scope, EpochDigest: epochDigest}
}

// RefuseMemoryPlanIfTooBigForReportedDevice is the injectable, exported twin of
// RefuseMemoryPlanIfTooBig: the caller supplies an already-measured device memory snapshot
// instead of reading the live device. It exists because a plan is SIZED against one probe and
// JUDGED against another, and free memory drifts between them (Darwin/Linux MemAvailable is
// live); a context auto-sized to fill the first probe then fails the second by a few MiB and the
// serve refuses to launch. Passing the same (total, free, known) the sizing used makes the
// derivation and the admission provably agree. Host-scoped demands still consult the backend and
// the contract stays fail-open: an unknown device capacity can never produce a refusal.
func RefuseMemoryPlanIfTooBigForReportedDevice(b Backend, plan MemoryPlan, total, free int64, known bool, headroom float64) error {
	scope, verdict, avail, want := fitsMemoryPlanByScopeWithDevice(b, plan, headroom, total, free, known)
	if verdict != FitTooBig {
		return nil
	}
	epochDigest := plan.EpochDigest()
	if epochDigest == "" {
		if ep, ok := BackendCurrentEpoch(b); ok {
			epochDigest = ep.Digest
		}
	}
	return &FitError{Verdict: verdict, Want: want, Avail: avail, Demands: cloneMemoryPlan(plan), Scope: scope, EpochDigest: epochDigest}
}

// RefuseMemoryPlanIfTooBigForHost is the NO-BACKEND, host-RAM counterpart of
// RefuseMemoryPlanIfTooBig for the pure-CPU reference serve path, where there is no HAL backend
// to ask its capacity — the weights are copied to ANONYMOUS process RAM, so the only ceiling is
// what the kernel will hand the process. It checks the plan's GRAND total (every demand, device-
// or host-scoped, since on a CPU serve they are all anonymous host RAM) against the process
// host's allocatable memory (HostSystemMemoryInfo → Linux MemAvailable, which already excludes
// hugepage-locked and unreclaimable RAM — the exact ceiling a co-tenant's reserved hugepages
// impose). It is fail-open: a platform that cannot report host memory yields FitUnknown → nil,
// so the load proceeds exactly as before. headroom in [0,1) reserves a fraction of the budget for
// the bytes NOT in the header estimate — the resident-Q4K struct overshoot over the raw-payload
// estimate, gateway/KV init, and MemAvailable jitter while clean cache is evicted during the load.
// Without it the CPU path loads until the host OOM-wedges instead of refusing cleanly (#974).
func RefuseMemoryPlanIfTooBigForHost(plan MemoryPlan, headroom float64) error {
	total, free, known := HostSystemMemoryInfo()
	return refuseMemoryPlanForHostMem(plan, total, free, known, headroom)
}

// RefuseMemoryPlanIfTooBigForReportedHost is the injectable, exported twin of
// RefuseMemoryPlanIfTooBigForHost: callers provide the already-measured host
// memory snapshot instead of reading the live machine. It preserves the same
// fail-open semantics and host-scoped FitError contract, so higher-level
// diagnostics can prove a would-be CPU load refusal without touching a payload.
func RefuseMemoryPlanIfTooBigForReportedHost(plan MemoryPlan, total, free int64, known bool, headroom float64) error {
	return refuseMemoryPlanForHostMem(plan, total, free, known, headroom)
}

// refuseMemoryPlanForHostMem is the injectable core of RefuseMemoryPlanIfTooBigForHost: it takes
// the host (total, free, known) explicitly so the refusal logic is testable without a live
// /proc/meminfo. The FitError's Scope is host, since the demand is anonymous host RAM.
func refuseMemoryPlanForHostMem(plan MemoryPlan, total, free int64, known bool, headroom float64) error {
	want := plan.Total()
	verdict, avail := fitsWithinReportedMemory(total, free, known, want, headroom)
	if verdict != FitTooBig {
		return nil
	}
	return &FitError{Verdict: verdict, Want: want, Avail: avail, Demands: cloneMemoryPlan(plan), Scope: MemoryScopeHost, EpochDigest: plan.EpochDigest()}
}

// RefuseHostScopedPlanIfTooBigForHost is the --cpu-offload-experts counterpart of
// RefuseMemoryPlanIfTooBigForHost (#974, #971). On a BACKED (device) serve with cpu-offloaded MoE
// experts the dense weights live in device VRAM — RefuseMemoryPlanIfTooBig already checks those
// against the device probe — but the routed experts are pinned in ANONYMOUS host RAM, and a device
// backend does NOT advertise HostCapacity, so FitsOnHost(be, …) fails OPEN and the host expert pool
// (~424 GiB for GLM-5.2 Q4_K) is never checked against the box's real free RAM. That gap OOM-kills
// the host (#971 blocker 3): a second concurrent large load, or one load on a contended box,
// exhausts host RAM with no refusal. This checks ONLY the plan's host-scoped subset against the
// PROCESS host's allocatable memory (HostSystemMemoryInfo → Linux MemAvailable), turning a would-be
// OOM into a typed FitTooBig(host) BEFORE the experts are pinned. Because the budget is MemAvailable
// (live free, not the static total), an already-running serve's resident experts shrink it — so this
// also refuses the "second concurrent large load" the issue names. Fail-open: a platform that cannot
// report host memory yields nil and loads exactly as before. headroom in [0,1) reserves a fraction
// for the bytes NOT in the header estimate (the resident-struct overshoot, dense weights transiting
// host buffers during upload, MemAvailable jitter as clean cache is evicted mid-load).
func RefuseHostScopedPlanIfTooBigForHost(plan MemoryPlan, headroom float64) error {
	total, free, known := HostSystemMemoryInfo()
	return refuseHostScopedPlanForHostMem(plan, total, free, known, headroom)
}

// refuseHostScopedPlanForHostMem is the injectable core of RefuseHostScopedPlanIfTooBigForHost: it
// takes the host (total, free, known) explicitly so the refusal is testable without a live
// /proc/meminfo. Unlike refuseMemoryPlanForHostMem (which sums the GRAND total for the pure-CPU
// serve, where every demand is anonymous host RAM), it checks ONLY the host-scoped demands — the
// device-scoped weights of a backed serve live in VRAM, not host RAM — and the FitError carries
// just that host-scoped subset so the refusal names the expert pool, not the VRAM-resident dense.
func refuseHostScopedPlanForHostMem(plan MemoryPlan, total, free int64, known bool, headroom float64) error {
	want := plan.HostTotal()
	verdict, avail := fitsWithinReportedMemory(total, free, known, want, headroom)
	if verdict != FitTooBig {
		return nil
	}
	hostPlan := make(MemoryPlan, 0, len(plan))
	for _, d := range plan {
		if d.Bytes > 0 && d.ScopeOrDefault() == MemoryScopeHost {
			hostPlan = append(hostPlan, d)
		}
	}
	return &FitError{Verdict: verdict, Want: want, Avail: avail, Demands: hostPlan, Scope: MemoryScopeHost, EpochDigest: plan.EpochDigest()}
}

// DeviceAllocError is the typed form of a RUNTIME in-kernel device allocation failure — the
// allocation that actually returned nil, as opposed to FitError's pre-flight refusal. It is
// raised (as a panic, since the failing alloc sits deep below a CGO boundary with no error
// return) by device backend allocation choke points and recovered at the in-kernel decode
// boundary, where it becomes an actionable error instead of crashing the serving goroutine.
//
// It carries the requested size so a caller can render a fak-owned, leak-free message (Bytes is
// fak's own number, never upstream content). The real CUDA cause — a genuine OOM vs a context
// poisoned by a prior async kernel fault — may be printed by the backend shim before nil is
// returned; Site names the allocation choke point that raised it, for the operator log. This
// lives in capacity.go (plain Go, no device build tag) so packages that only import compute for
// its types — e.g. internal/agent — can errors.As it without a GPU build.
type DeviceAllocError struct {
	Bytes int         // the device allocation that failed
	Site  string      // "dalloc" | "dallocManaged" | "evict-scratch" — the choke point that raised it
	Class MemoryClass // weights | kv_cache | offload | scratchpad | activation | unknown
}

func (e *DeviceAllocError) Error() string {
	class := e.DemandClass()
	subject := "device"
	if class != MemoryUnknown {
		subject = string(class)
	}
	site := e.Site
	if site == "" {
		site = "device allocator"
	}
	return "compute: " + subject + " allocation of " + memSize(int64(e.Bytes)) + " failed (" + site +
		"; device allocator returned nil)"
}

func (e *DeviceAllocError) DemandClass() MemoryClass {
	if e == nil || e.Class == "" {
		return MemoryUnknown
	}
	return e.Class
}

// AutotuneCandidate is one kernel candidate evaluated by the tuning path.
type AutotuneCandidate struct {
	ID   string
	Cost int64 // lower wins
}

// SelectAutotuneWinner evaluates candidates with a bounded pool of workers
// (FlashInfer parallel autotune compile pool, PR #3322 - principle only) and
// returns the lowest-cost candidate, ties broken by lowest index. Candidates
// whose eval fails are skipped; ok is false when none succeeds. Selection is
// independent of workers and scheduling, so workers=1 (serial) and workers=N
// pick the same winner. The selection metric is the eval result, unchanged.
func SelectAutotuneWinner(cands []AutotuneCandidate, workers int, eval func(AutotuneCandidate) (int64, error)) (winner AutotuneCandidate, ok bool) {
	if len(cands) == 0 {
		return AutotuneCandidate{}, false
	}
	workers = min(max(workers, 1), len(cands))
	costs := make([]int64, len(cands))
	valid := make([]bool, len(cands))
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				if c, err := eval(cands[i]); err == nil {
					costs[i], valid[i] = c, true
				}
			}
		}()
	}
	for i := range cands {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	best := -1
	for i := range cands {
		if valid[i] && (best < 0 || costs[i] < costs[best]) {
			best = i
		}
	}
	if best < 0 {
		return AutotuneCandidate{}, false
	}
	return cands[best], true
}
