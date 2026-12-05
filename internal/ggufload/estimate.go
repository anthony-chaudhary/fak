package ggufload

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// estimate.go — the load-time device-fit pre-check for the GGUF loader (issue #709; the
// capacity-bridge Plank 5, docs/explainers/hardware-limits-and-capacity.md). The Go load
// paths (WeightSource.QuantModelProfile / QuantModelQ4K) allocate optimistically (the
// make([]byte, ...) in TensorBytes, the dequant buffers); a model too big for the box
// OOM-panics mid-load, losing the sizing context of what was needed. EstimateLoadBytes lifts
// the bytes the loader will demand OFF THE HEADER ALONE (no tensor read, no full load), and
// FitOnDevice turns compute.FitsOnDevice's verdict into a typed refusal BEFORE the allocation
// — fail-open on a backend that cannot probe (cpu-ref), so the portable floor loads exactly
// as before.
//
// EstimateLoadBytes sums each tensor's on-disk block payload (tensorPayloadBytes: the bytes
// the loader must read). For the memory-lean resident paths this is the resident footprint to
// within a small constant factor: the direct-Q4_K path holds those bytes RAW (byte-for-byte
// the ggml layout the forward reads), and the Q8_0 re-quant path's resident bytes are the same
// order (out*in int8 codes + per-block f32 scales). It is therefore a faithful order-of-
// magnitude fit proxy for the lean paths the GGUF loader exists to serve; the f32 dequant path
// (WeightSource.Model / LoadModel) resident is larger (elems*4), so treat it as a lower bound
// there. Either way an oversize model exceeds a small KNOWN ceiling and is refused; an unknown
// ceiling (cpu-ref) never is.

// EstimateLoadBytes reports the GGUF weight payload the loader will read, summed from the
// parsed header's tensor directory WITHOUT reading a single tensor — so a caller can ask
// "will this fit?" before the make/append in QuantModelProfile/QuantModelQ4K. It walks
// s.File.Tensors (the header) and sums each tensor's block payload (tensorPayloadBytes), the
// same sizing TensorBytes uses to allocate its read buffer, so the estimate tracks the real
// allocation rather than guessing. Safe to call right after OpenWeights (which parses only the
// header); it never touches a tensor byte.
func (s *WeightSource) EstimateLoadBytes() (int64, error) {
	var total uint64
	for _, info := range s.File.Tensors {
		n, err := tensorPayloadBytes(info)
		if err != nil {
			return 0, fmt.Errorf("gguf: estimate tensor %s: %w", info.Name, err)
		}
		if total > math.MaxUint64-n {
			return 0, fmt.Errorf("gguf: estimated load bytes overflow uint64")
		}
		total += n
	}
	if total > math.MaxInt64 {
		return 0, fmt.Errorf("gguf: estimated load bytes %d overflow int64", total)
	}
	return int64(total), nil
}

// EstimateF32LoadBytes reports the resident f32 footprint of loading this GGUF through
// LoadModel/WeightSource.Model. Unlike EstimateLoadBytes (the raw/lean payload proxy),
// this counts every tensor by element-count * 4 bytes because the default dequant path
// expands quantized GGUF payloads into f32 resident weights. It is intentionally an
// upper-bound header estimate over the tensor directory; unmapped or later-skipped
// tensors still count, which is the safe direction for a pre-load capacity refusal.
func (s *WeightSource) EstimateF32LoadBytes() (int64, error) {
	var total uint64
	for _, info := range s.File.Tensors {
		elems, err := tensorElems(info)
		if err != nil {
			return 0, fmt.Errorf("gguf: estimate f32 tensor %s: %w", info.Name, err)
		}
		if elems > math.MaxUint64/4 || total > math.MaxUint64-elems*4 {
			return 0, fmt.Errorf("gguf: estimated f32 load bytes overflow uint64")
		}
		total += elems * 4
	}
	if total > math.MaxInt64 {
		return 0, fmt.Errorf("gguf: estimated f32 load bytes %d overflow int64", total)
	}
	return int64(total), nil
}

// EstimateLoadMemoryPlan is the classed form of EstimateLoadBytes. The whole estimate is a
// weights demand because the GGUF loader is admitting resident model weights; KV-cache,
// scratchpad, and offload staging are reserved separately by the caller's headroom or by a
// richer multi-demand plan.
func (s *WeightSource) EstimateLoadMemoryPlan() (compute.MemoryPlan, error) {
	byDType := map[string]uint64{}
	for _, info := range s.File.Tensors {
		n, err := tensorPayloadBytes(info)
		if err != nil {
			return nil, fmt.Errorf("gguf: estimate tensor %s: %w", info.Name, err)
		}
		dtype := ggufTensorDTypeLabel(info.Type)
		if byDType[dtype] > math.MaxUint64-n {
			return nil, fmt.Errorf("gguf: estimated load bytes overflow uint64")
		}
		byDType[dtype] += n
	}
	return ggufMemoryPlanByDType(compute.MemoryWeights, compute.MemoryScopeDevice, "gguf-load", byDType)
}

// ErrQ4KLoadEstimateUnsupported means the requested loader route has no qualified
// transformed-weight estimate. Callers must preserve their previous admission
// policy for that route; malformed supported inputs return other errors.
var ErrQ4KLoadEstimateUnsupported = errors.New("gguf: Q4K load estimate unsupported")

// EstimateQ4KLoadMemoryPlan estimates logical stored weights for dense
// Llama, Qwen2 and Qwen3.5-family native loads using QuantModelQ4KProfileOptions
// storage selection.
// It reads only headers. The result excludes page-rounded allocation capacity,
// staging lifetimes, device copies, KV/GDN state and driver overhead; it is not a
// physical-memory or startup-peak bound. EstimateLoadMemoryPlan remains raw payload.
// EstimateQ4KHostLoadPeak folds the same per-tensor storage
// classification into the host-resident load peak.
func (s *WeightSource) EstimateQ4KLoadMemoryPlan(opts ...Q4KLoadOption) (compute.MemoryPlan, error) {
	byDType := map[string]uint64{}
	hostDenseStreamed := uint64(0)
	_, loadOpts, err := s.walkQ4KLoadStorage(opts, func(st q4kTensorStorage) error {
		if st.streamedBounded {
			if hostDenseStreamed > math.MaxUint64-st.bytes {
				return fmt.Errorf("gguf: streamed-dense estimate bytes overflow")
			}
			hostDenseStreamed += st.bytes
			return nil
		}
		byDType[st.dtype] += st.bytes
		if st.tiedHeadQ8 > 0 {
			const headDType = "native-q8-f32-scales"
			if byDType[headDType] > math.MaxUint64-st.tiedHeadQ8 {
				return fmt.Errorf("gguf: Q4K tied head estimate bytes overflow")
			}
			byDType[headDType] += st.tiedHeadQ8
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	plan, err := ggufMemoryPlanByDType(compute.MemoryWeights, compute.MemoryScopeDevice, "gguf-native-q4k-logical-weights", byDType)
	if err != nil {
		return nil, err
	}
	// Fold the eligible dense Q4_K side into ONE bounded host working-set row charged
	// min(denseSide, workingSet). A zero working set is stream-through and charges nothing; a
	// bound above the dense side is capped by the actual dense bytes, never inflated past what
	// is resident.
	if loadOpts.streamedDenseBounded {
		resident := hostDenseStreamed
		if uint64(loadOpts.streamedDenseBytes) < resident {
			resident = uint64(loadOpts.streamedDenseBytes)
		}
		if resident > math.MaxInt64 {
			return nil, fmt.Errorf("gguf: streamed-dense working set overflows int64")
		}
		if resident > 0 {
			plan = append(plan, compute.MemoryDemand{
				Class:  compute.MemoryOffload,
				Bytes:  int64(resident),
				Detail: "gguf-host-dense-streamed",
				Scope:  compute.MemoryScopeHost,
				DType:  "streamed-resident",
			})
		}
	}
	return plan, nil
}

// q4kStorageKind is the representation the resident-Q4K loader (computeQ4KTensorWork) gives one
// GGUF tensor under a resolved option list.
type q4kStorageKind int

const (
	q4kStoragePackedEmbedding q4kStorageKind = iota + 1 // packed token table kept for row gathers
	q4kStoragePacked                                    // raw super-blocks retained (q4kw / kqw / q2w)
	q4kStorageQ8                                        // dequantized to f32, then native Q8 (q8w)
	q4kStorageF32                                       // dequantized and kept as f32 (builder raw arena)
)

// q4kTensorStorage is one tensor's storage classification, the unit both the logical-weights
// plan (EstimateQ4KLoadMemoryPlan) and the host load peak (EstimateQ4KHostLoadPeak) fold.
type q4kTensorStorage struct {
	info    TensorInfo
	canon   string
	qwenMTP bool
	shape   []int
	payload uint64 // on-disk packed bytes the loader reads
	elems   uint64
	kind    q4kStorageKind
	bytes   uint64 // logical stored bytes for kind
	dtype   string
	// streamedBounded marks an eligible dense k-quant the BOUNDED streamed-dense policy holds as
	// a range descriptor; it is charged to one bounded host working set, not to bytes/dtype.
	streamedBounded bool
	// tiedHeadQ8 is the separate native-Q8 head copy a tied, unpacked embedding also carries.
	tiedHeadQ8 uint64
}

// walkQ4KLoadStorage resolves opts exactly as QuantModelQ4KProfileOptions does and visits every
// materialized tensor, in header order, with the storage the loader selects for it. It is the one
// header-only mirror of the loader's storage selection; estimates fold it rather than re-deriving
// the predicates.
func (s *WeightSource) walkQ4KLoadStorage(opts []Q4KLoadOption, visit func(q4kTensorStorage) error) (model.Config, q4kLoadOptions, error) {
	if s == nil || s.File == nil {
		return model.Config{}, q4kLoadOptions{}, fmt.Errorf("gguf: Q4K estimate requires a weight source")
	}
	cfg, err := s.File.Config()
	if err != nil {
		return cfg, q4kLoadOptions{}, err
	}
	loadOpts, err := resolveQ4KLoadOptions(cfg, opts)
	if err != nil {
		return cfg, loadOpts, err
	}
	fail := func(err error) (model.Config, q4kLoadOptions, error) { return cfg, loadOpts, err }
	prism, err := s.File.PrismHadamardMeta()
	if err != nil {
		return fail(err)
	}
	loadOpts.prismGDNVGrouped = prism != nil && prism.GDNVGrouped
	if prism != nil {
		if embedding, ok := s.Tensor("token_embd.weight"); ok && embedding.Type == TensorPQ2_0 {
			loadOpts.residentPQ2Embedding = true
		}
	}
	standardDense := cfg.ModelType == "llama" || cfg.ModelType == "qwen2"
	if (!cfg.IsQwen35Hybrid() && !standardDense) || cfg.IsMoE() {
		return fail(fmt.Errorf("%w: requires dense Llama, Qwen2 or Qwen3.5-family weights", ErrQ4KLoadEstimateUnsupported))
	}
	if (loadOpts.streamedDenseQ4K && !loadOpts.streamedDenseBounded) || loadOpts.streamedExperts || loadOpts.expertShardSet || model.W3MLPRequested() {
		return fail(fmt.Errorf("%w: streaming, expert shards and W3 selection", ErrQ4KLoadEstimateUnsupported))
	}
	if loadOpts.residentQ2KEmbedding {
		if err := s.validateResidentQ2KEmbedding(cfg); err != nil {
			return fail(err)
		}
	}
	if loadOpts.residentQ4KEmbedding {
		if err := s.validateResidentQ4KEmbedding(cfg); err != nil {
			return fail(err)
		}
	}
	if loadOpts.residentPQ2Embedding {
		if loadOpts.residentQ2KEmbedding || loadOpts.residentQ4KEmbedding {
			return fail(fmt.Errorf("gguf: Prism PQ2_0 embedding conflicts with requested packed embedding format"))
		}
		if err := s.validateResidentPackedEmbedding(cfg, TensorPQ2_0, 128, blockPQ2_0Bytes); err != nil {
			return fail(err)
		}
	}
	if err := s.resolveTiedQ6KEmbedding(cfg, &loadOpts); err != nil {
		return fail(err)
	}
	seen := map[string]bool{}
	qwenMTPSeen := newQwen35MTPSeenWithRetention(cfg, loadOpts.retainMTP)
	if qwenMTPSeen != nil && (cfg.NumMTPLayers() != 1 || cfg.MTPUseDedicatedEmbeddings) {
		return fail(fmt.Errorf("%w: retained MTP requires one shared-embedding layer", ErrQ4KLoadEstimateUnsupported))
	}
	for _, info := range s.File.Tensors {
		canon, qwenMTP := qwen35MTPMaterializationNameWithRetention(info.Name, cfg, loadOpts.retainMTP)
		if qwenMTP {
			if canon == "" {
				continue
			}
		} else {
			if archShipsMTPOrVisionSidecar(cfg.ModelType) && glmMoeDsaMTPOrVisionTensor(info.Name) {
				continue
			}
			var ok bool
			canon, ok = CanonicalTensorNameArch(info.Name, cfg.ModelType)
			if !ok {
				// An unmapped tensor means this checkpoint is outside the qualified
				// transformed-storage route. Leave the caller on its prior
				// conservative raw-payload admission rather than claiming exactness.
				return fail(fmt.Errorf("%w: no canonical mapping for %s", ErrQ4KLoadEstimateUnsupported, info.Name))
			}
			var keep bool
			canon, keep = model.QuantSourceTensorName(cfg, canon)
			if !keep {
				continue
			}
		}
		// Linear-attention QKV/gate names have already resolved to their native
		// storage names. Remaining fused projections need a separate split-shape
		// contract; counting their source shape alone would assume that contract.
		if strings.HasSuffix(canon, ".self_attn.qkv_proj.weight") || strings.HasSuffix(canon, ".mlp.gate_up_proj.weight") {
			return fail(fmt.Errorf("%w: fused projection %s", ErrQ4KLoadEstimateUnsupported, info.Name))
		}
		if seen[canon] {
			return fail(fmt.Errorf("%w: duplicate canonical tensor %s", ErrQ4KLoadEstimateUnsupported, canon))
		}
		seen[canon] = true
		shape, err := modelShapeFromGGUFDims(info.Name, info.Dims)
		if err != nil {
			return fail(err)
		}
		if qwenMTP {
			if err := validateQwen35MTPShape(canon, shape, cfg); err != nil {
				return fail(err)
			}
			wantType, matrix, typeOK := qwen35MTPAllowedType(canon, info.Type)
			if !matrix {
				wantType = TensorF32
				typeOK = info.Type == TensorF32
			}
			if !typeOK {
				return fail(fmt.Errorf("gguf: Qwen MTP tensor %s has type %s, want %s", canon, info.Type, wantType))
			}
			qwenMTPSeen[canon] = true
		}
		payload, err := tensorPayloadBytes(info)
		if err != nil {
			return fail(err)
		}
		elems, err := tensorElems(info)
		if err != nil {
			return fail(err)
		}
		packedEmbedding := info.Name == "token_embd.weight" && (loadOpts.residentQ2KEmbedding || loadOpts.residentQ4KEmbedding || loadOpts.residentPQ2Embedding || loadOpts.residentTiedQ6KEmbedding)
		// The MTP loader preserves its closed Q4/Q6 matrix roles, including
		// reordered q/k, independently of ordinary target residency options.
		// fak#13567: the native-row route keeps qwen35 row-permuted projections packed. It is
		// the loader's own predicate (qwen35NativeRowResident), so the two cannot disagree.
		nativeRows := !qwenMTP && qwen35NativeRowResident(cfg, canon, info.Type, shape, loadOpts)
		// The tiled native out_proj route mirrors the loader's predicate the same way.
		tiledOut := !qwenMTP && qwen35TiledOutProjResident(cfg, canon, info.Type, shape, loadOpts)
		packedQ4 := info.Type == TensorQ4_K && (qwenMTP || nativeRows || tiledOut || model.ResidentQ4KEligible(cfg, canon))
		blockWeights, _, residentable := residentExpertBlockGeometry(info.Type)
		// retainKQuant mirrors the loader's dense k-quant retention predicate in
		// quant_q4k_loader.go byte-for-byte: blanket k-quant residency, the selective Q2_K
		// arm, and the selective Q6_K arm (fak#13310). A Q6-only effect must price eligible
		// Q6_K at packed bytes here, or admission would charge the Q8 fallback while the
		// loader retains the packed tensor.
		retainKQuant := denseKQuantRetained(loadOpts, info.Type)
		packedKQuant := info.Type != TensorQ4_K && residentable &&
			((qwenMTP && (info.Type == TensorQ6_K || info.Type == TensorQ2_K)) || nativeRows || tiledOut || (info.Type == TensorPQ2_0 && prismPQ2ResidentEligible(cfg, canon, loadOpts.prismGDNVGrouped)) ||
				(!qwenMTP && retainKQuant && model.ResidentKQuantEligible(cfg, canon)))
		n, dtype := payload, ggufTensorDTypeLabel(info.Type)
		var kind q4kStorageKind
		switch {
		case packedEmbedding:
			kind = q4kStoragePackedEmbedding
		case packedQ4 || packedKQuant:
			kind = q4kStoragePacked
			if packedQ4 {
				blockWeights = qkK
			}
			if len(shape) != 2 || blockWeights <= 0 || shape[1]%blockWeights != 0 {
				return fail(fmt.Errorf("%w: packed tensor %s shape %v", ErrQ4KLoadEstimateUnsupported, info.Name, shape))
			}
		case len(shape) == 2 && (qwenMTP || model.IsQuantWeight(canon)):
			if shape[1]%32 != 0 {
				return fail(fmt.Errorf("gguf: Q4K estimate tensor %s has invalid Q8 reduction dimension", info.Name))
			}
			kind = q4kStorageQ8
			n, err = estimateNativeQ8LogicalBytes(elems)
			dtype = "native-q8-f32-scales"
		default:
			if elems > math.MaxUint64/4 {
				return fail(fmt.Errorf("gguf: Q4K estimate F32 bytes overflow"))
			}
			kind = q4kStorageF32
			n, dtype = elems*4, compute.F32.String()
		}
		if err != nil {
			return fail(err)
		}
		st := q4kTensorStorage{info: info, canon: canon, qwenMTP: qwenMTP, shape: shape, payload: payload, elems: elems, kind: kind, bytes: n, dtype: dtype}
		// Under the BOUNDED streamed-dense policy, eligible dense k-quant tensors (Q4_K and the
		// #13201 non-Q4_K family Q2_K/Q3_K/Q5_K/Q6_K) stay on disk with range descriptors (the
		// loader's lazyDenseQ4KTensorWork / lazyKQuantTensorWork branches), so they are charged to
		// a single bounded HOST working set rather than the full dense side. denseBoundedEligible
		// is the SAME predicate the loader dispatches on, so the estimate and the loader cannot
		// disagree about which tensors the policy covers. A non-Q4_K type the residency options
		// send to Q8 (denseKQuantRetained false) is not held lazily by the loader either, so it
		// stays on the Q8 device charge above instead of folding into the host working set. A
		// tensor the executing backend's kernel preflight requires device-resident
		// (streamedDensePins, WithStreamedDenseDeviceResident) is excluded from the fold for the
		// same reason: the loader holds it resident, so charging it to the host working set would
		// admit a plan whose kernel operand the HAL spills to managed memory under VRAM pressure.
		if loadOpts.streamedDenseBounded && !loadOpts.streamedDensePins(canon) &&
			denseBoundedEligible(cfg, info.Type, canon) &&
			(info.Type == TensorQ4_K || denseKQuantRetained(loadOpts, info.Type)) {
			st.streamedBounded = true
			if err := visit(st); err != nil {
				return fail(err)
			}
			continue
		}
		// The legacy tied loader keeps F32 embedding rows for gathers and a
		// separate native-Q8 copy for the output head. Charge both allocations.
		// A packed tied Q6_K table (fak#13567) is the head itself: charged once above.
		if cfg.TieWordEmbeddings && canon == "model.embed_tokens.weight" && len(shape) == 2 && !packedEmbedding {
			if shape[1]%32 != 0 {
				return fail(fmt.Errorf("gguf: tied embedding has invalid Q8 reduction dimension"))
			}
			headBytes, err := estimateNativeQ8LogicalBytes(elems)
			if err != nil {
				return fail(err)
			}
			st.tiedHeadQ8 = headBytes
		}
		if err := visit(st); err != nil {
			return fail(err)
		}
	}
	if err := validateQwen35MTPMaterialized(qwenMTPSeen); err != nil {
		return fail(err)
	}
	return cfg, loadOpts, nil
}

// q4kExpandedUpperBoundDetail labels the rows EstimateQ4KLoadExpandedMemoryPlan returns, so a
// sizing report can tell the conservative expanded bound from the option-exact logical estimate.
const q4kExpandedUpperBoundDetail = "gguf-native-q4k-expanded-upper-bound"

// EstimateQ4KLoadExpandedMemoryPlan is the conservative UPPER BOUND of the resident-Q4K loader's
// weight footprint, for a host-memory sizing decision that must never undercharge what the loader
// can materialize. EstimateQ4KLoadMemoryPlan prices every eligible dense non-Q4_K k-quant/IQ
// matmul weight at its PACKED payload whenever the option list leaves dense k-quant residency on
// (the resolveQ4KLoadOptions default). Whether the loader actually keeps those tensors packed is a
// backend/option decision the header does not carry: every backend-bearing caller passes
// WithDenseKQuantResident(false), and then computeQ4KTensorWork dequantizes each such tensor and
// the QuantBuilder stores it as native Q8 (estimateNativeQ8LogicalBytes, 1.125 B/weight) -- for the
// 27B UD-Q2_K_XL header that is 30.87 GiB resident against a 17.92 GiB packed estimate (and 9.14
// GiB on disk). A context auto-sizer charging the packed figure admitted a KV cache that, added to
// the expanded resident weights, overran physical RAM.
//
// The bound re-runs the SAME per-tensor accounting with every dense k-quant retention option forced
// off, i.e. the loader's own expansion branch; per tensor native Q8 (1.125 B/weight) dominates
// every packed encoding the loader can retain (the densest, Q8_0, is 1.0625 B/weight), so the
// forced-off plan is never below the option-exact one. Packed embedding options are kept as passed
// (they are validated artifact selections, not backend capability guesses).
//
// When the transformed-storage estimate is unqualified (ErrQ4KLoadEstimateUnsupported) the
// historical fallback was the ON-DISK payload, a lower bound for any tensor the loader expands. For
// a DENSE checkpoint the bound is instead the larger of the raw payload and the lean-Q8 arm's
// element-based charge (EstimateQ8LoadMemoryPlan: every quant matmul weight at native Q8, every
// other tensor at F32), which dominates each loader outcome for a dense tensor. A MoE checkpoint
// keeps the raw-payload policy: its routed-expert bulk is held raw by the loader, and an
// element-based charge would inflate it ~2x.
func (s *WeightSource) EstimateQ4KLoadExpandedMemoryPlan(opts ...Q4KLoadOption) (compute.MemoryPlan, error) {
	if s == nil || s.File == nil {
		return nil, fmt.Errorf("gguf: Q4K expanded estimate requires a weight source")
	}
	forced := append(append([]Q4KLoadOption(nil), opts...),
		WithDenseKQuantResident(false), WithDenseQ2KResident(false), WithDenseQ6KResident(false), WithDenseQ5KResident(false))
	plan, err := s.EstimateQ4KLoadMemoryPlan(forced...)
	if errors.Is(err, ErrQ4KLoadEstimateUnsupported) {
		cfg, cerr := s.File.Config()
		if cerr != nil {
			return nil, cerr
		}
		raw, rerr := s.EstimateLoadMemoryPlan()
		if rerr != nil || cfg.IsMoE() {
			return raw, rerr
		}
		q8, qerr := s.EstimateQ8LoadMemoryPlan()
		if qerr != nil {
			return nil, qerr
		}
		if q8.Total() > raw.Total() {
			return q8, nil
		}
		return raw, nil
	}
	if err != nil {
		return nil, err
	}
	for i := range plan {
		if plan[i].Detail == "gguf-native-q4k-logical-weights" {
			plan[i].Detail = q4kExpandedUpperBoundDetail
		}
	}
	return plan, nil
}

// denseBoundedEligible is the ONE bounded-dense eligibility predicate, shared by BOTH the
// non-MoE fold in EstimateQ4KLoadMemoryPlan and the MoE fold in
// EstimateMoEBoundedDenseHostMemoryPlan, and mirrored EXACTLY by the loader's dispatch in
// quant_q4k_loader.go. canon is a canonical tensor name (the output of
// CanonicalTensorNameArch -> QuantSourceTensorName, which the caller has already applied).
//
// It admits a dense matmul weight whose GGUF type the loader can hold as a lazy range:
//
//   - TensorQ4_K (the original bounded route), gated on model.ResidentQ4KEligible; and
//   - the non-Q4_K dense k-quants Q2_K/Q3_K/Q5_K/Q6_K (#13201), gated on
//     model.ResidentKQuantEligible, which the loader reaches through the lazy k-quant store.
//
// Everything else - F32/F16, the legacy 32-weight blocks, the IQ family, and any tensor whose
// canonical name fails the identity-normalization gate (including the MoE routed-expert blobs,
// which CanonicalTensorNameArch does not map) - is non-eligible and stays on the raw device
// charge, so the fail-closed direction is preserved. This single predicate is what keeps the
// estimate and the loader from drifting about which tensors the bounded policy covers.
func denseBoundedEligible(cfg model.Config, t TensorType, canon string) bool {
	switch t {
	case TensorQ4_K:
		return model.ResidentQ4KEligible(cfg, canon)
	case TensorQ2_K, TensorQ3_K, TensorQ5_K, TensorQ6_K:
		return model.ResidentKQuantEligible(cfg, canon)
	}
	return false
}

// EstimateMoEBoundedDenseHostMemoryPlan is the MoE-capable sibling of the bounded
// streamed-dense fold inside EstimateQ4KLoadMemoryPlan (fak#13200). EstimateQ4KLoadMemoryPlan
// refuses EVERY MoE checkpoint by name (cfg.IsMoE()), so UnifiedHostResidencyPlan's
// streamedDenseBounded branch used to fall back to EstimateLoadMemoryPlan() - the raw
// full-payload charge - and SILENTLY discarded the declared bounded dense working set. For the
// pinned V4.1 Q2_K artifact that means the eligible dense side is charged at its full on-disk
// size whenever it is routed through the MoE guard, which defeats the declared bound.
//
// This helper charges the SAME accounting EstimateLoadMemoryPlan would (every tensor's raw
// header payload, so the fail-closed direction is preserved) EXCEPT the eligible dense Q4_K
// tensors, which are moved OUT of the device charge and folded into ONE bounded host working-set
// row charged min(denseEligibleBytes, bound). The eligible predicate is byte-for-byte the
// loader's lazyDenseQ4KTensorWork gate - CanonicalTensorNameArch -> model.QuantSourceTensorName
// -> (info.Type == TensorQ4_K && model.ResidentQ4KEligible) - so the estimate and the loader
// cannot disagree about which tensors the policy covers. A tensor with no canonical mapping
// (the MoE routed-expert blobs, whose 1->E split this plan deliberately does not model) is
// non-eligible and stays in the raw device charge exactly as before: the routed-expert side is
// governed by the separate streamedExperts policy, which UnifiedHostResidencyPlan checks first.
//
// bound < 0 is refused by name; bound == 0 is stream-through (zero dense host residency). A
// bound above the dense side is capped by the actual eligible bytes, never inflated past what is
// resident. The returned plan carries the SAME "gguf-load" raw device rows EstimateLoadMemoryPlan
// emits, so a genuinely unfit dense remainder still refuses fail-closed against the device
// aperture.
func (s *WeightSource) EstimateMoEBoundedDenseHostMemoryPlan(bound int64) (compute.MemoryPlan, error) {
	if s == nil || s.File == nil {
		return nil, fmt.Errorf("gguf: MoE bounded dense estimate requires a weight source")
	}
	if bound < 0 {
		return nil, fmt.Errorf("gguf: streamed-dense host working set %d is negative", bound)
	}
	cfg, err := s.File.Config()
	if err != nil {
		return nil, err
	}
	byDType := map[string]uint64{}
	var denseEligible uint64
	for _, info := range s.File.Tensors {
		n, err := tensorPayloadBytes(info)
		if err != nil {
			return nil, fmt.Errorf("gguf: estimate tensor %s: %w", info.Name, err)
		}
		// Mirror the bounded dense fold's eligibility gate exactly: a canonical name resolved
		// through the qwen35 source chain that is a RAW-identity dense k-quant matmul weight
		// (Q4_K, or the #13201 Q2_K/Q3_K/Q5_K/Q6_K family) is what the loader holds as a lazy
		// dense range. Everything else - including the MoE routed-expert blobs, which
		// CanonicalTensorNameArch deliberately does not map - is charged to device at its raw
		// payload, the pre-existing conservative accounting.
		if canon, ok := CanonicalTensorNameArch(info.Name, cfg.ModelType); ok {
			if resolved, keep := model.QuantSourceTensorName(cfg, canon); keep &&
				denseBoundedEligible(cfg, info.Type, resolved) {
				if denseEligible > math.MaxUint64-n {
					return nil, fmt.Errorf("gguf: MoE bounded dense estimate bytes overflow")
				}
				denseEligible += n
				continue
			}
		}
		dtype := ggufTensorDTypeLabel(info.Type)
		if byDType[dtype] > math.MaxUint64-n {
			return nil, fmt.Errorf("gguf: MoE bounded dense estimated load bytes overflow uint64")
		}
		byDType[dtype] += n
	}
	plan, err := ggufMemoryPlanByDType(compute.MemoryWeights, compute.MemoryScopeDevice, "gguf-load", byDType)
	if err != nil {
		return nil, err
	}
	resident := denseEligible
	if uint64(bound) < resident {
		resident = uint64(bound)
	}
	if resident > math.MaxInt64 {
		return nil, fmt.Errorf("gguf: MoE bounded dense working set overflows int64")
	}
	if resident > 0 {
		plan = append(plan, compute.MemoryDemand{
			Class:  compute.MemoryOffload,
			Bytes:  int64(resident),
			Detail: "gguf-host-dense-streamed",
			Scope:  compute.MemoryScopeHost,
			DType:  "streamed-resident",
		})
	}
	return plan, nil
}

func estimateNativeQ8LogicalBytes(elems uint64) (uint64, error) { // Native stored scales are F32; GGUF Q8_0 wire scales are F16.
	const residentBlockBytes = 32 + 4
	if elems > (math.MaxUint64-31)/residentBlockBytes {
		return 0, fmt.Errorf("gguf: estimated q8 load bytes overflow uint64")
	}
	return (elems*residentBlockBytes + 31) / 32, nil
}

// EstimateExpertParallelLoadMemoryPlan estimates the resident per-rank GGUF weight plan for an
// expert-parallel MoE load. Non-expert tensors are replicated on every rank; batched routed-expert
// blobs are charged only for the busiest rank's contiguous expert band. The estimate is header-only
// like EstimateLoadMemoryPlan: it reads no tensor payloads, and it preserves dtype rows so the
// capacity refusal still names the storage mix.
func (s *WeightSource) EstimateExpertParallelLoadMemoryPlan(ranks int) (compute.MemoryPlan, error) {
	if ranks <= 1 {
		return s.EstimateLoadMemoryPlan()
	}
	cfg, err := s.File.Config()
	if err != nil {
		return nil, err
	}
	if !archUsesGGUFBatchedMoEExperts(cfg.ModelType) || cfg.NumExperts <= 0 {
		return s.EstimateLoadMemoryPlan()
	}
	if _, err := model.ExpertParallelPlan(cfg.NumExperts, ranks); err != nil {
		return nil, err
	}
	band := compute.ExpertParallelLargestBandExperts(cfg.NumExperts, ranks)
	replicatedByDType := map[string]uint64{}
	expertByDType := map[string]uint64{}
	for _, info := range s.File.Tensors {
		if glmMoeDsaSkipGGUFTensorForType(cfg.ModelType, info.Name) {
			continue
		}
		n, err := tensorPayloadBytes(info)
		if err != nil {
			return nil, fmt.Errorf("gguf: estimate expert-parallel tensor %s: %w", info.Name, err)
		}
		shardedExpert := false
		if _, _, ok := glmMoeDsaBatchedExpert(info.Name); ok {
			n, err = scaleExpertBandBytes(n, band, cfg.NumExperts)
			if err != nil {
				return nil, fmt.Errorf("gguf: estimate expert-parallel tensor %s: %w", info.Name, err)
			}
			shardedExpert = true
		}
		dtype := ggufTensorDTypeLabel(info.Type)
		byDType := replicatedByDType
		if shardedExpert {
			byDType = expertByDType
		}
		if byDType[dtype] > math.MaxUint64-n {
			return nil, fmt.Errorf("gguf: estimated expert-parallel load bytes overflow uint64")
		}
		byDType[dtype] += n
	}
	replicated, err := ggufMemoryPlanByDType(compute.MemoryWeights, compute.MemoryScopeDevice, "gguf-ep-replicated-load", replicatedByDType)
	if err != nil {
		return nil, err
	}
	sharded, err := ggufMemoryPlanByDType(compute.MemoryWeights, compute.MemoryScopeDevice, "gguf-ep-routed-expert-shard", expertByDType)
	if err != nil {
		return nil, err
	}
	return append(replicated, sharded...), nil
}

func scaleExpertBandBytes(total uint64, band, experts int) (uint64, error) {
	if band <= 0 || experts <= 0 {
		return 0, nil
	}
	num, den := uint64(band), uint64(experts)
	q, r := total/den, total%den
	if q > math.MaxUint64/num {
		return 0, fmt.Errorf("expert band byte estimate overflows uint64")
	}
	out := q * num
	if r == 0 {
		return out, nil
	}
	if r > math.MaxUint64/num {
		return 0, fmt.Errorf("expert band byte estimate overflows uint64")
	}
	rem := r * num
	add := rem / den
	if rem%den != 0 {
		add++
	}
	if out > math.MaxUint64-add {
		return 0, fmt.Errorf("expert band byte estimate overflows uint64")
	}
	return out + add, nil
}

// RoutedExpertActiveSet is the header-only MoE active-set Lane F (#3074) pins from the witnessed
// GGUF header. It closes BOTH roofline inputs the ceiling doc had only ESTIMATED:
//
//   - active-bytes/token — the single-stream decode divisor. RoutedResident is the resident bytes
//     of ALL routed experts (the full unsharded band — for GLM-5.2 UD-Q4_K_M ~414 GiB across 256
//     experts, i.e. PerExpert ~1.619 GiB; the 51.80 GiB EP-8 figure is one rank's 32-expert shard,
//     not the whole band). ActivePerToken = K × PerExpert is the routed stream a token pulls;
//     ActiveBytesPerToken adds the NonExpertResident (attention / dense / shared-expert / router /
//     embedding) stream, so it is the full per-token byte divisor (an UPPER BOUND — the true decode
//     stream is a little lower, since the token-embedding read is a gather, not a full sweep).
//     ActiveBytesPerTokenSwept applies exactly that correction: when embeddings are UNTIED it drops
//     the input token_embd table (a get_rows gather, not swept), giving the header-tight sweep.
//   - active-params/token — the FLOP divisor. Params are element counts (tensorElems), quant-
//     independent: PerExpertParams = RoutedParams / NumExperts, and ActiveParamsPerToken =
//     K × PerExpertParams + NonExpertParams.
//
// Everything here is DERIVED header arithmetic, not the box-side per-op byte trace; the per-op trace
// remains the separate GPU witness. The two active-*/token fields are 0 until K (expert_used_count)
// is present in the header — the one scalar this derivation waits on.
type RoutedExpertActiveSet struct {
	NumExperts     int   // expert_count
	ExpertsUsed    int   // expert_used_count (K); 0 when the header omits it (active-*/token pending)
	MoELayers      int   // distinct block ordinals carrying a batched routed-expert tensor — the DENOMINATOR that turns the whole-model routed band into a per-layer one (a hybrid checkpoint's dense prefix carries none, so this is not block_count)
	RoutedResident int64 // sum of every batched routed-expert tensor payload (all experts, unsharded)
	PerExpert      int64 // RoutedResident / NumExperts — one expert's resident bytes across every MoE layer
	ActivePerToken int64 // K × PerExpert — routed-expert bytes a decoded token streams (0 when K unread)

	RoutedParams         int64 // routed-expert element count (all experts, unsharded)
	PerExpertParams      int64 // RoutedParams / NumExperts
	NonExpertResident    int64 // resident bytes of every LOADED tensor that is NOT a batched routed expert
	NonExpertParams      int64 // element count of every non-routed tensor
	ActiveBytesPerToken  int64 // ActivePerToken + NonExpertResident — full per-token divisor, UPPER BOUND (0 when K unread)
	ActiveParamsPerToken int64 // K × PerExpertParams + NonExpertParams (0 when K unread)

	// HostGatheredResident is the on-disk bytes of tensors the forward reads row-wise from the
	// checkpoint instead of holding as weights: the DeepSeek-V4.1 packed Engram tables
	// (blk.<L>.engram_embd.weight, ~30 GiB each on the Q2_K Flash checkpoint). The loader drops
	// them (glmMoeDsaSkipGGUFTensorForType) and rows are decoded on device after a host gather,
	// so they are never device-resident and are excluded from NonExpertResident; a host-scoped
	// plan charges their page working set instead. MTP/vision sidecars the loader also drops are
	// in neither field: they are never read.
	HostGatheredResident int64

	// Embedding-gather correction (the one named looseness in the ActiveBytesPerToken UPPER BOUND).
	// The input token-embedding is read by a get_rows GATHER at decode — one row (~hidden bytes) per
	// token, not the whole [vocab×hidden] table — yet the full table sits in NonExpertResident. When
	// embeddings are UNTIED (a distinct output.weight/lm_head carries the output projection, which IS
	// swept per token), that table is counted but not swept, so the upper bound overcounts it.
	InputEmbedResident       int64 // token_embd.weight resident bytes (0 if absent from the header)
	InputEmbedGather         int64 // bytes subtracted for the input-embedding gather: InputEmbedResident when UNTIED, else 0 (tied ⇒ the table IS the swept output projection, no saving)
	ActiveBytesPerTokenSwept int64 // ActiveBytesPerToken − InputEmbedGather — the header-tight per-token sweep (≤ the upper bound). 0 when K unread.
}

// RoutedExpertActiveSet derives the Lane F (#3074) active-set from the header alone — it reads NO
// tensor payloads. In one pass over the parsed tensor directory it sums, per tensor, the on-disk
// block payload (tensorPayloadBytes) and the element count (tensorElems), splitting each into the
// batched routed-expert band (the tensors EstimateExpertParallelLoadMemoryPlan shards) and the
// non-expert remainder (attention / dense / shared-expert / router / embedding). Dividing the routed
// band by expert_count gives per-expert resident bytes and params; multiplying by expert_used_count
// (K) gives the routed stream a single decoded token pulls — K experts fire per MoE layer and the
// summed band already spans every MoE layer, so K×(band/experts) is the whole active routed stream.
// Adding the non-expert remainder yields active-bytes/token and active-params/token, the two divisors
// the GPU-server roofline had only ESTIMATED; the live per-op trace remains the separate box-side
// witness. ok=false for a model with no batched expert axis (non-MoE, or an arch that does not carry
// routed experts as batched GGUF blobs).
func (s *WeightSource) RoutedExpertActiveSet() (RoutedExpertActiveSet, bool, error) {
	cfg, err := s.File.Config()
	if err != nil {
		return RoutedExpertActiveSet{}, false, err
	}
	if !archUsesGGUFBatchedMoEExperts(cfg.ModelType) || cfg.NumExperts <= 0 {
		return RoutedExpertActiveSet{}, false, nil
	}
	var routedBytes, routedElems, totalBytes, totalElems, inputEmbedBytes, hostGathered uint64
	moeLayers := map[int]struct{}{}
	for _, info := range s.File.Tensors {
		n, err := tensorPayloadBytes(info)
		if err != nil {
			return RoutedExpertActiveSet{}, false, fmt.Errorf("gguf: active-set tensor %s: %w", info.Name, err)
		}
		if glmMoeDsaSkipGGUFTensorForType(cfg.ModelType, info.Name) {
			if archIsDeepSeek41(cfg.ModelType) && deepseek41EngramTableTensor(info.Name) {
				if hostGathered > math.MaxUint64-n {
					return RoutedExpertActiveSet{}, false, fmt.Errorf("gguf: active-set host-gathered total overflows uint64")
				}
				hostGathered += n
			}
			continue
		}
		e, err := tensorElems(info)
		if err != nil {
			return RoutedExpertActiveSet{}, false, fmt.Errorf("gguf: active-set tensor %s: %w", info.Name, err)
		}
		if totalBytes > math.MaxUint64-n || totalElems > math.MaxUint64-e {
			return RoutedExpertActiveSet{}, false, fmt.Errorf("gguf: active-set totals overflow uint64")
		}
		totalBytes += n
		totalElems += e
		if layer, _, ok := glmMoeDsaBatchedExpert(info.Name); ok {
			routedBytes += n
			routedElems += e
			moeLayers[layer] = struct{}{}
		}
		if strings.EqualFold(info.Name, "token_embd.weight") {
			inputEmbedBytes = n
		}
	}
	if routedBytes == 0 {
		return RoutedExpertActiveSet{}, false, nil
	}
	if totalBytes > math.MaxInt64 || totalElems > math.MaxInt64 || hostGathered > math.MaxInt64 {
		return RoutedExpertActiveSet{}, false, fmt.Errorf("gguf: active-set totals %d/%d/%d overflow int64", totalBytes, totalElems, hostGathered)
	}
	perExpert := int64(routedBytes) / int64(cfg.NumExperts)
	perExpertParams := int64(routedElems) / int64(cfg.NumExperts)
	nonExpertBytes := int64(totalBytes - routedBytes)
	nonExpertParams := int64(totalElems - routedElems)
	as := RoutedExpertActiveSet{
		NumExperts:        cfg.NumExperts,
		ExpertsUsed:       cfg.NumExpertsPerTok,
		MoELayers:         len(moeLayers),
		RoutedResident:    int64(routedBytes),
		PerExpert:         perExpert,
		RoutedParams:      int64(routedElems),
		PerExpertParams:   perExpertParams,
		NonExpertResident: nonExpertBytes,
		NonExpertParams:   nonExpertParams,

		HostGatheredResident: int64(hostGathered),
	}
	if cfg.NumExpertsPerTok > 0 {
		k := int64(cfg.NumExpertsPerTok)
		if perExpert != 0 && k > math.MaxInt64/perExpert {
			return RoutedExpertActiveSet{}, false, fmt.Errorf("gguf: active-bytes/token overflows int64")
		}
		if perExpertParams != 0 && k > math.MaxInt64/perExpertParams {
			return RoutedExpertActiveSet{}, false, fmt.Errorf("gguf: active-params/token overflows int64")
		}
		as.ActivePerToken = perExpert * k
		routedActiveParams := perExpertParams * k
		if as.ActivePerToken > math.MaxInt64-nonExpertBytes || routedActiveParams > math.MaxInt64-nonExpertParams {
			return RoutedExpertActiveSet{}, false, fmt.Errorf("gguf: active-set/token + non-expert overflows int64")
		}
		as.ActiveBytesPerToken = as.ActivePerToken + nonExpertBytes
		as.ActiveParamsPerToken = routedActiveParams + nonExpertParams

		// Embedding-gather correction. The input token-embedding is a get_rows GATHER at decode
		// (one row per token, ~hidden bytes — negligible), not a full sweep of the [vocab×hidden]
		// table. When embeddings are UNTIED, a distinct output.weight/lm_head carries the swept
		// output projection, so the token_embd table sits in NonExpertResident yet is not swept:
		// subtract it to get the header-tight per-token sweep. When TIED, the same table IS the
		// swept output projection (there is no separate output.weight), so there is no saving.
		as.InputEmbedResident = int64(inputEmbedBytes)
		if !cfg.TieWordEmbeddings && inputEmbedBytes > 0 && int64(inputEmbedBytes) < as.ActiveBytesPerToken {
			as.InputEmbedGather = int64(inputEmbedBytes)
		}
		as.ActiveBytesPerTokenSwept = as.ActiveBytesPerToken - as.InputEmbedGather
	}
	return as, true, nil
}

// EstimateF32LoadMemoryPlan is the classed form of EstimateF32LoadBytes for the f32-resident
// device load path.
func (s *WeightSource) EstimateF32LoadMemoryPlan() (compute.MemoryPlan, error) {
	want, err := s.EstimateF32LoadBytes()
	if err != nil {
		return nil, err
	}
	return compute.MemoryPlan{{Class: compute.MemoryWeights, Bytes: want, Detail: "gguf-f32-load", DType: compute.F32.String()}}, nil
}

func isGGUFMatmulWeight(name string) bool {
	switch {
	case strings.HasSuffix(name, ".attn_q.weight"),
		strings.HasSuffix(name, ".attn_k.weight"),
		strings.HasSuffix(name, ".attn_v.weight"),
		strings.HasSuffix(name, ".attn_output.weight"),
		strings.HasSuffix(name, ".ffn_gate.weight"),
		strings.HasSuffix(name, ".ffn_up.weight"),
		strings.HasSuffix(name, ".ffn_down.weight"),
		strings.HasSuffix(name, ".attn_qkv.weight"),
		strings.HasSuffix(name, ".attn_gate.weight"):
		return true
	}
	return name == "output.weight"
}

// EstimateQ8LoadBytes reports the resident footprint of loading this GGUF through
// LoadModelQuantProfile / QuantModelProfile. 2D matmul projection weights are quantized
// to native Q8 at 1.125 bytes/parameter (32 int8 codes plus one F32 scale per
// 32-element block, matching model.newQ8Tensor and ResidentReport), while unquantized
// embedding tables and normalization tensors are retained as float32 (4 bytes/element).
// If word embeddings are tied, the embedding table is held both as float32 and quantized
// into Q8_0.
func (s *WeightSource) EstimateQ8LoadBytes() (int64, error) {
	var total uint64
	cfg, cfgErr := s.File.Config()
	for _, info := range s.File.Tensors {
		if cfgErr == nil {
			name, qwenMTPHandled := qwen35MTPMaterializationName(info.Name, cfg)
			if qwenMTPHandled && name == "" {
				continue
			}
			if !qwenMTPHandled && archShipsMTPOrVisionSidecar(cfg.ModelType) && glmMoeDsaMTPOrVisionTensor(info.Name) {
				continue
			}
		}

		elems, err := tensorElems(info)
		if err != nil {
			return 0, fmt.Errorf("gguf: estimate q8 tensor %s: %w", info.Name, err)
		}

		var canon string
		var ok bool
		if cfgErr == nil {
			canon, ok = CanonicalTensorNameArch(info.Name, cfg.ModelType)
		}

		batchedMoE := cfgErr == nil && archUsesGGUFBatchedMoEExperts(cfg.ModelType) &&
			len(info.Dims) == 3 && strings.Contains(info.Name, "_exps.weight")

		q8Weight := batchedMoE || (len(info.Dims) == 2 && ((ok && model.IsQuantWeight(canon)) || isGGUFMatmulWeight(info.Name)))

		tiedEmbedding := cfgErr == nil && cfg.TieWordEmbeddings && len(info.Dims) == 2 &&
			((ok && canon == "model.embed_tokens.weight") || info.Name == "token_embd.weight")

		var tensorBytes uint64
		if q8Weight || tiedEmbedding {
			q8Bytes, err := estimateNativeQ8LogicalBytes(elems)
			if err != nil {
				return 0, err
			}
			tensorBytes += q8Bytes
		}
		if !q8Weight || tiedEmbedding {
			if elems > math.MaxUint64/4 {
				return 0, fmt.Errorf("gguf: estimated q8 f32 bytes overflow uint64")
			}
			f32Bytes := elems * 4
			if tensorBytes > math.MaxUint64-f32Bytes {
				return 0, fmt.Errorf("gguf: estimated q8 load bytes overflow uint64")
			}
			tensorBytes += f32Bytes
		}

		if total > math.MaxUint64-tensorBytes {
			return 0, fmt.Errorf("gguf: estimated q8 load bytes overflow uint64")
		}
		total += tensorBytes
	}
	if total > math.MaxInt64 {
		return 0, fmt.Errorf("gguf: estimated q8 load bytes %d overflow int64", total)
	}
	return int64(total), nil
}

// EstimateQ8LoadMemoryPlan is the classed form of EstimateQ8LoadBytes for the Q8
// dequantization arm (LoadModelQuantProfile).
func (s *WeightSource) EstimateQ8LoadMemoryPlan() (compute.MemoryPlan, error) {
	want, err := s.EstimateQ8LoadBytes()
	if err != nil {
		return nil, err
	}
	return compute.MemoryPlan{{Class: compute.MemoryWeights, Bytes: want, Detail: "gguf-q8-load", DType: compute.Q8_0.String()}}, nil
}

// EstimateCPUOffloadExpertsMemoryPlan estimates the --cpu-offload-experts placement without
// reading tensor payloads. Dense/router/attention tensors remain device-scoped weights; ONLY the
// routed expert tensors are host-scoped offload bytes (the always-on shared expert stays
// device-resident, consistent with the runtime PLACEMENT split #1304). The partition uses the same
// canonical tensor names as the runtime split kernel (model.hostOffloadWeight), with GLM-DSA's
// batched routed-expert GGUF blobs classified before their loader-time 1->E split.
func (s *WeightSource) EstimateCPUOffloadExpertsMemoryPlan() (compute.MemoryPlan, error) {
	return s.estimateCPUOffloadExpertsMemoryPlan(1)
}

// EstimateCPUOffloadExpertsStreamedMemoryPlan is EstimateCPUOffloadExpertsMemoryPlan under the
// BOUNDED-RESIDENT NVMe-STREAMED expert policy (fak#13121): the SAME device/host partition, except
// the host-scoped routed-expert demand is the residentExpertBytes working set the loader KEEPS
// (faulting the remaining strides from the staged shards on demand) instead of the full routed
// payload. That is what lets a MoE artifact whose routed experts exceed host RAM - the DeepSeek-V4.1
// Flash Q2_K set is 183.25 GiB against a 62 GiB Halo - produce a plan that fits and reach the load,
// where the full-charge plan refused by name before reading a byte.
//
// residentExpertBytes <= 0 is STREAM-THROUGH: the resident set is zero (an expert is read, handed to
// the ring and dropped) and only the device dense side is charged. A negative value is refused
// rather than clamped, so a caller cannot ask for an unrepresentable policy. The device dense/router/
// attention/shared-expert side is byte-identical to EstimateCPUOffloadExpertsMemoryPlan: the SAME
// per-tensor classification runs, so the streamed arm and the resident arm cannot disagree about
// what stays on the device. The streamed host row carries the distinct
// "gguf-host-expert-offload-streamed" detail so a refusal names which of the two policies failed.
func (s *WeightSource) EstimateCPUOffloadExpertsStreamedMemoryPlan(residentExpertBytes int64) (compute.MemoryPlan, error) {
	if residentExpertBytes < 0 {
		return nil, fmt.Errorf("gguf: streamed expert resident budget %d is negative", residentExpertBytes)
	}
	return s.estimateCPUOffloadExpertsMemoryPlanFor(1, residentExpertBytes)
}

// EstimateCPUOffloadExpertsExpertParallelMemoryPlan is EstimateCPUOffloadExpertsMemoryPlan for a
// SHARDED expert-parallel rank: the same device/host partition, except batched routed-expert blobs
// are charged only for the BUSIEST rank's contiguous band. A --cpu-offload-experts rank in a
// sharded EP serve admits only its band [Lo,Hi) into the host expert pool (WithExpertShard), so
// charging the whole routed set to every rank overstates host demand ~ranks-fold and fires the
// host-scope refusal on a serve that actually fits (#4952). It shards on the SAME
// compute.ExpertParallelLargestBandExperts math as EstimateExpertParallelLoadMemoryPlan and the
// authoritative rank-local gate (#2997), so no two estimates on the load path can disagree.
//
// Shared experts stay replicated — only the batched routed blobs shard. ranks <= 1, a non-batched-
// MoE arch, or an unconfigurable header all fall back to the full-model plan, byte-identical.
func (s *WeightSource) EstimateCPUOffloadExpertsExpertParallelMemoryPlan(ranks int) (compute.MemoryPlan, error) {
	return s.estimateCPUOffloadExpertsMemoryPlan(ranks)
}

// EstimateCPUOffloadExpertsStreamedBoundedDenseMemoryPlan is the COMBINED arm (fak#13215): the
// bounded-resident STREAMED expert policy (fak#13121) AND the bounded dense policy (fak#13209)
// applied at once. It is the estimator the streamed-expert selection path must use when it also
// carries a declared bounded dense working set: EstimateCPUOffloadExpertsStreamedMemoryPlan pins
// denseResident = -1 (the historical full device dense charge), so a streamed serve that bounds its
// dense side would still charge the whole 63.22 GiB V4.1 device dense transit and refuse FitTooBig
// against the host staging window. Both policies are folded by the ONE shared kernel
// estimateCPUOffloadExpertsMemoryPlanForArm, which already supports streamResident >= 0 and
// denseResident >= 0 simultaneously, so this entry point adds no new accounting -- it only lets a
// caller declare both bounds.
//
// streamResident < 0 or denseResident < 0 is refused by name (an unrepresentable policy is never
// clamped). Either bound at 0 is stream-through for that policy. The device dense side is charged
// byte-identically to every other arm except for the eligible dense fold, so the fail-closed
// direction is preserved: a caller that declares no dense bound keeps
// EstimateCPUOffloadExpertsStreamedMemoryPlan byte-for-byte.
func (s *WeightSource) EstimateCPUOffloadExpertsStreamedBoundedDenseMemoryPlan(ranks int, streamResident, denseResident int64) (compute.MemoryPlan, error) {
	if streamResident < 0 {
		return nil, fmt.Errorf("gguf: streamed expert resident budget %d is negative", streamResident)
	}
	if denseResident < 0 {
		return nil, fmt.Errorf("gguf: streamed-dense host working set %d is negative", denseResident)
	}
	return s.estimateCPUOffloadExpertsMemoryPlanForArm(ranks, streamResident, denseResident, false)
}

// EstimateCPUOffloadExpertsStreamedBoundedDenseDiscreteMemoryPlan is
// EstimateCPUOffloadExpertsStreamedBoundedDenseMemoryPlan for a DISCRETE device: the eligible dense
// side still transits host RAM inside the bounded "gguf-host-dense-streamed" row, but the uploaded
// copy stays resident in VRAM for the model's lifetime, so it is ALSO charged as one device
// "gguf-device-dense-resident" row at its packed bytes. Without it the device plan priced only the
// non-eligible remainder and the context and expert-ring sizing judged a VRAM pool that already held
// the whole dense side. A shared-pool tier must keep the plain variant: there the host transit and the
// device copy are judged against the one physical pool by the caller.
func (s *WeightSource) EstimateCPUOffloadExpertsStreamedBoundedDenseDiscreteMemoryPlan(ranks int, streamResident, denseResident int64) (compute.MemoryPlan, error) {
	if streamResident < 0 {
		return nil, fmt.Errorf("gguf: streamed expert resident budget %d is negative", streamResident)
	}
	if denseResident < 0 {
		return nil, fmt.Errorf("gguf: streamed-dense host working set %d is negative", denseResident)
	}
	return s.estimateCPUOffloadExpertsMemoryPlanForArm(ranks, streamResident, denseResident, true)
}

// EstimateCPUOffloadExpertsBoundedDenseMemoryPlan is EstimateCPUOffloadExpertsMemoryPlan under the
// BOUNDED dense policy (fak#13209): the SAME device/host split for the routed experts, except the
// ELIGIBLE dense bounded k-quant side is moved OUT of the device "gguf-device-dense-load" charge
// and folded into ONE bounded host working-set row charged min(denseEligible, bound). That is the
// dense sibling of the bounded-resident streamed-expert policy: the device-scoped dense side is not
// born in VRAM (staging materializes it in host RAM, read -> dequant/transcode -> upload -> free),
// so a device --cpu-offload-experts plan that charges the full 63.22 GiB V4.1 dense side as one host
// anon buffer is exactly the fak#13171 kernel OOM. Charging the eligible dense side at a bounded
// host working set lets the arm's fit guard judge what the loader RETAINS, not the full on-disk
// side.
//
// bound < 0 is refused by name (an unrepresentable policy is never clamped). bound == 0 is
// stream-through: no dense host residency is charged and only the non-eligible device remainder is.
// A bound above the eligible dense side is capped by the actual eligible bytes, never inflated past
// what is resident. Eligibility is denseBoundedEligible, reached through the SAME
// CanonicalTensorNameArch -> model.QuantSourceTensorName chain the loader dispatches on, so the
// estimate and the loader cannot disagree about which tensors the bounded dense policy covers; a
// non-eligible dense tensor (F32/F16, the routed-expert blobs, anything without a canonical
// mapping) stays on the raw device charge, so the fail-closed direction is preserved.
func (s *WeightSource) EstimateCPUOffloadExpertsBoundedDenseMemoryPlan(ranks int, bound int64) (compute.MemoryPlan, error) {
	if bound < 0 {
		return nil, fmt.Errorf("gguf: streamed-dense host working set %d is negative", bound)
	}
	return s.estimateCPUOffloadExpertsMemoryPlanForArm(ranks, -1, bound, false)
}

func (s *WeightSource) estimateCPUOffloadExpertsMemoryPlan(ranks int) (compute.MemoryPlan, error) {
	return s.estimateCPUOffloadExpertsMemoryPlanFor(ranks, -1)
}

// estimateCPUOffloadExpertsMemoryPlanFor is the full-charge / streamed-expert-resident accounting
// kernel: it delegates to the shared arm kernel with denseResident = -1, the historical full device
// dense charge, so every pre-existing caller stays byte-identical.
func (s *WeightSource) estimateCPUOffloadExpertsMemoryPlanFor(ranks int, streamResident int64) (compute.MemoryPlan, error) {
	return s.estimateCPUOffloadExpertsMemoryPlanForArm(ranks, streamResident, -1, false)
}

// estimateCPUOffloadExpertsMemoryPlanForArm is the ONE accounting kernel every --cpu-offload-experts
// policy shares. Two independent bounded policies are folded into it:
//
//   - streamResident < 0 means the historical FULL host routed-expert charge; >= 0 means the
//     streamed-expert policy's resident set (0 = stream-through), which folds every HOST-scoped
//     routed-expert row into ONE "gguf-host-expert-offload-streamed" row charged
//     min(hostTotal, streamResident) (fak#13121).
//   - denseResident < 0 means the historical FULL device dense charge (byte-identical for every
//     existing caller); >= 0 means the BOUNDED dense policy (0 = stream-through), which moves every
//     ELIGIBLE dense bounded k-quant tensor OUT of the device "gguf-device-dense-load" charge and
//     folds it into ONE "gguf-host-dense-streamed" host row charged min(denseEligible, denseResident).
//
// The dense eligibility predicate is denseBoundedEligible, reached through the SAME
// CanonicalTensorNameArch -> model.QuantSourceTensorName chain the Q4_K loader dispatches on, so
// this estimator and the loader cannot disagree about which tensors the bounded dense policy
// covers: a non-eligible dense tensor stays on the raw device charge (fail-closed).
//
// denseDeviceResident additionally charges the eligible dense side to the device at its packed
// bytes, for a discrete device that keeps the uploaded copy after the host transit is freed.
func (s *WeightSource) estimateCPUOffloadExpertsMemoryPlanForArm(ranks int, streamResident, denseResident int64, denseDeviceResident bool) (compute.MemoryPlan, error) {
	arch, _ := s.File.String("general.architecture")
	modelType := canonicalGGUFArch(arch)
	// densePolicy turns on the bounded dense fold and the lazy Config() read it needs; the
	// historical denseResident < 0 path never reaches Config here, so no new error path appears
	// for the existing callers.
	densePolicy := denseResident >= 0
	var (
		cfg       model.Config
		cfgLoaded bool
	)
	// band>0 only for a real sharded EP rank on a batched-MoE arch; everything else keeps the
	// full-model accounting untouched (and never reads Config, so no new error path appears on
	// the ranks<=1 call this method has always served).
	band, experts := 0, 0
	if ranks > 1 {
		c, err := s.File.Config()
		if err != nil {
			return nil, err
		}
		cfg, cfgLoaded = c, true
		if archUsesGGUFBatchedMoEExperts(c.ModelType) && c.NumExperts > 0 {
			if _, err := model.ExpertParallelPlan(c.NumExperts, ranks); err != nil {
				return nil, err
			}
			band, experts = compute.ExpertParallelLargestBandExperts(c.NumExperts, ranks), c.NumExperts
		}
	}
	type key struct {
		class compute.MemoryClass
		scope compute.MemoryScope
		dtype string
		shard bool
	}
	by := map[key]uint64{}
	var denseEligible uint64
	for _, info := range s.File.Tensors {
		if glmMoeDsaSkipGGUFTensorForType(modelType, info.Name) {
			continue
		}
		n, err := tensorPayloadBytes(info)
		if err != nil {
			return nil, fmt.Errorf("gguf: estimate offload tensor %s: %w", info.Name, err)
		}
		hostExpert, err := tensorCPUOffloadExpert(info.Name, modelType)
		if err != nil {
			return nil, err
		}
		// Bounded dense policy (fak#13209): an ELIGIBLE dense bounded k-quant tensor is moved OUT
		// of the device charge and accumulated into the ONE bounded host working-set fold. It must
		// NOT be a host expert (those are governed by the separate streamed/routed policy) and must
		// resolve through the SAME CanonicalTensorNameArch -> model.QuantSourceTensorName chain the
		// loader dispatches on, so estimate and loader agree. Everything else stays on the raw
		// device charge (fail-closed).
		if densePolicy && !hostExpert {
			if !cfgLoaded {
				c, cerr := s.File.Config()
				if cerr != nil {
					return nil, cerr
				}
				cfg, cfgLoaded = c, true
			}
			if canon, ok := CanonicalTensorNameArch(info.Name, cfg.ModelType); ok {
				if resolved, keep := model.QuantSourceTensorName(cfg, canon); keep &&
					denseBoundedEligible(cfg, info.Type, resolved) {
					if denseEligible > math.MaxUint64-n {
						return nil, fmt.Errorf("gguf: bounded dense offload estimate bytes overflow")
					}
					denseEligible += n
					continue
				}
			}
		}
		// Mirror the loader's stored residency: the routed-expert loader holds a blob raw
		// (residentExpertBlockGeometry + model.ResidentKQuantEligible) ONLY for an admitted
		// encoding; otherwise it dequantizes to f32 and inflates a quantized weight toward
		// ~4 B/elem. A host-scoped routed expert whose QUANTIZED encoding the loader cannot
		// hold raw therefore refuses by the named key instead of silently charging the
		// transcoded footprint. Genuinely f32-resident inputs (F32/F16/BF16) carry no
		// raw-quant block geometry and dequantize to the same f32 width, so they keep the
		// historical raw-payload charge.
		if hostExpert && archUsesGGUFBatchedMoEExperts(modelType) {
			if _, _, isRouted := glmMoeDsaBatchedExpert(info.Name); isRouted && !routedExpertResidencyEncoding(info.Type) {
				return nil, fmt.Errorf("%w: tensor %s type %s", ErrRoutedExpertEncodingUnqualified, info.Name, info.Type)
			}
		}
		shard := false
		if experts > 0 {
			if _, _, ok := glmMoeDsaBatchedExpert(info.Name); ok {
				n, err = scaleExpertBandBytes(n, band, experts)
				if err != nil {
					return nil, fmt.Errorf("gguf: estimate offload tensor %s: %w", info.Name, err)
				}
				shard = true
			}
		}
		k := key{class: compute.MemoryWeights, scope: compute.MemoryScopeDevice, dtype: ggufTensorDTypeLabel(info.Type), shard: shard}
		if hostExpert {
			k = key{class: compute.MemoryOffload, scope: compute.MemoryScopeHost, dtype: ggufTensorDTypeLabel(info.Type), shard: shard}
		}
		if by[k] > math.MaxUint64-n {
			return nil, fmt.Errorf("gguf: estimated device bytes overflow uint64")
		}
		by[k] += n
	}
	keys := make([]key, 0, len(by))
	for k := range by {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].scope != keys[j].scope {
			return keys[i].scope < keys[j].scope
		}
		if keys[i].class != keys[j].class {
			return keys[i].class < keys[j].class
		}
		if keys[i].dtype != keys[j].dtype {
			return keys[i].dtype < keys[j].dtype
		}
		return !keys[i].shard && keys[j].shard
	})
	plan := make(compute.MemoryPlan, 0, len(keys)+1)
	// Under the bounded-resident streamed policy the host-scoped routed-expert bytes are NOT all
	// resident: only streamResident bytes are KEPT and the rest are faulted from the staged shards.
	// Fold every host offload row into ONE streamed row charged min(hostTotal, streamResident), so
	// the plan's host total is exactly the bounded working set. Device rows are untouched.
	streamed := streamResident >= 0
	var streamedHostBytes int64
	for _, k := range keys {
		total := by[k]
		if total == 0 {
			continue
		}
		if total > math.MaxInt64 {
			return nil, fmt.Errorf("gguf: estimated offload memory plan overflows int64")
		}
		if streamed && k.scope == compute.MemoryScopeHost {
			streamedHostBytes += int64(total)
			continue
		}
		detail := "gguf-device-dense-load"
		if k.scope == compute.MemoryScopeHost {
			// Keep the replicated host bytes (shared experts, charged to every rank) and the
			// per-rank routed band in SEPARATE rows, so a refusal message says which of the two
			// the host pool could not take. Only a sharded rank ever emits the -shard row.
			detail = "gguf-host-expert-offload"
			if k.shard {
				detail = "gguf-host-expert-offload-shard"
			}
		}
		plan = append(plan, compute.MemoryDemand{
			Class:  k.class,
			Bytes:  int64(total),
			Detail: detail,
			Scope:  k.scope,
			DType:  k.dtype,
		})
	}
	if streamed {
		resident := streamedHostBytes
		if streamResident < resident {
			resident = streamResident
		}
		if resident > 0 {
			plan = append(plan, compute.MemoryDemand{
				Class:  compute.MemoryOffload,
				Bytes:  resident,
				Detail: "gguf-host-expert-offload-streamed",
				Scope:  compute.MemoryScopeHost,
				DType:  "streamed-resident",
			})
		}
	}
	// Bounded dense fold (fak#13209), mirroring the MoE/streamed fold at EstimateMoEBoundedDenseHostMemoryPlan:
	// the eligible dense side is charged at the DECLARED host working set, min(eligible, bound). A zero
	// bound is stream-through and charges nothing; a bound above the eligible side is capped by the
	// actual resident bytes, never inflated past what is resident. Every non-eligible device demand was
	// left on its raw charge above, so the fail-closed floor is preserved.
	if densePolicy {
		resident := denseEligible
		if uint64(denseResident) < resident {
			resident = uint64(denseResident)
		}
		if resident > math.MaxInt64 {
			return nil, fmt.Errorf("gguf: bounded dense offload working set overflows int64")
		}
		if resident > 0 {
			plan = append(plan, compute.MemoryDemand{
				Class:  compute.MemoryOffload,
				Bytes:  int64(resident),
				Detail: "gguf-host-dense-streamed",
				Scope:  compute.MemoryScopeHost,
				DType:  "streamed-resident",
			})
		}
		if denseDeviceResident && denseEligible > 0 {
			if denseEligible > math.MaxInt64 {
				return nil, fmt.Errorf("gguf: device-resident dense bytes overflow int64")
			}
			plan = append(plan, compute.MemoryDemand{
				Class:  compute.MemoryWeights,
				Bytes:  int64(denseEligible),
				Detail: "gguf-device-dense-resident",
				Scope:  compute.MemoryScopeDevice,
				DType:  "mixed",
			})
		}
	}
	return plan, nil
}

func ggufTensorDTypeLabel(t TensorType) string {
	label := strings.ToLower(strings.TrimSpace(t.String()))
	if label == "" {
		return "unknown"
	}
	return label
}

func ggufMemoryPlanByDType(class compute.MemoryClass, scope compute.MemoryScope, detail string, byDType map[string]uint64) (compute.MemoryPlan, error) {
	dtypes := make([]string, 0, len(byDType))
	for dtype := range byDType {
		dtypes = append(dtypes, dtype)
	}
	sort.Strings(dtypes)
	plan := make(compute.MemoryPlan, 0, len(dtypes))
	for _, dtype := range dtypes {
		total := byDType[dtype]
		if total == 0 {
			continue
		}
		if total > math.MaxInt64 {
			return nil, fmt.Errorf("gguf: estimated load bytes %d overflow int64", total)
		}
		plan = append(plan, compute.MemoryDemand{
			Class:  class,
			Bytes:  int64(total),
			Detail: detail,
			Scope:  scope,
			DType:  dtype,
		})
	}
	return plan, nil
}

// isSharedExpertCanonicalName matches the ALWAYS-ON shared-expert projections by their canonical
// HF spelling, model.layers.<l>.mlp.shared_experts.{gate,up,down}_proj.weight. It mirrors the
// unexported model.isSharedExpertWeight predicate (internal/model/moe_offload.go) on the same
// ".mlp.shared_experts." / ".ffn.shared_experts." substrings, so the load-time planner and the
// runtime PLACEMENT split agree on the shared expert's home: DEVICE-resident, never the host-scoped
// routed-expert pool (#1304). The V4.1 forward spells the shared expert
// model.layers.<L>.ffn.shared_experts.{w1,w3,w2}.weight (fak#13271). Kimi-K3.1 (the only arch
// that produces the census spelling) spells it
// model.layers.<L>.block_sparse_moe.shared_experts.{gate,up,down}_proj.weight
// (kimik31_tensors.go), matched here so its always-on shared experts stay device-resident too.
func isSharedExpertCanonicalName(name string) bool {
	return strings.Contains(name, ".mlp.shared_experts.") ||
		strings.Contains(name, ".ffn.shared_experts.") ||
		strings.Contains(name, ".block_sparse_moe.shared_experts.")
}

func tensorCPUOffloadExpert(name, modelType string) (bool, error) {
	// The MTP ("nextn") head + vision tower carry no canonical HF mapping. Classify them as
	// non-expert (never a mapping error) via the UNGATED union: when model.RetainMTP retains
	// the MTP head, the offload estimator no longer skips it before this helper, so it must
	// still classify (as a device weight) rather than fall through to CanonicalTensorNameArch
	// and reject a real GLM-5.2, DeepSeek-V3, or Qwen3.6 checkpoint.
	if archShipsMTPOrVisionSidecar(modelType) && glmMoeDsaMTPOrVisionTensor(name) {
		return false, nil
	}
	if archUsesMLAMoELayout(modelType) {
		if _, _, ok := glmMoeDsaSplitKVB(name); ok {
			return false, nil
		}
	}
	if archUsesGGUFBatchedMoEExperts(modelType) {
		if _, _, ok := glmMoeDsaBatchedExpert(name); ok {
			return true, nil
		}
	}
	// The shared expert is active on EVERY token (hit rate 1.0), so the runtime pins it
	// DEVICE-resident (#1304); the load-time planner must agree. Classify it device-scoped
	// BEFORE the CPUOffloadExpertWeight union, which deliberately still counts the shared
	// expert against the expert block for byte accounting (see CPUOffloadExpertWeight's doc).
	if isSharedExpertCanonicalName(name) {
		return false, nil
	}
	canon, ok := CanonicalTensorNameArch(name, modelType)
	if !ok {
		return false, fmt.Errorf("gguf: no canonical mapping for tensor %s", name)
	}
	if isSharedExpertCanonicalName(canon) {
		return false, nil
	}
	return model.CPUOffloadExpertWeight(canon), nil
}

// FitOnDevice is the load-time device-fit refusal for a GGUF WeightSource: it estimates the
// load bytes off the header and returns a *compute.FitError ("needs ~W GiB, device has ~A
// GiB") ONLY when be is a capacity-reporting backend that KNOWS the model exceeds its ceiling.
// A backend that cannot probe (the cpu-ref floor, a device without a memory query) reports
// unknown capacity, so this returns nil — the load proceeds unchanged and the portable floor
// is never blocked (the fail-open contract). Call it BEFORE QuantModel / QuantModelQ4K to turn
// an oversize model into a typed refusal instead of an OOM panic; headroom in [0,1) reserves
// that fraction of the budget for the KV cache / activations / per-op scratch that do not
// pass through this single check (see compute.FitsOnDevice).
func (s *WeightSource) FitOnDevice(be compute.Backend, headroom float64) error {
	plan, err := s.EstimateLoadMemoryPlan()
	if err != nil {
		return err
	}
	return compute.RefuseMemoryPlanIfTooBig(be, plan, headroom)
}

// FitF32OnDevice is FitOnDevice for the f32-resident GGUF load path. Use this before
// LoadModel/WeightSource.Model when a device backend will hold f32 weights.
func (s *WeightSource) FitF32OnDevice(be compute.Backend, headroom float64) error {
	plan, err := s.EstimateF32LoadMemoryPlan()
	if err != nil {
		return err
	}
	return compute.RefuseMemoryPlanIfTooBig(be, plan, headroom)
}

// FitCPUOffloadExpertsOnDevice is FitOnDevice for the --cpu-offload-experts placement. Host
// expert bytes remain visible as MemoryOffload demands but do not count against device capacity.
func (s *WeightSource) FitCPUOffloadExpertsOnDevice(be compute.Backend, headroom float64) error {
	plan, err := s.EstimateCPUOffloadExpertsMemoryPlan()
	if err != nil {
		return err
	}
	return compute.RefuseMemoryPlanIfTooBig(be, plan, headroom)
}

// FitCPUOffloadExpertsStreamedOnDevice is FitCPUOffloadExpertsOnDevice for the bounded-resident
// streamed policy: the device side is checked against the device probe exactly as the full-charge
// arm does, but the host-scoped demand is the bounded resident set rather than the routed payload.
func (s *WeightSource) FitCPUOffloadExpertsStreamedOnDevice(be compute.Backend, headroom float64, residentExpertBytes int64) error {
	plan, err := s.EstimateCPUOffloadExpertsStreamedMemoryPlan(residentExpertBytes)
	if err != nil {
		return err
	}
	return compute.RefuseMemoryPlanIfTooBig(be, plan, headroom)
}
