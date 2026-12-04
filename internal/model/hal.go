package model

import (
	"context"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// graphBackend is an OPTIONAL capability: a device backend that can capture one token's op
// stream into a CUDA graph and replay it as a single launch. The HAL probes for it; cpu-ref
// does not implement it, so the Reference path is untouched (and stays bit-identical).
type graphBackend interface {
	GraphBegin() bool
	GraphEndLaunch()
	// GraphAbort ends and DISCARDS an open capture without launching it. The HAL calls it
	// only on the panic path (an unforeseen mid-capture cudaMalloc, or a KV append past the
	// preallocated capacity) so the shared capture stream is not left in capture mode — which
	// would fail every subsequent op and cascade the whole serve. The session whose capture
	// was aborted is left inconsistent (its KV host bookkeeping advanced without the captured
	// device writes executing) and must be dropped by the caller's decode-boundary recovery.
	GraphAbort()
}

// Graph-replay engagement witness (launch-overhead prevention P3): process-lifetime
// counts of logits-producing tokens served by the captured-graph fast path versus
// tokens that fell to the per-layer host loop on a capture-once-capable backend.
// The counters are process-wide, so a reader diffs them around its own window the
// way it reads any other process counter; armed flips once when any step runs on a
// backend implementing captureOnceBackend, which lets a receipt tell "this backend
// cannot replay" (unsupported) from "replayed zero times" (a measured zero).
var (
	graphReplayEngagedTokens  atomic.Uint64
	graphReplayDegradedTokens atomic.Uint64
	graphReplayWitnessArmed   atomic.Bool
)

// GraphReplayWitness returns the process-lifetime graph-replay engagement counts
// and whether any step has run on a capture-once-capable backend. It never blocks
// on device work.
func GraphReplayWitness() (engaged, degraded uint64, armed bool) {
	return graphReplayEngagedTokens.Load(), graphReplayDegradedTokens.Load(), graphReplayWitnessArmed.Load()
}

// NewBackendSession starts a session whose per-token path runs through the
// internal/compute HAL. The legacy optimized path remains NewSession(); this entry
// point is the adoption gate for proving a backend can execute the model loop without
// touching the direct []float32 implementation.
func (m *Model) NewBackendSession(be compute.Backend) *Session {
	s, err := m.NewBackendSessionChecked(be)
	if err != nil {
		panic(err)
	}
	return s
}

// ModelWeightsClosedError refuses new sessions or request leases after weight
// closing starts, even when an earlier request still retains a lifetime pin.
type ModelWeightsClosedError struct{}

func (*ModelWeightsClosedError) Error() string { return "model: weights are closing or closed" }

// NewBackendSessionChecked is the fail-closed constructor for a compute-HAL
// session. It returns a typed architecture/backend refusal before any weight
// upload or generic operator runs. NewBackendSession preserves the established
// panic-on-invalid-construction API by wrapping this checked entry point.
func (m *Model) NewBackendSessionChecked(be compute.Backend) (session *Session, err error) {
	return m.newBackendSessionChecked(be, true)
}

// NewBackendSessionCheckedDeferredState is NewBackendSessionChecked without the
// eager Qwen3.5-hybrid zero recurrent state. The prefix-restore path constructs a
// session and immediately installs a snapshot's own device state through
// PrefixSnapshot.Restore, so the eager zero conv/recurrent pair per linear layer
// would be uploaded and then freed unread (fak#13801). A caller that constructs
// this way and never restores state gets the ordinary fail-closed
// "validated Qwen35 GDN backend state is missing" refusal on the first forward.
func (m *Model) NewBackendSessionCheckedDeferredState(be compute.Backend) (session *Session, err error) {
	return m.newBackendSessionChecked(be, false)
}

func (m *Model) newBackendSessionChecked(be compute.Backend, materializeQwen35State bool) (session *Session, err error) {
	if be == nil {
		be = compute.Default()
	}
	if be == nil {
		panic("model: no compute backend registered")
	}
	scope := beginBackendExecution(be)
	completed := false
	defer func() {
		if scope == nil {
			return
		}
		failed := !completed || err != nil
		cleanup := scope.releaseCleanup(nil)
		if !failed && cleanup.present {
			panic(cleanup.value)
		}
	}()
	session, err = m.newBackendSessionOwned(scope, be, materializeQwen35State)
	// Include construction rollback defers in the completion boundary. Neither
	// a primary panic nor Goexit can return a false (nil session, nil error).
	completed = true
	return session, err
}

func (m *Model) newBackendSessionOwned(scope *backendExecutionScope, be compute.Backend, materializeQwen35State bool) (*Session, error) {
	if !m.holdModelWeights() {
		return nil, &ModelWeightsClosedError{}
	}
	held := true
	defer func() {
		if !held {
			return
		}
		held = false
		// This guard runs only on failed construction. Recover solely a
		// secondary cleanup panic; the constructor's unwind stays in flight.
		defer func() { _ = recover() }()
		scope.afterRelease(m.releaseWeightSession)
	}()
	if err := m.ValidateBackendForwardPath(be); err != nil {
		return nil, err
	}
	deviceRingBudget := m.expertCheckpoint.DeviceRingBudget()
	kv := newHALKVStore(be, m.Cfg)
	if kv == nil {
		panic("model: compute backend " + be.Name() + " does not provide KVStore")
	}

	s := &Session{
		M: m, Cache: NewKVCache(m.Cfg), Backend: be, halKV: kv,
		halW:             make(map[string]compute.Tensor),
		borrowedHALW:     make(map[string]struct{}),
		modelWeightsHeld: true,
		ExpertRingBytes:  deviceRingBudget,
	}
	held = false // Transfer exactly once to the Session cleanup guard.
	ready := false
	defer func() {
		if ready {
			return
		}
		// Both cleanup attempts are secondary to the construction failure.
		// The inner recovery never observes the constructor's primary unwind.
		defer func() { _ = recover() }()
		// Failed construction owns the transferred pin even if device
		// cleanup panics before closeOwned reaches its final release.
		defer func() {
			if s.modelWeightsHeld {
				s.modelWeightsHeld = false
				scope.afterRelease(m.releaseWeightSession)
			}
		}()
		s.closeOwned(scope)
	}()
	scope.bind(s)
	// A reusable captured graph is bound to one session's buffer addresses; reset it so
	// this session captures fresh (no-op on cpu-ref / when graphs are off).
	if gr, ok := be.(interface{ GraphReset() }); ok {
		gr.GraphReset()
	}
	s.initMixedQKV()
	if m.Cfg.IsQwen35Hybrid() && materializeQwen35State {
		// ValidateBackendForwardPath already proved this exact structural capability and
		// path identity before KV or weight allocation.
		s.initQwen35HALState(be.(Qwen35GDNBackend))
	}
	if m.Cfg.IsQwen35Hybrid() && !materializeQwen35State {
		s.qwen35StateDeferred = true
	}
	if err := m.attachSharedExpertRing(s); err != nil {
		return nil, err
	}
	ready = true
	return s, nil
}

// Close releases session-owned device state and its model-weight lifetime reference.
func (s *Session) Close() {
	defer s.releaseHostPathBypass()
	complete := false
	defer func() { s.finishV41EPOwner(complete) }()
	func() {
		scope := s.beginBackendExecution()
		bodyComplete := false
		defer scope.finishCompleted(&bodyComplete)
		s.closeOwned(scope)
		bodyComplete = true
	}()
	// Include deferred scope retirement in this boundary: only its normal
	// return permits the EP owner to be retired without an abort attempt.
	complete = true
}

func (s *Session) closeOwned(scope *backendExecutionScope) {
	if s == nil {
		return
	}
	s.closeOnce.Do(func() {
		s.closeGemma4CachedContinuation()
		retireBranchCache(s)
		// Retire both rotary-table consumers before any close callback can
		// interrupt teardown. Selected callers preserve their primary failure.
		cleanup := s.retireV41RoPETables()
		closeCompleted := false
		defer func() {
			// A table cleanup failure must not skip unrelated owners. Preserve
			// any interrupted close body; surface cleanup-only failure afterward.
			if closeCompleted && cleanup.present {
				panic(cleanup.value)
			}
		}()
		if stats := s.q4kMLPOutputSlabStats; stats.Calls != 0 {
			fmt.Fprintf(os.Stderr, "{\"schema\":%q,\"engine\":\"fak-native\",\"backend\":\"metal\",\"quant\":\"q4_k\",\"calls\":%d,\"allocations\":%d,\"reuses\":%d,\"high_water_bytes\":%d}\n",
				q4kMLPOutputSlabReceiptSchema, stats.Calls, stats.Allocations, stats.Reuses, stats.HighWaterBytes)
		}
		// The grouped-Q4_K readback slab is session-owned even on the legacy (Backend=nil) path.
		s.q4kMLPOutputSlab = nil
		s.mixedQKV = mixedQKVSession{}
		// Sequence auxiliary state can be owned by a native capability even when
		// Backend is nil, so its teardown is outside the compute-HAL branch.
		s.closeQwen35HALState()
		s.closeDenseDecodeGraph()
		if s.Backend != nil {
			s.halClosed = true
			if b, ok := s.Backend.(batchBackend); ok {
				b.FlushBatch()
			}
			// A kept exec this session captured is bound to its buffer addresses.
			if s.graphCaptured {
				s.graphCaptured = false
				if gr, ok := s.Backend.(interface{ GraphReset() }); ok {
					gr.GraphReset()
				}
			}
			s.releaseGreedyLogits()
			if s.halW != nil {
				for name, t := range s.halW {
					if _, borrowed := s.borrowedHALW[name]; !borrowed {
						s.Backend.Free(t)
					}
					delete(s.halW, name)
					delete(s.borrowedHALW, name)
				}
			}
			// Routed-expert weights served by the bounded ring are NOT in halW (that is the point), so they
			// need their own teardown or their device handles would outlive the session. A SHARED ring
			// (R7/#5618) is the exception and the reason the branch exists: its residency belongs to the
			// (model, device) pair, so this conversation ending must DETACH and leave every byte in place for
			// the agents still using it. Freeing here would page out a peer's working set — and Free a handle
			// it is about to multiply against.
			if s.sharedRing != nil {
				s.sharedRing.Detach(s)
			} else if s.expertRing != nil {
				s.expertRing.freeAll()
				s.expertRing = nil
			}
			if kv, ok := s.halKV.(interface{ Free() }); ok {
				kv.Free()
			}
			// The V4 routed-expert runtime is (model, backend)-scoped (fak#13479): this
			// conversation ending must DETACH and leave every resident page for the sessions
			// still using it. Freeing here would page out a peer's working set. The owner is
			// freed once by Model.CloseWeights after the last detach.
			if s.v4Expert != nil {
				s.v4Expert = nil
			}
			if s.v4ExpertOwner != nil {
				s.v4ExpertOwner.detach()
				s.v4ExpertOwner = nil
			}
			if r, ok := s.Backend.(interface{ Recycle() }); ok {
				r.Recycle()
			}
			if t, ok := s.Backend.(interface{ Trim() }); ok {
				t.Trim()
			}
			s.halKV = nil
			s.halW = nil
			s.borrowedHALW = nil
		}
		if s.modelWeightsHeld {
			s.modelWeightsHeld = false
			scope.afterRelease(s.M.releaseWeightSession)
		}
		closeCompleted = true
	})
}

type classedUploadBackend interface {
	UploadClass(t compute.Tensor, as compute.Dtype, class compute.MemoryClass, site string) compute.Tensor
}

func uploadHostF32Class(be compute.Backend, shape []int, data []float32, class compute.MemoryClass, site string) compute.Tensor {
	src := compute.NewF32(compute.Default(), append([]int(nil), shape...), data)
	var dst compute.Tensor
	if b, ok := be.(classedUploadBackend); ok {
		dst = b.UploadClass(src, compute.F32, class, site)
	} else {
		dst = be.Upload(src, compute.F32)
	}
	compute.H2DCensusRecordDeviceStaging(dst, class, site, int64(len(data))*4)
	return dst
}

func (s *Session) uploadHostF32(shape []int, data []float32, class compute.MemoryClass, site string) compute.Tensor {
	return uploadHostF32Class(s.Backend, shape, data, class, site)
}

func (s *Session) cachedImmutableWeight(sessionKey, residencyKey string, stage func() compute.Tensor) compute.Tensor {
	if s.halW != nil {
		if t, ok := s.halW[sessionKey]; ok {
			return t // already resident on the backend; never re-upload an immutable weight
		}
	}
	if resident := s.M.immutableDeviceWeights(s.Backend); resident != nil {
		started := time.Now()
		weight, staged := resident.getOrStageReport(residencyKey, stage)
		if staged {
			recordWeightUpload(s.M, s.Backend, tensorBytesOf(weight), started)
		}
		// Keep a session-local borrowed-handle memo so steady decode retains the original
		// plain-map fast path. Close distinguishes borrowed model residents from private
		// routed-expert fallbacks before freeing.
		if s.halW != nil {
			s.halW[sessionKey] = weight
			if s.borrowedHALW == nil {
				s.borrowedHALW = make(map[string]struct{})
			}
			s.borrowedHALW[sessionKey] = struct{}{}
		}
		return weight
	}
	started := time.Now()
	t := stage()
	recordWeightUpload(s.M, s.Backend, tensorBytesOf(t), started)
	if s.halW != nil {
		s.halW[sessionKey] = t
	}
	return t
}

func (s *Session) weightHAL(name string) compute.Tensor {
	stage := func() compute.Tensor {
		meta, ok := s.M.manifest[name]
		if !ok {
			panic("model: missing tensor " + name)
		}
		return s.uploadHostF32(meta.Shape, s.M.tensor(name), compute.MemoryWeights, "hal-weight "+name)
	}
	return s.cachedImmutableWeight(name, "f32:"+name, stage)
}

func (s *Session) useHALQ8Weights() bool {
	return s.Quant && s.M != nil && s.M.q8w != nil && s.Backend != nil && s.Backend.Caps().UploadDtype
}

// useHALQ4KWeights reports whether this session stages its eligible matmul weights as RAW
// resident Q4_K (the dequant-fused device GEMM, #485/#949) instead of Q8 — true for a Q4_K
// model (s.Q4K, m.q4kw populated) on a device backend that consumes quantized uploads. The
// normalize-sensitive minority (q/k_proj, Q6_K) stays in q8w and the q8 branch serves it; only
// the q4kw-resident majority (FFN gate/up/down, v/o_proj, lm_head) routes through Q4_K — the
// same split glmDsaWeightHAL uses for GLM-DSA, now reachable for a plain dense arch on CUDA.
func (s *Session) useHALQ4KWeights() bool {
	return s.Q4K && s.M != nil && s.M.q4kw != nil && s.Backend != nil && s.Backend.Caps().UploadDtype
}

// useHALF16Weights reports whether this session narrows its matmul weight uploads to device F16
// (the #484 fp16 HGEMM) at H2D instead of Q8/Q4_K — true for an F16-tagged session (s.F16) on a
// device backend that honors the upload dtype (Caps().UploadDtype). Unlike Q8/Q4_K it needs no
// resident prequantized map (m.q8w/m.q4kw): F16 is derived from the same host f32 weight the f32
// weightHAL uploads, just narrowed to __half at the copy. cpu-ref reports UploadDtype=false, so a
// reference session falls through to the f32 path and the Reference stays bit-identical.
func (s *Session) useHALF16Weights() bool {
	return s.F16 && s.M != nil && s.Backend != nil && s.Backend.Caps().UploadDtype
}

// useHALKQuantWeights reports whether this session stages its resident dense k-quant weights
// (Q5_K/Q6_K in m.kqw) directly onto a device backend that consumes quantized uploads (#9352).
func (s *Session) useHALKQuantWeights() bool {
	return s.M != nil && s.M.kqw != nil && s.Backend != nil && s.Backend.Caps().UploadDtype
}

// useHALKQuantWeight applies the exact native capability gate for dense Q6_K
// weights. Backends whose device-weight dtype probe already promises a resident
// Q6_K MatMul need no extra, backend-specific contract. When a backend exposes
// the optional Q6_K execution probe, however, that probe is authoritative; this
// keeps a Vulkan bundle with a missing optional shader on the dequantized path.
// Other resident k-quant formats retain their established admission behavior.
func (s *Session) useHALKQuantWeight(qt *kQuantTensor) bool {
	if !s.useHALKQuantWeights() || qt == nil {
		return false
	}
	if dt, ok := rawIQDenseHALDtypeFor(qt); ok {
		// Native i-quants (05f) stage only on a device backend that admits the raw dtype.
		return s.Backend.Caps().DeviceMemory && compute.BackendSupportsDeviceWeightDtype(s.Backend, dt)
	}
	if !SupportsHALKQuant(qt.kind) {
		return false
	}
	if qt.kind != kindQ6K {
		return true
	}
	if !s.Backend.Caps().DeviceMemory || !compute.BackendSupportsDeviceWeightDtype(s.Backend, compute.Q6_K) {
		return false
	}
	if native, ok := s.Backend.(compute.Qwen35MTPQ6KBackend); ok {
		return native.SupportsQ6KMatMul()
	}
	return true
}

var halQ8BatchLayers = envIntMin("FAK_HAL_Q8_BATCH_LAYERS", 0, 2)

// weightHALStaged caches one resident quantized weight on the backend under key,
// uploading it as dtype exactly once. On a cache hit the cached tensor is returned
// without ever calling mk; only a miss builds the src via mk (which carries the
// per-format construction + its own nil-tensor guard) and uploads it. Shared by
// weightHALQ8 / weightHALQ4K.
func (s *Session) weightHALStaged(key string, mk func() compute.Tensor, dtype compute.Dtype) compute.Tensor {
	stage := func() compute.Tensor { return s.Backend.Upload(mk(), dtype) }
	return s.cachedImmutableWeight(key, key, stage)
}

// requireTensorPresent panics with the uniform "missing weight" message the
// weightHALQ8/weightHALQ4K staged builders both raise when their source tensor is
// nil. kind names the tensor family (e.g. "Q8", "Q4_K") in the message.
func requireTensorPresent(missing bool, kind, name string) {
	if missing {
		panic("model: missing " + kind + " tensor " + name)
	}
}

func (s *Session) weightHALQ8(name string, qt *q8Tensor) compute.Tensor {
	return s.weightHALStagedBounded("q8:"+name, name, func() compute.Tensor {
		requireTensorPresent(qt == nil, "Q8", name)
		return compute.NewQ8(compute.Default(), []int{qt.out, qt.in}, qt.q, qt.d, qBlk)
	}, compute.Q8_0, q8ResidentBytes(qt))
}

// weightHALQ4K stages a resident Q4_K weight (raw GGUF super-block bytes) onto the backend, the
// Q4_K twin of weightHALQ8. The cuda backend copies the raw super-blocks resident and serves them
// with k_q4k_gemm (the dequant-fused tile, #485); the cpu-ref backend dequants them in its Q4_K
// MatMul. Cached in halW so a device session uploads each weight to VRAM exactly once. This is what
// lets the GLM-DSA forward run its dense projections from a memory-lean Q4_K model on the device —
// the Q4_K majority of a 753B GLM-5.2 on the GPU, with only ~0.56 B/weight resident.
func (s *Session) weightHALQ4K(name string, qt *q4kTensor) compute.Tensor {
	wt := s.weightHALStagedBounded("q4k:"+name, name, func() compute.Tensor {
		requireTensorPresent(qt == nil, "Q4_K", name)
		raw, err := qt.materializeRaw()
		if err != nil {
			panic("model: lazy Q4_K read " + name + ": " + err.Error())
		}
		return compute.NewQ4K(compute.Default(), []int{qt.out, qt.in}, raw)
	}, compute.Q4_K, q4kResidentBytes(qt))
	if q4kHostCopyReleasable(s, name, qt, wt.Ready()) {
		// Single residency: the device tensor is authoritative for every q4_k matmul
		// (useHALQ4KWeights), so the host packed copy is duplicated footprint: the SAME pool on a
		// unified-memory APU, ~15 GiB of Go heap for a 27B on a discrete card (FAK_Q4K_FREE_CPU=device).
		// Idempotent: a second call with raw already nil re-derives false (len(raw)==0, but the
		// gate never reads raw) and, being a no-op assignment, cannot resurrect a stale copy.
		qt.raw = nil
	}
	return wt
}

// weightHALKQuant stages verbatim k-quant GGUF bytes dispatched through the quant registry.
// CUDA dequantizes in the GEMV tile, so residency remains at checkpoint size and warm calls reuse the same allocation.
func (s *Session) weightHALKQuant(name string, qt *kQuantTensor) compute.Tensor {
	if s.Backend == nil || qt == nil {
		panic("model: weightHALKQuant requires backend and tensor: " + name)
	}
	desc, ok := LookupQuantDescriptor(qt.kind)
	if !ok || !(desc.SupportsHAL() || compute.IsRawIQ(desc.Dtype())) {
		panic("model: unsupported resident expert k-quant: " + qt.kind.String())
	}
	host := func() compute.Tensor {
		// A bounded streamed-dense k-quant (#13201) is held as a lazy range with no raw bytes;
		// fault it in here exactly as weightHALQ4K does, rather than staging an empty payload.
		raw, err := qt.materializeRaw()
		if err != nil {
			panic("model: lazy " + qt.kind.String() + " read " + name + ": " + err.Error())
		}
		return desc.NewHostTensor(qt.out, qt.in, raw)
	}
	return s.weightHALStagedBounded(desc.KeyPrefix()+name, name, host, desc.Dtype(), kQuantResidentBytes(qt))
}

// supportsRoutedExpertKQuant is the explicit optional capability used both by
// dispatch and execution. Keeping the predicate in one place prevents an earlier
// host fast path from silently intercepting a backend that can keep expert weights
// resident.
func (s *Session) supportsRoutedExpertKQuant() bool {
	if s == nil || s.Backend == nil {
		return false
	}
	routed, ok := s.Backend.(interface{ SupportsRoutedExpertKQuant() bool })
	return ok && routed.SupportsRoutedExpertKQuant()
}

// expertWeightDtype reports the device operand dtype this resolved expert projection would be
// staged as, or ok=false when no device representation exists. It mirrors the tier dispatch in
// expertSwiGLUHAL's resident() closure: a resident Q4_K tensor is compute.Q4_K, a resident
// k-quant is the dtype its registered HAL descriptor names, and a checkpoint-served projection
// carries its own device dtype. IQ2/IQ1_M registered raw representations are admitted only through
// supportsExpertWeight's explicit backend probe, without changing the generic registry.
// Other unregistered/non-HAL k-quants report ok=false rather than panicking inside staging.
func (w expertWeight) deviceDtype() (compute.Dtype, bool) {
	switch {
	case w.q4 != nil:
		return compute.Q4_K, true
	case w.kq != nil:
		desc, ok := LookupQuantDescriptor(w.kq.kind)
		if !ok || desc.Dtype() == 0 {
			return 0, false
		}
		if !desc.SupportsHAL() {
			dt, raw := rawIQDenseHALDtypeFor(w.kq)
			if !raw || (dt != compute.IQ2_XXS && dt != compute.IQ2_XS && dt != compute.IQ1_M) {
				return 0, false
			}
		}
		return desc.Dtype(), true
	case w.ck != nil:
		if w.ck.dt == 0 {
			return 0, false
		}
		return w.ck.dt, true
	default:
		return 0, false
	}
}

// supportsExpertWeight reports whether the session backend can stage this resolved routed-expert
// projection as a device weight the HAL route may execute.
//
// The authority is the backend's per-dtype device MatMul support (BackendSupportsDeviceWeightDtype)
// — NOT the SupportsRoutedExpertKQuant marker, which only CUDA advertises. A backend that reports
// support for the ACTUAL operand dtype of every projection is admitted even without the marker, so
// Vulkan's Q2_K/Q4_K/Q6_K expert slate is no longer barred from a route it can genuinely run.
//
// Backward compatibility (fak#13360): a backend that advertises the legacy SupportsRoutedExpertKQuant
// marker without implementing SupportsDeviceWeightDtype retains the pre-change admission — the
// dtype check is a strict BROADENING for marker-less backends and must never narrow a route that
// previously ran. A marker ALONE still never admits a dtype the backend's MatMul cannot serve: when
// the backend implements the predicate, its verdict is consulted and can refuse (see the marker-only
// negative control). A projection with no device representation (unregistered/non-HAL k-quant, or a
// dtype-less checkpoint descriptor) fails closed here rather than panicking inside staging.
func (s *Session) supportsExpertWeight(w expertWeight) bool {
	if s == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory {
		return false
	}
	dt, ok := w.deviceDtype()
	if !ok {
		return false
	}
	// Newly admitted native IQ2/IQ1_M experts require a concrete per-dtype promise;
	// the legacy marker cannot establish raw storage/kernel compatibility.
	if dt == compute.IQ2_XXS || dt == compute.IQ2_XS || dt == compute.IQ1_M {
		return compute.BackendSupportsDeviceWeightDtype(s.Backend, dt)
	}
	if _, typed := s.Backend.(compute.KQuantDeviceKernel); typed {
		return compute.BackendSupportsDeviceWeightDtype(s.Backend, dt)
	}
	// Marker-only backend (no per-dtype predicate): preserve the legacy admission.
	return s.supportsRoutedExpertKQuant()
}

// expertWeight is one resolved routed-expert projection: its canonical tensor name plus whichever
// tier can serve it — a resident quantized representation the model carries (q4 or kq), or the
// R5/#5616 checkpoint descriptor (ck) that says how to fault it out of the fused slab. Exactly one
// of the three is non-nil.
//
// ck carries a DESCRIPTOR, not bytes, and that distinction is the rung: a checkpoint-served weight
// is resolved, keyed, sized and held without any IO, and its stride is read only when the bounded
// device ring actually misses it.
type expertWeight struct {
	name string
	q4   *q4kTensor
	kq   *kQuantTensor
	ck   *checkpointStaging
	// borrowed marks immutable checkpoint bytes shared by fault waiters. A
	// consumer without borrow-safe upload must copy them without mutating w.
	borrowed bool
}

// halKey is the dtype-prefixed staging key this weight lands under — the same key weightHALQ4K /
// weightHALKQuant use for halW and for the routed-expert ring, so a hold names exactly the resident
// the staging created. A checkpoint-served weight reports the key its own tier derived, which is
// built to the same rule, so a resident and a faulted copy of one projection are one ring entry.
func (w expertWeight) halKey() string {
	if w.ck != nil {
		return w.ck.key
	}
	if w.q4 != nil {
		return "q4k:" + w.name
	}
	if w.kq != nil {
		if desc, ok := LookupQuantDescriptor(w.kq.kind); ok && desc.KeyPrefix() != "" {
			return desc.KeyPrefix() + w.name
		}
	}
	return "kquant-raw:" + w.name
}

// resolveExpertWeight resolves one routed-expert projection to whichever tier is actually reachable:
// the resident stores first, then — only when both are empty for this name — the R5/#5616 checkpoint
// tier. The resident stores WIN, so a fully-resident checkpoint never touches the tier and this is
// the pre-R5 path byte-for-byte; a model with no tier answers exactly as it did before.
//
// Resolution reads NOTHING in every case. That is what lets both consumers decide an expert is
// reachable before staging any of it, and what keeps a checkpoint expert already resident in the
// ring free of checkpoint IO.
//
// It is the single resolution both consumers share — the demand path (expertSwiGLUHAL, below) and
// the R3 activated-set prefetch (expert_ring_prefetch.go) — because a prefetch that resolved
// weights by a different rule than the GEMM would stage residents the GEMM then missed.
func (s *Session) resolveExpertWeight(name string) (expertWeight, bool) {
	if s == nil || s.M == nil {
		return expertWeight{}, false
	}
	if qt := s.M.q4kw[name]; qt != nil {
		return expertWeight{name: name, q4: qt}, true
	}
	if qt := s.M.kqw[name]; qt != nil {
		// Demand and prefetch may stage only the formats weightHALKQuant supports.
		// Other packed residents execute through the native host path.
		w := expertWeight{name: name, kq: qt}
		if _, ok := w.deviceDtype(); !ok {
			return expertWeight{}, false
		}
		return w, true
	}
	ck, ok := s.M.expertCheckpoint.stagingForBackend(name, s.Backend)
	if !ok {
		return expertWeight{}, false
	}
	return expertWeight{name: name, ck: ck}, true
}

// expertSwiGLUHAL keeps routed expert gate/up/down projections and the SwiGLU
// activation on Backend. It admits only projections with an honest resident Q4_K
// or one-time-staged F16 Q5_K/Q6_K representation.
func (s *Session) expertSwiGLUHAL(gateName, upName, downName string, x []float32) ([]float32, bool) {
	if s == nil || s.halW == nil {
		return nil, false
	}
	// A --n-cpu-moe session has deliberately routed the expert BYTES to host RAM
	// (hostOffloadWeight); the three-operand HAL route would stage them to device memory and
	// defeat the offload budget. Engine selection for those experts belongs to the split's
	// device seam (#13128), so decline here and let expertSwiGLU's split branch decide.
	if s.CPUOffloadExperts {
		return nil, false
	}
	weights := make([]expertWeight, 3)
	for i, name := range []string{gateName, upName, downName} {
		var found bool
		weights[i], found = s.resolveExpertWeight(name)
		if !found {
			return nil, false
		}
		// Admission is per-operand and all-or-nothing: EVERY projection's ACTUAL operand
		// dtype must have a resident device MatMul kernel before any of the three is
		// staged. The SupportsRoutedExpertKQuant marker is no longer the authority (a
		// marker alone never admits an unserved dtype), so a backend that reports
		// per-dtype support - Vulkan's Q2_K/Q4_K/Q6_K set, say - is no longer barred from
		// an expert slate it can genuinely run, while a backend that cannot serve any
		// operand still declines exactly as before. A projection with no device
		// representation (unregistered/non-HAL k-quant, or a dtype-less checkpoint
		// descriptor) fails closed here rather than panicking inside staging. (fak#13360)
		if !s.supportsExpertWeight(weights[i]) {
			return nil, false
		}
	}

	// Raw k-quant residency is already included in the model plan; no expanded F16 copy is created.
	// A checkpoint-served projection goes through the SAME bounded staging as a resident one — same
	// key, same dtype, same byte accounting — so the ring cannot tell the two apart and a hit costs
	// no checkpoint read.
	resident := func(w expertWeight) compute.Tensor {
		switch {
		case w.q4 != nil:
			return s.weightHALQ4K(w.name, w.q4)
		case w.kq != nil:
			return s.weightHALKQuant(w.name, w.kq)
		default:
			return s.weightHALStagedBounded(w.ck.key, w.name, w.ck.mk, w.ck.dt, w.ck.bytes)
		}
	}
	// One expert is THREE weights used together, so under a bounded routed-expert ring
	// (Session.ExpertRingBytes, #5611) staging `up` could evict `gate` and Free a handle the GEMMs
	// below still need. Hold each weight for the rest of this expert's computation and release it on
	// return; without a ring every hold is a no-op and this is byte-for-byte the previous path.
	//
	// Under a SHARED ring (R7/#5618) staging and holding must be ONE span, not two statements: a peer
	// agent's stage landing between them could evict the handle just returned and Free it — a
	// use-after-free the per-session ring could not produce, because nothing else could touch it. The
	// span is reentrant, so weightHALStagedBounded's own span nests inside this one, and it is a
	// no-op under the per-session default.
	staged := make([]compute.Tensor, len(weights))
	for i, w := range weights {
		r := s.routedExpertRing(w.name)
		if r == nil {
			staged[i] = resident(w)
			continue
		}
		done := s.ringEnter(r)
		staged[i] = resident(w)
		r.hold(w.halKey())
		done()
		defer func(key string) {
			done := s.ringEnter(r)
			r.release(key)
			done()
		}(w.halKey())
	}
	gateW, upW, downW := staged[0], staged[1], staged[2]

	// Keep the existing release attempts and order, without letting a secondary
	// Free panic replace the selected operation's original fault.
	var cleanup any
	defer func() {
		if primary := recover(); primary != nil {
			panic(primary)
		}
		if cleanup != nil {
			panic(cleanup)
		}
	}()
	free := func(t compute.Tensor) {
		defer func() {
			if r := recover(); r != nil && cleanup == nil {
				cleanup = r
			}
		}()
		s.Backend.Free(t)
	}

	hostX := compute.NewF32(compute.Default(), []int{len(x)}, append([]float32(nil), x...))
	dx := s.Backend.Upload(hostX, compute.F32)
	defer free(dx)
	gate := s.Backend.MatMul(gateW, dx)
	defer free(gate)
	up := s.Backend.MatMul(upW, dx)
	defer free(up)
	act := s.Backend.SwiGLU(gate, up)
	defer free(act)
	out := s.Backend.MatMul(downW, act)
	defer free(out)
	// Read may borrow out: own the successful host row before deferred Free.
	return append([]float32(nil), s.Backend.Read(out)...), true
}

// weightHALF16 stages the host f32 weight `name` onto the backend narrowed to device F16, the
// F16 twin of weightHALQ8/weightHALQ4K. Unlike those there is no resident prequantized source: the
// same manifest f32 tensor the f32 weightHAL uploads is handed to Upload with compute.F16, and an
// UploadDtype-capable backend narrows it to __half at H2D (#484). Cached under the f16 key so a
// device session uploads each weight to VRAM exactly once, like the Q8/Q4_K staged builders.
func (s *Session) weightHALF16(name string) compute.Tensor {
	return s.weightHALStaged("f16:"+name, func() compute.Tensor {
		meta, ok := s.M.manifest[name]
		if !ok {
			panic("model: missing tensor " + name)
		}
		return compute.NewF32(compute.Default(), append([]int(nil), meta.Shape...), s.M.tensor(name))
	}, compute.F16)
}

func (s *Session) matWeightHAL(name string) compute.Tensor {
	if s.useHALQ8Weights() {
		if qt, ok := s.M.q8w[name]; ok {
			return s.weightHALQ8(name, qt)
		}
	}
	if s.useHALQ4KWeights() {
		if qt, ok := s.M.q4kw[name]; ok {
			return s.weightHALQ4K(name, qt)
		}
	}
	if s.useHALKQuantWeights() {
		if qt, ok := s.M.kqw[name]; ok && s.useHALKQuantWeight(qt) {
			return s.weightHALKQuant(name, qt)
		}
	}
	if qt, ok := s.M.kqw[name]; ok {
		if _, raw := rawIQDenseHALDtypeFor(qt); raw {
			return s.weightHALRawIQExpanded(name, qt)
		}
	}

	if s.useHALF16Weights() {
		return s.weightHALF16(name)
	}
	return s.weightHAL(name)
}

// weightHALRawIQExpanded stages a packed native i-quant dense weight (05f) on a backend that
// cannot take the raw dtype: the loader kept it packed (so it has no Q8/F32 copy), and this
// expands it once at staging to Q8_0 (or F32 when the session does not stage Q8), the
// representation the loader would otherwise have produced.
func (s *Session) weightHALRawIQExpanded(name string, qt *kQuantTensor) compute.Tensor {
	dt, _ := rawIQDenseHALDtypeFor(qt)
	q8 := s.useHALQ8Weights()
	key := "iqexp-f32:" + name
	as := compute.F32
	if q8 {
		key, as = "iqexp-q8:"+name, compute.Q8_0
	}
	return s.weightHALStaged(key, func() compute.Tensor {
		raw, err := qt.materializeRaw()
		if err != nil {
			panic("model: lazy " + qt.kind.String() + " read " + name + ": " + err.Error())
		}
		f := compute.DequantRawIQ(dt, qt.out, qt.in, raw)
		if q8 {
			compute.RecordWeightRequant(dt, compute.Q8_0, len(raw), int(compute.Q8ResidentBytes(qt.out, qt.in, qBlk)))
			return compute.QuantizeQ8(compute.Default(), []int{qt.out, qt.in}, f, qBlk)
		}
		compute.RecordWeightRequant(dt, compute.F32, len(raw), 4*len(f))
		return compute.NewF32(compute.Default(), []int{qt.out, qt.in}, f)
	}, as)
}

func (s *Session) lmHeadHAL() compute.Tensor {
	if s.M.has("lm_head.weight") {
		return s.weightHAL("lm_head.weight")
	}
	return s.weightHAL("model.embed_tokens.weight")
}

func (s *Session) lmHeadMatHAL() compute.Tensor {
	if s.useHALQ8Weights() {
		name := s.M.headName()
		if qt, ok := s.M.q8w[name]; ok {
			return s.weightHALQ8(name, qt)
		}
	}
	if s.useHALQ4KWeights() {
		name := s.M.q4kHeadName()
		if qt, ok := s.M.q4kw[name]; ok {
			return s.weightHALQ4K(name, qt)
		}
	}
	if s.useHALKQuantWeights() {
		name := "lm_head.weight"
		if _, ok := s.M.kqw[name]; !ok {
			name = "model.embed_tokens.weight"
		}
		if qt, ok := s.M.kqw[name]; ok && s.useHALKQuantWeight(qt) {
			return s.weightHALKQuant(name, qt)
		}
	}
	if s.useHALF16Weights() {
		name := "lm_head.weight"
		if !s.M.has(name) {
			name = "model.embed_tokens.weight"
		}
		return s.weightHALF16(name)
	}
	return s.lmHeadHAL()
}

type batchBackend interface {
	BeginBatch()
	FlushBatch()
}

// batchCycler closes one batch window and opens the next without waiting for the
// closed one to execute.
type batchCycler interface {
	CycleBatch()
}

type ropeInPlaceBackend interface {
	RoPEInPlace(x compute.Tensor, pos, nHeads, headDim int, theta float64) compute.Tensor
}

type kvRoPEAppender interface {
	AppendKVRoPE(layer int, kRaw, val compute.Tensor, pos, nHeads, headDim int, theta float64)
}

type matMulAddBackend interface {
	MatMulAddInPlace(dst, w, x compute.Tensor)
}

type matMulArgmaxBackend interface {
	MatMulArgmax(w, x compute.Tensor) int
}

type rmsNormMatMulArgmaxBackend interface {
	RMSNormMatMulArgmax(w, x, normWeight compute.Tensor, eps float32) int
}

type rmsNormMatMulBackend interface {
	RMSNormMatMul(w, x, normWeight compute.Tensor, eps float32) compute.Tensor
}

type swigluMatMulAddBackend interface {
	SwiGLUMatMulAddInPlace(dst, w, gate, up compute.Tensor)
}

type matMul2Backend interface {
	MatMul2(w0, w1, x compute.Tensor) (compute.Tensor, compute.Tensor)
}

type matMul3Backend interface {
	MatMul3(wq, wk, wv, x compute.Tensor) (compute.Tensor, compute.Tensor, compute.Tensor)
}

type rmsNormMatMul2Backend interface {
	RMSNormMatMul2(w0, w1, x, normWeight compute.Tensor, eps float32) (compute.Tensor, compute.Tensor)
}

type rmsNormMatMul3Backend interface {
	RMSNormMatMul3(wq, wk, wv, x, normWeight compute.Tensor, eps float32) (compute.Tensor, compute.Tensor, compute.Tensor)
}

type weightBufferCapBackend interface {
	MaxWeightBufferBytes() int64
}

func f32TensorBytes(shape []int) (int64, bool) {
	elements := int64(1)
	for _, dimension := range shape {
		if dimension <= 0 || elements > (1<<63-1)/int64(dimension) {
			return 0, false
		}
		elements *= int64(dimension)
	}
	bytesPerElement := int64(compute.F32.Bytes())
	if elements > (1<<63-1)/bytesPerElement {
		return 0, false
	}
	return elements * bytesPerElement, true
}

func deviceEmbeddingTableFits(be compute.Backend, shape []int) bool {
	bytes, valid := f32TensorBytes(shape)
	if !valid {
		return false
	}
	capper, ok := be.(weightBufferCapBackend)
	if !ok || capper.MaxWeightBufferBytes() <= 0 {
		return true
	}
	return bytes <= capper.MaxWeightBufferBytes()
}

type embeddingRowBackend interface {
	EmbeddingRow(table compute.Tensor, row int) compute.Tensor
}

type halOutputMode uint8

const (
	halNoLogits halOutputMode = iota
	halFullLogits
	halArgmax
	// halRetainedArgmax preserves the full-logit projection while reducing its
	// token before tokenHALOutput closes the backend batch.
	halRetainedArgmax
)

// tokenHALOutput is the f32 decode/prefill step expressed through compute.Backend whole-op
// calls. With cpu-ref it must be byte-identical to tokenHidden+head; with a future Approx
// backend it is held to that backend's argmax/cosine gate, never the exact rungs. The output
// mode lets prompt ingestion skip discarded logits and greedy decode use a device argmax.
// A retained greedy distribution uses the same full-logit projection, then reduces it
// after any graph launch and before the deferred batch flush.
func (s *Session) tokenHALOutput(id, pos int, mode halOutputMode) (compute.Tensor, int) {
	s.ensureOpenBackendSession()
	finishLineage := s.beginHALTokenLineageWrite([]int{id})
	defer finishLineage()
	be := s.Backend
	m, cfg := s.M, s.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	scale := cfg.attnScale()

	var x compute.Tensor
	var embedTable compute.Tensor
	embedder, useDeviceEmbed := be.(embeddingRowBackend)
	if meta, ok := m.manifest["model.embed_tokens.weight"]; ok && !deviceEmbeddingTableFits(be, meta.Shape) {
		useDeviceEmbed = false
	}
	if m.Q2KEmbedding != nil {
		useDeviceEmbed = false
	}
	var q2kEmbedRow func(int) compute.Tensor
	if !useDeviceEmbed {
		q2kEmbedRow = s.q2kEmbeddingRowGatherHAL()
	}
	if useDeviceEmbed {
		embedTable = s.weightHAL("model.embed_tokens.weight")
	} else if q2kEmbedRow != nil {
		// The gather fences its own dispatch, so it runs before the token's batch opens.
		x = q2kEmbedRow(id)
	} else {
		if be.Caps().DeviceMemory {
			compute.CountHostFallback(hostFallbackEmbedRowUpload)
		}
		if m.Q2KEmbedding != nil {
			buf := make([]float32, H)
			if err := m.Q2KEmbedding.GatherRow(id, buf, 1.0); err != nil {
				panic(err)
			}
			s.admitHostStage(HostStageEmbeddingRowUpload)
			x = s.uploadHostF32([]int{H}, buf, compute.MemoryActivation, "hal-token-input")
		} else {
			s.admitHostStage(HostStageEmbeddingRowUpload)
			x = s.uploadHostF32([]int{H}, append([]float32(nil), m.embedRows()[id*H:(id+1)*H]...), compute.MemoryActivation, "hal-token-input")
		}
	}
	var batch batchBackend
	if b, ok := be.(batchBackend); ok {
		batch = b
		batch.BeginBatch()
		defer batch.FlushBatch()
	}
	if useDeviceEmbed {
		x = embedder.EmbeddingRow(embedTable, id)
	}
	featureResidualReleased := false
	if s.qwen35TargetFeatureTxn != nil || s.qwen35TargetLayerCapture != nil {
		defer func() {
			if !featureResidualReleased {
				if batch != nil {
					batch.FlushBatch()
				}
				be.Free(x)
			}
		}()
	}
	rope := func(x compute.Tensor, pos, nHeads, headDim int, theta float64) compute.Tensor {
		if r, ok := be.(ropeInPlaceBackend); ok {
			return r.RoPEInPlace(x, pos, nHeads, headDim, theta)
		}
		return be.RoPE(x, pos, nHeads, headDim, theta)
	}
	addMatMul := func(dst, w, x compute.Tensor) {
		if fused, ok := be.(matMulAddBackend); ok && w.Dtype == compute.F32 {
			fused.MatMulAddInPlace(dst, w, x)
			return
		}
		y := be.MatMul(w, x)
		be.AddInPlace(dst, y)
	}
	useQ8Weights := s.useHALQ8Weights()

	// CUDA-graph fast path: capture this token's whole op stream and replay it as ONE launch
	// — the only way past the proven ~12 tok/s op-per-call WSL floor. Pin the goroutine so the
	// open capture sees a single consistent stream. The x upload above and the logits Read
	// below stay OUTSIDE the captured region.
	//
	// We capture ONLY a logits-producing step (the steady decode topology the kept exec graph
	// reuses via cudaGraphExecUpdate) and ONLY after one such step has already run UNCAPTURED
	// (halLogitsWarm). That uncaptured step pools every weight (model.norm, lm_head) and every
	// transient size (incl. the vocab-wide logits buffer); without it the first captured logits
	// step hit a fresh cudaMalloc mid-capture and crashed the serve (#932). A noLogits prefill
	// step is left uncaptured: its topology differs from the decode graph, and it never warms
	// the logits path, so it must not be the step that instantiates the reused exec.
	gr, canGraph := be.(graphBackend)
	// One predicate (cudaGraphCaptureEligible) decides this capture and the session's
	// fixed KV prealloc; cudaGraphCaptureReady adds the per-session conditions.
	gpuLayers, isSplit := s.validateDenseGPULayers()
	canGraph = canGraph && s.cudaGraphCaptureReady(isSplit)
	once, hasOnce := be.(captureOnceBackend)
	if hasOnce {
		graphReplayWitnessArmed.Store(true)
	}
	onceEligible := hasOnce && canGraph && (mode == halFullLogits || mode == halArgmax) && s.halLogitsWarm &&
		!cfg.IsQwen35Hybrid() && !cfg.IsDeepSeekV4() && !useQ8Weights && m.Q2KEmbedding == nil &&
		!s.captureTargetHidden && s.qwen35TargetFeatureTxn == nil && s.qwen35TargetLayerCapture == nil && s.captureOnceF32Weights()
	if hasOnce && !onceEligible {
		once.GraphOnceInvalidate()
	}
	if onceEligible {
		runtime.LockOSThread()
		logits, used := func() (compute.Tensor, bool) {
			defer runtime.UnlockOSThread()
			return once.GraphOnceReplay(x, s.halKV, pos)
		}()
		if used {
			graphReplayEngagedTokens.Add(1)
			be.Free(x)
			featureResidualReleased = true
			s.halStep++
			s.halLogitsWarm = true
			if mode == halArgmax {
				return compute.Tensor{}, be.Argmax(logits)
			}
			if mode == halRetainedArgmax {
				return logits, be.Argmax(logits)
			}
			return logits, 0
		}
	}
	// P3 witness: a capture-once-capable backend ran this logits-producing token
	// through the per-layer host loop after the session had already warmed its
	// logits path — replay refused, the graph invalidated, or a re-capture in
	// flight. The pre-warmup uncaptured step is not a degradation.
	if hasOnce && mode != halNoLogits && s.halLogitsWarm {
		graphReplayDegradedTokens.Add(1)
	}
	capturing, onceCapturing, onceCaptured := false, false, false
	if onceEligible {
		runtime.LockOSThread()
		started := false
		func() {
			defer func() {
				if !started {
					runtime.UnlockOSThread()
				}
			}()
			started = once.GraphOnceBegin(x, s.halKV, pos)
		}()
		capturing, onceCapturing = started, started
	}
	if !capturing && canGraph && mode != halNoLogits && s.halLogitsWarm {
		runtime.LockOSThread()
		if gr.GraphBegin() {
			capturing = true
		} else {
			runtime.UnlockOSThread()
		}
	}
	// Panic-safety: if anything below unwinds (e.g. an unforeseen mid-capture cudaMalloc, or a
	// KV append past the preallocated capacity) while a capture is still open, end+discard it so
	// the shared stream is not left in capture mode and the PROCESS survives for the next
	// request. finishGraph clears `capturing` on the normal path, making this a no-op then.
	defer func() {
		if capturing {
			defer runtime.UnlockOSThread()
			capturing = false
			if onceCapturing {
				once.GraphOnceAbort()
			} else {
				gr.GraphAbort()
			}
		}
	}()
	finishGraph := func() {
		if capturing {
			if onceCapturing {
				once.GraphOnceEnd()
				onceCaptured = true
			} else {
				gr.GraphEndLaunch()
			}
			s.graphCaptured = true
			runtime.UnlockOSThread()
			capturing = false
		}
		featureResidualReleased = true
		be.Free(x) // per-token input/residual buffer; weights and KV are owned elsewhere.
		s.halStep++
		if mode != halNoLogits {
			// A full logits path just ran; its weights + transient sizes are now pooled, so the
			// next logits step is safe to capture.
			s.halLogitsWarm = true
		}
	}

	targetLayers := cfg.NumLayers
	if isSplit {
		targetLayers = gpuLayers
	}

	for l := 0; l < targetLayers; l++ {
		p := func(str string) string { return layerName(l, str) }
		if cfg.IsQwen35Hybrid() {
			if cfg.isLinearAttnLayer(l) {
				s.qwen35LinearHAL(l, x, eps)
			} else {
				s.qwen35FullAttentionHAL(l, pos, x, eps, scale, grp)
			}
		} else {
			var q, kRaw, v compute.Tensor
			inputNorm := s.normWeightHAL(p("input_layernorm.weight"))
			if fused, ok := be.(rmsNormMatMul3Backend); ok && !cfg.AttentionBias {
				q, kRaw, v = fused.RMSNormMatMul3(
					s.matWeightHAL(p("self_attn.q_proj.weight")),
					s.matWeightHAL(p("self_attn.k_proj.weight")),
					s.matWeightHAL(p("self_attn.v_proj.weight")),
					x,
					inputNorm,
					eps,
				)
			} else {
				xn := be.RMSNorm(x, inputNorm, eps)
				if fused, ok := be.(matMul3Backend); ok && !cfg.AttentionBias {
					q, kRaw, v = fused.MatMul3(
						s.matWeightHAL(p("self_attn.q_proj.weight")),
						s.matWeightHAL(p("self_attn.k_proj.weight")),
						s.matWeightHAL(p("self_attn.v_proj.weight")),
						xn,
					)
				} else {
					q = be.MatMul(s.matWeightHAL(p("self_attn.q_proj.weight")), xn)
					kRaw = be.MatMul(s.matWeightHAL(p("self_attn.k_proj.weight")), xn)
					v = be.MatMul(s.matWeightHAL(p("self_attn.v_proj.weight")), xn)
				}
			}
			if cfg.AttentionBias {
				be.AddBias(q, s.weightHAL(p("self_attn.q_proj.bias")))
				be.AddBias(kRaw, s.weightHAL(p("self_attn.k_proj.bias")))
				be.AddBias(v, s.weightHAL(p("self_attn.v_proj.bias")))
			}
			q = rope(q, pos, nH, hd, cfg.RopeTheta)
			if appender, ok := s.halKV.(kvRoPEAppender); ok {
				appender.AppendKVRoPE(l, kRaw, v, pos, nKV, hd, cfg.RopeTheta)
			} else {
				k := be.RoPE(kRaw, pos, nKV, hd, cfg.RopeTheta)
				s.halKV.AppendKV(l, kRaw, k, v, pos)
			}

			attnOut := be.Attention(q, s.halKV, l, true, grp, scale)
			addMatMul(x, s.matWeightHAL(p("self_attn.o_proj.weight")), attnOut)
		}

		postAttnNorm := s.normWeightHAL(p("post_attention_layernorm.weight"))
		if cfg.IsDeepSeekV4() {
			if err := s.applyV4ExpertHAL(l, id, x, postAttnNorm, eps); err != nil {
				panic(err)
			}
		} else {
			var g, u compute.Tensor
			if fused, ok := be.(rmsNormMatMul2Backend); ok {
				g, u = fused.RMSNormMatMul2(
					s.matWeightHAL(p("mlp.gate_proj.weight")),
					s.matWeightHAL(p("mlp.up_proj.weight")),
					x,
					postAttnNorm,
					eps,
				)
			} else {
				xn2 := be.RMSNorm(x, postAttnNorm, eps)
				if fused, ok := be.(matMul2Backend); ok {
					g, u = fused.MatMul2(
						s.matWeightHAL(p("mlp.gate_proj.weight")),
						s.matWeightHAL(p("mlp.up_proj.weight")),
						xn2,
					)
				} else {
					g = be.MatMul(s.matWeightHAL(p("mlp.gate_proj.weight")), xn2)
					u = be.MatMul(s.matWeightHAL(p("mlp.up_proj.weight")), xn2)
				}
			}
			if fused, ok := be.(swigluMatMulAddBackend); ok {
				fused.SwiGLUMatMulAddInPlace(x, s.matWeightHAL(p("mlp.down_proj.weight")), g, u)
			} else {
				ff := be.SwiGLU(g, u)
				addMatMul(x, s.matWeightHAL(p("mlp.down_proj.weight")), ff)
			}
		}
		if s.qwen35TargetLayerCapture != nil {
			s.captureQwen35TargetLayerHAL(id, pos, l, x, batch)
		}
		if useQ8Weights && batch != nil && halQ8BatchLayers > 0 && (l+1)%halQ8BatchLayers == 0 && l+1 < cfg.NumLayers {
			if cycler, ok := batch.(batchCycler); ok {
				cycler.CycleBatch()
			} else {
				batch.FlushBatch()
				batch.BeginBatch()
			}
		}
	}

	if isSplit {
		if batch != nil {
			batch.FlushBatch()
		}
		xHost := be.Read(x)
		be.Free(x)
		s.halStep++
		if mode != halNoLogits {
			s.halLogitsWarm = true
		}

		var xf []float32
		if cfg.usesMLAMoELayout() {
			needLast := mode != halNoLogits
			out, err := s.decodeBandGLMDsa(id, xHost, gpuLayers, cfg.NumLayers, pos, false, needLast)
			if err != nil {
				panic(err)
			}
			if !needLast {
				s.Cache.appendPosition(pos, id)
				return compute.Tensor{}, 0
			}
			xf = out
		} else {
			tap := s.activeTap()
			if tap != nil && !tap.wants(pos) {
				tap = nil
			}
			prevTap := s.tapActive
			s.tapActive = tap
			defer func() { s.tapActive = prevTap }()

			for l := gpuLayers; l < cfg.NumLayers; l++ {
				cos, sin := ropeRowForLayer(cfg, l, pos)
				xHost = s.blockStep(l, pos, xHost, cos, sin, s.hostMatKernel())
			}
			s.Cache.appendPosition(pos, id)
			if tap != nil {
				tap.writeMeta(cfg, H, pos)
			}
			s.rememberTargetHidden(pos, id, xHost)
			if mode == halNoLogits {
				return compute.Tensor{}, 0
			}
			xf = s.M.finalNorm(xHost)
		}

		logits := s.headResident(xf)
		if mode == halArgmax {
			return compute.Tensor{}, argmaxF32(logits)
		}
		return s.uploadHostF32([]int{len(logits)}, logits, compute.MemoryActivation, "hal-split-logits"), 0
	}
	if s.captureTargetHidden {
		rawHidden := be.Read(x)
		if len(rawHidden) != H {
			panic(fmt.Sprintf("model: compute backend %s returned raw target hidden width %d, want %d", be.Name(), len(rawHidden), H))
		}
		for _, value := range rawHidden {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				panic(fmt.Sprintf("model: compute backend %s returned non-finite raw target hidden", be.Name()))
			}
		}
		s.rememberTargetHidden(pos, id, rawHidden)
	}

	finalMode := mode
	if onceCapturing && mode == halArgmax {
		finalMode = halRetainedArgmax
	}
	logits, next := s.halFinalLogits(x, finalMode, capturing, useQ8Weights, finishGraph)
	if onceCaptured {
		once.GraphOnceSave(logits)
	}
	if mode == halArgmax {
		return compute.Tensor{}, next
	}
	return logits, next
}

// halFinalLogits runs the post-layer final RMSNorm + lm_head and finishes the CUDA-graph
// capture, returning the same (logits, nextToken) contract as the inline tail it replaces:
// halNoLogits short-circuits; halArgmax prefers a fused norm+matmul+argmax (then a fused
// matmul+argmax, then host Argmax); the logits modes prefer a fused norm+matmul. The fused
// argmax paths stay gated on !capturing and an explicitly supported head dtype. Q2_K
// bypasses the F32-only fused-norm path so its packed resident head reaches MatMulArgmax;
// every fused-norm path otherwise stays gated on !useQ8Weights, exactly as before.
// halRetainedArgmax uses the full-logit path, never an argmax-only fused projection:
// continuation snapshots still need those exact logits after the token was selected.
func (s *Session) halFinalLogits(x compute.Tensor, mode halOutputMode, capturing, useQ8Weights bool, finishGraph func()) (compute.Tensor, int) {
	be := s.Backend
	eps := float32(s.M.Cfg.RMSNormEps)
	if mode == halNoLogits {
		finishGraph()
		return compute.Tensor{}, 0
	}
	finalNorm := s.normWeightHAL("model.norm.weight")
	if mode == halArgmax {
		head := s.lmHeadMatHAL()
		if fused, ok := be.(rmsNormMatMulArgmaxBackend); ok && !capturing && !useQ8Weights && head.Dtype != compute.Q2_K {
			next := fused.RMSNormMatMulArgmax(s.lmHeadHAL(), x, finalNorm, eps)
			finishGraph()
			return compute.Tensor{}, next
		}
	}
	if mode != halArgmax {
		if fused, ok := be.(rmsNormMatMulBackend); ok && !useQ8Weights {
			logits := fused.RMSNormMatMul(s.lmHeadHAL(), x, finalNorm, eps)
			finishGraph()
			if mode == halRetainedArgmax {
				return logits, be.Argmax(logits)
			}
			return logits, 0
		}
	}
	hidden := be.RMSNorm(x, finalNorm, eps)
	head := s.lmHeadMatHAL()
	if mode == halArgmax {
		if fused, ok := be.(matMulArgmaxBackend); ok && !capturing && (head.Dtype == compute.F32 || head.Dtype == compute.Q2_K) {
			next := fused.MatMulArgmax(head, hidden)
			finishGraph()
			return compute.Tensor{}, next
		}
		logits := be.MatMul(head, hidden)
		finishGraph()
		next := be.Argmax(logits)
		return compute.Tensor{}, next
	}
	logits := be.MatMul(head, hidden)
	finishGraph()
	if mode == halRetainedArgmax {
		return logits, be.Argmax(logits)
	}
	return logits, 0
}

// tokenHAL preserves the public Step/Prefill contract: return the full host logits.
func (s *Session) tokenHAL(id, pos int) []float32 {
	if s.qwen35TargetFeatureTxn != nil || s.qwen35TargetLayerCapture != nil {
		return s.tokenHALTargetFeatures(id, pos)
	}
	be := s.Backend
	logits, _ := s.tokenHALOutput(id, pos, halFullLogits)
	s.admitHostStage(HostStageLogitsReadback)
	out := be.Read(logits)
	if out == nil {
		panic(fmt.Sprintf("model: compute backend %s returned unreadable logits", be.Name()))
	}
	s.recycleHALToken()
	return out
}

// tokenHALNoLogits advances backend KV state for a token whose distribution is discarded.
func (s *Session) tokenHALNoLogits(id, pos int) {
	s.tokenHALOutput(id, pos, halNoLogits)
	s.recycleHALToken()
}

// tokenHALArgmax keeps greedy decode on the backend: full logits stay device-resident and
// only the winning token id crosses the host boundary.
func (s *Session) tokenHALArgmax(id, pos int) int {
	_, next := s.tokenHALOutput(id, pos, halArgmax)
	s.recycleHALToken()
	return next
}

func (s *Session) recycleHALToken() {
	// Token boundary: a device backend recycles this token's transient op buffers (the KV
	// cache has already copied what it keeps; weights are cached separately). No-op on
	// cpu-ref. This is what keeps steady-state decode off the per-op cudaMalloc path.
	if r, ok := s.Backend.(interface{ Recycle() }); ok {
		r.Recycle()
	}
}

func (s *Session) prefillHAL(ids []int, wantLogits bool) []float32 {
	return s.prefillHALContext(nil, ids, wantLogits)
}

func (s *Session) prefillHALContext(ctx context.Context, ids []int, wantLogits bool) []float32 {
	s.ensureOpenBackendSession()
	if len(ids) == 0 {
		return nil
	}
	if logits, ok := s.prefillQwen35SplitRoute(ids, wantLogits); ok {
		return logits
	}
	if result, used, err := s.tryQwen35SequencePrefill(ids, wantLogits); used {
		if err != nil {
			s.failBackendForward(-1, "sequence prefill", err)
		}
		var logits []float32
		if wantLogits {
			logits = s.Backend.Read(result.Logits)
			s.halLogitsWarm = true
		}
		s.halStep += len(ids)
		s.retireRequestResources()
		return logits
	}
	panel, reason := s.promptPanelSelect(ids)
	if len(ids) > 1 {
		s.observeQ4KPrefillGEMM(promptPanelRouteLabel(reason))
	}
	if reason == promptPanelSelected {
		return s.prefillHALPanel(panel, ids, wantLogits)
	}
	// Sequence/panel operations above keep their own atomic boundary. An EP
	// frame must also finish on every rank: one caller's context cannot strand
	// peers inside an announced collective. The existing local scalar
	// token loop can observe cancellation here, after prior token retirement.
	s.validateDenseGPULayers()
	interruptible := ctx != nil && s.M.epCoord == nil && s.M.epRanks <= 1 && !s.M.epRankSet
	last := len(ids) - 1
	for i, id := range ids {
		if interruptible && ctx.Err() != nil {
			return nil
		}
		if i == last && wantLogits {
			return s.tokenHAL(id, s.halKV.Len())
		}
		s.tokenHALNoLogits(id, s.halKV.Len())
	}
	return nil
}
