package model

import (
	"fmt"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// BackendForwardOperationError is a fail-closed compute-HAL operation failure. The
// affected Session is closed before this value is raised; Unwrap preserves the backend's
// typed CUDA error for callers that recover at the request boundary.
type BackendForwardOperationError struct {
	Backend string
	Forward ForwardPathKind
	Path    string
	Layer   int
	Stage   string
	Cause   error
}

// ExecutionPolicy controls whether a Session may use legacy host correctness paths.
type ExecutionPolicy uint8

const (
	ExecutionPolicyPortable ExecutionPolicy = iota
	ExecutionPolicyDeviceOnly
)

// SetExecutionPolicy fixes the execution policy before a session begins inference.
func (s *Session) SetExecutionPolicy(policy ExecutionPolicy) {
	if s == nil {
		return
	}
	s.executionPolicy = policy
}

// HostFallbackObserved reports a host fallback attempt under the strict production policy.
func (s *Session) HostFallbackObserved() bool { return s != nil && s.hostFallbackObserved }

// BackendSessionClosed reports whether fail-closed teardown retired this session.
func (s *Session) BackendSessionClosed() bool { return s != nil && s.halClosed }

func (s *Session) deviceOnlyForward() ForwardPathKind {
	if s == nil || s.M == nil {
		return ForwardAttnSeqGQA
	}
	cfg := s.M.Cfg
	switch {
	case cfg.IsDeepSeekV41():
		return ForwardPathKind("deepseek41")
	case cfg.usesMLAMoELayout():
		return ForwardGLMDsaMLA
	case cfg.isMiniMaxSparseAttn():
		return ForwardMiniMax
	case cfg.isGemma4():
		return ForwardGemma4
	case cfg.IsQwen35Hybrid():
		return ForwardQwen35GDN
	default:
		return ForwardAttnSeqGQA
	}
}

func (s *Session) refuseHostFallback(stage string) {
	s.refuseHostFallbackCause(stage, fmt.Errorf("%w: device-only execution policy forbids host model compute", ErrDeviceOnlyHostStage))
}

func (s *Session) refuseHostFallbackCause(stage string, cause error) {
	if s == nil || s.executionPolicy != ExecutionPolicyDeviceOnly {
		return
	}
	s.hostFallbackObserved = true
	backend := ""
	if s.Backend != nil {
		backend = s.Backend.Name()
	}
	err := &BackendForwardOperationError{
		Backend: backend,
		Forward: s.deviceOnlyForward(),
		Path:    "device-only",
		Layer:   -1,
		Stage:   stage,
		Cause:   cause,
	}
	s.halFailure = err
	s.halClosed = true
	s.closeBackendOwned()
	panic(err)
}

// validateDeviceOnlyExecution refuses session shapes that cannot keep the forward
// on the device before callers acquire cacheGeometryMu, so fail-closed teardown
// cannot strand an entry lock. It is a pre-check, not the allow-list: any host
// stage that still runs later refuses through admitHostStage.
func (s *Session) validateDeviceOnlyExecution(stage string) {
	if s == nil || s.executionPolicy != ExecutionPolicyDeviceOnly {
		return
	}
	s.ensureOpenBackendSession()
	if s.Backend == nil || !s.Backend.Caps().DeviceMemory {
		s.refuseHostFallback(stage + ": backend does not prove device execution")
	}
	if s.M == nil {
		s.refuseHostFallback(stage + ": missing model")
	}
	cfg := s.M.Cfg
	n := s.denseGPULayers()
	if n > 0 && n < cfg.NumLayers {
		s.refuseHostFallback(stage + ": partial GPU layer placement")
	}
	if cfg.IsDeepSeekV41() {
		if cause := s.v41DeviceOnlyAdmissionRefusal(); cause != nil {
			s.refuseHostFallbackCause(stage+": architecture uses host model compute", cause)
		}
	}
	if cfg.isMiniMaxSparseAttn() || cfg.isGemma4() {
		s.refuseHostFallback(stage + ": architecture uses host model compute")
	}
	if cfg.IsQwen35Hybrid() {
		if cfg.rotaryDim() != cfg.HeadDim {
			_, partial := s.Backend.(qwen35PartialRoPEBackend)
			if !partial || cfg.RopeScaling != "" || cfg.LongRope != nil {
				s.refuseHostFallback(stage + ": Qwen partial RoPE lacks device kernel")
			}
		}
		if cfg.AttnOutputGate {
			if _, gated := s.Backend.(qwen35SigmoidGateBackend); !gated {
				s.refuseHostFallback(stage + ": Qwen attention output gate lacks device kernel")
			}
		}
	}
}

func (e *BackendForwardOperationError) Error() string {
	return fmt.Sprintf(
		"model: backend %q forward %q via %q failed closed at layer %d (%s): %v; session closed, no CPU retry",
		e.Backend, e.Forward, e.Path, e.Layer, e.Stage, e.Cause,
	)
}

func (e *BackendForwardOperationError) Unwrap() error { return e.Cause }

// Qwen35QKNormResidencyError is a typed refusal to execute Q/K normalization
// through the model's host fallback. Native-performance callers must not count a
// run unless the exact Qwen shared-head-weight RMSNorm can remain on the backend.
type Qwen35QKNormResidencyError struct {
	Layer  int
	Reason string
}

func (e *Qwen35QKNormResidencyError) Error() string {
	return fmt.Sprintf("model: Qwen QK normalization cannot remain device-resident at layer %d: %s", e.Layer, e.Reason)
}

type qwen35HALState struct {
	mu                  sync.Mutex
	hostMetadata        *qwen35HostMetadata
	backend             Qwen35GDNBackend
	layers              []qwen35HALLayerState
	sequenceBackend     Qwen35GDNPreprojectedSequenceBackend
	sequenceLayers      []Qwen35GDNAuxState
	sequenceAccepted    bool
	sequenceFailure     error
	prefillRoute        Qwen35SequencePrefillRouteStatus
	decodeAccepted      bool
	decodePath          string
	decodeHandoff       Qwen35DecodeHandoffReceipt
	lastQSAReceipt      compute.QSABlockSelectionReceipt
	qsaGatherTriggered  bool
	lastQSAScratchBytes int64
	qsaGatheredK        []float32
	qsaGatheredV        []float32
	qsaBlockScores      []float32
	qsaScores           [][]float32
	metalForwardReceipt *Qwen35MetalForwardSequenceReceipt
}

const (
	// Qwen35SequencePrefillFallbackPath names the ordinary token-at-a-time route
	// selected after native whole-sequence prefill declines before submission.
	Qwen35SequencePrefillFallbackPath = "qwen35/scalar-token-replay-v1"
	// Qwen35SequencePrefillDeclineEmbeddingCap is stable receipt vocabulary for
	// an embedding table or bounded row panel that cannot fit in one backend buffer.
	Qwen35SequencePrefillDeclineEmbeddingCap = "embedding-table-exceeds-device-weight-buffer-cap"
	// Qwen35SequencePrefillDeclineEmbeddingRowsUnsupported records that a backend
	// supports whole-sequence prefill but not compact pre-gathered embedding rows.
	Qwen35SequencePrefillDeclineEmbeddingRowsUnsupported = "packed-embedding-row-panel-unsupported"
	// Qwen35SequencePrefillDeclineF32EmbeddingPanelCap records that the compact
	// F32 prompt-row panel itself exceeds the backend's single-buffer ceiling.
	Qwen35SequencePrefillDeclineF32EmbeddingPanelCap = "f32-embedding-row-panel-exceeds-device-buffer-cap"
	// Qwen35SequencePrefillDeclineF32EmbeddingRowsUnsupported records that an
	// oversized F32 table could use a compact panel, but the backend lacks that contract.
	Qwen35SequencePrefillDeclineF32EmbeddingRowsUnsupported = "f32-embedding-row-panel-unsupported"
	// Qwen35SequencePrefillDeclineOutputHeadCap records that row-gathering the
	// input would still leave request construction with an oversized output head.
	Qwen35SequencePrefillDeclineOutputHeadCap = "output-head-exceeds-device-buffer-cap"
)

// Qwen35SequencePrefillRouteStatus is the session-local effective route marker
// for the latest eligible Qwen hybrid prefill. A decline is explicit evidence
// that ordinary serving may continue through scalar token replay, but that work
// must not be credited as native whole-sequence performance.
type Qwen35SequencePrefillRouteStatus struct {
	RequestedPath               string `json:"requested_path"`
	EffectivePath               string `json:"effective_path"`
	DeclineReason               string `json:"decline_reason,omitempty"`
	FallbackActive              bool   `json:"fallback_active"`
	NativePerformanceQualifying bool   `json:"native_performance_qualifying"`
	PackedEmbeddingRows         bool   `json:"packed_embedding_rows,omitempty"`
	EmbeddingPanelBytes         int64  `json:"embedding_panel_bytes,omitempty"`
}

// Qwen35SequencePrefillRouteStatus returns an immutable snapshot of the latest
// eligible route decision. false means no Qwen sequence-prefill decision exists.
func (s *Session) Qwen35SequencePrefillRouteStatus() (Qwen35SequencePrefillRouteStatus, bool) {
	if s == nil || s.qwen35HAL == nil || s.qwen35HAL.prefillRoute.RequestedPath == "" {
		return Qwen35SequencePrefillRouteStatus{}, false
	}
	return s.qwen35HAL.prefillRoute, true
}

// RequireQwen35SequencePrefillNativePerformance rejects a qualification attempt
// unless the latest eligible prefill actually completed on the canonical native
// sequence route. It is deliberately stricter than ordinary serving.
func (s *Session) RequireQwen35SequencePrefillNativePerformance() error {
	status, ok := s.Qwen35SequencePrefillRouteStatus()
	if !ok {
		return fmt.Errorf("model: Qwen sequence-prefill native performance is non-qualifying: no route decision")
	}
	if !status.NativePerformanceQualifying || status.FallbackActive || status.EffectivePath != compute.Qwen35SequencePrefillPath {
		return fmt.Errorf("model: Qwen sequence-prefill native performance is non-qualifying: requested=%q effective=%q fallback=%t reason=%q", status.RequestedPath, status.EffectivePath, status.FallbackActive, status.DeclineReason)
	}
	return nil
}

type qwen35HALLayerState struct {
	owner     *qwen35HALLayerOwner
	conv      compute.Tensor
	recurrent compute.Tensor
}

// qwen35HALLayerOwner is the physical owner of one convolution/recurrent pair.
// Snapshot layers retain it without copying device memory; the first branch that
// writes while refs > 1 receives a transactional pair clone.
// graphCaptureReady reports whether every recurrent layer's state is allocated, ready and
// private, so a captured GDN decode updates it in place with no copy-on-write clone (an
// allocation) inside the capture.
func (q *qwen35HALState) graphCaptureReady(cfg Config) bool {
	if q == nil || q.backend == nil || q.sequenceFailure != nil {
		return false
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	if len(q.layers) < cfg.NumLayers {
		return false
	}
	for l := 0; l < cfg.NumLayers; l++ {
		if !cfg.isLinearAttnLayer(l) {
			continue
		}
		st := q.layers[l]
		if st.conv.Buf() == nil || !st.conv.Ready() || st.recurrent.Buf() == nil || !st.recurrent.Ready() {
			return false
		}
		if st.owner != nil {
			st.owner.mu.Lock()
			shared := st.owner.refs != 1 || st.owner.graphMutating || st.owner.graphInvalid
			st.owner.mu.Unlock()
			if shared {
				return false
			}
		}
	}
	return true
}

type qwen35HALLayerOwner struct {
	// Host mutation-attempt identity, not device completion or content identity.
	// These fields are protected by mu and never refreshed on graph validation.
	graphEpoch    uint64
	graphMutating bool
	graphInvalid  bool
	mu            sync.Mutex
	refs          int
	backend       compute.Backend
	conv          compute.Tensor
	recurrent     compute.Tensor
}

func newQwen35HALLayerState(backend compute.Backend, conv, recurrent compute.Tensor) qwen35HALLayerState {
	return qwen35HALLayerState{
		owner:     &qwen35HALLayerOwner{refs: 1, backend: backend, conv: conv, recurrent: recurrent},
		conv:      conv,
		recurrent: recurrent,
	}
}

// ownerLocked adopts states restored by the host snapshot path, which predates
// the shared owner. The containing qwen35HALState.mu must be held by the caller.
func (l *qwen35HALLayerState) ownerLocked(backend compute.Backend) *qwen35HALLayerOwner {
	if l.owner == nil && (l.conv.Buf() != nil || l.recurrent.Buf() != nil) {
		l.owner = &qwen35HALLayerOwner{refs: 1, backend: backend, conv: l.conv, recurrent: l.recurrent}
	}
	return l.owner
}

func (l *qwen35HALLayerState) share(backend compute.Backend) qwen35HALLayerState {
	owner := l.ownerLocked(backend)
	if owner == nil {
		return qwen35HALLayerState{}
	}
	owner.mu.Lock()
	owner.refs++
	conv, recurrent := owner.conv, owner.recurrent
	owner.mu.Unlock()
	return qwen35HALLayerState{owner: owner, conv: conv, recurrent: recurrent}
}

type qwen35HALLayerRelease struct {
	backend         compute.Backend
	conv, recurrent compute.Tensor
}

func (r qwen35HALLayerRelease) free() {
	if r.backend == nil {
		return
	}
	runBackendSiblingCleanup(
		func() {
			if r.conv.Buf() != nil {
				r.backend.Free(r.conv)
			}
		},
		func() {
			if r.recurrent.Buf() != nil {
				r.backend.Free(r.recurrent)
			}
		},
	)
}

// detach releases this handle's reference while the containing state is
// locked. Physical frees are returned to the caller so backend callbacks never
// run under qwen35HALState.mu.
func (l *qwen35HALLayerState) detach(backend compute.Backend) (qwen35HALLayerRelease, bool) {
	owner := l.ownerLocked(backend)
	l.owner = nil
	l.conv = compute.Tensor{}
	l.recurrent = compute.Tensor{}
	if owner == nil {
		return qwen35HALLayerRelease{}, false
	}
	owner.mu.Lock()
	owner.refs--
	last := owner.refs == 0
	conv, recurrent, owningBackend := owner.conv, owner.recurrent, owner.backend
	if last {
		owner.conv = compute.Tensor{}
		owner.recurrent = compute.Tensor{}
	}
	owner.mu.Unlock()
	if owningBackend == nil {
		owningBackend = backend
	}
	if !last {
		return qwen35HALLayerRelease{}, false
	}
	return qwen35HALLayerRelease{backend: owningBackend, conv: conv, recurrent: recurrent}, true
}

// mutateLayer holds the handle/owner locks across the backend operation. That makes a
// concurrent snapshot either share the pre-write owner or observe the completed
// write, never a partially mutated pair.
func (q *qwen35HALState) mutateLayer(
	backend compute.Backend,
	layer int,
	fn func(conv, recurrent compute.Tensor) (compute.Tensor, compute.Tensor, compute.Tensor, error),
) (output, nextConv, nextRecurrent compute.Tensor, err error) {
	var cleanup qwen35HALLayerRelease
	complete := false
	defer func() {
		if complete {
			cleanup.free()
		} else {
			suppressBackendCleanupPanic(cleanup.free)
		}
	}()
	output, nextConv, nextRecurrent, err = func() (compute.Tensor, compute.Tensor, compute.Tensor, error) {
		q.mu.Lock()
		defer q.mu.Unlock()
		if layer < 0 || layer >= len(q.layers) {
			return compute.Tensor{}, compute.Tensor{}, compute.Tensor{}, fmt.Errorf("model: Qwen3.5 recurrent layer %d out of bounds", layer)
		}
		l := &q.layers[layer]
		inheritedGraphFailure := l.graphInheritedFailureLocked()
		owner, mutableErr := l.mutableOwnerLocked(backend, &cleanup)
		if mutableErr != nil {
			return compute.Tensor{}, compute.Tensor{}, compute.Tensor{}, mutableErr
		}
		defer owner.mu.Unlock()
		owner.graphInvalid = owner.graphInvalid || inheritedGraphFailure
		owner.graphMutationBeginLocked()
		graphComplete := false
		defer func() { owner.graphMutationFinishLocked(graphComplete) }()
		out, conv, recurrent, mutateErr := fn(owner.conv, owner.recurrent)
		if mutateErr == nil && conv.Buf() == owner.conv.Buf() && recurrent.Buf() == owner.recurrent.Buf() {
			owner.conv, owner.recurrent = conv, recurrent
			l.conv, l.recurrent = conv, recurrent
			graphComplete = true
		}
		return out, conv, recurrent, mutateErr
	}()
	complete = err == nil
	return output, nextConv, nextRecurrent, err
}

// mutateSequence makes every recurrent pair private, installs only those
// protected handles in the request, and keeps them locked through the backend's
// whole-sequence in-place mutation.
func (q *qwen35HALState) mutateSequence(
	backend compute.Backend,
	fn func(states []compute.Qwen35SequenceState) (compute.Qwen35SequencePrefillResult, error),
) (compute.Qwen35SequencePrefillResult, error) {
	var cleanup qwen35HALLayerRelease
	complete := false
	defer func() {
		if complete {
			cleanup.free()
		} else {
			suppressBackendCleanupPanic(cleanup.free)
		}
	}()
	result, err := func() (compute.Qwen35SequencePrefillResult, error) {
		q.mu.Lock()
		defer q.mu.Unlock()
		states := make([]compute.Qwen35SequenceState, len(q.layers))
		locked := make([]*qwen35HALLayerOwner, 0, len(q.layers))
		unlock := func() {
			for i := len(locked) - 1; i >= 0; i-- {
				locked[i].mu.Unlock()
			}
		}
		defer unlock()
		for layer := range q.layers {
			state := &q.layers[layer]
			if state.conv.Buf() == nil && state.recurrent.Buf() == nil {
				continue
			}
			inheritedGraphFailure := state.graphInheritedFailureLocked()
			owner, mutableErr := state.mutableOwnerLocked(backend, &cleanup)
			if mutableErr != nil {
				return compute.Qwen35SequencePrefillResult{}, fmt.Errorf("layer %d: %w", layer, mutableErr)
			}
			locked = append(locked, owner)
			owner.graphInvalid = owner.graphInvalid || inheritedGraphFailure
			states[layer] = compute.Qwen35SequenceState{Conv: owner.conv, Recurrent: owner.recurrent}
		}
		// Clone failures above issue no mutation attempt. Once the callback starts,
		// every locked pair participates and an abnormal exit invalidates them all.
		for _, owner := range locked {
			owner.graphMutationBeginLocked()
		}
		graphComplete := false
		defer func() {
			for _, owner := range locked {
				owner.graphMutationFinishLocked(graphComplete)
			}
		}()
		result, mutationErr := fn(states)
		graphComplete = mutationErr == nil
		return result, mutationErr
	}()
	complete = err == nil
	return result, err
}

type qwen35PartialRoPEBackend interface {
	PartialRoPEQK(
		q, k compute.Tensor,
		pos, nQHeads, nKHeads, headDim, rotaryDim int,
		theta float64,
	) (compute.Tensor, compute.Tensor)
}

type qwen35SigmoidGateBackend interface {
	SigmoidMulInPlace(x, gate compute.Tensor)
}

type qwen35QueryGateSplitBackend interface {
	SplitQwen35QueryGate(qg compute.Tensor, nHeads, headDim int) (compute.Tensor, compute.Tensor)
}

// Qwen hybrid CUDA-graph capture-eligibility verdicts (see cudaGraphCaptureEligible).
const (
	CUDAGraphQwen35ScaledRoPE       = "qwen35-scaled-rope-host-inv-freq"
	CUDAGraphQwen35NoPartialRoPE    = "qwen35-no-device-partial-rope"
	CUDAGraphQwen35NoQueryGateSplit = "qwen35-no-device-query-gate-split"
	CUDAGraphQwen35NoSigmoidGate    = "qwen35-no-device-sigmoid-gate"
	CUDAGraphQwen35GDNNotCaptured   = "qwen35-gdn-decode-not-capture-legal"
)

// qwen35GDNCaptureBackend is implemented by a backend whose whole-operation GDN decode
// skips its in-op stream synchronize while a graph capture is open, so the decode can sit
// inside a reusable capture and its asynchronous faults surface at the graph fence.
type qwen35GDNCaptureBackend interface {
	Qwen35GDNCaptureLegal() bool
}

// qwen35HybridGraphEligible restores the #9358 hybrid gate (e1a86a6ce) and adds what it
// lacked: every full-attention step must stay on the device (partial RoPE, query-gate split
// and the sigmoid output gate), and the GDN decode must be capture-legal. Scaled/YaRN RoPE
// keeps the cached-inv-freq host fallback, so it stays excluded. QSA sparse gather, which
// reads the host, is a context-depth condition checked per step by cudaGraphCaptureReady.
func qwen35HybridGraphEligible(cfg Config, be compute.Backend) (bool, string) {
	if cfg.RopeScaling != "" || cfg.LongRope != nil {
		return false, CUDAGraphQwen35ScaledRoPE
	}
	if cfg.rotaryDim() != cfg.HeadDim {
		if _, ok := be.(qwen35PartialRoPEBackend); !ok {
			return false, CUDAGraphQwen35NoPartialRoPE
		}
	}
	if cfg.AttnOutputGate {
		if _, ok := be.(qwen35QueryGateSplitBackend); !ok {
			return false, CUDAGraphQwen35NoQueryGateSplit
		}
		if _, ok := be.(qwen35SigmoidGateBackend); !ok {
			return false, CUDAGraphQwen35NoSigmoidGate
		}
	}
	if gdn, ok := be.(qwen35GDNCaptureBackend); !ok || !gdn.Qwen35GDNCaptureLegal() {
		return false, CUDAGraphQwen35GDNNotCaptured
	}
	return true, CUDAGraphEligible
}

func (s *Session) initQwen35HALState(gdn Qwen35GDNBackend) {
	if s == nil || s.M == nil || !s.M.Cfg.IsQwen35Hybrid() {
		return
	}
	cfg := s.M.Cfg
	layout, err := ComputeQwen35StateLayout(cfg, "f32")
	if err != nil {
		panic(err)
	}
	state := &qwen35HALState{backend: gdn, layers: make([]qwen35HALLayerState, cfg.NumLayers)}
	published := false
	defer func() {
		if !published {
			// Keep the original upload panic or Goexit while releasing every
			// returned handle; the session cannot see this unpublished state.
			suppressBackendCleanupPanic(func() { state.free(s.Backend) })
		}
	}()
	for l := 0; l < cfg.NumLayers; l++ {
		if !cfg.isLinearAttnLayer(l) {
			continue
		}
		conv := s.uploadHostF32(
			[]int{layout.ConvRows, layout.ConvDim},
			make([]float32, layout.ConvElements),
			compute.MemoryKVCache,
			"qwen35-gdn-conv-state layer "+itoa(l),
		)
		// Publish this partial pair before the next backend callback can fail.
		// free adopts the convolution-only owner on the rollback path.
		state.layers[l].conv = conv
		recurrent := s.uploadHostF32(
			[]int{layout.RecurrentHeads, layout.KeyHeadDim, layout.ValueHeadDim},
			make([]float32, layout.RecurrentElements),
			compute.MemoryKVCache,
			"qwen35-gdn-recurrent-state layer "+itoa(l),
		)
		state.layers[l] = newQwen35HALLayerState(s.Backend, conv, recurrent)
	}
	s.qwen35HAL = state
	published = true
}

// cloneQwen35HALState creates a read-only shared checkpoint of recurrent
// Qwen3.5/3.6 device state. Mutation performs the physical copy per layer.
func cloneQwen35HALState(src *qwen35HALState, backend compute.Backend) (*qwen35HALState, error) {
	if src == nil {
		return nil, nil
	}
	var out *qwen35HALState
	published := false
	defer func() {
		if !published && out != nil {
			suppressBackendCleanupPanic(func() { out.free(backend) })
		}
	}()
	src.mu.Lock()
	defer src.mu.Unlock()
	out = &qwen35HALState{backend: src.backend, layers: make([]qwen35HALLayerState, len(src.layers))}
	for i := range src.layers {
		out.layers[i] = src.layers[i].share(backend)
	}
	published = true
	return out, nil
}

func (q *qwen35HALState) free(backend compute.Backend) {
	if q == nil {
		return
	}
	q.mu.Lock()
	q.hostMetadata = nil
	releases := make([]qwen35HALLayerRelease, 0, len(q.layers))
	for i := range q.layers {
		if release, last := q.layers[i].detach(backend); last {
			releases = append(releases, release)
		}
	}
	q.qsaGatheredK = nil
	q.qsaGatheredV = nil
	q.qsaBlockScores = nil
	sequenceBackend, sequenceStates := q.detachSequenceLocked()
	q.mu.Unlock()
	actions := make([]func(), 0, len(releases)+1)
	for _, release := range releases {
		actions = append(actions, release.free)
	}
	actions = append(actions, func() { freeQwen35SequenceStates(sequenceBackend, sequenceStates) })
	runBackendSiblingCleanup(actions...)
}

func (q *qwen35HALState) detachSequenceLocked() (Qwen35GDNPreprojectedSequenceBackend, []Qwen35GDNAuxState) {
	backend := q.sequenceBackend
	states := q.sequenceLayers
	// Clear ownership before invoking backend cleanup so Close remains exact-once
	// even when a backend reports a teardown error or re-enters a failure path.
	q.sequenceBackend = nil
	q.sequenceLayers = nil
	q.metalForwardReceipt = nil
	return backend, states
}

func freeQwen35SequenceStates(backend Qwen35GDNPreprojectedSequenceBackend, states []Qwen35GDNAuxState) {
	if backend == nil {
		return
	}
	actions := make([]func(), 0, len(states))
	for _, state := range states {
		if state.valid() {
			actions = append(actions, func() { _ = backend.FreeQwen35GDNAuxState(state) })
		}
	}
	runBackendSiblingCleanup(actions...)
}

func (q *qwen35HALState) setMetalForwardReceipt(r Qwen35MetalForwardSequenceReceipt) {
	if q == nil {
		return
	}
	cloned := r
	q.metalForwardReceipt = &cloned
}

func (q *qwen35HALState) getMetalForwardReceipt() (Qwen35MetalForwardSequenceReceipt, bool) {
	if q == nil || q.metalForwardReceipt == nil {
		return Qwen35MetalForwardSequenceReceipt{}, false
	}
	return *q.metalForwardReceipt, true
}

func (q *qwen35HALState) freeSequence() {
	if q == nil {
		return
	}
	q.mu.Lock()
	backend, states := q.detachSequenceLocked()
	q.mu.Unlock()
	freeQwen35SequenceStates(backend, states)
}

func (s *Session) qwen35FullAttentionHAL(layer, pos int, residual compute.Tensor, eps, scale float32, grp int) {
	be, cfg := s.Backend, s.M.Cfg
	hd, nH, nKV := cfg.HeadDim, cfg.NumHeads, cfg.NumKVHeads
	p := func(suffix string) string { return layerName(layer, suffix) }
	xn := be.RMSNorm(residual, s.normWeightHAL(p("input_layernorm.weight")), eps)

	qProjection, kRaw, v, sharedQKV, qkvErr := s.qwen35QKVQualification(layer, xn)
	if qkvErr != nil {
		s.failBackendForward(layer, "qualified Q4_K shared-input QKV", qkvErr)
	}
	var q, gate compute.Tensor
	if cfg.AttnOutputGate {
		if splitter, ok := be.(qwen35QueryGateSplitBackend); ok {
			qg := qProjection
			if !sharedQKV {
				qg = be.MatMul(s.matWeightHAL(p("self_attn.q_proj.weight")), xn)
			}
			if cfg.AttentionBias {
				be.AddBias(qg, s.weightHAL(p("self_attn.q_proj.bias")))
			}
			q, gate = splitter.SplitQwen35QueryGate(qg, nH, hd)
		} else {
			qWeight, gateWeight := s.qwen35QueryWeightsHAL(layer)
			q, gate = be.MatMul(qWeight, xn), be.MatMul(gateWeight, xn)
			if cfg.AttentionBias {
				qBias, gateBias := s.qwen35QueryBiasHAL(layer)
				be.AddBias(q, qBias)
				be.AddBias(gate, gateBias)
			}
		}
	} else {
		q = qProjection
		if !sharedQKV {
			q = be.MatMul(s.matWeightHAL(p("self_attn.q_proj.weight")), xn)
		}
		if cfg.AttentionBias {
			be.AddBias(q, s.weightHAL(p("self_attn.q_proj.bias")))
		}
	}
	if !sharedQKV {
		kRaw = be.MatMul(s.matWeightHAL(p("self_attn.k_proj.weight")), xn)
		v = be.MatMul(s.matWeightHAL(p("self_attn.v_proj.weight")), xn)
	}
	if cfg.AttentionBias {
		be.AddBias(kRaw, s.weightHAL(p("self_attn.k_proj.bias")))
		be.AddBias(v, s.weightHAL(p("self_attn.v_proj.bias")))
	}

	kvLayer := qwen35HALKVLayer(cfg, layer)
	theta := cfg.ropeThetaForLayer(layer)
	qPost, fusedQK, fusedErr := s.qwen35TryFusedQK(layer, kvLayer, pos, q, kRaw, v)
	if fusedErr != nil {
		s.failBackendForward(layer, "fused QK normalization, RoPE and KV append", fusedErr)
	}
	if fusedQK {
		q = qPost
	} else {
		if cfg.QKNorm {
			var err error
			q, kRaw, err = s.qwen35ResidentQKNorm(layer, q, kRaw)
			if err != nil {
				s.failBackendForward(layer, "resident QK normalization", err)
			}
		}
		if cfg.rotaryDim() != hd {
			if partial, ok := be.(qwen35PartialRoPEBackend); ok && cfg.RopeScaling == "" && cfg.LongRope == nil {
				var kRope compute.Tensor
				q, kRope = partial.PartialRoPEQK(q, kRaw, pos, nH, nKV, hd, cfg.rotaryDim(), theta)
				s.halKV.AppendKV(kvLayer, kRaw, kRope, v, pos)
			} else {
				s.refuseHostFallback("Qwen partial RoPE")
				qHost := s.readQwen35FullAttention(layer, "partial-RoPE query read", q)
				kHost := s.readQwen35FullAttention(layer, "partial-RoPE key read", kRaw)
				cos, sin := ropeRowForLayer(cfg, layer, pos)
				ropeRowQKInto(qHost, kHost, cos, sin, hd, nH, nKV)
				q = s.uploadHostF32([]int{nH * hd}, qHost, compute.MemoryActivation, "qwen35-full-attn-rope-q")
				kRope := s.uploadHostF32([]int{nKV * hd}, kHost, compute.MemoryActivation, "qwen35-full-attn-rope-k")
				s.halKV.AppendKV(kvLayer, kRaw, kRope, v, pos)
			}
		} else {
			if rope, ok := be.(ropeInPlaceBackend); ok {
				q = rope.RoPEInPlace(q, pos, nH, hd, theta)
			} else {
				q = be.RoPE(q, pos, nH, hd, theta)
			}
			if appender, ok := s.halKV.(kvRoPEAppender); ok {
				appender.AppendKVRoPE(kvLayer, kRaw, v, pos, nKV, hd, theta)
			} else {
				kRope := be.RoPE(kRaw, pos, nKV, hd, theta)
				s.halKV.AppendKV(kvLayer, kRaw, kRope, v, pos)
			}
		}
	}

	var attnOut compute.Tensor
	if cfg.ShouldUseQSASparseGather(layer, s.halKV.Len(), 1) {
		var qsaErr error
		attnOut, qsaErr = s.qwen35QSASparseAttentionHAL(layer, kvLayer, q, grp, scale)
		if qsaErr != nil {
			if s.qwen35HAL != nil {
				s.qwen35HAL.qsaGatherTriggered = false
			}
			attnOut = be.Attention(q, s.halKV, kvLayer, true, grp, scale)
		}
	} else {
		if s.qwen35HAL != nil {
			s.qwen35HAL.qsaGatherTriggered = false
		}
		attnOut = be.Attention(q, s.halKV, kvLayer, true, grp, scale)
	}
	if cfg.AttnOutputGate {
		if gated, ok := be.(qwen35SigmoidGateBackend); ok {
			gated.SigmoidMulInPlace(attnOut, gate)
		} else {
			s.refuseHostFallback("Qwen attention output gate")
			gateHost := s.readQwen35FullAttention(layer, "full-attention gate read", gate)
			outHost := s.readQwen35FullAttention(layer, "full-attention output read", attnOut)
			if len(gateHost) != len(outHost) {
				s.failBackendForward(layer, "full-attention output gate", fmt.Errorf("gate width %d does not match attention width %d", len(gateHost), len(outHost)))
			}
			for i := range outHost {
				outHost[i] *= sigmoidf(gateHost[i])
			}
			attnOut = s.uploadHostF32([]int{nH * hd}, outHost, compute.MemoryActivation, "qwen35-full-attn-gated-output")
		}
	}
	out := be.MatMul(s.matWeightHAL(p("self_attn.o_proj.weight")), attnOut)
	if cfg.AttentionBias && s.M.has(p("self_attn.o_proj.bias")) {
		be.AddBias(out, s.weightHAL(p("self_attn.o_proj.bias")))
	}
	be.AddInPlace(residual, out)
}

func (s *Session) closeQwen35HALState() {
	if s == nil {
		return
	}
	// Receipt observation has no execution ownership, but it is session-local and
	// must not remain readable after Close even for a selector-off control arm.
	s.qwen35MetalStateIdentity = nil
	if s.qwen35HAL == nil {
		return
	}
	s.qwen35HAL.free(s.Backend)
	s.qwen35HAL = nil
}

// Qwen35GDNSequenceOperationError marks an admitted capability failure. Used is
// returned true by tryQwen35GDNPreprojectedSequence even on this error, binding
// callers to fail closed rather than replaying the sequence on the host.
