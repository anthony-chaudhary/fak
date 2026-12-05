package model

import (
	"fmt"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func (m *Model) SessionFromPrefix(prefix *KVCache) *Session {
	if !m.Cfg.KVPrefixReuseSupported() {
		panic("model: SessionFromPrefix is not available for architecture " + m.Cfg.archFamilyKey() +
			": its session state is the token history, not the KV cache, so a cache clone carries no prefix")
	}
	return &Session{M: m, Cache: prefix.Clone()}
}

type PrefixSnapshot struct {
	mu     sync.Mutex
	closed bool // Protected by mu; ownership detached, cleanup may still be running.
	owner  *Session
	epoch  uint64
	Cache  *KVCache
	halKV  compute.KVStore
	// halKVPrecision is the device tier halKV holds, restored onto the session with it.
	halKVPrecision compute.KVPrecision
	halLineage     tokenLineage
	qwen35         *qwen35HALState
	Backend        compute.Backend
	Tokens         int
	// DenseGPULayers / GPULayers preserve layer placement across prefix snapshots.
	DenseGPULayers      int
	GPULayers           int
	ExecutionPolicy     ExecutionPolicy
	captureTargetHidden bool
	targetHidden        [][]float32
	targetHiddenTokens  []int
	v41                 *v41ForwardSnapshot
	// Complete selected Gemma4 host owner; never reconstructed from bare Cache.
	gemma4               *gemma4CachedContinuation
	coverage             *NativeForwardCoverage
	v41DeviceIdentity    compute.Backend
	hasV41DeviceIdentity bool
	v41Tokens            int
	hasV41Tokens         bool
}

func (p *PrefixSnapshot) v41BackendSnapshotSupported() bool {
	if p == nil || !p.hasV41DeviceIdentity || p.v41DeviceIdentity == nil {
		return false
	}
	if p.v41DeviceIdentity.Name() == "" {
		return false
	}
	return v41QualifiedBackend(p.v41DeviceIdentity.Name())
}

func v41QualifiedBackend(name string) bool {
	return name == "cpu-ref" || name == "vulkan" || name == "cuda"
}

type v41ForwardSnapshot struct {
	history  []int
	attn     *V41AttentionState
	layers   []*V41AttentionState
	hadState bool
}

func (s *Session) PrefixSnapshot() (*PrefixSnapshot, error) {
	return s.prefixSnapshot(true)
}

func (s *Session) PrefixSnapshotHostOnly() (*PrefixSnapshot, error) {
	return s.prefixSnapshot(false)
}

func (s *Session) prefixSnapshot(readResidentGDN bool) (*PrefixSnapshot, error) {
	return acquireCompletePrefixSnapshot(s.Backend, func(scope *backendExecutionScope) (*PrefixSnapshot, error) {
		scope.bind(s)
		return s.prefixSnapshotOwned(scope, readResidentGDN)
	})
}

func acquireCompletePrefixSnapshot(backend compute.Backend, body func(*backendExecutionScope) (*PrefixSnapshot, error)) (out *PrefixSnapshot, err error) {
	var candidate *PrefixSnapshot
	published := false
	defer func() {
		if !published && candidate != nil {
			suppressBackendCleanupPanic(candidate.Close)
		}
	}()
	func() {
		scope := beginBackendExecution(backend)
		complete := false
		defer scope.finishCompleted(&complete)
		candidate, err = body(scope)
		complete = err == nil
	}()
	if err != nil {
		return nil, err
	}
	published = true
	return candidate, nil
}

func (s *Session) prefixSnapshotOwned(scope *backendExecutionScope, readResidentGDN bool) (*PrefixSnapshot, error) {
	if s != nil && s.halClosed {
		if s.halFailure != nil {
			return nil, s.halFailure
		}
		return nil, fmt.Errorf("model: cannot snapshot closed backend session")
	}
	var out *PrefixSnapshot
	published := false
	defer func() {
		if !published && out != nil {
			suppressBackendCleanupPanic(func() { out.closeOwned(scope) })
		}
	}()
	if s != nil && s.M.v41EPRequested() {
		return nil, fmt.Errorf("%w: distributed prefix snapshot is not supported", ErrV41ExpertParallel)
	}
	s.cacheGeometryMu.RLock()
	defer s.cacheGeometryMu.RUnlock()
	if s == nil || s.Cache == nil {
		return nil, fmt.Errorf("model: cannot snapshot nil session cache")
	}
	if s.M != nil && s.M.Cfg.isGemma4() {
		if err := s.gemma4Cached.validate(s); err != nil {
			return nil, err // Recompute history or failed/closed state is not a complete snapshot.
		}
	}
	tokens := s.Cache.Len()
	if s.Backend != nil && s.halKV != nil {
		tokens = s.halKV.Len()
	}
	out = &PrefixSnapshot{owner: s, epoch: s.cacheGeometryEpoch, Cache: s.Cache.Clone(), halLineage: s.halLineage.clone(0), Backend: s.Backend, Tokens: tokens, DenseGPULayers: s.DenseGPULayers, GPULayers: s.GPULayers, ExecutionPolicy: s.executionPolicy}
	if s.gemma4Cached != nil {
		out.gemma4 = s.gemma4Cached.clone()
		out.Tokens = len(out.gemma4.rows.history)
	}
	s.targetHiddenMu.RLock()
	out.captureTargetHidden = s.captureTargetHidden
	out.targetHidden = cloneTargetHidden(s.targetHidden)
	out.targetHiddenTokens = append([]int(nil), s.targetHiddenTokens...)
	s.targetHiddenMu.RUnlock()
	out.v41 = captureV41ForwardSnapshotWithPublications(s.v41Forward, true)
	if out.v41 == nil && s.M != nil && s.M.Cfg.IsDeepSeekV41() {
		out.v41 = &v41ForwardSnapshot{}
	}
	if s.v41Forward != nil && s.v41Forward.forwardCoverage != nil {
		coverage := *s.v41Forward.forwardCoverage
		out.coverage = &coverage
	}
	if out.v41 != nil && out.v41.hadState {
		out.v41Tokens = len(out.v41.history)
		out.hasV41Tokens = true
		out.Tokens = out.v41Tokens
		if s.Backend != nil {
			out.v41DeviceIdentity = s.Backend
			out.hasV41DeviceIdentity = true
		}
	}
	if s.Backend == nil && !readResidentGDN {
		published = true
		return out, nil
	}
	if s.Backend == nil {
		if s.qwen35GDNOwnersHoldLiveState() {
			snapshots, layer, stage, err := s.snapshotQwen35GDNOwners()
			if err != nil {
				return nil, fmt.Errorf("model: prefix snapshot cannot read resident GDN layer %d (%s): %w", layer, stage, err)
			}
			writeQwen35GDNSnapshotsToHost(s.M.Cfg, out.Cache, snapshots)
		} else if s.qwen35HAL != nil && s.qwen35HAL.sequenceFailure != nil {
			return nil, fmt.Errorf("model: cannot snapshot prefix after resident GDN failure: %w", s.qwen35HAL.sequenceFailure)
		}
		published = true
		return out, nil
	}
	if s.halKV == nil {
		return nil, fmt.Errorf("model: backend session has no device KV store")
	}
	out.halKV, out.halKVPrecision = s.halKV.Clone(), s.halKVPrecision
	var err error
	out.qwen35, err = cloneQwen35HALState(s.qwen35HAL, s.Backend)
	if err != nil {
		return nil, err
	}
	published = true
	return out, nil
}

func (p *PrefixSnapshot) PrepareForCache() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.Cache == nil || p.v41 == nil || !p.v41.hadState {
		return
	}
	p.v41.attn.sealPublications()
	for _, layer := range p.v41.layers {
		layer.sealPublications()
	}
}

func (p *PrefixSnapshot) Clone() (out *PrefixSnapshot, err error) {
	if p == nil {
		return nil, nil
	}
	return acquireCompletePrefixSnapshot(p.Backend, p.cloneOwned)
}

func (p *PrefixSnapshot) CloneForRestore() (out *PrefixSnapshot, err error) {
	if p == nil {
		return nil, nil
	}
	return acquireCompletePrefixSnapshot(p.Backend, func(scope *backendExecutionScope) (*PrefixSnapshot, error) {
		return p.cloneOwnedWithPublications(scope, true)
	})
}

func (p *PrefixSnapshot) cloneOwned(scope *backendExecutionScope) (*PrefixSnapshot, error) {
	return p.cloneOwnedWithPublications(scope, false)
}

func (p *PrefixSnapshot) cloneOwnedWithPublications(scope *backendExecutionScope, shareSealed bool) (*PrefixSnapshot, error) {
	var out *PrefixSnapshot
	published := false
	defer func() {
		if !published && out != nil {
			suppressBackendCleanupPanic(func() { out.closeOwned(scope) })
		}
	}()
	if p == nil {
		return nil, nil
	}
	err := func() error {
		p.mu.Lock()
		defer p.mu.Unlock()
		started := prefixProfileStart()
		defer func() { emitPrefixProfile(started, "device_clone", "complete", p, nil) }()
		if p.Cache == nil {
			return nil
		}
		out = &PrefixSnapshot{
			owner: p.owner, epoch: p.epoch, Cache: p.Cache.Clone(), halLineage: p.halLineage.clone(0), Backend: p.Backend, Tokens: p.Tokens, ExecutionPolicy: p.ExecutionPolicy,
			DenseGPULayers: p.DenseGPULayers, GPULayers: p.GPULayers,
			captureTargetHidden:  p.captureTargetHidden,
			targetHidden:         cloneTargetHidden(p.targetHidden),
			targetHiddenTokens:   append([]int(nil), p.targetHiddenTokens...),
			v41:                  p.v41.cloneWithPublications(shareSealed),
			gemma4:               p.gemma4.clone(),
			v41DeviceIdentity:    p.v41DeviceIdentity,
			hasV41DeviceIdentity: p.hasV41DeviceIdentity,
			v41Tokens:            p.v41Tokens,
			hasV41Tokens:         p.hasV41Tokens,
		}
		if p.coverage != nil {
			coverage := *p.coverage
			out.coverage = &coverage
		}
		if p.Backend == nil {
			return nil
		}
		if p.halKV == nil {
			return fmt.Errorf("model: device prefix snapshot has no KV store")
		}
		out.halKV, out.halKVPrecision = p.halKV.Clone(), p.halKVPrecision
		var err error
		out.qwen35, err = cloneQwen35HALState(p.qwen35, p.Backend)
		if err != nil {
			return err
		}
		return nil
	}()
	if err != nil {
		return nil, err
	}
	// The source lock and deferred profile callback have both completed.
	published = true
	return out, nil
}

// Restore installs this snapshot into a fresh backend session and transfers ownership.
func (p *PrefixSnapshot) Restore(s *Session) (err error) {
	if p == nil {
		return fmt.Errorf("model: invalid prefix snapshot restore")
	}
	scope := beginBackendExecution(p.Backend)
	defer scope.finishError(&err)
	return p.restoreOwned(scope, s)
}

func (p *PrefixSnapshot) restoreOwned(scope *backendExecutionScope, s *Session) error {
	if s != nil && s.M.v41EPRequested() {
		return fmt.Errorf("%w: distributed prefix restore is not supported", ErrV41ExpertParallel)
	}
	if p == nil {
		return fmt.Errorf("model: invalid prefix snapshot restore")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.owner != nil {
		p.owner.cacheGeometryMu.RLock()
		defer p.owner.cacheGeometryMu.RUnlock()
	}
	if p.owner != nil && p.epoch != p.owner.cacheGeometryEpoch {
		return fmt.Errorf("model: stale prefix snapshot after cache rebuild")
	}
	if s == nil || p.Cache == nil {
		return fmt.Errorf("model: invalid prefix snapshot restore")
	}
	if p.Backend != s.Backend {
		return fmt.Errorf("model: prefix snapshot backend mismatch")
	}
	if p.gemma4 != nil || p.Cache.cfg.isGemma4() || s.M != nil && s.M.Cfg.isGemma4() {
		if p.Cache.Len() != 0 {
			return fmt.Errorf("%w: snapshot has conflicting uniform KV positions", ErrGemma4CachedContinuation)
		}
		if err := p.gemma4.validateRestore(s, p.Tokens); err != nil {
			return err
		}
	}
	if p.coverage != nil || p.v41 != nil && p.v41.hadState {
		if p.owner == nil || p.owner.M == nil || p.owner.M != s.M {
			return fmt.Errorf("%w: prefix snapshot model identity mismatch", ErrNativeForwardCoverageInvalid)
		}
	}
	if p.coverage != nil {
		coverage := p.coverage
		if err := coverage.Validate(); err != nil {
			return err
		}
		if coverage.ModelType != s.M.Cfg.ModelType || coverage.ConfiguredLayers != s.M.Cfg.NumLayers || coverage.HeadDim != s.M.Cfg.HeadDim {
			return fmt.Errorf("%w: prefix snapshot model geometry mismatch", ErrNativeForwardCoverageInvalid)
		}
	}
	scope.bind(s)
	deviceBackedV41 := p.v41 != nil && p.v41.hadState && p.hasV41DeviceIdentity
	if deviceBackedV41 {
		if !p.v41BackendSnapshotSupported() {
			return fmt.Errorf("model: V4.1 backend prefix snapshot has no qualified device identity")
		}
		if s.Backend == nil {
			return fmt.Errorf("model: V4.1 backend prefix snapshot requires a device session")
		}
		if p.v41DeviceIdentity != s.Backend {
			return fmt.Errorf("model: V4.1 prefix snapshot device mismatch")
		}
	}
	if p.v41 != nil && p.v41.hadState && p.hasV41Tokens {
		if s.v41Forward != nil && len(s.v41Forward.history) != p.v41Tokens {
			return fmt.Errorf("model: V4.1 prefix snapshot token authority mismatch: committed=%d snapshot=%d", len(s.v41Forward.history), p.v41Tokens)
		}
	}
	if s.Backend != nil {
		if p.halKV == nil {
			return fmt.Errorf("model: device prefix snapshot missing KV")
		}
		oldKV, oldRecurrent := s.halKV, s.qwen35HAL
		s.halKV, s.qwen35HAL = nil, nil
		s.qwen35MetalStateIdentity = nil
		runBackendSiblingCleanup(
			func() {
				if oldKV != nil {
					oldKV.Free()
				}
			},
			func() {
				if oldRecurrent != nil {
					oldRecurrent.free(s.Backend)
				}
			},
		)
		// The source still owns both replacements until all old cleanup returns.
		s.halKV, s.halLineage, s.qwen35HAL = p.halKV, p.halLineage, p.qwen35
		s.halKVPrecision = p.halKVPrecision
		p.halKV, p.qwen35 = nil, nil
		p.halLineage = tokenLineage{}
		if s.qwen35HAL == nil && s.qwen35StateDeferred && s.M != nil && s.M.Cfg.IsQwen35Hybrid() {
			s.initQwen35HALState(s.Backend.(Qwen35GDNBackend))
		}
	}
	if s.DenseGPULayers == 0 && p.DenseGPULayers != 0 {
		s.DenseGPULayers = p.DenseGPULayers
	}
	if s.GPULayers == 0 && p.GPULayers != 0 {
		s.GPULayers = p.GPULayers
	}
	if p.ExecutionPolicy == ExecutionPolicyDeviceOnly {
		s.executionPolicy = p.ExecutionPolicy
	}

	if p.gemma4 != nil {
		s.gemma4Cached.rows.close()
		s.gemma4Cached = p.gemma4
		s.gemma4Cached.epoch = s.cacheGeometryEpoch
		s.gemma4Cached.computed = 0
		p.gemma4 = nil
	}
	s.Cache = p.Cache
	p.Cache = nil
	p.halLineage = tokenLineage{}
	s.targetHiddenMu.Lock()
	s.captureTargetHidden = p.captureTargetHidden
	s.targetHidden, s.targetHiddenTokens = p.targetHidden, p.targetHiddenTokens
	s.targetHiddenMu.Unlock()
	p.targetHidden, p.targetHiddenTokens = nil, nil
	if p.v41 != nil {
		if p.v41.hadState {
			s.v41Forward = p.v41.restore()
			s.v41Forward.forwardCoverage = p.coverage
			s.v41State()
		} else {
			s.v41Forward = nil
		}
		p.v41 = nil
	}
	p.coverage = nil
	return nil
}

func (p *PrefixSnapshot) Close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	closed := p.closed
	p.mu.Unlock()
	if closed {
		return
	}
	scope := beginBackendExecution(p.Backend)
	complete := false
	defer scope.finishCompleted(&complete)
	p.closeOwned(scope)
	complete = true
}

func (p *PrefixSnapshot) closeOwned(scope *backendExecutionScope) {
	if p == nil {
		return
	}
	p.mu.Lock()
	kv, recurrent, backend := p.halKV, p.qwen35, p.Backend
	p.halKV, p.qwen35 = nil, nil
	p.halLineage = tokenLineage{}
	p.Cache = nil
	p.targetHidden, p.targetHiddenTokens = nil, nil
	p.v41, p.coverage = nil, nil
	if p.gemma4 != nil {
		p.gemma4.rows.close()
		p.gemma4 = nil
	}
	p.closed = true
	p.mu.Unlock()
	runBackendSiblingCleanup(
		func() {
			if kv != nil {
				kv.Free()
			}
		},
		func() {
			if recurrent != nil {
				recurrent.free(backend)
			}
		},
	)
}

// captureV41ForwardSnapshot deep-copies a session's V4.1 continuation state, or
// returns nil when the session never ran a V4.1 forward. The per-layer temporal
// states and the shared source-publication registry are copied row-by-row so the
// snapshot owns them independently of the session; the expertGateUp callback is
// deliberately NOT captured (it is a per-session device binding, not
// continuation data), matching the step-local run state the assembly builds.
// Last-logits coverage is also excluded: failed attempts clear it while restoring
// arithmetic continuation. PrefixSnapshot owns cached-logit provenance separately.
func captureV41ForwardSnapshot(st *v41ForwardState) *v41ForwardSnapshot {
	return captureV41ForwardSnapshotWithPublications(st, false)
}

func captureV41ForwardSnapshotWithPublications(st *v41ForwardState, shareSealed bool) *v41ForwardSnapshot {
	if st == nil {
		return nil
	}
	out := &v41ForwardSnapshot{
		history:  append([]int(nil), st.history...),
		attn:     st.attn.cloneWithPublications(shareSealed),
		hadState: true,
	}
	if len(st.layers) > 0 {
		out.layers = make([]*V41AttentionState, len(st.layers))
		for i, layer := range st.layers {
			out.layers[i] = layer.cloneWithPublications(shareSealed)
		}
	}
	return out
}

func (n *v41ForwardSnapshot) clone() *v41ForwardSnapshot {
	return n.cloneWithPublications(false)
}

func (n *v41ForwardSnapshot) cloneWithPublications(shareSealed bool) *v41ForwardSnapshot {
	if n == nil {
		return nil
	}
	out := &v41ForwardSnapshot{
		history:  append([]int(nil), n.history...),
		attn:     n.attn.cloneWithPublications(shareSealed),
		hadState: n.hadState,
	}
	if len(n.layers) > 0 {
		out.layers = make([]*V41AttentionState, len(n.layers))
		for i, layer := range n.layers {
			out.layers[i] = layer.cloneWithPublications(shareSealed)
		}
	}
	return out
}

func (n *v41ForwardSnapshot) restore() *v41ForwardState {
	if n == nil {
		return nil
	}
	out := &v41ForwardState{
		history: n.history,
		attn:    n.attn,
		layers:  n.layers,
	}
	n.history, n.attn, n.layers = nil, nil, nil
	return out
}

func (s *V41AttentionState) clone() *V41AttentionState {
	return s.cloneWithPublications(false)
}

func (s *V41AttentionState) cloneWithPublications(shareSealed bool) *V41AttentionState {
	if s == nil {
		return nil
	}
	out := &V41AttentionState{
		windowSize:         s.windowSize,
		headDim:            s.headDim,
		indexHeadDim:       s.indexHeadDim,
		ratioCap:           s.ratioCap,
		nextWindowPos:      s.nextWindowPos,
		nextCompressRow:    s.nextCompressRow,
		retainedWindowRows: s.retainedWindowRows,
		retainedCopies:     s.retainedCopies,
		kvPublishedEnd:     make(map[int]int, len(s.kvPublishedEnd)),
		indexPublishedEnd:  make(map[int]int, len(s.indexPublishedEnd)),
		candidatesSet:      s.candidatesSet,
		candidateRatio:     s.candidateRatio,
		topkSet:            s.topkSet,
		topkRatio:          s.topkRatio,
	}
	out.window = cloneV41Rows(s.window)
	out.partialKV = cloneV41Rows(s.partialKV)
	out.partialInputs = cloneV41Rows(s.partialInputs)
	out.partialPositions = append([]int(nil), s.partialPositions...)
	if shareSealed || s.publicationPrefix == nil {
		out.publicationPrefix = s.publicationPrefix
		out.kvPublications = cloneV41PublicationRows(s.kvPublications)
		out.indexPublications = cloneV41PublicationRows(s.indexPublications)
	} else {
		out.kvPublications = cloneV41PublicationView(s.publicationPrefix.kv, s.kvPublications)
		out.indexPublications = cloneV41PublicationView(s.publicationPrefix.index, s.indexPublications)
	}
	for k, v := range s.kvPublishedEnd {
		out.kvPublishedEnd[k] = v
	}
	for k, v := range s.indexPublishedEnd {
		out.indexPublishedEnd[k] = v
	}
	if s.candidates != nil {
		out.candidates = append([]bool(nil), s.candidates...)
	}
	if s.topk != nil {
		out.topk = make([][]int32, len(s.topk))
		for i, row := range s.topk {
			out.topk[i] = append([]int32(nil), row...)
		}
	}
	return out
}

func cloneV41Rows(in [][]float32) [][]float32 {
	if in == nil {
		return nil
	}
	out := make([][]float32, len(in))
	for i, row := range in {
		out[i] = append([]float32(nil), row...)
	}
	return out
}

func cloneV41PublicationRows(in map[v41AttentionPublicationKey][]float32) map[v41AttentionPublicationKey][]float32 {
	if in == nil {
		return nil
	}
	out := make(map[v41AttentionPublicationKey][]float32, len(in))
	for k, row := range in {
		out[k] = append([]float32(nil), row...)
	}
	return out
}

func cloneTargetHidden(in [][]float32) [][]float32 {
	out := make([][]float32, len(in))
	for i := range in {
		out[i] = append([]float32(nil), in[i]...)
	}
	return out
}
