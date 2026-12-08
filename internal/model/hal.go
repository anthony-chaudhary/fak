package model

import (
	"fmt"
	"os"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type graphBackend interface {
	GraphBegin() bool
	GraphEndLaunch()
	GraphAbort()
}

var (
	graphReplayEngagedTokens  atomic.Uint64
	graphReplayDegradedTokens atomic.Uint64
	graphReplayWitnessArmed   atomic.Bool
)

func GraphReplayWitness() (engaged, degraded uint64, armed bool) {
	return graphReplayEngagedTokens.Load(), graphReplayDegradedTokens.Load(), graphReplayWitnessArmed.Load()
}

func (m *Model) NewBackendSession(be compute.Backend) *Session {
	s, err := m.NewBackendSessionChecked(be)
	if err != nil {
		panic(err)
	}
	return s
}

type ModelWeightsClosedError struct{}

func (*ModelWeightsClosedError) Error() string { return "model: weights are closing or closed" }

func (m *Model) NewBackendSessionChecked(be compute.Backend) (session *Session, err error) {
	return m.newBackendSessionChecked(be, true)
}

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
		defer func() { _ = recover() }()
		defer func() {
			if s.modelWeightsHeld {
				s.modelWeightsHeld = false
				scope.afterRelease(m.releaseWeightSession)
			}
		}()
		s.closeOwned(scope)
	}()
	scope.bind(s)
	if gr, ok := be.(interface{ GraphReset() }); ok {
		gr.GraphReset()
	}
	s.initMixedQKV()
	if m.Cfg.IsQwen35Hybrid() && materializeQwen35State {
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
	complete = true
}

func (s *Session) closeOwned(scope *backendExecutionScope) {
	if s == nil {
		return
	}
	s.closeOnce.Do(func() {
		s.closeGemma4CachedContinuation()
		retireBranchCache(s)
		cleanup := s.retireV41RoPETables()
		closeCompleted := false
		defer func() {
			if closeCompleted && cleanup.present {
				panic(cleanup.value)
			}
		}()
		if stats := s.q4kMLPOutputSlabStats; stats.Calls != 0 {
			fmt.Fprintf(os.Stderr, "{\"schema\":%q,\"engine\":\"fak-native\",\"backend\":\"metal\",\"quant\":\"q4_k\",\"calls\":%d,\"allocations\":%d,\"reuses\":%d,\"high_water_bytes\":%d}\n",
				q4kMLPOutputSlabReceiptSchema, stats.Calls, stats.Allocations, stats.Reuses, stats.HighWaterBytes)
		}
		s.q4kMLPOutputSlab = nil
		s.mixedQKV = mixedQKVSession{}
		s.closeQwen35HALState()
		s.closeErgoExpertLRU()
		s.closeDenseDecodeGraph()
		if s.Backend != nil {
			s.halClosed = true
			if b, ok := s.Backend.(batchBackend); ok {
				b.FlushBatch()
			}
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
			if s.sharedRing != nil {
				s.sharedRing.Detach(s)
			} else if s.expertRing != nil {
				s.expertRing.freeAll()
				s.expertRing = nil
			}
			if kv, ok := s.halKV.(interface{ Free() }); ok {
				kv.Free()
			}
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
	if s.halW != nil {
		if t, ok := s.halW[name]; ok {
			return t
		}
	}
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

func (s *Session) useHALQ4KWeights() bool {
	return s.Q4K && s.M != nil && s.M.q4kw != nil && s.Backend != nil && s.Backend.Caps().UploadDtype
}

func (s *Session) useHALF16Weights() bool {
	return s.F16 && s.M != nil && s.Backend != nil && s.Backend.Caps().UploadDtype
}

func (s *Session) useHALKQuantWeights() bool {
	return s.M != nil && s.M.kqw != nil && s.Backend != nil && s.Backend.Caps().UploadDtype
}

func (s *Session) useHALKQuantWeight(qt *kQuantTensor) bool {
	if !s.useHALKQuantWeights() || qt == nil {
		return false
	}
	if dt, ok := rawIQDenseHALDtypeFor(qt); ok {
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

func (s *Session) weightHALStaged(key string, mk func() compute.Tensor, dtype compute.Dtype) compute.Tensor {
	stage := func() compute.Tensor { return s.Backend.Upload(mk(), dtype) }
	return s.cachedImmutableWeight(key, key, stage)
}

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
		qt.raw = nil
	}
	return wt
}

func (s *Session) weightHALKQuant(name string, qt *kQuantTensor) compute.Tensor {
	if s.Backend == nil || qt == nil {
		panic("model: weightHALKQuant requires backend and tensor: " + name)
	}
	desc, ok := LookupQuantDescriptor(qt.kind)
	if !ok || !(desc.SupportsHAL() || compute.IsRawIQ(desc.Dtype())) {
		panic("model: unsupported resident expert k-quant: " + qt.kind.String())
	}
	host := func() compute.Tensor {
		raw, err := qt.materializeRaw()
		if err != nil {
			panic("model: lazy " + qt.kind.String() + " read " + name + ": " + err.Error())
		}
		return desc.NewHostTensor(qt.out, qt.in, raw)
	}
	return s.weightHALStagedBounded(desc.KeyPrefix()+name, name, host, desc.Dtype(), kQuantResidentBytes(qt))
}

func (s *Session) supportsRoutedExpertKQuant() bool {
	if s == nil || s.Backend == nil {
		return false
	}
	routed, ok := s.Backend.(interface{ SupportsRoutedExpertKQuant() bool })
	return ok && routed.SupportsRoutedExpertKQuant()
}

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

func (s *Session) supportsExpertWeight(w expertWeight) bool {
	if s == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory {
		return false
	}
	dt, ok := w.deviceDtype()
	if !ok {
		return false
	}
	if dt == compute.IQ2_XXS || dt == compute.IQ2_XS || dt == compute.IQ1_M {
		return compute.BackendSupportsDeviceWeightDtype(s.Backend, dt)
	}
	if _, typed := s.Backend.(compute.KQuantDeviceKernel); typed {
		return compute.BackendSupportsDeviceWeightDtype(s.Backend, dt)
	}
	return s.supportsRoutedExpertKQuant()
}

type expertWeight struct {
	name     string
	q4       *q4kTensor
	kq       *kQuantTensor
	ck       *checkpointStaging
	borrowed bool
}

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

func (s *Session) resolveExpertWeight(name string) (expertWeight, bool) {
	if s == nil || s.M == nil {
		return expertWeight{}, false
	}
	if qt := s.M.q4kw[name]; qt != nil {
		return expertWeight{name: name, q4: qt}, true
	}
	if qt := s.M.kqw[name]; qt != nil {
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

func (s *Session) expertSwiGLUHAL(gateName, upName, downName string, x []float32) ([]float32, bool) {
	if s == nil || s.halW == nil {
		return nil, false
	}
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
		if !s.supportsExpertWeight(weights[i]) {
			return nil, false
		}
	}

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
	return append([]float32(nil), s.Backend.Read(out)...), true
}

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

func (s *Session) halQ6KHeadCached(name string) bool {
	if s == nil || s.halW == nil {
		return false
	}
	desc, ok := LookupQuantDescriptor(kindQ6K)
	if !ok {
		return false
	}
	wt, ok := s.halW[desc.KeyPrefix()+name]
	return ok && wt.Ready()
}

func (s *Session) lmHeadQ6KFitsBackend(name string, qt *kQuantTensor) bool {
	if qt == nil || qt.kind != kindQ6K {
		return true
	}
	return halBackendSupportsQ6KHead(s.Backend, qt, s.halQ6KHeadCached(name))
}

func (s *Session) lmHeadFallsBackToHostKQuant() bool {
	if s == nil || s.M == nil || s.Backend == nil {
		return false
	}
	if s.useHALQ8Weights() {
		if _, ok := s.M.q8w[s.M.headName()]; ok {
			return false
		}
	}
	if s.useHALQ4KWeights() {
		if _, ok := s.M.q4kw[s.M.q4kHeadName()]; ok {
			return false
		}
	}
	if !s.useHALKQuantWeights() {
		return false
	}
	name := "lm_head.weight"
	if _, ok := s.M.kqw[name]; !ok {
		name = "model.embed_tokens.weight"
	}
	qt, ok := s.M.kqw[name]
	if !ok || qt == nil || qt.kind != kindQ6K || !s.useHALKQuantWeight(qt) {
		return false
	}
	if s.M.has(name) {
		return false
	}
	return !s.lmHeadQ6KFitsBackend(name, qt)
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
			if s.lmHeadQ6KFitsBackend(name, qt) {
				wt := s.weightHALKQuant(name, qt)
				if wt.Ready() && wt.Dtype == compute.Q6_K && s.Backend.Caps().DeviceMemory {
					s.M.setHALLMHeadRoute(s.Backend.Name() + "-q6k")
				}
				return wt
			}
			s.M.setHALLMHeadRoute("")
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
