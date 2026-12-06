package model

import (
	"fmt"
	"reflect"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	DefaultWeightArenaAlign        int64 = 256
	DefaultWeightArenaMaxSlabBytes int64 = 2 << 30
)

type BulkWeightSlab interface {
	Bytes() int64
	SliceTensor(offset int64, spec BulkWeightSpec) compute.Tensor
	Free()
}

type BulkSlabAllocator interface {
	AllocWeightSlab(bytes int64, site string) (BulkWeightSlab, error)
}

type BulkWeightSpec struct {
	Key     string
	ByteLen int64
	Shape   []int
	Dtype   compute.Dtype
	Layout  compute.Layout
	Quant   *compute.QuantSpec
	Stage   func() compute.Tensor
}

type BulkArenaEntry struct {
	Key          string
	SpecIndex    int
	SlabIndex    int
	Offset       int64
	AlignedBytes int64
}

type BulkArenaSlabPlan struct {
	TotalBytes int64
	Entries    []BulkArenaEntry
}

type weightArenaSlabRef struct {
	slab   BulkWeightSlab
	refs   atomic.Int64
	closed atomic.Bool
}

func (s *weightArenaSlabRef) acquire() {
	s.refs.Add(1)
}

func (s *weightArenaSlabRef) release() {
	if s.refs.Add(-1) == 0 && s.closed.CompareAndSwap(false, true) {
		s.slab.Free()
	}
}

type modelHALWeightResidency struct {
	mu       sync.Mutex
	backends []*backendHALWeightResidency
	closed   bool
}

type backendHALWeightResidency struct {
	mu            sync.Mutex
	be            compute.Backend
	weights       map[string]compute.Tensor
	arenaRefs     map[string]*weightArenaSlabRef
	slabs         []*weightArenaSlabRef
	residentBytes int64
	closed        bool
}

func backendHasComparableIdentity(be compute.Backend) bool {
	if be == nil {
		return false
	}
	t := reflect.TypeOf(be)
	return t != nil && t.Kind() == reflect.Pointer && t.Comparable()
}

func (r *modelHALWeightResidency) backend(be compute.Backend) *backendHALWeightResidency {
	if r == nil || !backendHasComparableIdentity(be) {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nil
	}
	for _, resident := range r.backends {
		if resident.be == be {
			return resident
		}
	}
	resident := &backendHALWeightResidency{be: be, weights: make(map[string]compute.Tensor)}
	r.backends = append(r.backends, resident)
	return resident
}

func (r *backendHALWeightResidency) getOrStage(key string, stage func() compute.Tensor) compute.Tensor {
	weight, _ := r.getOrStageReport(key, stage)
	return weight
}

func (r *backendHALWeightResidency) getOrStageReport(key string, stage func() compute.Tensor) (compute.Tensor, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		panic("model: immutable device weight residency is closed")
	}
	if resident, ok := r.weights[key]; ok {
		return resident, false
	}
	resident := stage()
	r.weights[key] = resident
	r.residentBytes += tensorBytesOf(resident)
	return resident, true
}

func (r *backendHALWeightResidency) ResidentBytes() int64 {
	if r == nil {
		return 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return 0
	}
	return r.residentBytes
}

func (r *modelHALWeightResidency) close() {
	if r == nil {
		return
	}
	r.mu.Lock()
	if r.closed {
		r.mu.Unlock()
		return
	}
	r.closed = true
	backends := append([]*backendHALWeightResidency(nil), r.backends...)
	r.backends = nil
	r.mu.Unlock()

	for _, resident := range backends {
		resident.close()
	}
}

func (resident *backendHALWeightResidency) close() {
	scope := beginBackendExecution(resident.be)
	complete := false
	defer scope.finishCompleted(&complete)
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if !resident.closed {
		resident.closed = true
		for key, weight := range resident.weights {
			if ref, ok := resident.arenaRefs[key]; ok {
				ref.release()
				delete(resident.arenaRefs, key)
			} else {
				resident.be.Free(weight)
			}
			delete(resident.weights, key)
		}
		for _, slabRef := range resident.slabs {
			slabRef.release()
		}
		resident.slabs = nil
		resident.arenaRefs = nil
		resident.residentBytes = 0
	}
	complete = true
}

func (m *Model) immutableDeviceWeights(be compute.Backend) *backendHALWeightResidency {
	if m == nil || be == nil || !be.Caps().DeviceMemory || !backendHasComparableIdentity(be) {
		return nil
	}
	closer := m.ensureWeightCloser()
	closer.mu.Lock()
	defer closer.mu.Unlock()
	if closer.halWeights != nil {
		return closer.halWeights.backend(be)
	}
	if closer.closing || closer.closed {
		return nil
	}
	closer.halWeights = &modelHALWeightResidency{}
	return closer.halWeights.backend(be)
}

func (s *Session) lookupImmutableWeight(sessionKey, residencyKey string) (compute.Tensor, bool) {
	if s == nil || s.halClosed {
		return compute.Tensor{}, false
	}
	if weight, ok := s.halW[sessionKey]; ok {
		return weight, true // Preserve the local handle's existing ownership marker.
	}
	if s.M == nil || !s.modelWeightsHeld || s.halW == nil || !backendHasComparableIdentity(s.Backend) {
		return compute.Tensor{}, false
	}
	weightCloserInitMu.Lock()
	closer := s.M.weightCloser
	weightCloserInitMu.Unlock()
	if closer == nil {
		return compute.Tensor{}, false
	}
	closer.mu.Lock()
	defer closer.mu.Unlock()
	if closer.closed || closer.halWeights == nil {
		return compute.Tensor{}, false
	}
	registry := closer.halWeights
	registry.mu.Lock()
	defer registry.mu.Unlock()
	if registry.closed {
		return compute.Tensor{}, false
	}
	for _, resident := range registry.backends {
		if resident.be != s.Backend {
			continue
		}
		resident.mu.Lock()
		defer resident.mu.Unlock()
		if resident.closed {
			return compute.Tensor{}, false
		}
		weight, ok := resident.weights[residencyKey]
		if !ok {
			return compute.Tensor{}, false
		}
		s.halW[sessionKey] = weight
		if s.borrowedHALW == nil {
			s.borrowedHALW = make(map[string]struct{})
		}
		s.borrowedHALW[sessionKey] = struct{}{}
		return weight, true
	}
	return compute.Tensor{}, false
}

func (m *Model) VisitImmutableDeviceWeights(be compute.Backend, visit func(compute.Tensor) bool) bool {
	if m == nil || !backendHasComparableIdentity(be) || visit == nil {
		return false
	}
	weightCloserInitMu.Lock()
	closer := m.weightCloser
	weightCloserInitMu.Unlock()
	if closer == nil {
		return true
	}
	closer.mu.Lock()
	defer closer.mu.Unlock()
	if closer.closing || closer.closed {
		return false
	}
	registry := closer.halWeights
	if registry == nil {
		return true
	}
	registry.mu.Lock()
	defer registry.mu.Unlock()
	if registry.closed {
		return false
	}
	for _, resident := range registry.backends {
		if resident.be != be {
			continue
		}
		resident.mu.Lock()
		defer resident.mu.Unlock()
		if resident.closed {
			return false
		}
		for _, tensor := range resident.weights {
			if !visit(tensor) {
				return false
			}
		}
		break
	}
	return true
}

func (m *Model) ResidentDeviceWeightBytes(be compute.Backend) int64 {
	if m == nil || !backendHasComparableIdentity(be) {
		return 0
	}
	weightCloserInitMu.Lock()
	closer := m.weightCloser
	weightCloserInitMu.Unlock()
	if closer == nil {
		return 0
	}
	closer.mu.Lock()
	defer closer.mu.Unlock()
	if closer.closing || closer.closed || closer.halWeights == nil {
		return 0
	}
	registry := closer.halWeights
	registry.mu.Lock()
	defer registry.mu.Unlock()
	if registry.closed {
		return 0
	}
	for _, resident := range registry.backends {
		if resident.be == be {
			return resident.ResidentBytes()
		}
	}
	return 0
}

func alignArenaOffset(offset, align int64) int64 {
	if align <= 1 {
		return offset
	}
	rem := offset % align
	if rem == 0 {
		return offset
	}
	return offset + (align - rem)
}

func PlanBulkWeightArena(specs []BulkWeightSpec, align, maxSlabBytes int64) []BulkArenaSlabPlan {
	if align <= 0 {
		align = DefaultWeightArenaAlign
	}
	if maxSlabBytes <= 0 {
		maxSlabBytes = DefaultWeightArenaMaxSlabBytes
	}
	var plans []BulkArenaSlabPlan
	cur := BulkArenaSlabPlan{}
	for i, sp := range specs {
		if sp.ByteLen <= 0 {
			continue
		}
		aligned := alignArenaOffset(sp.ByteLen, align)
		if len(cur.Entries) > 0 && cur.TotalBytes+aligned > maxSlabBytes {
			plans = append(plans, cur)
			cur = BulkArenaSlabPlan{}
		}
		slabIdx := len(plans)
		offset := cur.TotalBytes
		cur.Entries = append(cur.Entries, BulkArenaEntry{
			Key:          sp.Key,
			SpecIndex:    i,
			SlabIndex:    slabIdx,
			Offset:       offset,
			AlignedBytes: aligned,
		})
		cur.TotalBytes += aligned
	}
	if len(cur.Entries) > 0 {
		plans = append(plans, cur)
	}
	return plans
}

func (r *backendHALWeightResidency) StageBulkWeights(specs []BulkWeightSpec) ([]compute.Tensor, error) {
	if r == nil {
		return nil, fmt.Errorf("model: nil device weight residency")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nil, fmt.Errorf("model: immutable device weight residency is closed")
	}
	out := make([]compute.Tensor, len(specs))
	var pendingIdx []int
	var pendingSpecs []BulkWeightSpec
	for i, sp := range specs {
		if existing, ok := r.weights[sp.Key]; ok {
			out[i] = existing
			continue
		}
		pendingIdx = append(pendingIdx, i)
		pendingSpecs = append(pendingSpecs, sp)
	}
	if len(pendingSpecs) == 0 {
		return out, nil
	}
	if alloc, ok := r.be.(BulkSlabAllocator); ok {
		plans := PlanBulkWeightArena(pendingSpecs, DefaultWeightArenaAlign, DefaultWeightArenaMaxSlabBytes)
		allocated := make([]*weightArenaSlabRef, 0, len(plans))
		for _, plan := range plans {
			slab, err := alloc.AllocWeightSlab(plan.TotalBytes, "bulk-weight-arena")
			if err != nil {
				for _, prev := range allocated {
					prev.release()
				}
				return nil, err
			}
			ref := &weightArenaSlabRef{slab: slab}
			ref.refs.Store(1)
			allocated = append(allocated, ref)
			if r.arenaRefs == nil {
				r.arenaRefs = make(map[string]*weightArenaSlabRef, len(pendingSpecs))
			}
			for _, entry := range plan.Entries {
				origIdx := pendingIdx[entry.SpecIndex]
				sp := pendingSpecs[entry.SpecIndex]
				t := slab.SliceTensor(entry.Offset, sp)
				ref.acquire()
				r.weights[sp.Key] = t
				r.arenaRefs[sp.Key] = ref
				r.residentBytes += tensorBytesOf(t)
				out[origIdx] = t
			}
		}
		r.slabs = append(r.slabs, allocated...)
		for i, sp := range pendingSpecs {
			if sp.ByteLen <= 0 && sp.Stage != nil {
				t := sp.Stage()
				r.weights[sp.Key] = t
				r.residentBytes += tensorBytesOf(t)
				out[pendingIdx[i]] = t
			}
		}
		return out, nil
	}
	for i, sp := range pendingSpecs {
		if sp.Stage == nil {
			return nil, fmt.Errorf("model: weight %q missing stage callback and backend lacks BulkSlabAllocator", sp.Key)
		}
		t := sp.Stage()
		r.weights[sp.Key] = t
		r.residentBytes += tensorBytesOf(t)
		out[pendingIdx[i]] = t
	}
	return out, nil
}

func (m *Model) StageBulkWeights(be compute.Backend, specs []BulkWeightSpec) ([]compute.Tensor, error) {
	resident := m.immutableDeviceWeights(be)
	if resident == nil {
		return nil, fmt.Errorf("model: device weight residency unavailable for backend")
	}
	return resident.StageBulkWeights(specs)
}
