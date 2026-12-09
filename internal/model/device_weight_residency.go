package model

import (
	"errors"
	"fmt"
	"os"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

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
	Key        string
	ByteLen    int64
	Shape      []int
	Dtype      compute.Dtype
	Layout     compute.Layout
	Quant      *compute.QuantSpec
	HostData   []byte
	FileReader *ParallelSafetensorsReader
	FileOffset int64
	Stage      func() compute.Tensor
}

type computeWeightSlabAdapter struct {
	slab compute.WeightSlab
}

func (a *computeWeightSlabAdapter) Bytes() int64 {
	return a.slab.Bytes()
}

func (a *computeWeightSlabAdapter) SliceTensor(offset int64, spec BulkWeightSpec) compute.Tensor {
	return a.slab.SliceTensor(offset, int(spec.ByteLen), spec.Shape, spec.Dtype, spec.Layout, spec.Quant)
}

func (a *computeWeightSlabAdapter) PtrAt(offset int64) unsafe.Pointer {
	return a.slab.PtrAt(offset)
}

func (a *computeWeightSlabAdapter) CopyFromHost(offset int64, src []byte) error {
	return a.slab.CopyFromHost(offset, src)
}

func (a *computeWeightSlabAdapter) Free() {
	a.slab.Free()
}

type bulkSlabTransferTarget interface {
	PtrAt(offset int64) unsafe.Pointer
	CopyFromHost(offset int64, src []byte) error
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
	var allocFn func(bytes int64, site string) (BulkWeightSlab, error)
	if compute.IsCUDAWeightArenaEnabled() {
		if alloc, ok := r.be.(BulkSlabAllocator); ok {
			allocFn = alloc.AllocWeightSlab
		} else if cAlloc, ok := r.be.(compute.WeightSlabAllocator); ok {
			allocFn = func(bytes int64, site string) (BulkWeightSlab, error) {
				slab, err := cAlloc.AllocComputeWeightSlab(bytes, site)
				if err != nil {
					return nil, err
				}
				return &computeWeightSlabAdapter{slab: slab}, nil
			}
		}
	}
	if allocFn != nil {
		var ring compute.PinnedRingUploader
		if compute.IsCUDAPinnedRingEnabled() {
			if u, ok := r.be.(compute.PinnedRingUploader); ok {
				ring = u
			}
		}
		var slabPendingIdx []int
		var slabSpecs []BulkWeightSpec
		var stageOnlyIdx []int
		for i, sp := range pendingSpecs {
			if sp.ByteLen > 0 && (sp.FileReader != nil || len(sp.HostData) > 0 || sp.Stage == nil) {
				slabPendingIdx = append(slabPendingIdx, i)
				slabSpecs = append(slabSpecs, sp)
			} else if sp.Stage != nil {
				stageOnlyIdx = append(stageOnlyIdx, i)
			}
		}
		plans := PlanBulkWeightArena(slabSpecs, DefaultWeightArenaAlign, DefaultWeightArenaMaxSlabBytes)
		allocated := make([]*weightArenaSlabRef, 0, len(plans))
		deferredToStage := make([]bool, len(slabSpecs))
		var inflight []compute.Fence
		drainFences := func() {
			for _, f := range inflight {
				if f != nil {
					f.Wait()
				}
			}
			inflight = inflight[:0]
		}
		releaseAll := func() {
			drainFences()
			for _, prev := range allocated {
				prev.release()
			}
		}
		for _, plan := range plans {
			slab, err := allocFn(plan.TotalBytes, "bulk-weight-arena")
			if err != nil {
				releaseAll()
				return nil, err
			}
			ref := &weightArenaSlabRef{slab: slab}
			ref.refs.Store(1)
			allocated = append(allocated, ref)
			xfer, hasXfer := slab.(bulkSlabTransferTarget)
			for _, entry := range plan.Entries {
				sp := slabSpecs[entry.SpecIndex]
				if sp.FileReader != nil || len(sp.HostData) > 0 {
					if hasXfer {
						if err := uploadSpecToSlab(xfer, entry.Offset, sp, ring, &inflight); err != nil {
							releaseAll()
							return nil, err
						}
					} else if sp.Stage != nil {
						deferredToStage[entry.SpecIndex] = true
						stageOnlyIdx = append(stageOnlyIdx, slabPendingIdx[entry.SpecIndex])
					}
				}
			}
		}
		drainFences()
		if len(allocated) > 0 && r.arenaRefs == nil {
			r.arenaRefs = make(map[string]*weightArenaSlabRef, len(slabSpecs))
		}
		for slabIdx, plan := range plans {
			ref := allocated[slabIdx]
			sliced := 0
			for _, entry := range plan.Entries {
				if deferredToStage[entry.SpecIndex] {
					continue
				}
				origIdx := pendingIdx[slabPendingIdx[entry.SpecIndex]]
				sp := slabSpecs[entry.SpecIndex]
				t := ref.slab.SliceTensor(entry.Offset, sp)
				ref.acquire()
				r.weights[sp.Key] = t
				r.arenaRefs[sp.Key] = ref
				r.residentBytes += bulkWeightBytesOf(t, sp.ByteLen)
				out[origIdx] = t
				sliced++
			}
			if sliced > 0 {
				r.slabs = append(r.slabs, ref)
			} else {
				ref.release()
			}
		}
		for _, pIdx := range stageOnlyIdx {
			sp := pendingSpecs[pIdx]
			origIdx := pendingIdx[pIdx]
			if existing, ok := r.weights[sp.Key]; ok {
				out[origIdx] = existing
				continue
			}
			t := sp.Stage()
			r.weights[sp.Key] = t
			r.residentBytes += bulkWeightBytesOf(t, sp.ByteLen)
			out[origIdx] = t
		}
		return out, nil
	}
	for i, sp := range pendingSpecs {
		if sp.Stage == nil {
			return nil, fmt.Errorf("model: weight %q missing stage callback and backend lacks BulkSlabAllocator", sp.Key)
		}
		if existing, ok := r.weights[sp.Key]; ok {
			out[pendingIdx[i]] = existing
			continue
		}
		t := sp.Stage()
		r.weights[sp.Key] = t
		r.residentBytes += bulkWeightBytesOf(t, sp.ByteLen)
		out[pendingIdx[i]] = t
	}
	return out, nil
}

func bulkWeightBytesOf(t compute.Tensor, specBytes int64) int64 {
	if specBytes > 0 && t.Numel() > 0 && t.Dtype != compute.F32 && t.Dtype != compute.F16 && t.Dtype != compute.BF16 {
		return specBytes
	}
	return tensorBytesOf(t)
}

func acquireRingSlotWithBackpressure(ring compute.PinnedRingUploader, n int, inflight *[]compute.Fence) (compute.PinnedSlot, error) {
	for {
		slot, err := ring.AcquireRingSlot(n)
		if err == nil {
			return slot, nil
		}
		if !errors.Is(err, compute.ErrPinnedRingBusy) || len(*inflight) == 0 {
			return nil, err
		}
		oldest := (*inflight)[0]
		*inflight = (*inflight)[1:]
		if oldest != nil {
			oldest.Wait()
		}
	}
}

func uploadSpecToSlab(
	slab bulkSlabTransferTarget,
	slabOffset int64,
	sp BulkWeightSpec,
	ring compute.PinnedRingUploader,
	inflight *[]compute.Fence,
) error {
	dstBase := slab.PtrAt(slabOffset)
	if sp.FileReader != nil {
		if ring != nil && dstBase != nil {
			cfg := ring.PinnedRingConfig()
			maxChunk := int64(cfg.SlotCapBytes)
			if maxChunk <= 0 {
				maxChunk = int64(compute.DefaultPinnedRingSlotCap)
			}
			var relOff int64
			return sp.FileReader.StreamRangeIntoSlots(sp.FileOffset, sp.ByteLen, maxChunk, func(n int) ([]byte, func(int) error, func(), error) {
				slot, err := acquireRingSlotWithBackpressure(ring, n, inflight)
				if err != nil {
					return nil, nil, nil, err
				}
				curOff := relOff
				relOff += int64(n)
				commit := func(written int) error {
					f, err := slot.CommitPinnedSlot(unsafe.Add(dstBase, curOff), written)
					if err != nil {
						return err
					}
					if f != nil {
						*inflight = append(*inflight, f)
					}
					return nil
				}
				release := func() { _ = slot.Release() }
				return slot.Bytes(), commit, release, nil
			})
		}
		buf := AllocAlignedBuffer(int(sp.ByteLen), directIOBlockAlign)
		if err := sp.FileReader.ReadRangeInto(sp.FileOffset, sp.ByteLen, buf); err != nil {
			return err
		}
		return slab.CopyFromHost(slabOffset, buf)
	}
	if len(sp.HostData) == 0 {
		return nil
	}
	if ring != nil && dstBase != nil {
		cfg := ring.PinnedRingConfig()
		maxChunk := cfg.SlotCapBytes
		if maxChunk <= 0 {
			maxChunk = compute.DefaultPinnedRingSlotCap
		}
		for off := 0; off < len(sp.HostData); off += maxChunk {
			n := maxChunk
			if off+n > len(sp.HostData) {
				n = len(sp.HostData) - off
			}
			slot, err := acquireRingSlotWithBackpressure(ring, n, inflight)
			if err != nil {
				return err
			}
			copy(slot.Bytes()[:n], sp.HostData[off:off+n])
			f, err := slot.CommitPinnedSlot(unsafe.Add(dstBase, off), n)
			if err != nil {
				_ = slot.Release()
				return err
			}
			if f != nil {
				*inflight = append(*inflight, f)
			}
		}
		return nil
	}
	return slab.CopyFromHost(slabOffset, sp.HostData)
}

func (m *Model) StageBulkWeights(be compute.Backend, specs []BulkWeightSpec) ([]compute.Tensor, error) {
	resident := m.immutableDeviceWeights(be)
	if resident == nil {
		return nil, fmt.Errorf("model: device weight residency unavailable for backend")
	}
	return resident.StageBulkWeights(specs)
}

const StageQuantWeightsEnv = "FAK_CUDA_STAGE_QUANT_WEIGHTS"

func stageQuantWeightsEnabled(getenv func(string) string) bool {
	on, err := strconv.ParseBool(strings.TrimSpace(getenv(StageQuantWeightsEnv)))
	return err == nil && on
}

func isEagerStageExcludedExpertWeight(name string) bool {
	return CPUOffloadExpertWeight(name) || strings.Contains(name, "_exps.")
}

func rawKQuantSpecBits(dt compute.Dtype) uint8 {
	switch dt {
	case compute.Q2_K, compute.IQ2_XXS, compute.IQ2_XS, compute.IQ2_S:
		return 2
	case compute.Q3_K, compute.IQ3_XXS, compute.IQ3_S:
		return 3
	case compute.IQ1_M, compute.IQ1_S:
		return 1
	case compute.Q5_K:
		return 5
	case compute.Q6_K:
		return 6
	default:
		return 4
	}
}

func (m *Model) StageModelWeights(be compute.Backend, prof *StartupProfile) ([]compute.Tensor, error) {
	if m == nil || be == nil {
		return nil, fmt.Errorf("model: nil model or backend")
	}
	resident := m.immutableDeviceWeights(be)
	if resident == nil {
		return nil, nil
	}
	f32Names := make([]string, 0, len(m.manifest))
	for name, meta := range m.manifest {
		if meta.Dtype == "f32" && meta.Nbytes > 0 && meta.Offset >= 0 && meta.Offset+meta.Nbytes <= len(m.raw) {
			f32Names = append(f32Names, name)
		}
	}
	sort.Strings(f32Names)
	specs := make([]BulkWeightSpec, 0, len(f32Names)+len(m.q4kw)+len(m.kqw))
	var totalBytes int64
	for _, name := range f32Names {
		meta := m.manifest[name]
		rawSlice := m.raw[meta.Offset : meta.Offset+meta.Nbytes]
		shape := append([]int(nil), meta.Shape...)
		n := name
		specs = append(specs, BulkWeightSpec{
			Key:      "f32:" + name,
			ByteLen:  int64(meta.Nbytes),
			Shape:    shape,
			Dtype:    compute.F32,
			Layout:   compute.RowMajor,
			HostData: rawSlice,
			Stage: func() compute.Tensor {
				return uploadHostF32Class(be, shape, m.tensor(n), compute.MemoryWeights, "hal-weight "+n)
			},
		})
		totalBytes += int64(meta.Nbytes)
	}
	if be.Caps().UploadDtype && stageQuantWeightsEnabled(os.Getenv) {
		if compute.BackendSupportsDeviceWeightDtype(be, compute.Q4_K) {
			q4Names := make([]string, 0, len(m.q4kw))
			for name, qt := range m.q4kw {
				if qt == nil || qt.lazy != nil || len(qt.raw) == 0 || qt.out <= 0 || qt.in <= 0 {
					continue
				}
				if isEagerStageExcludedExpertWeight(name) {
					continue
				}
				q4Names = append(q4Names, name)
			}
			sort.Strings(q4Names)
			for _, name := range q4Names {
				qt := m.q4kw[name]
				raw := qt.raw
				shape := []int{qt.out, qt.in}
				specs = append(specs, BulkWeightSpec{
					Key:      "q4k:" + name,
					ByteLen:  int64(len(raw)),
					Shape:    shape,
					Dtype:    compute.Q4_K,
					Layout:   compute.RowMajor,
					Quant:    &compute.QuantSpec{Block: 256, Axis: 2, Bits: 4, Symmetric: false},
					HostData: raw,
					Stage: func() compute.Tensor {
						return be.Upload(compute.NewQ4K(compute.Default(), shape, raw), compute.Q4_K)
					},
				})
				totalBytes += int64(len(raw))
			}
			if head := m.q4khead; head != nil && head.lazy == nil && len(head.raw) > 0 && head.out > 0 && head.in > 0 {
				if headName := m.q4kHeadName(); headName != "" && m.q4kw[headName] == nil {
					raw := head.raw
					shape := []int{head.out, head.in}
					specs = append(specs, BulkWeightSpec{
						Key:      "q4k:" + headName,
						ByteLen:  int64(len(raw)),
						Shape:    shape,
						Dtype:    compute.Q4_K,
						Layout:   compute.RowMajor,
						Quant:    &compute.QuantSpec{Block: 256, Axis: 2, Bits: 4, Symmetric: false},
						HostData: raw,
						Stage: func() compute.Tensor {
							return be.Upload(compute.NewQ4K(compute.Default(), shape, raw), compute.Q4_K)
						},
					})
					totalBytes += int64(len(raw))
				}
			}
		}
		if len(m.kqw) > 0 {
			kqNames := make([]string, 0, len(m.kqw))
			for name, qt := range m.kqw {
				if qt == nil || qt.lazy != nil || len(qt.raw) == 0 || qt.out <= 0 || qt.in <= 0 {
					continue
				}
				if isEagerStageExcludedExpertWeight(name) {
					continue
				}
				desc, ok := LookupQuantDescriptor(qt.kind)
				if !ok || !desc.SupportsHAL() || !compute.BackendSupportsDeviceWeightDtype(be, desc.Dtype()) {
					continue
				}
				if qt.kind == kindQ6K {
					if native, ok := be.(compute.Qwen35MTPQ6KBackend); ok && !native.SupportsQ6KMatMul() {
						continue
					}
				}
				kqNames = append(kqNames, name)
			}
			sort.Strings(kqNames)
			for _, name := range kqNames {
				qt := m.kqw[name]
				desc, ok := LookupQuantDescriptor(qt.kind)
				if !ok {
					continue
				}
				dt := desc.Dtype()
				raw := qt.raw
				outDim, inDim := qt.out, qt.in
				specs = append(specs, BulkWeightSpec{
					Key:      desc.KeyPrefix() + name,
					ByteLen:  int64(len(raw)),
					Shape:    []int{outDim, inDim},
					Dtype:    dt,
					Layout:   compute.RowMajor,
					Quant:    &compute.QuantSpec{Block: 256, Axis: 2, Bits: rawKQuantSpecBits(dt), Symmetric: false},
					HostData: raw,
					Stage: func() compute.Tensor {
						return be.Upload(desc.NewHostTensor(outDim, inDim, raw), dt)
					},
				})
				totalBytes += int64(len(raw))
			}
		}
	}
	if len(specs) == 0 {
		return nil, nil
	}
	h2dSpan := prof.StartPhase(StartupPhaseH2DDMA)
	staged, err := resident.StageBulkWeights(specs)
	h2dSpan.End(totalBytes)
	if err != nil {
		return nil, err
	}
	return staged, nil
}

func (m *Model) StageSafetensorsWeights(be compute.Backend, reader *ParallelSafetensorsReader, names []string, prof *StartupProfile) ([]compute.Tensor, error) {
	if m == nil || be == nil || reader == nil {
		return nil, fmt.Errorf("model: nil model, backend, or reader")
	}
	resident := m.immutableDeviceWeights(be)
	if resident == nil {
		return nil, nil
	}
	if len(names) == 0 {
		names = reader.TensorNames()
	}
	specs := make([]BulkWeightSpec, 0, len(names))
	var totalBytes int64
	for _, name := range names {
		entry, ok := reader.TensorEntry(name)
		if !ok {
			return nil, fmt.Errorf("safetensors: tensor %q not found", name)
		}
		start, end, err := safetensorsDataBounds(reader.DataBase(), reader.FileSize(), entry)
		if err != nil {
			return nil, err
		}
		var dt compute.Dtype
		switch entry.Dtype {
		case "F32":
			dt = compute.F32
		case "F16":
			dt = compute.F16
		case "BF16":
			dt = compute.BF16
		default:
			continue
		}
		byteLen := end - start
		shape := append([]int(nil), entry.Shape...)
		n := name
		e := entry
		specs = append(specs, BulkWeightSpec{
			Key:        stringsKeyForDtype(dt, name),
			ByteLen:    byteLen,
			Shape:      shape,
			Dtype:      dt,
			Layout:     compute.RowMajor,
			FileReader: reader,
			FileOffset: start,
			Stage: func() compute.Tensor {
				buf := AllocAlignedBuffer(int(byteLen), directIOBlockAlign)
				if rerr := reader.ReadRangeInto(start, byteLen, buf); rerr != nil {
					panic(rerr)
				}
				f32Bytes, derr := decodeSafetensorF32(n, e, buf)
				if derr != nil {
					panic(derr)
				}
				f32 := unsafe.Slice((*float32)(unsafe.Pointer(&f32Bytes[0])), len(f32Bytes)/4)
				return uploadHostF32Class(be, shape, f32, compute.MemoryWeights, "hal-weight "+n)
			},
		})
		totalBytes += byteLen
	}
	if len(specs) == 0 {
		return nil, nil
	}
	h2dSpan := prof.StartPhase(StartupPhaseH2DDMA)
	staged, err := resident.StageBulkWeights(specs)
	h2dSpan.End(totalBytes)
	if err != nil {
		return nil, err
	}
	return staged, nil
}

func stringsKeyForDtype(dt compute.Dtype, name string) string {
	switch dt {
	case compute.F16:
		return "f16:" + name
	case compute.BF16:
		return "bf16:" + name
	default:
		return "f32:" + name
	}
}
