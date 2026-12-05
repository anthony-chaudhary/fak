package model

import (
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

type pagedRing struct {
	be   compute.Backend
	pool *polymodel.Pool
	// resident is kept in exact lockstep with pool (a name is in one iff it is in the other).
	resident map[polymodel.ModelID]compute.Tensor
	refill   *expertRingRefill

	pageIn int // cold uploads (a miss that was admitted)
	hit    int // resident reuses (a handle served without upload)
	evict  int // page-outs (LRU victims dropped during admit to stay within budget)

	lookups     int
	refused     int
	pageInBytes int64

	pending         map[polymodel.ModelID]*expertRingTransfer
	asyncOverlapped int
	asyncWaited     int
	drainScope      *backendExecutionScope

	// High-water mark of pool.Used(): the boundedness witness, unrecoverable from used() alone.
	peak int64

	stableCap   int64
	stableBytes int64

	holds    map[polymodel.ModelID]int
	heldPins map[polymodel.ModelID]bool

	pins *ExpertPinSet
	// This turn's routed-expert usage, consumed by Session.ExpertRingEndTurn. nil alongside a nil pins.
	turn   *ExpertUsageHistogram
	hotSet *ExpertHotSetLearner

	policy ExpertRingEvictPolicy
	// Starts at one so zero remains an uninitialized/not-a-ring value in exported receipts.
	policyGeneration uint64
	heat             map[polymodel.ModelID]int
	lastUse          map[polymodel.ModelID]uint64
	clock            uint64
	accesses         int

	trace        []ExpertAccessTraceEvent
	traceDropped int

	prefetching bool
	// Coverage meter: of the experts the router activated, how many the budget could actually hold.
	prefetched       int
	activatedExperts int
	activatedCovered int

	shared *SharedExpertRing
}

func (r *pagedRing) dropResidency(id polymodel.ModelID) {
	if r.shared != nil {
		r.shared.endResidency(id)
	}
}

func newPagedRing(be compute.Backend, budgetBytes int64) *pagedRing {
	if be == nil {
		be = compute.Default()
	}
	return &pagedRing{
		be:               be,
		pool:             polymodel.NewPool(budgetBytes),
		resident:         map[polymodel.ModelID]compute.Tensor{},
		policyGeneration: 1,
	}
}

func uploadStaged(be compute.Backend, src compute.Tensor, dtype compute.Dtype, site string) compute.Tensor {
	if b, ok := be.(classedUploadBackend); ok {
		return b.UploadClass(src, dtype, compute.MemoryOffload, site)
	}
	return be.Upload(src, dtype)
}

func uploadStagedAsync(be compute.Backend, src compute.Tensor, dtype compute.Dtype, site string, domainJoined bool) (compute.Tensor, compute.Fence) {
	if _, owned := be.(compute.ForwardExecutionOwnerBackend); owned && !domainJoined {
		return uploadStaged(be, src, dtype, site), nil
	}
	if _, classed := be.(classedUploadBackend); classed {
		if cb, ok := be.(compute.ClassedAsyncUploader); ok {
			return cb.UploadAsyncClass(src, dtype, compute.MemoryOffload, site)
		}
		return uploadStaged(be, src, dtype, site), nil
	}
	if ab, ok := be.(compute.AsyncUploader); ok {
		return ab.UploadAsync(src, dtype)
	}
	return uploadStaged(be, src, dtype, site), nil
}

func (r *pagedRing) domainJoined() bool {
	return r.drainScope != nil && r.drainScope.live
}

func (r *pagedRing) settlePendingTransfers() {
	r.drainScope = nil
	r.drainTransfers()
	r.requireRefillIdle()
}

func (r *pagedRing) matMulStaged(name string, mk func() compute.Tensor, dtype compute.Dtype, x compute.Tensor, weightBytes int64, pinned bool) []float32 {
	wt, ok := r.stage(name, mk, dtype, weightBytes, pinned)
	if !ok {
		return nil
	}
	return append([]float32(nil), r.be.Read(r.be.MatMul(wt, x))...)
}

func (r *pagedRing) stage(name string, mk func() compute.Tensor, dtype compute.Dtype, weightBytes int64, pinned bool) (compute.Tensor, bool) {
	t, err := r.stageWithError(name, mk, dtype, weightBytes, pinned)
	if expertRingIsTransferError(err) {
		panic(err) // A failed copy is not a budget refusal permitting a fallback upload.
	}
	return t, err == nil
}

func (r *pagedRing) stageWithError(name string, mk func() compute.Tensor, dtype compute.Dtype, weightBytes int64, pinned bool) (compute.Tensor, error) {
	id := polymodel.ModelID(name)
	r.lookups++ // booked before anything is decided, so it counts every exit
	booked := false
	defer func() {
		if !booked {
			r.refused++
			if r.shared != nil {
				r.shared.noteRefusal()
			}
		}
	}()
	r.requireRefillIdle()
	r.noteAccess(id) // recency clock always, decaying heat under a value-aware policy
	// A demand is an agent asking for bytes, so the prefetch's hints are excluded from the ledger.
	if r.shared != nil && !r.prefetching {
		r.shared.noteDemand()
	}
	if wt, ok := r.resident[id]; ok {
		if !r.prefetching {
			if err := r.awaitStaged(id); err != nil {
				return compute.Tensor{}, err
			}
		}
		r.pool.Touch(id)
		r.hit++
		booked = true
		r.noteDemandServe(id)
		return wt, nil
	}
	if p := r.pending[id]; p != nil {
		return compute.Tensor{}, p.refused(compute.ErrOwnedTransferUnknown)
	}
	if weightBytes > r.pool.Budget() {
		return compute.Tensor{}, polymodel.ErrTooLarge
	}
	stable := !pinned && r.stableAdmit(weightBytes)
	if stable {
		pinned = true
	}
	if r.pool.CheckAdmission(polymodel.Model{ID: id, WeightBytes: weightBytes, Pinned: pinned}) == polymodel.ErrPinnedNoRoom {
		return compute.Tensor{}, polymodel.ErrPinnedNoRoom
	}
	source := mk()
	m := polymodel.Model{ID: id, WeightBytes: weightBytes, Pinned: pinned}
	if wt, reused := r.tryRefill(source, m, dtype); reused {
		r.noteStableAdmit(stable, weightBytes)
		r.pageIn++
		booked = true
		r.pageInBytes += weightBytes // Reusing storage does not remove H2D traffic.
		r.noteDemandServe(id)
		return wt, nil
	}
	wt, fence := uploadStagedAsync(r.be, source, dtype, "paged-ring-weight", r.domainJoined())
	if err := r.retainStaged(id, source, wt, fence); err != nil {
		return compute.Tensor{}, err
	}
	if err := r.settleAdmissionVictims(m); err != nil {
		if cleanup := r.rollbackStaged(id, wt); cleanup != nil {
			return compute.Tensor{}, cleanup
		}
		return compute.Tensor{}, err
	}
	r.evictForPolicy(weightBytes)
	evicted, err := r.pool.Admit(m)
	if err != nil {
		if cleanup := r.rollbackStaged(id, wt); cleanup != nil {
			return compute.Tensor{}, cleanup
		}
		return compute.Tensor{}, err
	}
	r.noteStableAdmit(stable, weightBytes)
	r.pageIn++
	booked = true
	r.pageInBytes += weightBytes
	if r.shared != nil {
		r.shared.notePageIn(id, weightBytes)
	}
	r.resident[id] = wt
	if used := r.pool.Used(); used > r.peak {
		r.peak = used
	}
	for _, vid := range evicted {
		if vh, ok := r.resident[vid]; ok {
			r.discardStaged(vid)
			r.be.Free(vh)
			delete(r.resident, vid)
			r.dropResidency(vid)
			r.evict++
		}
	}
	if !r.prefetching {
		if err := r.awaitStaged(id); err != nil {
			return compute.Tensor{}, err
		}
	}
	r.noteDemandServe(id)
	return wt, nil
}

func (r *pagedRing) noteDemandServe(id polymodel.ModelID) {
	if r.shared != nil && !r.prefetching {
		r.shared.noteServe(id)
	}
}

func (r *pagedRing) awaitStaged(id polymodel.ModelID) error {
	return r.settleStaged(id, true)
}

func (r *pagedRing) discardStaged(id polymodel.ModelID) {
	if err := r.settleStaged(id, false); err != nil {
		panic(err)
	}
}

func (r *pagedRing) stageInFlight(name string, mk func() compute.Tensor, dtype compute.Dtype, weightBytes int64, pinned bool) (compute.Tensor, bool) {
	wasPrefetching := r.prefetching
	r.prefetching = true
	defer func() { r.prefetching = wasPrefetching }()
	return r.stage(name, mk, dtype, weightBytes, pinned)
}

func (r *pagedRing) hold(name string) {
	id := polymodel.ModelID(name)
	if r.holds == nil {
		r.holds = map[polymodel.ModelID]int{}
	}
	r.holds[id]++
	if r.holds[id] > 1 {
		return // already held; the first hold owns the pin
	}
	m, ok := r.pool.Get(id)
	if !ok || m.Pinned {
		return // not ring-resident, or already pinned by the durable pin-set — nothing to set or restore
	}
	m.Pinned = true
	r.repin(id, m)
	if r.heldPins == nil {
		r.heldPins = map[polymodel.ModelID]bool{}
	}
	r.heldPins[id] = true
}

func (r *pagedRing) release(name string) {
	id := polymodel.ModelID(name)
	n := r.holds[id]
	if n <= 0 {
		return
	}
	if n > 1 {
		r.holds[id] = n - 1
		return
	}
	delete(r.holds, id)
	if !r.heldPins[id] {
		return
	}
	delete(r.heldPins, id)
	if m, ok := r.pool.Get(id); ok {
		m.Pinned = false
		r.repin(id, m)
	}
}

func (r *pagedRing) repin(id polymodel.ModelID, m polymodel.Model) {
	if old, ok := r.pool.Get(id); !ok || m.ID != id || m.WeightBytes != old.WeightBytes {
		r.discardStaged(id)
	}
	r.pool.Evict(id)
	if _, err := r.pool.Admit(m); err != nil {
		if h, live := r.resident[id]; live {
			r.discardStaged(id)
			r.be.Free(h)
			delete(r.resident, id)
			r.dropResidency(id)
		}
		delete(r.holds, id)
		delete(r.heldPins, id)
	}
}

func (r *pagedRing) freeAll() {
	if r == nil {
		return
	}
	r.requireRefillIdle() // No optimistic Free or retry of an uncertain refill.
	r.drainTransfers()
	for id, t := range r.resident {
		r.discardStaged(id) // never tear down storage a transfer is still writing into
		r.be.Free(t)
		delete(r.resident, id)
		r.dropResidency(id)
		r.pool.Evict(id)
	}
	r.pending = nil
	r.holds, r.heldPins = nil, nil
	r.stableBytes = 0
}

func (r *pagedRing) matMul(name string, shape []int, w []float32, x compute.Tensor, weightBytes int64, pinned bool) []float32 {
	return r.matMulStaged(name, func() compute.Tensor {
		return compute.NewF32(compute.Default(), append([]int(nil), shape...), w)
	}, compute.F32, x, weightBytes, pinned)
}

func (r *pagedRing) matMulQ8(name string, qt *q8Tensor, x compute.Tensor, weightBytes int64, pinned bool) []float32 {
	return r.matMulStaged(name, func() compute.Tensor {
		return compute.NewQ8(compute.Default(), []int{qt.out, qt.in}, qt.q, qt.d, qBlk)
	}, compute.Q8_0, x, weightBytes, pinned)
}

func (r *pagedRing) matMulQ4K(name string, qt *q4kTensor, x compute.Tensor, weightBytes int64, pinned bool) []float32 {
	return r.matMulStaged(name, func() compute.Tensor {
		return compute.NewQ4K(compute.Default(), []int{qt.out, qt.in}, qt.raw)
	}, compute.Q4_K, x, weightBytes, pinned)
}

// isResident reports whether the named weight currently holds a device handle in the ring.
func (r *pagedRing) isResident(name string) bool {
	_, ok := r.resident[polymodel.ModelID(name)]
	return ok
}

func (r *pagedRing) residentTensor(name string) (compute.Tensor, bool) {
	t, ok := r.resident[polymodel.ModelID(name)]
	return t, ok
}

// residentCount is the number of weights holding a device handle (== the pool's resident count).
func (r *pagedRing) residentCount() int { return len(r.resident) }

func (r *pagedRing) used() int64 {
	n := r.pool.Used()
	if r.refill != nil && r.refill.reserved {
		n += r.refill.bytes
	}
	return n
}
func (r *pagedRing) budget() int64 { return r.pool.Budget() }

func (r *pagedRing) peakUsed() int64 { return r.peak }
