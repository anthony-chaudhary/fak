package compute

import (
	"fmt"
	"math"
	"sync"
	"unsafe"
)

// CUDAExpertPtrHALAdapter adapts an Inkling2ExpertPtrDevice to the
// backend-agnostic ExpertPtrHAL contract.
type CUDAExpertPtrHALAdapter struct {
	dev    Inkling2ExpertPtrDevice
	ink2   Inkling2Device
	mu     sync.Mutex
	tables map[*ExpertPtrHALTable]unsafe.Pointer

	scratchMu     sync.Mutex
	persistent    bool
	scratch       [cudaExpertScratchSlots]Tensor
	scratchCap    [cudaExpertScratchSlots]int
	scratchAllocs int
}

const (
	cudaExpertScratchIDs = iota
	cudaExpertScratchX
	cudaExpertScratchY
	cudaExpertScratchScale
	cudaExpertScratchMid
	cudaExpertScratchSlots
)

var (
	_ ExpertPtrHAL         = (*CUDAExpertPtrHALAdapter)(nil)
	_ ExpertPtrReLU2MLPHAL = (*CUDAExpertPtrHALAdapter)(nil)
)

// NewCUDAExpertPtrHALAdapter wraps an Inkling2ExpertPtrDevice as an ExpertPtrHAL.
// If dev also implements Inkling2Device, ExpertMatVecIndirect stages operands
// through Ink2Alloc/Ink2Write/Ink2Read.
func NewCUDAExpertPtrHALAdapter(dev Inkling2ExpertPtrDevice) *CUDAExpertPtrHALAdapter {
	var ink2 Inkling2Device
	if d, ok := dev.(Inkling2Device); ok {
		ink2 = d
	}
	return &CUDAExpertPtrHALAdapter{
		dev:    dev,
		ink2:   ink2,
		tables: make(map[*ExpertPtrHALTable]unsafe.Pointer),
	}
}

// NewCUDAExpertPtrHALAdapterWithDevice wraps an Inkling2ExpertPtrDevice with an
// explicit Inkling2Device for staging MatVec operands.
func NewCUDAExpertPtrHALAdapterWithDevice(dev Inkling2ExpertPtrDevice, ink2 Inkling2Device) *CUDAExpertPtrHALAdapter {
	return &CUDAExpertPtrHALAdapter{
		dev:    dev,
		ink2:   ink2,
		tables: make(map[*ExpertPtrHALTable]unsafe.Pointer),
	}
}

// ExpertPtrCaps returns the CUDA indirect expert-pointer capability contract.
func (a *CUDAExpertPtrHALAdapter) ExpertPtrCaps() ExpertPtrCaps {
	return ExpertPtrCapsForBackend(ExpertPtrBackendCUDA)
}

// AllocPtrTable allocates a device-side per-expert pointer table of nExperts entries.
func (a *CUDAExpertPtrHALAdapter) AllocPtrTable(nExperts int) (*ExpertPtrHALTable, error) {
	if a == nil || a.dev == nil {
		return nil, fmt.Errorf("cuda_expert_ptr_hal: nil device")
	}
	if nExperts <= 0 {
		return nil, fmt.Errorf("cuda_expert_ptr_hal: nExperts must be positive, got %d", nExperts)
	}
	devPtrs, err := a.dev.Ink2PtrTableAlloc(nExperts)
	if err != nil {
		return nil, fmt.Errorf("cuda_expert_ptr_hal: alloc ptr table: %w", err)
	}
	tbl := &ExpertPtrHALTable{
		Backend:        ExpertPtrBackendCUDA,
		AddressingMode: ExpertAddrDevicePtr,
		Entries:        make([]ExpertSlotAddr, nExperts),
	}
	a.mu.Lock()
	a.tables[tbl] = devPtrs
	a.mu.Unlock()
	return tbl, nil
}

// FreePtrTable releases the device-side pointer table and marks tbl freed.
func (a *CUDAExpertPtrHALAdapter) FreePtrTable(tbl *ExpertPtrHALTable) {
	if a == nil || a.dev == nil || tbl == nil {
		return
	}
	a.mu.Lock()
	devPtrs, ok := a.tables[tbl]
	delete(a.tables, tbl)
	a.mu.Unlock()
	if ok && devPtrs != nil {
		a.dev.Ink2PtrTableFree(devPtrs)
	}
	tbl.Freed = true
	tbl.Entries = nil
}

// WritePtrTable updates the device-side pointer table from entries.
func (a *CUDAExpertPtrHALAdapter) WritePtrTable(tbl *ExpertPtrHALTable, entries []ExpertSlotAddr) error {
	if a == nil || a.dev == nil {
		return fmt.Errorf("cuda_expert_ptr_hal: nil device")
	}
	if tbl == nil {
		return fmt.Errorf("cuda_expert_ptr_hal: nil pointer table")
	}
	if tbl.Freed {
		return fmt.Errorf("cuda_expert_ptr_hal: pointer table already freed")
	}
	if len(entries) != len(tbl.Entries) {
		return fmt.Errorf("cuda_expert_ptr_hal: entry count %d does not match table size %d", len(entries), len(tbl.Entries))
	}

	devPtrs, ok := a.lookupTable(tbl)
	if !ok || devPtrs == nil {
		return fmt.Errorf("cuda_expert_ptr_hal: pointer table not owned by adapter")
	}

	hostPtrs := make([]unsafe.Pointer, len(entries))
	for i, entry := range entries {
		ptr, err := a.resolveAddrPtr(entry)
		if err != nil {
			return fmt.Errorf("cuda_expert_ptr_hal: entry %d: %w", i, err)
		}
		hostPtrs[i] = ptr
	}

	if err := a.dev.Ink2PtrTableWrite(devPtrs, hostPtrs); err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: write ptr table: %w", err)
	}
	copy(tbl.Entries, entries)
	return nil
}

// CopyExpertSlotAsync enqueues an async copy of nbytes from src to dst.
func (a *CUDAExpertPtrHALAdapter) CopyExpertSlotAsync(dst, src ExpertSlotAddr, nbytes int) error {
	if a == nil || a.dev == nil {
		return fmt.Errorf("cuda_expert_ptr_hal: nil device")
	}
	if nbytes <= 0 {
		return fmt.Errorf("cuda_expert_ptr_hal: copy nbytes must be positive, got %d", nbytes)
	}
	dstPtr, err := a.resolveAddrPtr(dst)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: dst: %w", err)
	}
	srcPtr, err := a.resolveAddrPtr(src)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: src: %w", err)
	}
	if err := a.dev.Ink2CopyExpertAsync(dstPtr, srcPtr, nbytes); err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: copy expert async: %w", err)
	}
	return nil
}

// SyncExpertStream waits for all prior expert slot copies and dispatches to complete.
func (a *CUDAExpertPtrHALAdapter) SyncExpertStream() error {
	if a == nil || a.dev == nil {
		return fmt.Errorf("cuda_expert_ptr_hal: nil device")
	}
	return a.dev.Ink2StreamSync()
}

// ExpertMatVecIndirect executes k routed expert MatVec operations through tbl.
func (a *CUDAExpertPtrHALAdapter) ExpertMatVecIndirect(
	tbl *ExpertPtrHALTable,
	expertRows, inCols int,
	dtype Dtype,
	ids []int32,
	x []float32,
	xStride int,
	y []float32,
	k int,
	scale []float32,
	situ *Ink2Situ,
) error {
	if a == nil || a.dev == nil {
		return fmt.Errorf("cuda_expert_ptr_hal: nil device")
	}
	if tbl == nil || tbl.Freed {
		return fmt.Errorf("cuda_expert_ptr_hal: invalid or freed pointer table")
	}
	devPtrs, ok := a.lookupTable(tbl)
	if !ok || devPtrs == nil {
		return fmt.Errorf("cuda_expert_ptr_hal: pointer table not owned by adapter")
	}
	if k < 0 {
		return fmt.Errorf("cuda_expert_ptr_hal: negative k=%d", k)
	}
	if k == 0 {
		return nil
	}
	if expertRows <= 0 || inCols <= 0 {
		return fmt.Errorf("cuda_expert_ptr_hal: invalid expert shape [%d, %d]", expertRows, inCols)
	}
	if len(ids) < k {
		return fmt.Errorf("cuda_expert_ptr_hal: ids len %d < k %d", len(ids), k)
	}
	if len(y) < k*expertRows {
		return fmt.Errorf("cuda_expert_ptr_hal: y len %d < k*expertRows %d", len(y), k*expertRows)
	}
	shared := xStride == ExpertXShared
	if shared {
		xStride = 0
	} else if xStride <= 0 {
		xStride = inCols
	}

	reqCols := inCols
	if situ != nil {
		if situ.Width != inCols {
			return fmt.Errorf("cuda_expert_ptr_hal: situ width %d != inCols %d", situ.Width, inCols)
		}
		reqCols = 2 * situ.Width
	}
	if (k-1)*xStride+reqCols > len(x) {
		return fmt.Errorf("cuda_expert_ptr_hal: x len %d too small for k=%d xStride=%d reqCols=%d", len(x), k, xStride, reqCols)
	}

	idBits := make([]float32, k)
	for s := 0; s < k; s++ {
		eid := int(ids[s])
		if eid < 0 || eid >= len(tbl.Entries) {
			return fmt.Errorf("cuda_expert_ptr_hal: expert id %d out of range [0, %d)", eid, len(tbl.Entries))
		}
		if len(scale) > 0 && eid >= len(scale) {
			return fmt.Errorf("cuda_expert_ptr_hal: scale len %d <= expert %d", len(scale), eid)
		}
		idBits[s] = math.Float32frombits(uint32(ids[s]))
	}

	stack := expertPtrStack(tbl, expertRows, inCols, dtype)

	if shared {
		x = x[:reqCols]
	}
	if a.ink2 != nil {
		if a.usesPersistentScratch() {
			return a.dispatchViaScratch(stack, devPtrs, expertRows, idBits, x, xStride, y, k, scale, situ)
		}
		return a.dispatchViaInk2(stack, devPtrs, expertRows, idBits, x, xStride, y, k, scale, situ)
	}

	cpu := &cpuBackend{}
	dIDs := NewF32(cpu, []int{k}, idBits)
	dx := NewF32(cpu, []int{len(x)}, x)
	dyBuf := make([]float32, k*expertRows)
	dy := NewF32(cpu, []int{k * expertRows}, dyBuf)
	var scaleRef Ink2Ref
	if len(scale) > 0 {
		dScale := NewF32(cpu, []int{len(scale)}, scale)
		scaleRef = Ink2At(dScale, 0)
	}

	handled, err := a.dev.Ink2ExpertMatVecPtrs(stack, devPtrs, expertRows, Ink2At(dIDs, 0), Ink2At(dx, 0), xStride, Ink2At(dy, 0), k, scaleRef, situ)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: expert matvec ptrs: %w", err)
	}
	if !handled {
		return fmt.Errorf("cuda_expert_ptr_hal: Ink2ExpertMatVecPtrs unsupported for dtype %v", dtype)
	}
	if err := a.dev.Ink2StreamSync(); err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: stream sync: %w", err)
	}
	copy(y, dyBuf)
	return nil
}

func (a *CUDAExpertPtrHALAdapter) dispatchViaInk2(
	stack Tensor,
	devPtrs unsafe.Pointer,
	expertRows int,
	idBits []float32,
	x []float32,
	xStride int,
	y []float32,
	k int,
	scale []float32,
	situ *Ink2Situ,
) error {
	var allocated []Tensor
	defer func() {
		if freer, ok := a.ink2.(interface{ Free(Tensor) }); ok {
			for _, t := range allocated {
				freer.Free(t)
			}
		}
	}()

	allocWrite := func(data []float32) (Tensor, error) {
		t, err := a.ink2.Ink2Alloc(len(data))
		if err != nil {
			return Tensor{}, err
		}
		allocated = append(allocated, t)
		if err := a.ink2.Ink2Write(Ink2At(t, 0), data); err != nil {
			return Tensor{}, err
		}
		return t, nil
	}

	dIDs, err := allocWrite(idBits)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: stage ids: %w", err)
	}
	dx, err := allocWrite(x)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: stage x: %w", err)
	}
	dy, err := a.ink2.Ink2Alloc(k * expertRows)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: alloc y: %w", err)
	}
	allocated = append(allocated, dy)

	var scaleRef Ink2Ref
	if len(scale) > 0 {
		dScale, err := allocWrite(scale)
		if err != nil {
			return fmt.Errorf("cuda_expert_ptr_hal: stage scale: %w", err)
		}
		scaleRef = Ink2At(dScale, 0)
	}

	handled, err := a.dev.Ink2ExpertMatVecPtrs(stack, devPtrs, expertRows, Ink2At(dIDs, 0), Ink2At(dx, 0), xStride, Ink2At(dy, 0), k, scaleRef, situ)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: expert matvec ptrs: %w", err)
	}
	if !handled {
		return fmt.Errorf("cuda_expert_ptr_hal: Ink2ExpertMatVecPtrs unsupported for dtype %v", stack.Dtype)
	}
	if err := a.dev.Ink2StreamSync(); err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: stream sync: %w", err)
	}
	out, err := a.ink2.Ink2Read(Ink2At(dy, 0), k*expertRows)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: read y: %w", err)
	}
	copy(y, out[:k*expertRows])
	return nil
}

func (a *CUDAExpertPtrHALAdapter) UsePersistentScratch() {
	a.scratchMu.Lock()
	a.persistent = true
	a.scratchMu.Unlock()
}

func (a *CUDAExpertPtrHALAdapter) usesPersistentScratch() bool {
	a.scratchMu.Lock()
	defer a.scratchMu.Unlock()
	return a.persistent
}

func (a *CUDAExpertPtrHALAdapter) ScratchAllocs() int {
	a.scratchMu.Lock()
	defer a.scratchMu.Unlock()
	return a.scratchAllocs
}

func (a *CUDAExpertPtrHALAdapter) Close() {
	if a == nil {
		return
	}
	var stale []Tensor
	a.scratchMu.Lock()
	for i := range a.scratch {
		if a.scratchCap[i] > 0 {
			stale = append(stale, a.scratch[i])
		}
		a.scratch[i], a.scratchCap[i] = Tensor{}, 0
	}
	a.scratchMu.Unlock()
	a.freeScratch(stale)
}

func (a *CUDAExpertPtrHALAdapter) freeScratch(stale []Tensor) {
	if freer, ok := a.ink2.(interface{ Free(Tensor) }); ok {
		for _, t := range stale {
			freer.Free(t)
		}
	}
}

func (a *CUDAExpertPtrHALAdapter) scratchSlot(slot, n int, stale *[]Tensor) (Tensor, error) {
	if a.scratchCap[slot] >= n {
		return a.scratch[slot], nil
	}
	if a.scratchCap[slot] > 0 {
		*stale = append(*stale, a.scratch[slot])
		a.scratch[slot], a.scratchCap[slot] = Tensor{}, 0
	}
	t, err := a.ink2.Ink2Alloc(n)
	if err != nil {
		return Tensor{}, err
	}
	a.scratch[slot], a.scratchCap[slot] = t, n
	a.scratchAllocs++
	return t, nil
}

func (a *CUDAExpertPtrHALAdapter) dispatchViaScratch(
	stack Tensor,
	devPtrs unsafe.Pointer,
	expertRows int,
	idBits []float32,
	x []float32,
	xStride int,
	y []float32,
	k int,
	scale []float32,
	situ *Ink2Situ,
) error {
	var stale []Tensor
	defer func() { a.freeScratch(stale) }()
	a.scratchMu.Lock()
	defer a.scratchMu.Unlock()
	write := func(slot int, data []float32) (Ink2Ref, error) {
		t, err := a.scratchSlot(slot, len(data), &stale)
		if err != nil {
			return Ink2Ref{}, err
		}
		ref := Ink2At(t, 0)
		return ref, a.ink2.Ink2Write(ref, data)
	}
	dIDs, err := write(cudaExpertScratchIDs, idBits)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: stage ids: %w", err)
	}
	dx, err := write(cudaExpertScratchX, x)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: stage x: %w", err)
	}
	yt, err := a.scratchSlot(cudaExpertScratchY, k*expertRows, &stale)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: alloc y: %w", err)
	}
	dy := Ink2At(yt, 0)
	var scaleRef Ink2Ref
	if len(scale) > 0 {
		if scaleRef, err = write(cudaExpertScratchScale, scale); err != nil {
			return fmt.Errorf("cuda_expert_ptr_hal: stage scale: %w", err)
		}
	}
	handled, err := a.dev.Ink2ExpertMatVecPtrs(stack, devPtrs, expertRows, dIDs, dx, xStride, dy, k, scaleRef, situ)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: expert matvec ptrs: %w", err)
	}
	if !handled {
		return fmt.Errorf("cuda_expert_ptr_hal: Ink2ExpertMatVecPtrs unsupported for dtype %v", stack.Dtype)
	}
	if err := a.dev.Ink2StreamSync(); err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: stream sync: %w", err)
	}
	out, err := a.ink2.Ink2Read(dy, k*expertRows)
	if err != nil {
		return fmt.Errorf("cuda_expert_ptr_hal: read y: %w", err)
	}
	copy(y, out[:k*expertRows])
	return nil
}

func expertPtrStack(tbl *ExpertPtrHALTable, expertRows, inCols int, dtype Dtype) Tensor {
	stack := Tensor{Shape: []int{len(tbl.Entries) * expertRows, inCols}, Dtype: dtype}
	if len(tbl.Entries) > 0 {
		b := tbl.Entries[0].Backing
		if b.Dtype == dtype && len(b.Shape) == 2 && b.Shape[1] == inCols {
			stack = b
		}
	}
	return stack
}

func (a *CUDAExpertPtrHALAdapter) CanReLU2MLP() bool {
	if a == nil || a.dev == nil || a.ink2 == nil || !a.usesPersistentScratch() {
		return false
	}
	_, ok := a.ink2.(Ink2ReLU2Device)
	return ok
}

// ExpertReLU2MLPIndirect runs y = down(ReLU²(up·x)) with one host write and one readback.
func (a *CUDAExpertPtrHALAdapter) ExpertReLU2MLPIndirect(up, down *ExpertPtrHALTable, upDtype, downDtype Dtype, inter, hidden int, ids []int32, x, y []float32, k int) (bool, error) {
	if !a.CanReLU2MLP() {
		return false, nil
	}
	relu := a.ink2.(Ink2ReLU2Device)
	if up == nil || up.Freed || down == nil || down.Freed {
		return false, fmt.Errorf("cuda_expert_ptr_hal: invalid or freed pointer table")
	}
	upPtrs, okUp := a.lookupTable(up)
	downPtrs, okDown := a.lookupTable(down)
	if !okUp || !okDown || upPtrs == nil || downPtrs == nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: pointer table not owned by adapter")
	}
	if k <= 0 || inter <= 0 || hidden <= 0 {
		return false, fmt.Errorf("cuda_expert_ptr_hal: invalid relu2 mlp k=%d inter=%d hidden=%d", k, inter, hidden)
	}
	if len(ids) < k || len(x) < hidden || len(y) < k*hidden {
		return false, fmt.Errorf("cuda_expert_ptr_hal: relu2 mlp ids %d x %d y %d too small for k=%d hidden=%d", len(ids), len(x), len(y), k, hidden)
	}
	idBits := make([]float32, k)
	for s := 0; s < k; s++ {
		eid := int(ids[s])
		if eid < 0 || eid >= len(up.Entries) || eid >= len(down.Entries) {
			return false, fmt.Errorf("cuda_expert_ptr_hal: expert id %d out of range [0, %d)", eid, min(len(up.Entries), len(down.Entries)))
		}
		idBits[s] = math.Float32frombits(uint32(ids[s]))
	}
	upStack := expertPtrStack(up, inter, hidden, upDtype)
	downStack := expertPtrStack(down, hidden, inter, downDtype)

	var stale []Tensor
	defer func() { a.freeScratch(stale) }()
	a.scratchMu.Lock()
	defer a.scratchMu.Unlock()
	write := func(slot int, data []float32) (Ink2Ref, error) {
		t, err := a.scratchSlot(slot, len(data), &stale)
		if err != nil {
			return Ink2Ref{}, err
		}
		ref := Ink2At(t, 0)
		return ref, a.ink2.Ink2Write(ref, data)
	}
	dIDs, err := write(cudaExpertScratchIDs, idBits)
	if err != nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: stage ids: %w", err)
	}
	dx, err := write(cudaExpertScratchX, x[:hidden])
	if err != nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: stage x: %w", err)
	}
	mt, err := a.scratchSlot(cudaExpertScratchMid, k*inter, &stale)
	if err != nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: alloc up: %w", err)
	}
	yt, err := a.scratchSlot(cudaExpertScratchY, k*hidden, &stale)
	if err != nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: alloc y: %w", err)
	}
	dMid, dy := Ink2At(mt, 0), Ink2At(yt, 0)
	handled, err := a.dev.Ink2ExpertMatVecPtrs(upStack, upPtrs, inter, dIDs, dx, 0, dMid, k, Ink2Ref{}, nil)
	if err != nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: up matvec ptrs: %w", err)
	}
	if !handled {
		return false, fmt.Errorf("cuda_expert_ptr_hal: Ink2ExpertMatVecPtrs unsupported for dtype %v", upDtype)
	}
	if err := relu.Ink2ReLU2(dMid, k*inter); err != nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: relu2: %w", err)
	}
	handled, err = a.dev.Ink2ExpertMatVecPtrs(downStack, downPtrs, hidden, dIDs, dMid, inter, dy, k, Ink2Ref{}, nil)
	if err != nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: down matvec ptrs: %w", err)
	}
	if !handled {
		return false, fmt.Errorf("cuda_expert_ptr_hal: Ink2ExpertMatVecPtrs unsupported for dtype %v", downDtype)
	}
	if err := a.dev.Ink2StreamSync(); err != nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: stream sync: %w", err)
	}
	out, err := a.ink2.Ink2Read(dy, k*hidden)
	if err != nil {
		return false, fmt.Errorf("cuda_expert_ptr_hal: read y: %w", err)
	}
	copy(y, out[:k*hidden])
	return true, nil
}

func (a *CUDAExpertPtrHALAdapter) lookupTable(tbl *ExpertPtrHALTable) (unsafe.Pointer, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	p, ok := a.tables[tbl]
	return p, ok
}

func (a *CUDAExpertPtrHALAdapter) resolveAddrPtr(addr ExpertSlotAddr) (unsafe.Pointer, error) {
	if addr.OffsetBytes < 0 {
		return nil, fmt.Errorf("negative offset %d", addr.OffsetBytes)
	}
	if addr.Backing.buf != nil {
		if base := a.dev.Ink2TensorBasePtr(addr.Backing); base != nil {
			return unsafe.Add(base, addr.OffsetBytes), nil
		}
		if hb, ok := addr.Backing.buf.(HostBuffer); ok {
			if f := hb.F32(); len(f) > 0 {
				if addr.OffsetBytes%4 != 0 {
					return nil, fmt.Errorf("unaligned f32 offset %d", addr.OffsetBytes)
				}
				elem := addr.OffsetBytes / 4
				if elem >= len(f) {
					return nil, fmt.Errorf("f32 offset %d out of bounds (len=%d)", elem, len(f))
				}
				return unsafe.Pointer(&f[elem]), nil
			}
			if i8 := hb.I8(); len(i8) > 0 {
				if addr.OffsetBytes >= len(i8) {
					return nil, fmt.Errorf("i8 offset %d out of bounds (len=%d)", addr.OffsetBytes, len(i8))
				}
				return unsafe.Pointer(&i8[addr.OffsetBytes]), nil
			}
		}
	}
	return nil, fmt.Errorf("unresolvable expert address (missing backing buffer)")
}
