package compute

import (
	"fmt"
	"math"
	"testing"
	"unsafe"
)

type fakeCUDAPtrTable struct {
	ptrs []unsafe.Pointer
}

type fakeInkling2ExpertPtrDev struct {
	tables      map[unsafe.Pointer]*fakeCUDAPtrTable
	tensorBases map[any]unsafe.Pointer
	copyCalls   int
	syncCalls   int
	freedCount  int
	forceFalse  bool
	allocErr    error
	writeErr    error
	copyErr     error
	syncErr     error
	matvecErr   error
}

func newFakeInkling2ExpertPtrDev() *fakeInkling2ExpertPtrDev {
	return &fakeInkling2ExpertPtrDev{
		tables:      make(map[unsafe.Pointer]*fakeCUDAPtrTable),
		tensorBases: make(map[any]unsafe.Pointer),
	}
}

func (f *fakeInkling2ExpertPtrDev) registerTensorBase(t Tensor, base unsafe.Pointer) {
	f.tensorBases[t.buf] = base
}

func (f *fakeInkling2ExpertPtrDev) Ink2PtrTableAlloc(nExperts int) (unsafe.Pointer, error) {
	if f.allocErr != nil {
		return nil, f.allocErr
	}
	tbl := &fakeCUDAPtrTable{ptrs: make([]unsafe.Pointer, nExperts)}
	p := unsafe.Pointer(tbl)
	f.tables[p] = tbl
	return p, nil
}

func (f *fakeInkling2ExpertPtrDev) Ink2PtrTableFree(devPtrs unsafe.Pointer) {
	if _, ok := f.tables[devPtrs]; ok {
		delete(f.tables, devPtrs)
		f.freedCount++
	}
}

func (f *fakeInkling2ExpertPtrDev) Ink2PtrTableWrite(devPtrs unsafe.Pointer, hostPtrs []unsafe.Pointer) error {
	if f.writeErr != nil {
		return f.writeErr
	}
	tbl, ok := f.tables[devPtrs]
	if !ok {
		return fmt.Errorf("unknown devPtrs")
	}
	if len(hostPtrs) != len(tbl.ptrs) {
		return fmt.Errorf("len mismatch: %d vs %d", len(hostPtrs), len(tbl.ptrs))
	}
	copy(tbl.ptrs, hostPtrs)
	return nil
}

func (f *fakeInkling2ExpertPtrDev) Ink2CopyExpertAsync(dstDevPtr, srcHostPtr unsafe.Pointer, nbytes int) error {
	if f.copyErr != nil {
		return f.copyErr
	}
	f.copyCalls++
	dst := unsafe.Slice((*byte)(dstDevPtr), nbytes)
	src := unsafe.Slice((*byte)(srcHostPtr), nbytes)
	copy(dst, src)
	return nil
}

func (f *fakeInkling2ExpertPtrDev) Ink2StreamSync() error {
	if f.syncErr != nil {
		return f.syncErr
	}
	f.syncCalls++
	return nil
}

func (f *fakeInkling2ExpertPtrDev) Ink2TensorBasePtr(t Tensor) unsafe.Pointer {
	return f.tensorBases[t.buf]
}

func (f *fakeInkling2ExpertPtrDev) Ink2ExpertMatVecPtrs(
	stack Tensor,
	devPtrs unsafe.Pointer,
	expertRows int,
	ids, x Ink2Ref,
	xStride int,
	y Ink2Ref,
	k int,
	scale Ink2Ref,
	situ *Ink2Situ,
) (bool, error) {
	if f.matvecErr != nil {
		return false, f.matvecErr
	}
	if f.forceFalse {
		return false, nil
	}
	tbl, ok := f.tables[devPtrs]
	if !ok {
		return false, fmt.Errorf("unknown devPtrs")
	}
	if len(stack.Shape) != 2 {
		return false, fmt.Errorf("stack must be 2D")
	}
	inCols := stack.Shape[1]

	idsHB := ids.T.buf.(HostBuffer).F32()[ids.Off:]
	xHB := x.T.buf.(HostBuffer).F32()[x.Off:]
	yHB := y.T.buf.(HostBuffer).F32()[y.Off:]
	var scaleHB []float32
	if scale.T.buf != nil {
		scaleHB = scale.T.buf.(HostBuffer).F32()[scale.Off:]
	}

	for s := 0; s < k; s++ {
		eid := int(int32(math.Float32bits(idsHB[s])))
		wPtr := tbl.ptrs[eid]
		w := unsafe.Slice((*float32)(wPtr), expertRows*inCols)

		xOff := s * xStride
		var xVec []float32
		if situ != nil {
			xVec = make([]float32, inCols)
			for j := 0; j < situ.Width; j++ {
				g := float64(xHB[xOff+j])
				u := float64(xHB[xOff+situ.Width+j])
				a := situ.Beta * math.Tanh(g/situ.Beta) * (1.0 / (1.0 + math.Exp(-g)))
				if situ.LinearBeta > 0 {
					u = situ.LinearBeta * math.Tanh(u/situ.LinearBeta)
				}
				xVec[j] = float32(a * u)
			}
		} else {
			xVec = xHB[xOff : xOff+inCols]
		}

		sc := float32(1.0)
		if len(scaleHB) > 0 {
			sc = scaleHB[eid]
		}
		for r := 0; r < expertRows; r++ {
			var acc float32
			row := w[r*inCols : (r+1)*inCols]
			for c := 0; c < inCols; c++ {
				acc += row[c] * xVec[c]
			}
			yHB[s*expertRows+r] = acc * sc
		}
	}
	return true, nil
}

// fakeCUDAInk2Full embeds fakeInkling2ExpertPtrDev and adds Ink2Alloc/Write/Read
// to exercise the Inkling2Device staging path in CUDAExpertPtrHALAdapter.
type fakeCUDAInk2Full struct {
	*fakeInkling2ExpertPtrDev
	Inkling2Device
	allocCalls int
	freeCalls  int
}

func (f *fakeCUDAInk2Full) Ink2Alloc(n int) (Tensor, error) {
	f.allocCalls++
	return NewF32(&cpuBackend{}, []int{n}, make([]float32, n)), nil
}

func (f *fakeCUDAInk2Full) Ink2Write(dst Ink2Ref, src []float32) error {
	hb := dst.T.buf.(HostBuffer).F32()
	copy(hb[dst.Off:], src)
	return nil
}

func (f *fakeCUDAInk2Full) Ink2Read(src Ink2Ref, n int) ([]float32, error) {
	hb := src.T.buf.(HostBuffer).F32()
	out := make([]float32, n)
	copy(out, hb[src.Off:src.Off+n])
	return out, nil
}

func (f *fakeCUDAInk2Full) Free(Tensor) {
	f.freeCalls++
}

func TestCUDAExpertPtrHALCaps(t *testing.T) {
	adapter := NewCUDAExpertPtrHALAdapter(newFakeInkling2ExpertPtrDev())
	caps := adapter.ExpertPtrCaps()
	if caps.Backend != ExpertPtrBackendCUDA {
		t.Fatalf("Backend=%q, want %q", caps.Backend, ExpertPtrBackendCUDA)
	}
	if !caps.Supported || caps.AddressingMode != ExpertAddrDevicePtr || !caps.AsyncBulkDMA || !caps.MappedHostFallback || !caps.GraphReplaySafe {
		t.Fatalf("unexpected CUDA caps: %+v", caps)
	}
}

func TestCUDAExpertPtrHALAllocWriteFreeAndCopy(t *testing.T) {
	fake := newFakeInkling2ExpertPtrDev()
	adapter := NewCUDAExpertPtrHALAdapter(fake)
	be := &cpuBackend{}

	const (
		nExperts   = 4
		expertRows = 3
		inCols     = 4
		k          = 2
	)
	expertElems := expertRows * inCols
	expertBytes := expertElems * 4

	hostWeights := make([]float32, nExperts*expertElems)
	for i := range hostWeights {
		hostWeights[i] = float32((i%13)-6) * 0.25
	}
	hostTensor := NewF32(be, []int{nExperts * expertRows, inCols}, hostWeights)

	// Device-resident buffer for 2 experts, registered with Ink2TensorBasePtr.
	vramWeights := make([]float32, 2*expertElems)
	vramTensor := NewF32(be, []int{2 * expertRows, inCols}, vramWeights)
	fake.registerTensorBase(vramTensor, unsafe.Pointer(&vramWeights[0]))

	tbl, err := adapter.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatalf("AllocPtrTable: %v", err)
	}
	if tbl.Backend != ExpertPtrBackendCUDA || tbl.AddressingMode != ExpertAddrDevicePtr || len(tbl.Entries) != nExperts {
		t.Fatalf("unexpected table metadata: %+v", tbl)
	}

	entries := make([]ExpertSlotAddr, nExperts)
	for e := 0; e < nExperts; e++ {
		// Mapped-host fallback entries (no registered device base ptr).
		entries[e] = ExpertSlotAddr{
			Backing:     hostTensor,
			OffsetBytes: e * expertBytes,
			Resident:    false,
		}
	}

	// Copy expert 1 into VRAM slot 0 and expert 3 into VRAM slot 1.
	dst0 := ExpertSlotAddr{Backing: vramTensor, OffsetBytes: 0, Resident: true}
	dst1 := ExpertSlotAddr{Backing: vramTensor, OffsetBytes: expertBytes, Resident: true}
	if err := adapter.CopyExpertSlotAsync(dst0, entries[1], expertBytes); err != nil {
		t.Fatalf("CopyExpertSlotAsync(0): %v", err)
	}
	if err := adapter.CopyExpertSlotAsync(dst1, entries[3], expertBytes); err != nil {
		t.Fatalf("CopyExpertSlotAsync(1): %v", err)
	}
	if err := adapter.SyncExpertStream(); err != nil {
		t.Fatalf("SyncExpertStream: %v", err)
	}
	if fake.copyCalls != 2 || fake.syncCalls != 1 {
		t.Fatalf("copyCalls=%d syncCalls=%d, want 2 and 1", fake.copyCalls, fake.syncCalls)
	}
	entries[1] = dst0
	entries[3] = dst1

	if err := adapter.WritePtrTable(tbl, entries); err != nil {
		t.Fatalf("WritePtrTable: %v", err)
	}

	// Compare ExpertMatVecIndirect against CPUExpertPtrOracle.
	ids := []int32{3, 0} // mix of VRAM-resident (3) and mapped-host (0)
	scale := []float32{0.5, 1.0, 1.5, 2.0}
	x := make([]float32, k*inCols)
	for i := range x {
		x[i] = float32(i+1) * 0.5
	}
	gotY := make([]float32, k*expertRows)
	if err := adapter.ExpertMatVecIndirect(tbl, expertRows, inCols, F32, ids, x, inCols, gotY, k, scale, nil); err != nil {
		t.Fatalf("ExpertMatVecIndirect: %v", err)
	}

	oracle := NewCPUExpertPtrOracle()
	oracleTbl, err := oracle.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatalf("oracle AllocPtrTable: %v", err)
	}
	defer oracle.FreePtrTable(oracleTbl)
	if err := oracle.WritePtrTable(oracleTbl, entries); err != nil {
		t.Fatalf("oracle WritePtrTable: %v", err)
	}
	wantY := make([]float32, k*expertRows)
	if err := oracle.ExpertMatVecIndirect(oracleTbl, expertRows, inCols, F32, ids, x, inCols, wantY, k, scale, nil); err != nil {
		t.Fatalf("oracle ExpertMatVecIndirect: %v", err)
	}

	for i := range wantY {
		if math.Abs(float64(gotY[i]-wantY[i])) > 1e-5 {
			t.Fatalf("y[%d] = %v, want %v", i, gotY[i], wantY[i])
		}
	}

	adapter.FreePtrTable(tbl)
	if !tbl.Freed || fake.freedCount != 1 {
		t.Fatalf("FreePtrTable did not release table: freed=%v freedCount=%d", tbl.Freed, fake.freedCount)
	}
	// Idempotent free.
	adapter.FreePtrTable(tbl)
	if fake.freedCount != 1 {
		t.Fatalf("expected idempotent FreePtrTable, got freedCount=%d", fake.freedCount)
	}
}

func TestCUDAExpertPtrHALInk2StagingAndSitu(t *testing.T) {
	fake := &fakeCUDAInk2Full{fakeInkling2ExpertPtrDev: newFakeInkling2ExpertPtrDev()}
	adapter := NewCUDAExpertPtrHALAdapter(fake)
	be := &cpuBackend{}

	const (
		nExperts   = 3
		expertRows = 2
		inCols     = 4
		k          = 2
	)
	expertBytes := expertRows * inCols * 4
	weights := make([]float32, nExperts*expertRows*inCols)
	for i := range weights {
		weights[i] = float32((i%7)-3) * 0.25
	}
	wTensor := NewF32(be, []int{nExperts * expertRows, inCols}, weights)
	fake.registerTensorBase(wTensor, unsafe.Pointer(&weights[0]))

	tbl, err := adapter.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatalf("AllocPtrTable: %v", err)
	}
	defer adapter.FreePtrTable(tbl)

	entries := make([]ExpertSlotAddr, nExperts)
	for e := 0; e < nExperts; e++ {
		entries[e] = ExpertSlotAddr{Backing: wTensor, OffsetBytes: e * expertBytes, Resident: true}
	}
	if err := adapter.WritePtrTable(tbl, entries); err != nil {
		t.Fatalf("WritePtrTable: %v", err)
	}

	situ := &Ink2Situ{Width: inCols, Beta: 1.5, LinearBeta: 6.0}
	xStride := 2 * inCols
	x := make([]float32, k*xStride)
	for i := range x {
		x[i] = float32((i%9)-4) * 0.2
	}
	ids := []int32{2, 1}
	gotY := make([]float32, k*expertRows)
	if err := adapter.ExpertMatVecIndirect(tbl, expertRows, inCols, F32, ids, x, xStride, gotY, k, nil, situ); err != nil {
		t.Fatalf("ExpertMatVecIndirect(situ): %v", err)
	}
	if fake.allocCalls != 3 || fake.freeCalls != 3 {
		t.Fatalf("expected 3 allocs and 3 frees via Inkling2Device staging, got alloc=%d free=%d", fake.allocCalls, fake.freeCalls)
	}

	oracle := NewCPUExpertPtrOracle()
	oracleTbl, _ := oracle.AllocPtrTable(nExperts)
	defer oracle.FreePtrTable(oracleTbl)
	_ = oracle.WritePtrTable(oracleTbl, entries)
	wantY := make([]float32, k*expertRows)
	if err := oracle.ExpertMatVecIndirect(oracleTbl, expertRows, inCols, F32, ids, x, xStride, wantY, k, nil, situ); err != nil {
		t.Fatalf("oracle ExpertMatVecIndirect(situ): %v", err)
	}
	for i := range wantY {
		if math.Abs(float64(gotY[i]-wantY[i])) > 1e-5 {
			t.Fatalf("situ y[%d] = %v, want %v", i, gotY[i], wantY[i])
		}
	}
}

func TestCUDAExpertPtrHALValidationErrors(t *testing.T) {
	var nilAdapter *CUDAExpertPtrHALAdapter
	if _, err := nilAdapter.AllocPtrTable(2); err == nil {
		t.Fatal("expected error for nil adapter")
	}

	fake := newFakeInkling2ExpertPtrDev()
	adapter := NewCUDAExpertPtrHALAdapter(fake)

	if _, err := adapter.AllocPtrTable(0); err == nil {
		t.Fatal("expected error for nExperts=0")
	}
	if err := adapter.WritePtrTable(nil, nil); err == nil {
		t.Fatal("expected error for nil table")
	}
	if err := adapter.CopyExpertSlotAsync(ExpertSlotAddr{}, ExpertSlotAddr{}, 0); err == nil {
		t.Fatal("expected error for nbytes=0")
	}

	tbl, err := adapter.AllocPtrTable(2)
	if err != nil {
		t.Fatalf("AllocPtrTable: %v", err)
	}
	if err := adapter.WritePtrTable(tbl, make([]ExpertSlotAddr, 1)); err == nil {
		t.Fatal("expected error for entry count mismatch")
	}

	// Valid empty-ish matvec with k=0 succeeds.
	if err := adapter.ExpertMatVecIndirect(tbl, 2, 2, F32, nil, nil, 0, nil, 0, nil, nil); err != nil {
		t.Fatalf("k=0 should succeed, got %v", err)
	}

	// Out-of-range expert ID fails.
	if err := adapter.ExpertMatVecIndirect(tbl, 2, 2, F32, []int32{5}, make([]float32, 2), 2, make([]float32, 2), 1, nil, nil); err == nil {
		t.Fatal("expected error for out-of-range expert id")
	}

	// Unsupported dtype (handled=false) returns error.
	fake.forceFalse = true
	if err := adapter.ExpertMatVecIndirect(tbl, 2, 2, F32, []int32{0}, make([]float32, 2), 2, make([]float32, 2), 1, nil, nil); err == nil {
		t.Fatal("expected error when Ink2ExpertMatVecPtrs returns false")
	}
	fake.forceFalse = false

	// Freed table rejects WritePtrTable and ExpertMatVecIndirect.
	adapter.FreePtrTable(tbl)
	if err := adapter.WritePtrTable(tbl, make([]ExpertSlotAddr, 2)); err == nil {
		t.Fatal("expected error for freed table write")
	}
	if err := adapter.ExpertMatVecIndirect(tbl, 2, 2, F32, []int32{0}, make([]float32, 2), 2, make([]float32, 2), 1, nil, nil); err == nil {
		t.Fatal("expected error for freed table matvec")
	}
}
