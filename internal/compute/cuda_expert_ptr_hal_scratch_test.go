package compute

import (
	"math"
	"testing"
	"unsafe"
)

// fak-test:runtime fast est=10ms
func TestCUDAExpertPtrHALPersistentScratchAndSharedX(t *testing.T) {
	fake := &fakeCUDAInk2Full{fakeInkling2ExpertPtrDev: newFakeInkling2ExpertPtrDev()}
	adapter := NewCUDAExpertPtrHALAdapter(fake)
	adapter.UsePersistentScratch()
	be := &cpuBackend{}

	const nExperts, expertRows, inCols = 4, 3, 8
	expertBytes := expertRows * inCols * 4
	weights := make([]float32, nExperts*expertRows*inCols)
	for i := range weights {
		weights[i] = float32((i%11)-5) * 0.125
	}
	wTensor := NewF32(be, []int{nExperts * expertRows, inCols}, weights)
	fake.registerTensorBase(wTensor, unsafe.Pointer(&weights[0]))
	tbl, err := adapter.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.FreePtrTable(tbl)
	entries := make([]ExpertSlotAddr, nExperts)
	for e := range entries {
		entries[e] = ExpertSlotAddr{Backing: wTensor, OffsetBytes: e * expertBytes, Resident: true}
	}
	if err := adapter.WritePtrTable(tbl, entries); err != nil {
		t.Fatal(err)
	}
	oracle := NewCPUExpertPtrOracle()
	otbl, _ := oracle.AllocPtrTable(nExperts)
	defer oracle.FreePtrTable(otbl)
	_ = oracle.WritePtrTable(otbl, entries)

	x := make([]float32, inCols)
	for i := range x {
		x[i] = float32(i%7-3) * 0.3
	}
	run := func(ids []int32) {
		t.Helper()
		k := len(ids)
		replicated := make([]float32, k*inCols)
		for s := 0; s < k; s++ {
			copy(replicated[s*inCols:], x)
		}
		want := make([]float32, k*expertRows)
		if err := oracle.ExpertMatVecIndirect(otbl, expertRows, inCols, F32, ids, replicated, inCols, want, k, nil, nil); err != nil {
			t.Fatal(err)
		}
		shared := make([]float32, k*expertRows)
		if err := oracle.ExpertMatVecIndirect(otbl, expertRows, inCols, F32, ids, x, ExpertXShared, shared, k, nil, nil); err != nil {
			t.Fatal(err)
		}
		got := make([]float32, k*expertRows)
		if err := adapter.ExpertMatVecIndirect(tbl, expertRows, inCols, F32, ids, x, ExpertXShared, got, k, nil, nil); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if shared[i] != want[i] || math.Abs(float64(got[i]-want[i])) > 1e-6 {
				t.Fatalf("ids %v y[%d]: device %v, oracle shared %v, oracle replicated %v", ids, i, got[i], shared[i], want[i])
			}
		}
	}
	for i := 0; i < 16; i++ {
		run([]int32{int32(i % nExperts), int32((i + 1) % nExperts)})
	}
	if fake.allocCalls != 3 || fake.freeCalls != 0 || adapter.ScratchAllocs() != 3 {
		t.Fatalf("16 GEMVs: %d device allocs, %d frees, %d scratch allocs; want 3, 0, 3", fake.allocCalls, fake.freeCalls, adapter.ScratchAllocs())
	}
	run([]int32{0, 1, 2, 3})
	if fake.allocCalls != 5 || fake.freeCalls != 2 {
		t.Fatalf("growing k: %d allocs, %d frees; want ids and y regrown once", fake.allocCalls, fake.freeCalls)
	}
	for i := 0; i < 8; i++ {
		run([]int32{3, 2})
	}
	if fake.allocCalls != 5 {
		t.Fatalf("shrinking k reallocated: %d allocs", fake.allocCalls)
	}
	adapter.Close()
	if fake.freeCalls != 5 {
		t.Fatalf("Close freed %d of 5 scratch buffers", fake.freeCalls-2)
	}
}
