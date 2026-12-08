package compute

import (
	"math"
	"testing"
	"unsafe"
)

type fakeCUDAInk2ReLU2 struct {
	*fakeCUDAInk2Full
	reads, writes, relus int
}

func (f *fakeCUDAInk2ReLU2) Ink2Write(dst Ink2Ref, src []float32) error {
	f.writes++
	return f.fakeCUDAInk2Full.Ink2Write(dst, src)
}

func (f *fakeCUDAInk2ReLU2) Ink2Read(src Ink2Ref, n int) ([]float32, error) {
	f.reads++
	return f.fakeCUDAInk2Full.Ink2Read(src, n)
}

func (f *fakeCUDAInk2ReLU2) Ink2ReLU2(x Ink2Ref, n int) error {
	f.relus++
	hb := x.T.buf.(HostBuffer).F32()[x.Off : x.Off+n]
	for i, v := range hb {
		if v <= 0 {
			hb[i] = 0
		} else {
			hb[i] = v * v
		}
	}
	return nil
}

func relu2TestTable(t *testing.T, fake *fakeCUDAInk2ReLU2, a *CUDAExpertPtrHALAdapter, o *CPUExpertPtrOracle, nExperts, rows, cols int, seed int) (*ExpertPtrHALTable, *ExpertPtrHALTable) {
	t.Helper()
	w := make([]float32, nExperts*rows*cols)
	for i := range w {
		w[i] = float32((i*seed)%13-6) * 0.0625
	}
	wt := NewF32(&cpuBackend{}, []int{nExperts * rows, cols}, w)
	fake.registerTensorBase(wt, unsafe.Pointer(&w[0]))
	entries := make([]ExpertSlotAddr, nExperts)
	for e := range entries {
		entries[e] = ExpertSlotAddr{Backing: wt, OffsetBytes: e * rows * cols * 4, Resident: true}
	}
	tbl, err := a.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.WritePtrTable(tbl, entries); err != nil {
		t.Fatal(err)
	}
	otbl, err := o.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatal(err)
	}
	if err := o.WritePtrTable(otbl, entries); err != nil {
		t.Fatal(err)
	}
	return tbl, otbl
}

// fak-test:runtime fast est=10ms
func TestCUDAExpertPtrHALReLU2MLPOneReadback(t *testing.T) {
	fake := &fakeCUDAInk2ReLU2{fakeCUDAInk2Full: &fakeCUDAInk2Full{fakeInkling2ExpertPtrDev: newFakeInkling2ExpertPtrDev()}}
	adapter := NewCUDAExpertPtrHALAdapter(fake)
	oracle := NewCPUExpertPtrOracle()
	const nExperts, hidden, inter = 5, 8, 6
	up, oup := relu2TestTable(t, fake, adapter, oracle, nExperts, inter, hidden, 7)
	down, odown := relu2TestTable(t, fake, adapter, oracle, nExperts, hidden, inter, 5)
	defer adapter.FreePtrTable(up)
	defer adapter.FreePtrTable(down)

	ids := []int32{4, 1, 3}
	k := len(ids)
	x := make([]float32, hidden)
	for i := range x {
		x[i] = float32(i%5-2) * 0.4
	}
	y := make([]float32, k*hidden)
	if handled, err := adapter.ExpertReLU2MLPIndirect(up, down, F32, F32, inter, hidden, ids, x, y, k); err != nil || handled || adapter.CanReLU2MLP() {
		t.Fatalf("without persistent scratch: handled=%v err=%v can=%v, want unhandled", handled, err, adapter.CanReLU2MLP())
	}
	adapter.UsePersistentScratch()
	if !adapter.CanReLU2MLP() || NewCUDAExpertPtrHALAdapter(newFakeInkling2ExpertPtrDev()).CanReLU2MLP() {
		t.Fatal("CanReLU2MLP must need persistent scratch and a ReLU² device")
	}

	mid := make([]float32, k*inter)
	if err := oracle.ExpertMatVecIndirect(oup, inter, hidden, F32, ids, x, ExpertXShared, mid, k, nil, nil); err != nil {
		t.Fatal(err)
	}
	for i, v := range mid {
		if v <= 0 {
			mid[i] = 0
		} else {
			mid[i] = v * v
		}
	}
	want := make([]float32, k*hidden)
	if err := oracle.ExpertMatVecIndirect(odown, hidden, inter, F32, ids, mid, inter, want, k, nil, nil); err != nil {
		t.Fatal(err)
	}

	for iter := 0; iter < 8; iter++ {
		reads, writes, syncs := fake.reads, fake.writes, fake.syncCalls
		clear(y)
		handled, err := adapter.ExpertReLU2MLPIndirect(up, down, F32, F32, inter, hidden, ids, x, y, k)
		if err != nil || !handled {
			t.Fatalf("iter %d: handled=%v err=%v", iter, handled, err)
		}
		if fake.reads-reads != 1 || fake.writes-writes != 2 || fake.syncCalls-syncs != 1 {
			t.Fatalf("iter %d: %d reads, %d writes, %d syncs; want 1, 2, 1", iter, fake.reads-reads, fake.writes-writes, fake.syncCalls-syncs)
		}
		for i := range want {
			if math.Abs(float64(y[i]-want[i])) > 1e-5 {
				t.Fatalf("iter %d y[%d]=%v, oracle %v", iter, i, y[i], want[i])
			}
		}
	}
	if fake.relus != 8 || adapter.ScratchAllocs() != 4 || fake.allocCalls != 4 || fake.freeCalls != 0 {
		t.Fatalf("8 calls: %d relu2, %d scratch allocs, %d device allocs, %d frees; want 8, 4, 4, 0", fake.relus, adapter.ScratchAllocs(), fake.allocCalls, fake.freeCalls)
	}
	if _, err := adapter.ExpertReLU2MLPIndirect(up, down, F32, F32, inter, hidden, []int32{int32(nExperts)}, x, y, 1); err == nil {
		t.Fatal("out-of-range expert id accepted")
	}
	adapter.Close()
}
