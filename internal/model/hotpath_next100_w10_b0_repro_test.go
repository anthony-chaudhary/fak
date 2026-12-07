package model

import (
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestHotPathNext100Bug91_Inkling2TopKBounds(t *testing.T) {
	got := inkling2TopK([]float32{1.0, 2.0}, 3)
	want := []int{1, 0}
	if !slices.Equal(got, want) {
		t.Fatalf("inkling2TopK([1 2], 3) = %v, want %v", got, want)
	}

	gotTies := inkling2TopK([]float32{3.0, 3.0, 1.0}, 5)
	wantTies := []int{0, 1, 2}
	if !slices.Equal(gotTies, wantTies) {
		t.Fatalf("inkling2TopK([3 3 1], 5) = %v, want %v", gotTies, wantTies)
	}

	if gotEmpty := inkling2TopK(nil, 2); len(gotEmpty) != 0 {
		t.Fatalf("inkling2TopK(nil, 2) = %v, want empty", gotEmpty)
	}
	if gotZero := inkling2TopK([]float32{1.0, 2.0}, 0); len(gotZero) != 0 {
		t.Fatalf("inkling2TopK([1 2], 0) = %v, want empty", gotZero)
	}
	if gotNeg := inkling2TopK([]float32{1.0, 2.0}, -1); len(gotNeg) != 0 {
		t.Fatalf("inkling2TopK([1 2], -1) = %v, want empty", gotNeg)
	}
}

func TestHotPathNext100Bug92_Dequantize1DFP4Bounds(t *testing.T) {
	src := make([]float32, 32)
	for i := range src {
		src[i] = float32((i%7)-3) * 0.5
	}
	codes, scales := Quantize1DFP4(src, 16)

	if got := Dequantize1DFP4(codes[:4], scales, 16, 16); got != nil {
		t.Fatalf("Dequantize1DFP4 with short codes returned len=%d, want nil", len(got))
	}
	if got := Dequantize1DFP4(codes, scales[:1], 32, 16); got != nil {
		t.Fatalf("Dequantize1DFP4 with short scales returned len=%d, want nil", len(got))
	}
	if got := Dequantize1DFP4(nil, nil, 1, 16); got != nil {
		t.Fatalf("Dequantize1DFP4 with nil inputs returned len=%d, want nil", len(got))
	}
	if got := Dequantize1DFP4(codes[:8], scales, 17, 16); got != nil {
		t.Fatalf("Dequantize1DFP4(n=17, codes=8) returned len=%d, want nil", len(got))
	}

	const n17 = 17
	got17 := Dequantize1DFP4(codes[:9], scales, n17, 16)
	if len(got17) != n17 {
		t.Fatalf("Dequantize1DFP4(n=17, codes=9) len=%d, want %d", len(got17), n17)
	}
	const n32 = 32
	got32 := Dequantize1DFP4(codes, scales, n32, 16)
	if len(got32) != n32 {
		t.Fatalf("Dequantize1DFP4(n=32) len=%d, want %d", len(got32), n32)
	}
	for i := range src {
		if math.Abs(float64(got32[i]-src[i])) > 0.35 {
			t.Fatalf("idx %d: got %g, want ~%g", i, got32[i], src[i])
		}
	}
}

type reproBug93FaultHAL struct {
	inner             *compute.CPUExpertPtrOracle
	copyCalls         int
	failCopyOnCall    int
	failSync          bool
	failWritePtrTable bool
}

func (h *reproBug93FaultHAL) ExpertPtrCaps() compute.ExpertPtrCaps {
	return h.inner.ExpertPtrCaps()
}

func (h *reproBug93FaultHAL) AllocPtrTable(nExperts int) (*compute.ExpertPtrHALTable, error) {
	return h.inner.AllocPtrTable(nExperts)
}

func (h *reproBug93FaultHAL) FreePtrTable(tbl *compute.ExpertPtrHALTable) {
	h.inner.FreePtrTable(tbl)
}

func (h *reproBug93FaultHAL) WritePtrTable(tbl *compute.ExpertPtrHALTable, entries []compute.ExpertSlotAddr) error {
	if h.failWritePtrTable {
		return errors.New("injected WritePtrTable failure")
	}
	return h.inner.WritePtrTable(tbl, entries)
}

func (h *reproBug93FaultHAL) CopyExpertSlotAsync(dst, src compute.ExpertSlotAddr, nbytes int) error {
	h.copyCalls++
	if h.failCopyOnCall > 0 && h.copyCalls == h.failCopyOnCall {
		return errors.New("injected CopyExpertSlotAsync failure")
	}
	return h.inner.CopyExpertSlotAsync(dst, src, nbytes)
}

func (h *reproBug93FaultHAL) SyncExpertStream() error {
	if h.failSync {
		return errors.New("injected SyncExpertStream failure")
	}
	return h.inner.SyncExpertStream()
}

func (h *reproBug93FaultHAL) ExpertMatVecIndirect(
	tbl *compute.ExpertPtrHALTable,
	expertRows, inCols int,
	dtype compute.Dtype,
	ids []int32,
	x []float32,
	xStride int,
	y []float32,
	k int,
	scale []float32,
	situ *compute.Ink2Situ,
) error {
	return h.inner.ExpertMatVecIndirect(tbl, expertRows, inCols, dtype, ids, x, xStride, y, k, scale, situ)
}

func newReproBug93Fixture(t *testing.T) (*MoEExpertBinder, *reproBug93FaultHAL, *compute.ExpertPtrHALTable, compute.Tensor) {
	t.Helper()
	const (
		nExperts   = 4
		expertRows = 4
		inCols     = 8
		k          = 2
	)
	expertBytes := int64(expertRows * inCols * 4)
	hal := &reproBug93FaultHAL{inner: compute.NewCPUExpertPtrOracle()}
	be := compute.Default()

	binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model: Config{
			ModelType:        "qwen3_moe",
			NumLayers:        1,
			NumExperts:       nExperts,
			NumExpertsPerTok: k,
		},
		HAL:            hal,
		TotalVRAMBytes: 2*expertBytes + 1024,
		DenseBytes:     512,
		ReserveBytes:   512,
		ExpertBytes:    expertBytes,
		AdmitThreshold: 1,
	})
	if err != nil {
		t.Fatalf("NewMoEExpertBinder: %v", err)
	}
	t.Cleanup(binder.Close)

	stackData := make([]float32, nExperts*expertRows*inCols)
	for e := 0; e < nExperts; e++ {
		base := e * expertRows * inCols
		for i := 0; i < expertRows*inCols; i++ {
			stackData[base+i] = float32(e+1)*0.5 + float32(i%5)*0.125
		}
	}
	mapped := compute.NewF32(be, []int{nExperts * expertRows, inCols}, stackData)
	vram := compute.NewF32(be, []int{2 * expertRows, inCols}, make([]float32, 2*expertRows*inCols))
	if err := binder.BindLayerTensors(0, mapped, vram); err != nil {
		t.Fatalf("BindLayerTensors: %v", err)
	}

	refTbl, err := hal.inner.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatalf("AllocPtrTable: %v", err)
	}
	t.Cleanup(func() { hal.inner.FreePtrTable(refTbl) })
	refEntries := make([]compute.ExpertSlotAddr, nExperts)
	for e := 0; e < nExperts; e++ {
		refEntries[e] = compute.ExpertSlotAddr{
			Addr:        uint64(0x10000 + e*int(expertBytes)),
			Backing:     mapped,
			OffsetBytes: e * int(expertBytes),
			Resident:    false,
		}
	}
	if err := hal.inner.WritePtrTable(refTbl, refEntries); err != nil {
		t.Fatalf("WritePtrTable: %v", err)
	}

	hal.copyCalls = 0
	return binder, hal, refTbl, mapped
}

func assertReproBug93Parity(t *testing.T, binder *MoEExpertBinder, oracle *compute.CPUExpertPtrOracle, refTbl *compute.ExpertPtrHALTable, ids []int32) {
	t.Helper()
	const (
		expertRows = 4
		inCols     = 8
		k          = 2
	)
	x := make([]float32, k*inCols)
	for i := range x {
		x[i] = float32((i%7)-3) * 0.25
	}
	gotY := make([]float32, k*expertRows)
	wantY := make([]float32, k*expertRows)
	if err := binder.ExpertMatVec(0, expertRows, inCols, compute.F32, ids, x, inCols, gotY, k, nil, nil); err != nil {
		t.Fatalf("ExpertMatVec(%v): %v", ids, err)
	}
	if err := oracle.ExpertMatVecIndirect(refTbl, expertRows, inCols, compute.F32, ids, x, inCols, wantY, k, nil, nil); err != nil {
		t.Fatalf("oracle ExpertMatVecIndirect(%v): %v", ids, err)
	}
	for i := range gotY {
		if math.Abs(float64(gotY[i]-wantY[i])) > 1e-6 {
			t.Fatalf("ids=%v y[%d] = %g, want %g", ids, i, gotY[i], wantY[i])
		}
	}
}

func TestHotPathNext100Bug93_MoEExpertBinderPrepareLockedCoherency(t *testing.T) {
	t.Run("pin_conflict_preserves_pool_and_entries", func(t *testing.T) {
		binder, hal, refTbl, _ := newReproBug93Fixture(t)
		lb := binder.layerBinding[0]

		pinnedSlots, err := binder.PinLayerExperts(0, []int32{1})
		if err != nil {
			t.Fatalf("PinLayerExperts: %v", err)
		}

		if _, err := binder.PrefetchNextLayer(0, []int32{2, 3}); !errors.Is(err, compute.ErrSlotPinnedInFlight) {
			t.Fatalf("PrefetchNextLayer while slot 1 pinned = %v, want ErrSlotPinnedInFlight", err)
		}
		if hal.copyCalls != 0 {
			t.Fatalf("copyCalls = %d after pin rejection, want 0", hal.copyCalls)
		}
		if rc, err := binder.LayerSlotPinRefCount(0, 0); err != nil || rc != 0 {
			t.Fatalf("slot 0 refcount = (%d, %v), want (0, nil)", rc, err)
		}
		if lb.pool.SlotOf(0) != 0 || lb.pool.SlotOf(1) != 1 || lb.pool.SlotOf(2) != -1 || lb.pool.SlotOf(3) != -1 {
			t.Fatalf("pool desynced after pin error: slots=(0:%d 1:%d 2:%d 3:%d)",
				lb.pool.SlotOf(0), lb.pool.SlotOf(1), lb.pool.SlotOf(2), lb.pool.SlotOf(3))
		}
		entries, err := binder.LayerEntries(0)
		if err != nil {
			t.Fatalf("LayerEntries: %v", err)
		}
		if !entries[0].Resident || !entries[1].Resident || entries[2].Resident || entries[3].Resident {
			t.Fatalf("entries mutated on pin error: [%v %v %v %v]",
				entries[0].Resident, entries[1].Resident, entries[2].Resident, entries[3].Resident)
		}

		if err := binder.UnpinLayerSlots(0, pinnedSlots); err != nil {
			t.Fatalf("UnpinLayerSlots: %v", err)
		}
		refills, err := binder.PrepareExpertPtrs(0, []int32{2, 3})
		if err != nil {
			t.Fatalf("PrepareExpertPtrs after unpin: %v", err)
		}
		if refills != 2 {
			t.Fatalf("refills after unpin = %d, want 2", refills)
		}
		entries, err = binder.LayerEntries(0)
		if err != nil {
			t.Fatalf("LayerEntries after retry: %v", err)
		}
		if entries[0].Resident || entries[1].Resident || !entries[2].Resident || !entries[3].Resident {
			t.Fatalf("entries after retry = [%v %v %v %v], want [false false true true]",
				entries[0].Resident, entries[1].Resident, entries[2].Resident, entries[3].Resident)
		}
		assertReproBug93Parity(t, binder, hal.inner, refTbl, []int32{2, 3})
	})

	t.Run("write_ptr_table_failure_preserves_coherency", func(t *testing.T) {
		binder, hal, refTbl, _ := newReproBug93Fixture(t)
		lb := binder.layerBinding[0]

		hal.failWritePtrTable = true
		if _, err := binder.PrepareExpertPtrs(0, []int32{2}); err == nil {
			t.Fatal("expected WritePtrTable error")
		}
		hal.failWritePtrTable = false

		if lb.pool.SlotOf(0) != 0 || lb.pool.SlotOf(1) != 1 || lb.pool.SlotOf(2) != -1 {
			t.Fatalf("pool desynced after WritePtrTable error: slots=(0:%d 1:%d 2:%d)",
				lb.pool.SlotOf(0), lb.pool.SlotOf(1), lb.pool.SlotOf(2))
		}
		entries, err := binder.LayerEntries(0)
		if err != nil {
			t.Fatalf("LayerEntries: %v", err)
		}
		if !entries[0].Resident || !entries[1].Resident || entries[2].Resident {
			t.Fatalf("entries mutated on WritePtrTable error: [%v %v %v]",
				entries[0].Resident, entries[1].Resident, entries[2].Resident)
		}

		assertReproBug93Parity(t, binder, hal.inner, refTbl, []int32{0, 1})

		refills, err := binder.PrepareExpertPtrs(0, []int32{2, 1})
		if err != nil {
			t.Fatalf("PrepareExpertPtrs retry: %v", err)
		}
		if refills != 1 {
			t.Fatalf("refills = %d, want 1", refills)
		}
		assertReproBug93Parity(t, binder, hal.inner, refTbl, []int32{2, 1})
	})

	t.Run("copy_failure_on_second_refill_preserves_coherency", func(t *testing.T) {
		binder, hal, refTbl, _ := newReproBug93Fixture(t)
		lb := binder.layerBinding[0]

		hal.failCopyOnCall = 2
		if _, err := binder.PrepareExpertPtrs(0, []int32{2, 3}); err == nil {
			t.Fatal("expected CopyExpertSlotAsync error on second refill")
		}
		hal.failCopyOnCall = 0

		if lb.pool.SlotOf(0) != 0 || lb.pool.SlotOf(1) != 1 || lb.pool.SlotOf(2) != -1 || lb.pool.SlotOf(3) != -1 {
			t.Fatalf("pool desynced after copy error: slots=(0:%d 1:%d 2:%d 3:%d)",
				lb.pool.SlotOf(0), lb.pool.SlotOf(1), lb.pool.SlotOf(2), lb.pool.SlotOf(3))
		}
		entries, err := binder.LayerEntries(0)
		if err != nil {
			t.Fatalf("LayerEntries: %v", err)
		}
		if !entries[0].Resident || !entries[1].Resident || entries[2].Resident || entries[3].Resident {
			t.Fatalf("entries mutated on copy error: [%v %v %v %v]",
				entries[0].Resident, entries[1].Resident, entries[2].Resident, entries[3].Resident)
		}

		assertReproBug93Parity(t, binder, hal.inner, refTbl, []int32{0, 1})

		refills, err := binder.PrepareExpertPtrs(0, []int32{2, 3})
		if err != nil {
			t.Fatalf("PrepareExpertPtrs retry: %v", err)
		}
		if refills != 2 {
			t.Fatalf("refills = %d, want 2", refills)
		}
		assertReproBug93Parity(t, binder, hal.inner, refTbl, []int32{2, 3})
	})

	t.Run("sync_stream_failure_preserves_coherency_and_unpins_prefetch", func(t *testing.T) {
		binder, hal, refTbl, _ := newReproBug93Fixture(t)
		lb := binder.layerBinding[0]

		hal.failSync = true
		if _, err := binder.PrefetchNextLayer(0, []int32{2}); err == nil {
			t.Fatal("expected SyncExpertStream error")
		}
		hal.failSync = false

		for s := 0; s < 2; s++ {
			if rc, err := binder.LayerSlotPinRefCount(0, s); err != nil || rc != 0 {
				t.Fatalf("slot %d refcount = (%d, %v), want (0, nil)", s, rc, err)
			}
		}
		if lb.pool.SlotOf(0) != 0 || lb.pool.SlotOf(2) != -1 {
			t.Fatalf("pool desynced after sync error: slots=(0:%d 2:%d)", lb.pool.SlotOf(0), lb.pool.SlotOf(2))
		}
		assertReproBug93Parity(t, binder, hal.inner, refTbl, []int32{0, 1})

		refills, err := binder.PrefetchNextLayer(0, []int32{2})
		if err != nil {
			t.Fatalf("PrefetchNextLayer retry: %v", err)
		}
		if refills != 1 {
			t.Fatalf("refills = %d, want 1", refills)
		}
		assertReproBug93Parity(t, binder, hal.inner, refTbl, []int32{2, 1})
	})
}
