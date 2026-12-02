package compute

import (
	"errors"
	"sync"
	"testing"
)

func TestExpertRefillTiersAndDescribe(t *testing.T) {
	tiers := SupportedExpertRefillTiers()
	if len(tiers) != 4 {
		t.Fatalf("SupportedExpertRefillTiers len = %d, want 4", len(tiers))
	}
	wantTiers := []ExpertRefillTier{
		ExpertRefillTierUVAH2D,
		ExpertRefillTierPeerP2P,
		ExpertRefillTierGPUDirectRDMA,
		ExpertRefillTierGPUDirectStorage,
	}
	for i, want := range wantTiers {
		if tiers[i] != want {
			t.Errorf("tiers[%d] = %q, want %q", i, tiers[i], want)
		}
		if !want.Valid() {
			t.Errorf("tier %q should be valid", want)
		}
		spec, err := DescribeExpertRefillTier(want)
		if err != nil {
			t.Fatalf("DescribeExpertRefillTier(%q): %v", want, err)
		}
		if spec.Transport == "" || !spec.SupportsAsyncStream {
			t.Errorf("tier %q spec incomplete: %+v", want, spec)
		}
	}

	if ExpertRefillTier("bogus").Valid() {
		t.Errorf("bogus tier reported Valid()=true")
	}
	if _, err := DescribeExpertRefillTier("bogus"); err == nil {
		t.Errorf("DescribeExpertRefillTier(bogus) expected error")
	}
	if ExpertStreamCompute.String() != "compute" || ExpertStreamPrefetch.String() != "prefetch" {
		t.Errorf("unexpected stream names: %q, %q", ExpertStreamCompute.String(), ExpertStreamPrefetch.String())
	}
}

func TestExpertRefillHALSourceAdapter(t *testing.T) {
	oracle := NewCPUExpertPtrOracle()
	if _, err := NewHALExpertRefillSource(nil, ExpertRefillTierUVAH2D); err == nil {
		t.Fatalf("expected error for nil HAL")
	}
	if _, err := NewHALExpertRefillSource(oracle, "invalid-tier"); err == nil {
		t.Fatalf("expected error for invalid tier")
	}

	defSrc, err := NewHALExpertRefillSource(oracle, "")
	if err != nil {
		t.Fatalf("NewHALExpertRefillSource default: %v", err)
	}
	if defSrc.Tier() != ExpertRefillTierUVAH2D {
		t.Fatalf("default tier = %q, want %q", defSrc.Tier(), ExpertRefillTierUVAH2D)
	}
	if defSrc.Name() == "" {
		t.Errorf("expected non-empty Name()")
	}

	be := Default()
	srcData := []float32{1.5, -2.5, 3.25, 4.75}
	dstData := make([]float32, 4)
	srcTensor := NewF32(be, []int{4}, srcData)
	dstTensor := NewF32(be, []int{4}, dstData)

	dstAddr := ExpertSlotAddr{Backing: dstTensor, OffsetBytes: 0, Resident: true}
	srcAddr := ExpertSlotAddr{Backing: srcTensor, OffsetBytes: 0, Resident: false}
	if err := defSrc.RefillSlotAsync(0, dstAddr, srcAddr, 16, ExpertStreamPrefetch); err != nil {
		t.Fatalf("RefillSlotAsync: %v", err)
	}
	if err := defSrc.SyncStream(ExpertStreamPrefetch); err != nil {
		t.Fatalf("SyncStream: %v", err)
	}

	got := dstTensor.buf.(HostBuffer).F32()
	for i := range srcData {
		if got[i] != srcData[i] {
			t.Fatalf("got[%d] = %v, want %v", i, got[i], srcData[i])
		}
	}
}

func TestExpertRefillTwoStreamSlotPinContract(t *testing.T) {
	pins := NewExpertSlotPinTable(3)
	if pins.NumSlots() != 3 {
		t.Fatalf("NumSlots = %d, want 3", pins.NumSlots())
	}

	// Layer L pins slots 0 and 1 on the compute stream.
	if rc, err := pins.Pin(0, ExpertStreamCompute); err != nil || rc != 1 {
		t.Fatalf("Pin(0, compute) = (%d, %v), want (1, nil)", rc, err)
	}
	if rc, err := pins.Pin(1, ExpertStreamCompute); err != nil || rc != 1 {
		t.Fatalf("Pin(1, compute) = (%d, %v), want (1, nil)", rc, err)
	}
	// Nested/shared-slot pin increments ref-count to 2.
	if rc, err := pins.Pin(0, ExpertStreamCompute); err != nil || rc != 2 {
		t.Fatalf("second Pin(0, compute) = (%d, %v), want (2, nil)", rc, err)
	}

	if !pins.IsPinned(0) || pins.CanEvict(0) {
		t.Fatalf("slot 0 must not be evictable while compute-pinned")
	}

	// L+1 prefetch stream must be blocked from evicting in-flight slot 0 or 1.
	if err := pins.TryPinForPrefetch(0); !errors.Is(err, ErrSlotPinnedInFlight) {
		t.Fatalf("TryPinForPrefetch(0) = %v, want ErrSlotPinnedInFlight", err)
	}
	if err := pins.TryPinForPrefetch(1); !errors.Is(err, ErrSlotPinnedInFlight) {
		t.Fatalf("TryPinForPrefetch(1) = %v, want ErrSlotPinnedInFlight", err)
	}

	// SelectEvictableSlot skips pinned slots 0, 1 and picks unpinned slot 2.
	if slot, ok := pins.SelectEvictableSlot([]int{0, 1, 2}); !ok || slot != 2 {
		t.Fatalf("SelectEvictableSlot([0,1,2]) = (%d, %v), want (2, true)", slot, ok)
	}
	if _, ok := pins.SelectEvictableSlot([]int{0, 1}); ok {
		t.Fatalf("SelectEvictableSlot([0,1]) expected false when all candidates are pinned")
	}

	// L+1 prefetch can pin unpinned slot 2.
	if err := pins.TryPinForPrefetch(2); err != nil {
		t.Fatalf("TryPinForPrefetch(2): %v", err)
	}
	if pins.StreamRefCount(2, ExpertStreamPrefetch) != 1 || pins.CanEvict(2) {
		t.Fatalf("slot 2 should be prefetch-pinned and non-evictable")
	}

	// Partial unpin on slot 0 leaves ref-count 1 -> still non-evictable.
	if rc, err := pins.Unpin(0, ExpertStreamCompute); err != nil || rc != 1 {
		t.Fatalf("first Unpin(0) = (%d, %v), want (1, nil)", rc, err)
	}
	if pins.CanEvict(0) {
		t.Fatalf("slot 0 with ref-count 1 must not be evictable")
	}

	// Final unpin on slot 0 drops ref-count to 0 -> now L+1 prefetch can use it.
	if rc, err := pins.Unpin(0, ExpertStreamCompute); err != nil || rc != 0 {
		t.Fatalf("second Unpin(0) = (%d, %v), want (0, nil)", rc, err)
	}
	if !pins.CanEvict(0) {
		t.Fatalf("slot 0 with ref-count 0 should be evictable")
	}
	if err := pins.TryPinForPrefetch(0); err != nil {
		t.Fatalf("TryPinForPrefetch(0) after unpin: %v", err)
	}
	if _, err := pins.Unpin(0, ExpertStreamPrefetch); err != nil {
		t.Fatalf("Unpin(0, prefetch): %v", err)
	}
	if _, err := pins.Unpin(2, ExpertStreamPrefetch); err != nil {
		t.Fatalf("Unpin(2, prefetch): %v", err)
	}
	if _, err := pins.Unpin(1, ExpertStreamCompute); err != nil {
		t.Fatalf("Unpin(1, compute): %v", err)
	}

	snap := pins.Snapshot()
	for i, v := range snap {
		if v != 0 {
			t.Errorf("Snapshot[%d] = %d, want 0", i, v)
		}
	}

	// Underflow and bounds errors.
	if _, err := pins.Unpin(0, ExpertStreamCompute); err == nil {
		t.Errorf("expected underflow error on Unpin")
	}
	if _, err := pins.Pin(-1, ExpertStreamCompute); err == nil {
		t.Errorf("expected out-of-range error on Pin(-1)")
	}
}

func TestExpertRefillPinTableConcurrent(t *testing.T) {
	pins := NewExpertSlotPinTable(4)
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			slot := id % 4
			for iter := 0; iter < 50; iter++ {
				if _, err := pins.Pin(slot, ExpertStreamCompute); err != nil {
					t.Errorf("Pin(%d): %v", slot, err)
					return
				}
				_ = pins.CanEvict(slot)
				_ = pins.RefCount(slot)
				if _, err := pins.Unpin(slot, ExpertStreamCompute); err != nil {
					t.Errorf("Unpin(%d): %v", slot, err)
					return
				}
			}
		}(g)
	}
	wg.Wait()
	for s := 0; s < 4; s++ {
		if rc := pins.RefCount(s); rc != 0 {
			t.Fatalf("slot %d leaked ref-count %d", s, rc)
		}
	}
}
