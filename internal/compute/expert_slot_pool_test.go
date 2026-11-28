package compute

import (
	"sync"
	"testing"
	"unsafe"
)

func TestExpertSlotPoolSizingAcrossMoEFamilies(t *testing.T) {
	const giB = int64(1) << 30

	cases := []struct {
		name       string
		cfg        ExpertPoolSizingConfig
		wantFull   int
		wantLRU    int
		wantSlots  int
		wantAllRes bool
		wantErr    bool
	}{
		{
			name: "Mixtral-8x7B-fits-all-resident",
			cfg: ExpertPoolSizingConfig{
				TotalVRAMBytes: 24 * giB,
				DenseBytes:     2 * giB,
				ReserveBytes:   4 * giB,
				NumMoELayers:   32,
				NumExperts:     8,
				ExpertBytes:    32 << 20, // 32 MiB/expert -> 256 MiB/layer, 8 GiB total
				FullLayers:     0,
			},
			wantFull:   0,
			wantLRU:    32,
			wantSlots:  8,
			wantAllRes: true,
		},
		{
			name: "Qwen3-MoE-128experts-partial-LRU",
			cfg: ExpertPoolSizingConfig{
				TotalVRAMBytes: 24 * giB,
				DenseBytes:     3 * giB,
				ReserveBytes:   5 * giB, // 16 GiB avail
				NumMoELayers:   48,
				NumExperts:     128,
				ExpertBytes:    8 << 20, // 8 MiB/expert -> 1 GiB/full layer
				FullLayers:     4,       // 4 GiB full -> 12 GiB left for 44 LRU layers -> 34 slots/layer
			},
			wantFull:   4,
			wantLRU:    44,
			wantSlots:  34,
			wantAllRes: false,
		},
		{
			name: "DeepSeek-V3-256experts-with-headroom-ratio",
			cfg: ExpertPoolSizingConfig{
				TotalVRAMBytes: 32 * giB,
				DenseBytes:     4 * giB,
				ReserveBytes:   4 * giB,
				HeadroomRatio:  0.125, // 4 GiB headroom (matches ReserveBytes) -> 24 GiB avail
				NumMoELayers:   58,
				NumExperts:     256,
				ExpertBytes:    4 << 20, // 4 MiB/expert -> 1 GiB/full layer
				FullLayers:     8,       // 8 GiB full -> 16 GiB left for 50 LRU layers -> 81 slots/layer
			},
			wantFull:   8,
			wantLRU:    50,
			wantSlots:  81,
			wantAllRes: false,
		},
		{
			name: "GLM-MoE-288experts-full-layers-clamped",
			cfg: ExpertPoolSizingConfig{
				TotalVRAMBytes: 24 * giB,
				DenseBytes:     2 * giB,
				ReserveBytes:   2 * giB, // 20 GiB avail
				NumMoELayers:   10,
				NumExperts:     288,
				ExpertBytes:    4 << 20, // 1152 MiB/layer -> 11.25 GiB for 10 layers
				FullLayers:     16,      // clamped to 10
			},
			wantFull:   10,
			wantLRU:    0,
			wantSlots:  288,
			wantAllRes: true,
		},
		{
			name: "Insufficient-VRAM-returns-error",
			cfg: ExpertPoolSizingConfig{
				TotalVRAMBytes: 8 * giB,
				DenseBytes:     4 * giB,
				ReserveBytes:   4 * giB,
				NumMoELayers:   16,
				NumExperts:     64,
				ExpertBytes:    8 << 20,
			},
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ComputeExpertPoolSizing(tc.cfg)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %+v", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got.FullLayers != tc.wantFull {
				t.Errorf("FullLayers = %d, want %d", got.FullLayers, tc.wantFull)
			}
			if got.LRULayers != tc.wantLRU {
				t.Errorf("LRULayers = %d, want %d", got.LRULayers, tc.wantLRU)
			}
			if got.SlotsPerLayer != tc.wantSlots {
				t.Errorf("SlotsPerLayer = %d, want %d", got.SlotsPerLayer, tc.wantSlots)
			}
			if got.AllResident != tc.wantAllRes {
				t.Errorf("AllResident = %v, want %v", got.AllResident, tc.wantAllRes)
			}
			if got.TotalFullVRAMBytes+got.TotalLRUVRAMBytes > got.AvailableVRAMBytes {
				t.Errorf("allocated VRAM (%d) exceeds available (%d)",
					got.TotalFullVRAMBytes+got.TotalLRUVRAMBytes, got.AvailableVRAMBytes)
			}
		})
	}
}

func TestExpertSlotPoolMultiLayerCreationAndStats(t *testing.T) {
	const giB = int64(1) << 30
	cfg := ExpertPoolSizingConfig{
		TotalVRAMBytes: 24 * giB,
		DenseBytes:     4 * giB,
		ReserveBytes:   4 * giB,
		NumMoELayers:   6,
		NumExperts:     16,
		ExpertBytes:    128 << 20, // 2 GiB per full layer -> 2 full (4 GiB) + 4 LRU (12 GiB -> 24 slots/layer clamped to 16? wait: 12 GiB / 4 / 128 MiB = 24 -> clamped to 16)
		FullLayers:     2,
	}
	// Adjust ExpertBytes so LRU layers have 8 slots/layer (< 16):
	// 16 GiB avail - 2*(16*256MiB = 4 GiB) = 8 GiB -> 8 GiB / 4 / 256 MiB = 8 slots/layer.
	cfg.ExpertBytes = 256 << 20

	mp, err := NewMultiLayerExpertSlotPool(cfg, 1)
	if err != nil {
		t.Fatalf("NewMultiLayerExpertSlotPool: %v", err)
	}
	if mp.Sizing().SlotsPerLayer != 8 {
		t.Fatalf("SlotsPerLayer = %d, want 8", mp.Sizing().SlotsPerLayer)
	}
	if mp.Layer(0).ExpertLimit() != 16 {
		t.Errorf("full layer 0 ExpertLimit = %d, want 16", mp.Layer(0).ExpertLimit())
	}
	if mp.Layer(2).ExpertLimit() != 8 {
		t.Errorf("LRU layer 2 ExpertLimit = %d, want 8", mp.Layer(2).ExpertLimit())
	}

	if refills := mp.Layer(0).Access([]int32{0, 15}); len(refills) != 0 {
		t.Errorf("full layer 0 should not refill, got %+v", refills)
	}
	if refills := mp.Layer(2).Access([]int32{0, 12}); len(refills) != 1 || refills[0].ExpertID != 12 {
		t.Errorf("LRU layer 2 expected 1 refill for expert 12, got %+v", refills)
	}

	tot := mp.TotalStats()
	if tot.Hits != 3 || tot.Misses != 1 || tot.Refills != 1 {
		t.Errorf("TotalStats = %+v, want Hits=3 Misses=1 Refills=1", tot)
	}
}

func TestExpertSlotPoolHitMissEvictionAndAdmitInvariants(t *testing.T) {
	pool := NewExpertSlotPoolWithAdmit(8, 3, 2)
	// Initial residency: experts 0, 1, 2 in slots 0, 1, 2 (0 is LRU, 2 is MRU).
	for s := 0; s < 3; s++ {
		if pool.SlotOf(s) != s || pool.SlotOwner(s) != s {
			t.Fatalf("initial slot %d mismatch: SlotOf=%d SlotOwner=%d", s, pool.SlotOf(s), pool.SlotOwner(s))
		}
	}

	// First miss on expert 5: admitThreshold=2, so no refill yet.
	if refills := pool.Access([]int32{0, 5}); len(refills) != 0 {
		t.Fatalf("expected 0 refills on first miss with admitThreshold=2, got %+v", refills)
	}
	if pool.SlotOf(5) != -1 {
		t.Fatalf("expert 5 should still be uncached, got slot %d", pool.SlotOf(5))
	}

	// 0 was hit above, so LRU order is now: 1 (LRU), 2, 0 (MRU).
	// Second miss on expert 5: must evict 1 (slot 1) and admit 5 into slot 1.
	refills := pool.Access([]int32{5})
	if len(refills) != 1 {
		t.Fatalf("expected 1 refill, got %+v", refills)
	}
	if refills[0].ExpertID != 5 || refills[0].Slot != 1 || refills[0].EvictedExpertID != 1 {
		t.Fatalf("unexpected refill: %+v", refills[0])
	}
	if pool.SlotOf(1) != -1 || pool.SlotOf(5) != 1 || pool.SlotOwner(1) != 5 {
		t.Fatalf("inconsistent residency after eviction: expertIdx(1)=%d expertIdx(5)=%d slotOwner(1)=%d",
			pool.SlotOf(1), pool.SlotOf(5), pool.SlotOwner(1))
	}

	st := pool.Stats()
	if st.Hits != 1 || st.Misses != 2 || st.Refills != 1 {
		t.Errorf("stats = %+v, want Hits=1 Misses=2 Refills=1", st)
	}
}

func TestExpertSlotPoolZeroEvictionOfActiveIDsInSameBatch(t *testing.T) {
	// Scenario 1: Batch has [4, 0] when 0 is currently the LRU victim.
	// Because 0 is active in the same batch, 4 must NOT evict 0; it must evict 1.
	pool := NewExpertSlotPool(8, 2) // initial: slot0=0 (LRU), slot1=1 (MRU)
	refills := pool.Access([]int32{4, 0})
	if len(refills) != 1 {
		t.Fatalf("expected 1 refill, got %+v", refills)
	}
	if refills[0].EvictedExpertID != 1 || refills[0].Slot != 1 || refills[0].ExpertID != 4 {
		t.Fatalf("expected expert 4 to evict 1 (not active 0), got %+v", refills[0])
	}
	if pool.SlotOf(0) != 0 || pool.SlotOf(4) != 1 {
		t.Fatalf("expected 0 in slot 0 and 4 in slot 1, got expertIdx(0)=%d expertIdx(4)=%d",
			pool.SlotOf(0), pool.SlotOf(4))
	}

	// Scenario 2: Batch requests more distinct experts than expertLimit: [0, 4, 5].
	// Both 0 and 4 are resident and active in this batch, so 5 must NOT evict either.
	refills2 := pool.Access([]int32{0, 4, 5})
	if len(refills2) != 0 {
		t.Fatalf("expected 0 refills when all slots are active in batch, got %+v", refills2)
	}
	if pool.SlotOf(0) != 0 || pool.SlotOf(4) != 1 || pool.SlotOf(5) != -1 {
		t.Fatalf("active experts displaced: expertIdx(0)=%d expertIdx(4)=%d expertIdx(5)=%d",
			pool.SlotOf(0), pool.SlotOf(4), pool.SlotOf(5))
	}
	if st := pool.Stats(); st.EvictionBlocked != 1 {
		t.Errorf("EvictionBlocked = %d, want 1", st.EvictionBlocked)
	}
}

func TestExpertSlotPoolPtrTablePatchesAndCopies(t *testing.T) {
	const (
		numExperts  = 6
		expertLimit = 2
		expertBytes = 16
	)
	mappedBuf := make([]byte, numExperts*expertBytes)
	vramBuf := make([]byte, expertLimit*expertBytes)
	mappedBase := unsafe.Pointer(&mappedBuf[0])
	vramBase := unsafe.Pointer(&vramBuf[0])

	tbl, err := NewExpertPtrTable(numExperts, expertLimit, mappedBase, vramBase, expertBytes)
	if err != nil {
		t.Fatalf("NewExpertPtrTable: %v", err)
	}
	if initOps := tbl.InitialCopies(); len(initOps) != expertLimit {
		t.Fatalf("InitialCopies len = %d, want %d", len(initOps), expertLimit)
	}

	// Initially 0,1 point to VRAM; 2..5 point to mappedBuf.
	if tbl.Ptr(0) != unsafe.Add(vramBase, 0) || tbl.Ptr(2) != unsafe.Add(mappedBase, 2*expertBytes) {
		t.Fatalf("unexpected initial pointers")
	}

	pool := NewExpertSlotPool(numExperts, expertLimit)
	refills := pool.Access([]int32{1, 4}) // 1 is hit -> 0 is LRU -> 4 evicts 0 into slot 0
	copies, patches := tbl.ApplyRefills(refills)
	if len(copies) != 1 {
		t.Fatalf("expected 1 copy op, got %+v", copies)
	}
	if copies[0].ExpertID != 4 || copies[0].Slot != 0 || copies[0].Bytes != expertBytes ||
		copies[0].Dst != unsafe.Add(vramBase, 0) || copies[0].Src != unsafe.Add(mappedBase, 4*expertBytes) {
		t.Fatalf("unexpected copy op: %+v", copies[0])
	}
	if len(patches) != 2 {
		t.Fatalf("expected 2 patches (evicted + admitted), got %+v", patches)
	}
	if patches[0].ExpertID != 0 || patches[0].InVRAM || patches[0].Ptr != unsafe.Add(mappedBase, 0) {
		t.Fatalf("unexpected evict patch: %+v", patches[0])
	}
	if patches[1].ExpertID != 4 || !patches[1].InVRAM || patches[1].Slot != 0 || patches[1].Ptr != unsafe.Add(vramBase, 0) {
		t.Fatalf("unexpected admit patch: %+v", patches[1])
	}

	ptrs := tbl.HostPtrs()
	if ptrs[0] != unsafe.Add(mappedBase, 0) || ptrs[1] != unsafe.Add(vramBase, expertBytes) || ptrs[4] != unsafe.Add(vramBase, 0) {
		t.Fatalf("hostPtrs mismatch after ApplyRefills")
	}
}

func TestExpertSlotPoolConcurrentAccess(t *testing.T) {
	pool := NewExpertSlotPool(64, 16)
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(base int) {
			defer wg.Done()
			batch := make([]int32, 4)
			for step := 0; step < 50; step++ {
				for k := range batch {
					batch[k] = int32((base*7 + step + k) % 64)
				}
				pool.Access(batch)
			}
		}(g)
	}
	wg.Wait()

	st := pool.Stats()
	if st.Hits+st.Misses != 8*50*4 {
		t.Errorf("Hits+Misses = %d, want %d", st.Hits+st.Misses, 8*50*4)
	}
}
