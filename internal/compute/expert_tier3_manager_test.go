package compute

import (
	"sync"
	"testing"
	"unsafe"
)

func assertTier3Invariants(t *testing.T, c *ExpertTier3Coordinator, numExperts, vramLimit, ramLimit int) {
	t.Helper()
	vram, ram, nvme := c.ResidencyCounts()
	if vram+ram+nvme != numExperts {
		t.Fatalf("residency sum = %d + %d + %d = %d, want %d", vram, ram, nvme, vram+ram+nvme, numExperts)
	}
	if vram > vramLimit {
		t.Fatalf("vram count %d > vramLimit %d", vram, vramLimit)
	}
	if ram > ramLimit {
		t.Fatalf("ram count %d > ramLimit %d", ram, ramLimit)
	}
	for e := 0; e < numExperts; e++ {
		tier := c.TierOf(e)
		idx := c.VRAMIndexOf(e)
		if (tier == TierVRAM) != (idx >= 0) {
			t.Fatalf("expert %d: TierOf=%s but VRAMIndexOf=%d", e, tier, idx)
		}
	}
}

func TestExpertTier3CoordinatorPromotionDemotionInvariants(t *testing.T) {
	// 8 experts: 2 in VRAM (0,1), 2 in Host RAM (2,3), 4 on NVMe (4,5,6,7).
	// admitThreshold=2 so first miss queues async promotion rather than immediate VRAM refill.
	coord, err := NewExpertTier3Coordinator(8, 2, 2, 2)
	if err != nil {
		t.Fatalf("NewExpertTier3Coordinator: %v", err)
	}
	assertTier3Invariants(t, coord, 8, 2, 2)

	if coord.TierOf(0) != TierVRAM || coord.TierOf(2) != TierHostRAM || coord.TierOf(4) != TierNVMe {
		t.Fatalf("unexpected initial tiers: 0=%s 2=%s 4=%s", coord.TierOf(0), coord.TierOf(2), coord.TierOf(4))
	}

	// Touch expert 0 so expert 1 becomes LRU in VRAM, then touch cold NVMe expert 4.
	r1 := coord.Access([]int32{0, 4})
	assertTier3Invariants(t, coord, 8, 2, 2)
	if r1.VRAMHits != 1 || r1.NVMeHits != 1 {
		t.Fatalf("r1 hits = (vram=%d, nvme=%d), want (1, 1)", r1.VRAMHits, r1.NVMeHits)
	}
	if len(r1.Queued) != 1 || r1.Queued[0] != 4 {
		t.Fatalf("r1.Queued = %v, want [4]", r1.Queued)
	}

	// Drain promotion: expert 4 stages from NVMe -> Host RAM (evicting LRU RAM expert 2 -> NVMe).
	d1 := coord.DrainPromotions(1)
	assertTier3Invariants(t, coord, 8, 2, 2)
	if coord.TierOf(4) != TierHostRAM {
		t.Fatalf("after drain, expert 4 tier = %s, want host_ram", coord.TierOf(4))
	}
	if coord.TierOf(2) != TierNVMe {
		t.Fatalf("LRU RAM expert 2 should demote to nvme, got %s", coord.TierOf(2))
	}
	if len(d1.Promoted) != 1 || len(d1.Demoted) != 1 {
		t.Fatalf("d1 promoted=%d demoted=%d, want 1 and 1", len(d1.Promoted), len(d1.Demoted))
	}

	// Queue explicit promotion of expert 4 from Host RAM -> VRAM and drain.
	if !coord.EnqueuePromotion(4, TierVRAM) {
		t.Fatalf("expected EnqueuePromotion(4, TierVRAM) to succeed")
	}
	// Duplicate enqueue should be ignored.
	if coord.EnqueuePromotion(4, TierVRAM) {
		t.Fatalf("expected duplicate EnqueuePromotion(4, TierVRAM) to return false")
	}
	d2 := coord.DrainPromotions(0)
	assertTier3Invariants(t, coord, 8, 2, 2)
	if coord.TierOf(4) != TierVRAM || coord.VRAMIndexOf(4) < 0 {
		t.Fatalf("expert 4 should be in VRAM, tier=%s idx=%d", coord.TierOf(4), coord.VRAMIndexOf(4))
	}
	// Expert 1 was LRU in VRAM, so it must have demoted to Host RAM (evicting 3 -> NVMe).
	if coord.TierOf(1) != TierHostRAM {
		t.Fatalf("evicted VRAM expert 1 should demote to host_ram, got %s", coord.TierOf(1))
	}
	if coord.TierOf(3) != TierNVMe {
		t.Fatalf("LRU RAM expert 3 should demote to nvme, got %s", coord.TierOf(3))
	}
	if len(d2.Promoted) != 1 || d2.Promoted[0].EvictedExpertID != 1 {
		t.Fatalf("d2.Promoted = %+v, want expert 4 evicting 1", d2.Promoted)
	}

	st := coord.Stats()
	if st.PromotionsQueued < 2 || st.PromotionsCompleted < 2 || st.DemotionsToRAM < 1 || st.DemotionsToNVMe < 2 {
		t.Fatalf("unexpected stats: %+v", st)
	}
}

func TestExpertTier3CoordinatorDirectNVMeDemotionWhenRAMZero(t *testing.T) {
	coord, err := NewExpertTier3Coordinator(6, 2, 0, 1)
	if err != nil {
		t.Fatalf("NewExpertTier3Coordinator: %v", err)
	}
	assertTier3Invariants(t, coord, 6, 2, 0)

	// Access expert 5 with admitThreshold=1 -> immediate refill, evicting 0 directly to NVMe.
	r := coord.AccessInts([]int{1, 5})
	assertTier3Invariants(t, coord, 6, 2, 0)
	if coord.TierOf(5) != TierVRAM {
		t.Fatalf("expert 5 tier = %s, want vram", coord.TierOf(5))
	}
	if coord.TierOf(0) != TierNVMe {
		t.Fatalf("evicted expert 0 tier = %s, want nvme", coord.TierOf(0))
	}
	if len(r.Demoted) != 1 || r.Demoted[0].ToTier != TierNVMe {
		t.Fatalf("expected direct NVMe demotion, got %+v", r.Demoted)
	}
}

func TestExpertTier3CoordinatorConcurrentAccessAndDrain(t *testing.T) {
	coord, err := NewExpertTier3Coordinator(32, 8, 8, 2)
	if err != nil {
		t.Fatalf("NewExpertTier3Coordinator: %v", err)
	}

	var wg sync.WaitGroup
	for g := 0; g < 6; g++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for step := 0; step < 40; step++ {
				a := int32((worker*7 + step) % 32)
				b := int32((worker*11 + step*3) % 32)
				coord.Access([]int32{a, b})
				if step%4 == 0 {
					coord.DrainPromotions(2)
				}
			}
		}(g)
	}
	wg.Wait()
	coord.DrainPromotions(0)
	assertTier3Invariants(t, coord, 32, 8, 8)
}

func TestSparseKVPageManagerHitMissEvictionAndBulkDMA(t *testing.T) {
	const (
		numPages      = 16
		vramPageLimit = 4
		pageBytes     = 4096
	)
	hostBuf := make([]byte, numPages*pageBytes)
	vramBuf := make([]byte, vramPageLimit*pageBytes)

	mgr, err := NewSparseKVPageManager(
		numPages,
		vramPageLimit,
		pageBytes,
		1,
		unsafe.Pointer(&hostBuf[0]),
		unsafe.Pointer(&vramBuf[0]),
	)
	if err != nil {
		t.Fatalf("NewSparseKVPageManager: %v", err)
	}

	// Initial resident pages are 0, 1, 2, 3.
	r1 := mgr.PrepareAttention([]int32{0, 1, 2, 3})
	if r1.Hits != 4 || r1.Misses != 0 || r1.Refills != 0 || r1.DMABytes != 0 {
		t.Fatalf("unexpected warm hit receipt: %+v", r1)
	}

	// Request 2 resident pages (2, 3) and 2 offloaded pages (8, 9).
	// Pages 0 and 1 are LRU and must be evicted; 2 and 3 must stay resident.
	r2 := mgr.PrepareAttention([]int32{2, 3, 8, 9})
	if r2.Hits != 2 || r2.Misses != 2 || r2.Refills != 2 {
		t.Fatalf("r2 hits=%d misses=%d refills=%d, want 2/2/2", r2.Hits, r2.Misses, r2.Refills)
	}
	if r2.DMABytes != int64(2*pageBytes) {
		t.Fatalf("r2.DMABytes = %d, want %d", r2.DMABytes, 2*pageBytes)
	}
	if len(r2.Transfers) != 2 || len(r2.Patches) != 4 {
		t.Fatalf("expected 2 DMA transfers and 4 pointer patches, got %d transfers, %d patches", len(r2.Transfers), len(r2.Patches))
	}
	for _, tr := range r2.Transfers {
		if tr.Dst == nil || tr.Src == nil || tr.Bytes != pageBytes {
			t.Fatalf("invalid DMA transfer pointers/bytes: %+v", tr)
		}
	}
	if !mgr.IsResident(2) || !mgr.IsResident(3) || !mgr.IsResident(8) || !mgr.IsResident(9) {
		t.Fatalf("expected pages 2,3,8,9 resident after refill")
	}
	if mgr.IsResident(0) || mgr.IsResident(1) {
		t.Fatalf("expected pages 0,1 evicted")
	}

	// All 4 active pages + 1 cold page (12): active pages 2,3,8,9 must NOT evict each other.
	r3 := mgr.PrepareAttentionInts([]int{2, 3, 8, 9, 12})
	if r3.EvictionBlocked != 1 || r3.Refills != 0 {
		t.Fatalf("expected EvictionBlocked=1 and Refills=0 when all frames active, got %+v", r3)
	}
	if r3.FrameIndices[4] != -1 {
		t.Fatalf("expected uncached page 12 frame index -1, got %d", r3.FrameIndices[4])
	}
}

func TestLoRAAdapterManagerHotSwapAndBatchResidency(t *testing.T) {
	mgr, err := NewLoRAAdapterManager(6, 2, 1)
	if err != nil {
		t.Fatalf("NewLoRAAdapterManager: %v", err)
	}

	adapters := []LoRAAdapterSpec{
		{Name: "sql-coder", Rank: 16, Alpha: 32, Bytes: 16 << 20},
		{Name: "medical-v2", Rank: 8, Alpha: 16, Bytes: 8 << 20},
		{Name: "finance-pro", Rank: 16, Alpha: 32, Bytes: 16 << 20},
	}
	for i, spec := range adapters {
		id, regErr := mgr.RegisterAdapter(spec)
		if regErr != nil {
			t.Fatalf("RegisterAdapter(%s): %v", spec.Name, regErr)
		}
		if id != i {
			t.Fatalf("adapter %s ID = %d, want %d", spec.Name, id, i)
		}
	}
	if mgr.RegisteredCount() != 3 {
		t.Fatalf("RegisteredCount = %d, want 3", mgr.RegisteredCount())
	}

	// Unregistered adapter must fail cleanly.
	if _, err := mgr.HotSwap("unknown-adapter"); err == nil {
		t.Fatalf("expected error for unregistered adapter")
	}

	// Activate initial two adapters -> cold-loads into their pre-assigned VRAM banks.
	r1, err := mgr.ActivateBatch([]string{"sql-coder", "medical-v2"})
	if err != nil {
		t.Fatalf("ActivateBatch: %v", err)
	}
	if len(r1.Swaps) != 2 {
		t.Fatalf("expected 2 initial load swaps, got %d", len(r1.Swaps))
	}
	if !mgr.IsResident("sql-coder") || !mgr.IsResident("medical-v2") {
		t.Fatalf("expected sql-coder and medical-v2 resident")
	}

	// Re-activating medical-v2 is a pure hit with 0 swaps, making sql-coder LRU.
	r2, err := mgr.HotSwap("medical-v2")
	if err != nil {
		t.Fatalf("HotSwap(medical-v2): %v", err)
	}
	if r2.Hits != 1 || len(r2.Swaps) != 0 {
		t.Fatalf("expected 1 hit and 0 swaps, got hits=%d swaps=%d", r2.Hits, len(r2.Swaps))
	}

	// Hot-swap finance-pro: must evict LRU sql-coder and keep medical-v2 resident.
	r3, err := mgr.HotSwap("finance-pro")
	if err != nil {
		t.Fatalf("HotSwap(finance-pro): %v", err)
	}
	if len(r3.Swaps) != 1 || r3.Swaps[0].EvictedAdapterName != "sql-coder" {
		t.Fatalf("expected finance-pro to evict sql-coder, got %+v", r3.Swaps)
	}
	if mgr.IsResident("sql-coder") || !mgr.IsResident("medical-v2") || !mgr.IsResident("finance-pro") {
		t.Fatalf("unexpected residency after hot-swap: sql=%v med=%v fin=%v",
			mgr.IsResident("sql-coder"), mgr.IsResident("medical-v2"), mgr.IsResident("finance-pro"))
	}
	if mgr.BankOf("finance-pro") < 0 || mgr.BankOf("sql-coder") != -1 {
		t.Fatalf("unexpected bank indices: fin=%d sql=%d", mgr.BankOf("finance-pro"), mgr.BankOf("sql-coder"))
	}
}
