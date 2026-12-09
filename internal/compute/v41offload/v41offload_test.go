package v41offload

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"
)

func TestL1LRUSizingPinEvictAndHitRate(t *testing.T) {
	expertBytes := int64(3*MiB + 512*KiB)
	slots, err := L1SlotCount(DefaultAegisL1MinBytes, expertBytes)
	if err != nil {
		t.Fatalf("L1SlotCount failed: %v", err)
	}
	if slots < 2400 {
		t.Fatalf("slots = %d, want >= 2400 for 8.5 GiB L1 budget", slots)
	}

	lru, err := NewL1LRU(L1LRUConfig{
		Capacity:       4,
		ExpertBytes:    4096,
		SlotBaseOffset: 8192,
	})
	if err != nil {
		t.Fatalf("NewL1LRU failed: %v", err)
	}

	for i := int32(0); i < 4; i++ {
		slot, off, _, didEvict, hit, err := lru.Allocate(ExpertKey{Layer: 0, ExpertID: i}, false)
		if err != nil || hit || didEvict {
			t.Fatalf("alloc %d: slot=%d hit=%v didEvict=%v err=%v", i, slot, hit, didEvict, err)
		}
		if off != 8192+int64(slot)*4096 {
			t.Fatalf("slot %d offset = %d, want %d", slot, off, 8192+int64(slot)*4096)
		}
	}

	if _, _, ok := lru.Pin(ExpertKey{Layer: 0, ExpertID: 0}); !ok {
		t.Fatalf("Pin(0) failed")
	}
	if !lru.Touch(ExpertKey{Layer: 0, ExpertID: 1}) {
		t.Fatalf("Touch(1) failed")
	}

	_, _, evicted, didEvict, hit, err := lru.Allocate(ExpertKey{Layer: 0, ExpertID: 4}, false)
	if err != nil || hit || !didEvict {
		t.Fatalf("alloc 4: didEvict=%v hit=%v err=%v", didEvict, hit, err)
	}
	if evicted != (ExpertKey{Layer: 0, ExpertID: 2}) {
		t.Fatalf("evicted = %+v, want {0 2}", evicted)
	}

	for _, eid := range []int32{1, 3, 4} {
		if _, _, ok := lru.Pin(ExpertKey{Layer: 0, ExpertID: eid}); !ok {
			t.Fatalf("Pin(%d) failed", eid)
		}
	}
	if _, _, _, _, _, err := lru.Allocate(ExpertKey{Layer: 0, ExpertID: 5}, false); !errors.Is(err, ErrAllSlotsPinned) {
		t.Fatalf("all-pinned alloc err = %v, want ErrAllSlotsPinned", err)
	}

	if !lru.Unpin(ExpertKey{Layer: 0, ExpertID: 3}) {
		t.Fatalf("Unpin(3) failed")
	}
	_, _, evicted, didEvict, _, err = lru.Allocate(ExpertKey{Layer: 0, ExpertID: 5}, false)
	if err != nil || !didEvict || evicted != (ExpertKey{Layer: 0, ExpertID: 3}) {
		t.Fatalf("alloc 5 after unpin: evicted=%+v didEvict=%v err=%v", evicted, didEvict, err)
	}

	if _, _, hit := lru.Lookup(ExpertKey{Layer: 0, ExpertID: 5}); !hit {
		t.Fatalf("Lookup(5) missed")
	}
	if _, _, hit := lru.Lookup(ExpertKey{Layer: 0, ExpertID: 99}); hit {
		t.Fatalf("Lookup(99) unexpectedly hit")
	}

	st := lru.Stats()
	if st.Evictions != 2 || st.PinFailures != 1 || st.Pinned != 3 || st.Resident != 4 {
		t.Fatalf("unexpected stats: %+v", st)
	}
	if hr := lru.HitRate(); hr <= 0 || hr >= 1 {
		t.Fatalf("unexpected hit rate: %.4f", hr)
	}
}

func TestL2StrictRSSCapAlignmentAndSplitPlanner(t *testing.T) {
	if _, err := NewL2Cache(L2CacheConfig{
		BudgetBytes: DefaultAegisL2MaxBytes + 4096,
		ExpertBytes: 4096,
	}); !errors.Is(err, ErrL2BudgetExceeded) {
		t.Fatalf("over-21GiB err = %v, want ErrL2BudgetExceeded", err)
	}
	if _, err := NewL2Cache(L2CacheConfig{
		BudgetBytes:    64 * KiB,
		MaxBudgetBytes: 32 * KiB,
		ExpertBytes:    4096,
	}); !errors.Is(err, ErrL2BudgetExceeded) {
		t.Fatalf("over-max err = %v, want ErrL2BudgetExceeded", err)
	}

	l2, err := NewL2Cache(L2CacheConfig{
		BudgetBytes:    32 * KiB,
		MaxBudgetBytes: 32 * KiB,
		ExpertBytes:    5000,
	})
	if err != nil {
		t.Fatalf("NewL2Cache failed: %v", err)
	}
	if l2.StrideBytes() != 8192 {
		t.Fatalf("stride = %d, want 8192", l2.StrideBytes())
	}
	if l2.Capacity() != 4 {
		t.Fatalf("capacity = %d, want 4", l2.Capacity())
	}
	if l2.ArenaBytes() > 32*KiB {
		t.Fatalf("arena %d > 32 KiB", l2.ArenaBytes())
	}
	for s := int32(0); s < int32(l2.Capacity()); s++ {
		sl := l2.SlabSlice(s)
		if uintptr(unsafe.Pointer(&sl[0]))%uintptr(DirectIOAlign) != 0 {
			t.Fatalf("slab %d not 4KiB-aligned", s)
		}
	}

	payload := bytes.Repeat([]byte{0x5A}, 5000)
	for i := int32(0); i < 4; i++ {
		payload[0] = byte(i)
		if _, _, _, err := l2.Put(ExpertKey{Layer: 2, ExpertID: i}, payload); err != nil {
			t.Fatalf("Put %d failed: %v", i, err)
		}
	}

	id, buf, _, didEvict, hit, err := l2.AcquireWriteSlab(ExpertKey{Layer: 2, ExpertID: 4})
	if err != nil || hit || !didEvict {
		t.Fatalf("AcquireWriteSlab: id=%d didEvict=%v hit=%v err=%v", id, didEvict, hit, err)
	}
	if uintptr(unsafe.Pointer(&buf[0]))%uintptr(DirectIOAlign) != 0 {
		t.Fatalf("write slab not 4KiB aligned")
	}
	l2.CommitWriteSlab(id, false)
	if _, ok := l2.Contains(ExpertKey{Layer: 2, ExpertID: 4}); ok {
		t.Fatalf("aborted write slab should not be resident")
	}

	l1, err := NewL1LRU(L1LRUConfig{Capacity: 4, ExpertBytes: 8192})
	if err != nil {
		t.Fatalf("NewL1LRU failed: %v", err)
	}
	_, _, _, _, _, _ = l1.Allocate(ExpertKey{Layer: 2, ExpertID: 10}, false)
	_, _, _, _, _, _ = l1.Allocate(ExpertKey{Layer: 2, ExpertID: 11}, false)

	_, _, _ = l2.Lookup(ExpertKey{Layer: 2, ExpertID: 1})
	_, _, _ = l2.Lookup(ExpertKey{Layer: 2, ExpertID: 2})

	planner := NewSplitPlanner(l1, l2, SplitPlannerConfig{
		PromoteThreshold:    3,
		MaxPromotesPerLayer: 1,
	})
	plan := NewSplitPlan(8)
	active := []int32{10, 11, 1, 2, 3, 20, 21, 22}
	planner.PlanInto(plan, 2, active)

	if len(plan.L1GPUHits) != 2 {
		t.Fatalf("L1GPUHits = %d, want 2", len(plan.L1GPUHits))
	}
	if len(plan.L2Promotes) != 1 || plan.L2Promotes[0].Key.ExpertID != 1 {
		t.Fatalf("L2Promotes = %+v, want [expert 1]", plan.L2Promotes)
	}
	if len(plan.L2CPUHits) != 2 {
		t.Fatalf("L2CPUHits = %d, want 2 (experts 2 and 3)", len(plan.L2CPUHits))
	}
	if len(plan.L3Misses) != 3 {
		t.Fatalf("L3Misses = %d, want 3", len(plan.L3Misses))
	}
}

func TestL3NVMeAlignmentMultiShardAndWorkerPool(t *testing.T) {
	dir := t.TempDir()
	const (
		numShards   = 4
		numLayers   = 2
		numExperts  = 8
		expertBytes = 8192
	)
	shardPaths := make([]string, numShards)
	table, err := NewShardOffsetTable(numLayers, numExperts)
	if err != nil {
		t.Fatalf("NewShardOffsetTable failed: %v", err)
	}

	expected := make(map[ExpertKey][]byte)
	for s := 0; s < numShards; s++ {
		p := filepath.Join(dir, "shard_"+string(rune('0'+s))+".gguf")
		shardPaths[s] = p
		var data bytes.Buffer
		off := int64(0)
		for l := 0; l < numLayers; l++ {
			for e := 0; e < numExperts; e++ {
				if (l*numExperts+e)%numShards != s {
					continue
				}
				rec := bytes.Repeat([]byte{byte(l*31 + e + 1)}, expertBytes)
				rec[0] = byte(l)
				rec[1] = byte(e)
				rec[expertBytes-1] = byte(s)
				data.Write(rec)
				key := ExpertKey{Layer: int32(l), ExpertID: int32(e)}
				expected[key] = rec
				if err := table.Set(key, ShardLocation{
					ShardIdx:   uint16(s),
					FileOffset: off,
					ByteLen:    expertBytes,
				}); err != nil {
					t.Fatalf("table.Set failed: %v", err)
				}
				off += expertBytes
			}
		}
		if err := os.WriteFile(p, data.Bytes(), 0o600); err != nil {
			t.Fatalf("write shard %d: %v", s, err)
		}
	}

	if err := table.ValidateAlignment(DirectIOAlign); err != nil {
		t.Fatalf("ValidateAlignment failed: %v", err)
	}

	streamer, err := NewL3NVMeStreamer(L3StreamerConfig{
		ShardPaths:      shardPaths,
		Offsets:         table,
		QueueDepth:      12,
		RequireDirectIO: true,
		AllowFallback:   true,
	})
	if err != nil {
		t.Fatalf("NewL3NVMeStreamer failed: %v", err)
	}
	defer streamer.Close()

	_, alignedBuf := allocAlignedBytes(expertBytes, DirectIOAlign)
	if err := ValidateDirectIO(alignedBuf[1:], 0, expertBytes); !errors.Is(err, ErrUnalignedDirectIO) {
		t.Fatalf("unaligned buf err = %v, want ErrUnalignedDirectIO", err)
	}
	if err := ValidateDirectIO(alignedBuf, 512, expertBytes); !errors.Is(err, ErrUnalignedDirectIO) {
		t.Fatalf("unaligned offset err = %v, want ErrUnalignedDirectIO", err)
	}
	if err := ValidateDirectIO(alignedBuf, 0, 5000); !errors.Is(err, ErrUnalignedDirectIO) {
		t.Fatalf("unaligned len err = %v, want ErrUnalignedDirectIO", err)
	}

	ctx := context.Background()
	unaligned := make([]byte, expertBytes+16)[1 : expertBytes+1]
	if _, err := streamer.ReadExpert(ctx, ExpertKey{Layer: 0, ExpertID: 0}, unaligned); !errors.Is(err, ErrUnalignedDirectIO) {
		t.Fatalf("ReadExpert unaligned dst err = %v, want ErrUnalignedDirectIO", err)
	}

	reqs := make([]L3ReadRequest, 0, numLayers*numExperts)
	results := make([]L3ReadResult, numLayers*numExperts)
	for l := int32(0); l < numLayers; l++ {
		for e := int32(0); e < numExperts; e++ {
			_, buf := allocAlignedBytes(expertBytes, DirectIOAlign)
			reqs = append(reqs, L3ReadRequest{
				Key: ExpertKey{Layer: l, ExpertID: e},
				Dst: buf,
			})
		}
	}
	if err := streamer.ReadBatch(ctx, reqs, results); err != nil {
		t.Fatalf("ReadBatch failed: %v", err)
	}
	for i, res := range results {
		if res.Err != nil || res.Bytes != expertBytes {
			t.Fatalf("result[%d] = %+v", i, res)
		}
		if !bytes.Equal(reqs[i].Dst, expected[res.Key]) {
			t.Fatalf("payload mismatch for %+v", res.Key)
		}
	}

	l2, err := NewL2Cache(L2CacheConfig{
		BudgetBytes:    64 * KiB,
		MaxBudgetBytes: 64 * KiB,
		ExpertBytes:    expertBytes,
	})
	if err != nil {
		t.Fatalf("NewL2Cache failed: %v", err)
	}
	targetKey := ExpertKey{Layer: 1, ExpertID: 5}
	slotID, hit, err := streamer.ReadExpertIntoL2(ctx, l2, targetKey)
	if err != nil || hit || slotID < 0 {
		t.Fatalf("ReadExpertIntoL2: slot=%d hit=%v err=%v", slotID, hit, err)
	}
	_, got, ok := l2.Lookup(targetKey)
	if !ok || !bytes.Equal(got, expected[targetKey]) {
		t.Fatalf("L2 payload after ReadExpertIntoL2 mismatch ok=%v", ok)
	}

	st := streamer.Stats()
	if st.Reads != uint64(numLayers*numExperts+1) || st.QueueDepth != 12 || st.ShardCount != numShards {
		t.Fatalf("unexpected L3 stats: %+v", st)
	}
}

func TestLookaheadPrefetchDedupBoundAndCancel(t *testing.T) {
	gate := make(chan struct{})
	var loaded sync.Map
	var calls atomic.Int32

	p, err := NewLookaheadPrefetcher(PrefetchConfig{
		QueueDepth: 4,
		Workers:    2,
		Loader: func(ctx context.Context, key ExpertKey) error {
			<-gate
			calls.Add(1)
			loaded.Store(key, true)
			return nil
		},
	})
	if err != nil {
		t.Fatalf("NewLookaheadPrefetcher failed: %v", err)
	}
	defer p.Close()

	q, d, dr := p.Enqueue(3, []int32{1, 2, 1, 3, 2})
	if q != 3 || d != 2 || dr != 0 {
		t.Fatalf("first enqueue = (%d,%d,%d), want (3,2,0)", q, d, dr)
	}

	q2, d2, dr2 := p.Enqueue(4, []int32{10, 11, 12, 13, 14, 15, 16})
	if dr2 == 0 {
		t.Fatalf("expected bounded queue drops, got (%d,%d,%d)", q2, d2, dr2)
	}

	p.CancelLayer(4)
	close(gate)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := p.WaitLayer(ctx, 3); err != nil {
		t.Fatalf("WaitLayer(3) failed: %v", err)
	}

	for _, eid := range []int32{1, 2, 3} {
		if _, ok := loaded.Load(ExpertKey{Layer: 3, ExpertID: eid}); !ok {
			t.Fatalf("layer 3 expert %d not loaded", eid)
		}
	}
	st := p.Stats()
	if st.Deduped < 2 || st.Dropped == 0 || st.Canceled == 0 || st.Completed < 3 {
		t.Fatalf("unexpected prefetch stats: %+v", st)
	}
}

func TestEngramNVMeCacheStrictCapAndLoad(t *testing.T) {
	if _, err := NewEngramNVMeCache(EngramCacheConfig{
		BudgetBytes: DefaultEngramCacheBytes + 4096,
		EntryBytes:  4096,
	}); !errors.Is(err, ErrEngramCapExceeded) {
		t.Fatalf("over-256MiB err = %v, want ErrEngramCapExceeded", err)
	}

	dir := t.TempDir()
	shardPath := filepath.Join(dir, "shard6_engram_iq4_nl.gguf")
	const entryBytes = 4096
	raw := make([]byte, entryBytes*4)
	for i := 0; i < 4; i++ {
		copy(raw[i*entryBytes:(i+1)*entryBytes], bytes.Repeat([]byte{byte(0xA0 + i)}, entryBytes))
	}
	if err := os.WriteFile(shardPath, raw, 0o600); err != nil {
		t.Fatalf("write engram shard: %v", err)
	}

	cache, err := NewEngramNVMeCache(EngramCacheConfig{
		BudgetBytes:     entryBytes * 2,
		MaxBytes:        DefaultEngramCacheBytes,
		EntryBytes:      entryBytes,
		ShardPath:       shardPath,
		RequireDirectIO: true,
		AllowFallback:   true,
	})
	if err != nil {
		t.Fatalf("NewEngramNVMeCache failed: %v", err)
	}
	defer cache.Close()

	if cache.Stats().ShardIdx != DefaultEngramShardIdx {
		t.Fatalf("shardIdx = %d, want %d", cache.Stats().ShardIdx, DefaultEngramShardIdx)
	}

	ctx := context.Background()
	k0 := EngramKey{TableID: 1, NgramHash: 1001}
	k1 := EngramKey{TableID: 1, NgramHash: 1002}
	k2 := EngramKey{TableID: 15, NgramHash: 1003}

	if _, _, err := cache.FetchOrLoad(ctx, k0, 128); !errors.Is(err, ErrUnalignedDirectIO) {
		t.Fatalf("unaligned engram offset err = %v, want ErrUnalignedDirectIO", err)
	}

	b0, hit, err := cache.FetchOrLoad(ctx, k0, 0)
	if err != nil || hit || b0[0] != 0xA0 {
		t.Fatalf("FetchOrLoad k0: hit=%v err=%v", hit, err)
	}
	b0Hit, hit, err := cache.FetchOrLoad(ctx, k0, 0)
	if err != nil || !hit || b0Hit[0] != 0xA0 {
		t.Fatalf("second FetchOrLoad k0: hit=%v err=%v", hit, err)
	}

	if _, _, err := cache.FetchOrLoad(ctx, k1, entryBytes); err != nil {
		t.Fatalf("FetchOrLoad k1 failed: %v", err)
	}
	if _, _, err := cache.FetchOrLoad(ctx, k2, entryBytes*2); err != nil {
		t.Fatalf("FetchOrLoad k2 failed: %v", err)
	}

	if _, ok := cache.Lookup(k0); ok {
		t.Fatalf("k0 should have been evicted")
	}
	st := cache.Stats()
	if st.ArenaBytes != entryBytes*2 || st.Resident != 2 || st.Evictions != 1 || st.NVMeReads != 3 {
		t.Fatalf("unexpected engram stats: %+v", st)
	}
}

func TestSpecVerifyPlanDeduplication(t *testing.T) {
	tokenExperts := [][]int32{
		{1, 2, 3, 4, 5, 6, 7, 8},
		{1, 2, 9, 10, 5, 6, 11, 12},
		{1, 3, 9, 13, 5, 7, 14, 15},
		{2, 4, 10, 13, 6, 8, 14, 16},
	}
	plan, err := BuildSpecVerifyPlan(5, tokenExperts)
	if err != nil {
		t.Fatalf("BuildSpecVerifyPlan failed: %v", err)
	}
	if plan.TotalSelections != 32 {
		t.Fatalf("TotalSelections = %d, want 32", plan.TotalSelections)
	}
	if len(plan.UniqueExperts) != 16 {
		t.Fatalf("UniqueExperts = %d, want 16", len(plan.UniqueExperts))
	}
	if plan.DeduplicationRatio != 0.5 {
		t.Fatalf("DeduplicationRatio = %.4f, want 0.5", plan.DeduplicationRatio)
	}

	for _, g := range plan.UniqueExperts {
		if g.ExpertID == 1 && (g.TokenMask != 0b0111 || g.TokenCount != 3) {
			t.Fatalf("expert 1 group = %+v, want mask=0b0111 count=3", g)
		}
		if g.ExpertID == 16 && (g.TokenMask != 0b1000 || g.TokenCount != 1) {
			t.Fatalf("expert 16 group = %+v, want mask=0b1000 count=1", g)
		}
	}

	l1, _ := NewL1LRU(L1LRUConfig{Capacity: 8, ExpertBytes: 4096})
	l2, _ := NewL2Cache(L2CacheConfig{BudgetBytes: 32 * KiB, MaxBudgetBytes: 32 * KiB, ExpertBytes: 4096})
	_, _, _, _, _, _ = l1.Allocate(ExpertKey{Layer: 5, ExpertID: 1}, false)
	_, _, _, _ = l2.Put(ExpertKey{Layer: 5, ExpertID: 2}, make([]byte, 4096))

	planner := NewSplitPlanner(l1, l2, SplitPlannerConfig{})
	sp := NewSplitPlan(16)
	plan.PartitionWith(planner, sp)
	if len(sp.L1GPUHits) != 1 || len(sp.L2CPUHits) != 1 || len(sp.L3Misses) != 14 {
		t.Fatalf("partition = L1:%d L2:%d L3:%d, want 1/1/14", len(sp.L1GPUHits), len(sp.L2CPUHits), len(sp.L3Misses))
	}
}

func TestV41OffloadZeroAllocHotPathAndMemStats(t *testing.T) {
	l1, err := NewL1LRU(L1LRUConfig{Capacity: 64, ExpertBytes: 4096})
	if err != nil {
		t.Fatalf("NewL1LRU: %v", err)
	}
	for i := int32(0); i < 64; i++ {
		_, _, _, _, _, _ = l1.Allocate(ExpertKey{Layer: 0, ExpertID: i}, false)
	}

	l1Allocs := testing.AllocsPerRun(100, func() {
		k := ExpertKey{Layer: 0, ExpertID: 17}
		_, _, _ = l1.Lookup(k)
		_ = l1.Touch(k)
		_, _, _ = l1.Pin(k)
		_ = l1.Unpin(k)
		_, _, _, _, _, _ = l1.Allocate(ExpertKey{Layer: 0, ExpertID: 65}, false)
	})
	if l1Allocs != 0 {
		t.Fatalf("L1 hot-path allocs = %v, want 0", l1Allocs)
	}

	l2, err := NewL2Cache(L2CacheConfig{BudgetBytes: 128 * KiB, MaxBudgetBytes: 128 * KiB, ExpertBytes: 4096})
	if err != nil {
		t.Fatalf("NewL2Cache: %v", err)
	}
	slab := make([]byte, 4096)
	for i := int32(0); i < 16; i++ {
		_, _, _, _ = l2.Put(ExpertKey{Layer: 1, ExpertID: i}, slab)
	}
	l2Allocs := testing.AllocsPerRun(100, func() {
		_, _, _ = l2.Lookup(ExpertKey{Layer: 1, ExpertID: 5})
		_, _, _, _ = l2.Put(ExpertKey{Layer: 1, ExpertID: 20}, slab)
	})
	if l2Allocs != 0 {
		t.Fatalf("L2 hot-path allocs = %v, want 0", l2Allocs)
	}

	planner := NewSplitPlanner(l1, l2, SplitPlannerConfig{PromoteThreshold: 4, MaxPromotesPerLayer: 2})
	splitPlan := NewSplitPlan(8)
	active := []int32{0, 1, 2, 3, 4, 5, 100, 101}
	splitAllocs := testing.AllocsPerRun(100, func() {
		planner.PlanInto(splitPlan, 1, active)
	})
	if splitAllocs != 0 {
		t.Fatalf("SplitPlanner.PlanInto allocs = %v, want 0", splitAllocs)
	}

	engram, err := NewEngramNVMeCache(EngramCacheConfig{BudgetBytes: 64 * KiB, MaxBytes: DefaultEngramCacheBytes, EntryBytes: 4096})
	if err != nil {
		t.Fatalf("NewEngramNVMeCache: %v", err)
	}
	for i := uint64(0); i < 16; i++ {
		_, _, _ = engram.Put(EngramKey{TableID: 1, NgramHash: i}, slab)
	}
	engramAllocs := testing.AllocsPerRun(100, func() {
		_, _ = engram.Lookup(EngramKey{TableID: 1, NgramHash: 7})
		_, _, _ = engram.Put(EngramKey{TableID: 1, NgramHash: 99}, slab)
	})
	if engramAllocs != 0 {
		t.Fatalf("Engram hot-path allocs = %v, want 0", engramAllocs)
	}

	specPlan := NewSpecVerifyPlan(32)
	flat := []int32{
		1, 2, 3, 4, 5, 6, 7, 8,
		1, 2, 9, 10, 5, 6, 11, 12,
		1, 3, 9, 13, 5, 7, 14, 15,
		2, 4, 10, 13, 6, 8, 14, 16,
	}
	specAllocs := testing.AllocsPerRun(100, func() {
		_ = BuildSpecVerifyPlanInto(specPlan, 1, 4, 8, flat)
	})
	if specAllocs != 0 {
		t.Fatalf("BuildSpecVerifyPlanInto allocs = %v, want 0", specAllocs)
	}

	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for step := 0; step < 5000; step++ {
		eid := int32(step % 128)
		_, _, _, _, _, _ = l1.Allocate(ExpertKey{Layer: 0, ExpertID: eid}, false)
		_, _, _ = l2.Lookup(ExpertKey{Layer: 1, ExpertID: int32(step % 16)})
		planner.PlanInto(splitPlan, 1, active)
		_, _ = engram.Lookup(EngramKey{TableID: 1, NgramHash: uint64(step % 16)})
		_ = BuildSpecVerifyPlanInto(specPlan, 1, 4, 8, flat)
	}
	runtime.GC()
	runtime.ReadMemStats(&after)
	if after.HeapAlloc > before.HeapAlloc+64*1024 {
		t.Fatalf("retained heap grew by %d bytes across 5000 steps", after.HeapAlloc-before.HeapAlloc)
	}
}
