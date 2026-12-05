package radixkv

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func newW10B3PagedPool(t *testing.T, totalPages, tokensPerPage int) (*PagedRadixKVPool, *ctxmmu.KVPool) {
	t.Helper()
	kvPool, err := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
		TotalPages:    totalPages,
		TokensPerPage: tokensPerPage,
		NumLayers:     2,
		NumKVHeads:    2,
		HeadDim:       16,
		DType:         ctxmmu.KVDTypeFP32,
		Topology:      ctxmmu.KVTopologyGQA,
	})
	if err != nil {
		t.Fatalf("NewKVPool failed: %v", err)
	}
	return NewPagedRadixKVPool(0, kvPool), kvPool
}

func makeSequentialTokens(start, count int) []int {
	out := make([]int, count)
	for i := range out {
		out[i] = start + i
	}
	return out
}

func TestHotPathNext100Bug100_ResolveBlockIDsMidEdgeSplit(t *testing.T) {
	t.Run("multi_segment_incremental_block_mid_edge_split", func(t *testing.T) {
		pool, kvPool := newW10B3PagedPool(t, 64, 16)
		alloc := kvPool.Allocator()

		seg1 := makeSequentialTokens(1, 16)
		seg2 := makeSequentialTokens(101, 16)

		root, _ := pool.Tree.Lookup(nil)
		leaf1, blocks1, err := pool.InsertWithAllocatedTokens(root, seg1)
		if err != nil {
			t.Fatalf("InsertWithAllocatedTokens seg1: %v", err)
		}
		_, blocks2, err := pool.InsertWithAllocatedTokens(leaf1, seg2)
		if err != nil {
			t.Fatalf("InsertWithAllocatedTokens seg2: %v", err)
		}

		query := make([]int, 0, 24)
		query = append(query, seg1...)
		query = append(query, seg2[:8]...)

		tbl, matched, hit, err := pool.BindPrefix(query, "s-split-24")
		if err != nil {
			t.Fatalf("BindPrefix(24) error: %v", err)
		}
		if !hit || matched != 24 {
			t.Fatalf("BindPrefix(24) = (matched=%d, hit=%v), want (24, true)", matched, hit)
		}
		defer func() {
			if err := pool.ReleaseBlockTable(tbl); err != nil {
				t.Fatalf("ReleaseBlockTable: %v", err)
			}
		}()

		if len(tbl.BlockIDs) != 2 || tbl.BlockIDs[0] != blocks1[0] || tbl.BlockIDs[1] != blocks2[0] {
			t.Fatalf("tbl.BlockIDs = %v, want [%d %d]", tbl.BlockIDs, blocks1[0], blocks2[0])
		}
		if _, _, err := pool.GatherBlockTableKV(tbl, 0); err != nil {
			t.Fatalf("GatherBlockTableKV: %v", err)
		}
		b0, err := alloc.GetBlock(blocks1[0])
		if err != nil {
			t.Fatalf("GetBlock(blocks1[0]): %v", err)
		}
		b1, err := alloc.GetBlock(blocks2[0])
		if err != nil {
			t.Fatalf("GetBlock(blocks2[0]): %v", err)
		}
		if b0.RefCount() != 2 || b1.RefCount() != 2 {
			t.Fatalf("refcounts = (%d, %d), want (2, 2)", b0.RefCount(), b1.RefCount())
		}
	})

	t.Run("multi_segment_multi_block_child_mid_edge_split", func(t *testing.T) {
		pool, _ := newW10B3PagedPool(t, 64, 16)

		seg1 := makeSequentialTokens(1, 16)
		seg2 := makeSequentialTokens(101, 32)

		root, _ := pool.Tree.Lookup(nil)
		leaf1, blocks1, err := pool.InsertWithAllocatedTokens(root, seg1)
		if err != nil {
			t.Fatalf("InsertWithAllocatedTokens seg1: %v", err)
		}
		_, blocks2, err := pool.InsertWithAllocatedTokens(leaf1, seg2)
		if err != nil {
			t.Fatalf("InsertWithAllocatedTokens seg2: %v", err)
		}
		if len(blocks2) != 2 {
			t.Fatalf("len(blocks2) = %d, want 2", len(blocks2))
		}

		q24 := append(append([]int(nil), seg1...), seg2[:8]...)
		tbl24, matched24, hit24, err := pool.BindPrefix(q24, "s-split-24-multi")
		if err != nil {
			t.Fatalf("BindPrefix(24) error: %v", err)
		}
		if !hit24 || matched24 != 24 {
			t.Fatalf("BindPrefix(24) = (matched=%d, hit=%v), want (24, true)", matched24, hit24)
		}
		if len(tbl24.BlockIDs) != 2 || tbl24.BlockIDs[0] != blocks1[0] || tbl24.BlockIDs[1] != blocks2[0] {
			t.Fatalf("tbl24.BlockIDs = %v, want [%d %d]", tbl24.BlockIDs, blocks1[0], blocks2[0])
		}
		if err := pool.ReleaseBlockTable(tbl24); err != nil {
			t.Fatalf("ReleaseBlockTable(tbl24): %v", err)
		}

		q40 := append(append([]int(nil), seg1...), seg2[:24]...)
		tbl40, matched40, hit40, err := pool.BindPrefix(q40, "s-split-40-multi")
		if err != nil {
			t.Fatalf("BindPrefix(40) error: %v", err)
		}
		if !hit40 || matched40 != 40 {
			t.Fatalf("BindPrefix(40) = (matched=%d, hit=%v), want (40, true)", matched40, hit40)
		}
		if len(tbl40.BlockIDs) != 3 || tbl40.BlockIDs[0] != blocks1[0] || tbl40.BlockIDs[1] != blocks2[0] || tbl40.BlockIDs[2] != blocks2[1] {
			t.Fatalf("tbl40.BlockIDs = %v, want [%d %d %d]", tbl40.BlockIDs, blocks1[0], blocks2[0], blocks2[1])
		}
		if err := pool.ReleaseBlockTable(tbl40); err != nil {
			t.Fatalf("ReleaseBlockTable(tbl40): %v", err)
		}
	})

	t.Run("double_split_with_divergent_branch_prefers_split_descendant", func(t *testing.T) {
		pool, _ := newW10B3PagedPool(t, 64, 16)

		seg1 := makeSequentialTokens(1, 16)
		seg2 := makeSequentialTokens(101, 16)

		root, _ := pool.Tree.Lookup(nil)
		leaf1, blocks1, err := pool.InsertWithAllocatedTokens(root, seg1)
		if err != nil {
			t.Fatalf("InsertWithAllocatedTokens seg1: %v", err)
		}
		_, blocks2, err := pool.InsertWithAllocatedTokens(leaf1, seg2)
		if err != nil {
			t.Fatalf("InsertWithAllocatedTokens seg2: %v", err)
		}

		q24 := append(append([]int(nil), seg1...), seg2[:8]...)
		mid24, m24 := pool.Tree.Lookup(q24)
		if mid24 == nil || m24 != 24 {
			t.Fatalf("Lookup(24) = (%v, %d), want non-nil and 24", mid24, m24)
		}
		pool.Tree.Done(mid24)

		if _, _, err := pool.InsertWithAllocatedTokens(mid24, makeSequentialTokens(901, 8)); err != nil {
			t.Fatalf("InsertWithAllocatedTokens divergent branch: %v", err)
		}

		q28 := append(append([]int(nil), seg1...), seg2[:12]...)
		mid28, m28 := pool.Tree.Lookup(q28)
		if mid28 == nil || m28 != 28 {
			t.Fatalf("Lookup(28) = (%v, %d), want non-nil and 28", mid28, m28)
		}
		pool.Tree.Done(mid28)

		for i := 0; i < 16; i++ {
			probe24 := append(append([]int(nil), q24...), 7000+i)
			tbl, matched, hit, err := pool.BindPrefix(probe24, "s-double-24")
			if err != nil || !hit || matched != 24 {
				t.Fatalf("iter %d BindPrefix(24) = (matched=%d, hit=%v, err=%v)", i, matched, hit, err)
			}
			if len(tbl.BlockIDs) != 2 || tbl.BlockIDs[0] != blocks1[0] || tbl.BlockIDs[1] != blocks2[0] {
				t.Fatalf("iter %d tbl.BlockIDs = %v, want [%d %d]", i, tbl.BlockIDs, blocks1[0], blocks2[0])
			}
			if err := pool.ReleaseBlockTable(tbl); err != nil {
				t.Fatalf("ReleaseBlockTable: %v", err)
			}
		}

		probe28 := append(append([]int(nil), q28...), 8000)
		tbl28, matched28, hit28, err := pool.BindPrefix(probe28, "s-double-28")
		if err != nil || !hit28 || matched28 != 28 {
			t.Fatalf("BindPrefix(28) = (matched=%d, hit=%v, err=%v)", matched28, hit28, err)
		}
		if len(tbl28.BlockIDs) != 2 || tbl28.BlockIDs[0] != blocks1[0] || tbl28.BlockIDs[1] != blocks2[0] {
			t.Fatalf("tbl28.BlockIDs = %v, want [%d %d]", tbl28.BlockIDs, blocks1[0], blocks2[0])
		}
		if err := pool.ReleaseBlockTable(tbl28); err != nil {
			t.Fatalf("ReleaseBlockTable(tbl28): %v", err)
		}
	})

	t.Run("retracted_descendant_not_bound_after_split", func(t *testing.T) {
		for _, seg2Len := range []int{16, 32} {
			pool, _ := newW10B3PagedPool(t, 64, 16)

			seg1 := makeSequentialTokens(1, 16)
			seg2 := makeSequentialTokens(101, seg2Len)

			root, _ := pool.Tree.Lookup(nil)
			leaf1, _, err := pool.InsertWithAllocatedTokens(root, seg1)
			if err != nil {
				t.Fatalf("InsertWithAllocatedTokens seg1: %v", err)
			}
			leaf2, blocks2, err := pool.InsertWithAllocatedTokens(leaf1, seg2)
			if err != nil {
				t.Fatalf("InsertWithAllocatedTokens seg2: %v", err)
			}

			pool.RetractPublishedHash(leaf2)

			q24 := append(append([]int(nil), seg1...), seg2[:8]...)
			mid24, m24 := pool.Tree.Lookup(q24)
			if mid24 == nil || m24 != 24 {
				t.Fatalf("Lookup(24) = (%v, %d), want non-nil and 24", mid24, m24)
			}
			pool.Tree.Done(mid24)

			for _, id := range pool.ResolveBlockIDs(mid24) {
				for _, retractedID := range blocks2 {
					if id == retractedID {
						t.Fatalf("ResolveBlockIDs(mid24) leaked retracted block %d", retractedID)
					}
				}
			}
			if _, _, hit, err := pool.BindPrefix(q24, "s-retracted"); hit && err == nil {
				t.Fatalf("BindPrefix(q24) unexpectedly hit with retracted descendant")
			}
		}
	})
}
