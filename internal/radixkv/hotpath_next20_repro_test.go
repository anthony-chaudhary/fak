package radixkv

import (
	"context"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func newReproPagedPool(t *testing.T, totalPages, tokensPerPage int) (*PagedRadixKVPool, *ctxmmu.KVPool) {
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

func TestBug6MultiSegmentResolveBlockIDs(t *testing.T) {
	t.Run("multi_segment_insert_with_allocated_tokens_preserves_ancestor_blocks", func(t *testing.T) {
		pool, _ := newReproPagedPool(t, 64, 16)

		p1 := make([]int, 16)
		p2 := make([]int, 16)
		for i := range p1 {
			p1[i] = i + 1
			p2[i] = i + 101
		}

		root, _ := pool.Tree.Lookup(nil)
		leaf1, blocks1, err := pool.InsertWithAllocatedTokens(root, p1)
		if err != nil {
			t.Fatalf("InsertWithAllocatedTokens p1: %v", err)
		}
		leaf2, blocks2, err := pool.InsertWithAllocatedTokens(leaf1, p2)
		if err != nil {
			t.Fatalf("InsertWithAllocatedTokens p2: %v", err)
		}
		if leaf2.plen != 32 {
			t.Fatalf("leaf2.plen = %d, want 32", leaf2.plen)
		}

		full := append(append([]int(nil), p1...), p2...)
		tbl, matched, hit, err := pool.BindPrefix(full, "s1")
		if err != nil {
			t.Fatalf("BindPrefix: %v", err)
		}
		if !hit || matched != 32 {
			t.Fatalf("BindPrefix = (matched=%d, hit=%v), want (32, true)", matched, hit)
		}
		defer func() { _ = pool.ReleaseBlockTable(tbl) }()

		if len(tbl.BlockIDs) != 2 {
			t.Fatalf("len(tbl.BlockIDs) = %d, want 2 (blocks1=%v, blocks2=%v, got=%v)", len(tbl.BlockIDs), blocks1, blocks2, tbl.BlockIDs)
		}
		if tbl.BlockIDs[0] != blocks1[0] || tbl.BlockIDs[1] != blocks2[0] {
			t.Fatalf("tbl.BlockIDs = %v, want [%d %d]", tbl.BlockIDs, blocks1[0], blocks2[0])
		}

		if _, _, err := pool.GatherBlockTableKV(tbl, 0); err != nil {
			t.Fatalf("GatherBlockTableKV(tbl, 0): %v", err)
		}
	})
}

func TestBug7EvictNodePagedUnattachedOrRoot(t *testing.T) {
	t.Run("evict_root_is_noop_and_preserves_subtree_blocks", func(t *testing.T) {
		pool, kvPool := newReproPagedPool(t, 64, 16)
		alloc := kvPool.Allocator()

		tokens := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
		root, _ := pool.Tree.Lookup(nil)
		leaf, blocks, err := pool.InsertWithAllocatedTokens(root, tokens)
		if err != nil {
			t.Fatalf("InsertWithAllocatedTokens: %v", err)
		}

		freed, err := pool.EvictNodePaged(root)
		if err != nil {
			t.Fatalf("EvictNodePaged(root): %v", err)
		}
		if freed != 0 {
			t.Fatalf("EvictNodePaged(root) freed = %d, want 0", freed)
		}
		if !pool.Tree.nodeAttached(leaf) {
			t.Fatalf("leaf unexpectedly detached after EvictNodePaged(root)")
		}
		if got := pool.GetNodeBlocks(leaf); len(got) != len(blocks) {
			t.Fatalf("GetNodeBlocks(leaf) = %v, want %v", got, blocks)
		}
		blk, err := alloc.GetBlock(blocks[0])
		if err != nil {
			t.Fatalf("GetBlock(%d): %v", blocks[0], err)
		}
		if ref := blk.RefCount(); ref != 1 {
			t.Fatalf("blk.RefCount() = %d, want 1", ref)
		}
	})
}

func TestHotpathNext20_Backfill24_CoalesceNSTreeLock(t *testing.T) {
	t.Run("coalesce_ns_reads_node_kv_and_logits_under_tree_lock", func(t *testing.T) {
		m := newSyntheticTiny()
		tree := New(0)
		var mu sync.Mutex
		g := NewPrefixFlightGroupWithLocker(tree, &mu)

		prefix := seq(1, 8)
		sess := m.NewSession()
		logits := sess.Prefill(prefix)

		root, _ := tree.Lookup(nil)
		boundary := tree.InsertWithLogits(root, prefix, sess.Cache, logits)
		if boundary == nil {
			t.Fatalf("InsertWithLogits returned nil boundary")
		}
		defer tree.Done(boundary)

		const iters = 300
		var wg sync.WaitGroup
		wg.Add(2)

		go func() {
			defer wg.Done()
			ctx := context.Background()
			for i := 0; i < iters; i++ {
				kv, gotLogits, _, err := g.CoalesceNS(ctx, "", prefix, func(context.Context) (*model.KVCache, []float32, error) {
					return nil, nil, nil
				})
				if err != nil {
					t.Errorf("CoalesceNS error: %v", err)
					return
				}
				if kv == nil || len(gotLogits) == 0 {
					t.Errorf("CoalesceNS returned empty payload: kv=%v logits=%d", kv, len(gotLogits))
					return
				}
			}
		}()

		go func() {
			defer wg.Done()
			updated := append([]float32(nil), logits...)
			for i := 0; i < iters; i++ {
				updated[0] = float32(i + 1)
				mu.Lock()
				tree.InsertWithLogits(boundary, nil, nil, updated)
				mu.Unlock()
			}
		}()

		wg.Wait()
	})
}
