package radixkv

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func newW4B1TestPool(t *testing.T, totalPages, tokensPerPage int) (*PagedRadixKVPool, *ctxmmu.KVPool) {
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

func TestHotPathNext100Bug102_BindPrefixMissLeaksRootLease(t *testing.T) {
	pool, _ := newW4B1TestPool(t, 16, 4)

	_, matched, hit, err := pool.BindPrefix([]int{1, 2, 3}, "s1")
	if err != nil {
		t.Fatalf("BindPrefix returned unexpected error: %v", err)
	}
	if hit || matched != 0 {
		t.Fatalf("expected miss (hit=false, matched=0), got hit=%v matched=%d", hit, matched)
	}
	if got := pool.Tree.root.refs; got != 0 {
		t.Fatalf("pool.Tree.root.refs = %d after BindPrefix miss, want 0", got)
	}

	if chain := pool.ResolvePublishedChain([]int{1, 2, 3}); chain != nil {
		t.Fatalf("expected nil chain on miss, got %v", chain)
	}
	if got := pool.Tree.root.refs; got != 0 {
		t.Fatalf("pool.Tree.root.refs = %d after ResolvePublishedChain miss, want 0", got)
	}
}

func TestHotPathNext100Bug103_BindOverwriteLeaksPriorBlockRefs(t *testing.T) {
	pool, kvPool := newW4B1TestPool(t, 16, 4)
	tokens := []int{1, 2, 3, 4}

	boundary, _ := pool.Tree.Lookup(nil)
	leaf, blocks, err := pool.InsertWithAllocatedTokens(boundary, tokens)
	if err != nil {
		t.Fatalf("InsertWithAllocatedTokens failed: %v", err)
	}
	if leaf == nil || len(blocks) != 1 {
		t.Fatalf("expected 1 block and non-nil leaf, got leaf=%v blocks=%v", leaf, blocks)
	}

	if _, matched, hit, err := pool.BindPrefix(tokens, "s1"); err != nil || !hit || matched != len(tokens) {
		t.Fatalf("first BindPrefix failed: matched=%d hit=%v err=%v", matched, hit, err)
	}
	if _, matched, hit, err := pool.BindPrefix(tokens, "s1"); err != nil || !hit || matched != len(tokens) {
		t.Fatalf("second BindPrefix failed: matched=%d hit=%v err=%v", matched, hit, err)
	}

	if err := pool.ReleaseStream("s1"); err != nil {
		t.Fatalf("ReleaseStream failed: %v", err)
	}

	alloc := kvPool.Allocator()
	blk, err := alloc.GetBlock(blocks[0])
	if err != nil {
		t.Fatalf("GetBlock failed: %v", err)
	}
	if got := blk.RefCount(); got != 1 {
		t.Fatalf("block %d refcount = %d after ReleaseStream, want 1 (tree-only)", blocks[0], got)
	}

	if _, err := pool.BindNode(leaf, "s2"); err != nil {
		t.Fatalf("first BindNode failed: %v", err)
	}
	if _, err := pool.BindNode(leaf, "s2"); err != nil {
		t.Fatalf("second BindNode failed: %v", err)
	}
	if err := pool.ReleaseStream("s2"); err != nil {
		t.Fatalf("ReleaseStream s2 failed: %v", err)
	}
	if got := blk.RefCount(); got != 1 {
		t.Fatalf("block %d refcount = %d after BindNode overwrite + ReleaseStream, want 1", blocks[0], got)
	}
}

func TestHotPathNext100Bug104_EvictPrefixPagedMissAndPartial(t *testing.T) {
	pool, _ := newW4B1TestPool(t, 16, 4)

	evicted, err := pool.EvictPrefixPaged([]int{99})
	if err != nil {
		t.Fatalf("EvictPrefixPaged on empty pool failed: %v", err)
	}
	if evicted != 0 {
		t.Fatalf("expected 0 evicted on miss, got %d", evicted)
	}
	if got := pool.Tree.root.refs; got != 0 {
		t.Fatalf("pool.Tree.root.refs = %d after EvictPrefixPaged miss, want 0", got)
	}

	tokens := []int{1, 2, 3}
	boundary, _ := pool.Tree.Lookup(nil)
	if _, _, err := pool.InsertWithAllocatedTokens(boundary, tokens); err != nil {
		t.Fatalf("InsertWithAllocatedTokens failed: %v", err)
	}

	evicted, err = pool.EvictPrefixPaged([]int{1, 2, 3, 4, 5})
	if err != nil {
		t.Fatalf("EvictPrefixPaged partial failed: %v", err)
	}
	if evicted != 0 {
		t.Fatalf("expected 0 evicted when query extends past cached prefix, got %d", evicted)
	}

	_, matched, hit, err := pool.BindPrefix(tokens, "s1")
	if err != nil || !hit || matched != len(tokens) {
		t.Fatalf("expected [1,2,3] to remain cached after uncached-suffix EvictPrefixPaged, got matched=%d hit=%v err=%v", matched, hit, err)
	}
	if err := pool.ReleaseStream("s1"); err != nil {
		t.Fatalf("ReleaseStream failed: %v", err)
	}
}
