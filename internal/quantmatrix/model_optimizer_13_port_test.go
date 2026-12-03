package quantmatrix

import "testing"

func TestModelOptimizer13PreallocateResizeAndEvict(t *testing.T) {
	tbl, err := NewDMSPagedBlockTable(DMSPagedCacheConfig{
		NumLayers:           2,
		BlockSize:           4,
		InitialBlocksPerSeq: 2,
		MaxBlocksPerLayer:   8,
	})
	if err != nil {
		t.Fatalf("NewDMSPagedBlockTable failed: %v", err)
	}

	if err := tbl.AllocateSeq(101, 5); err != nil {
		t.Fatalf("AllocateSeq failed: %v", err)
	}
	blocks, live, err := tbl.SeqBlocks(101, 0)
	if err != nil {
		t.Fatalf("SeqBlocks failed: %v", err)
	}
	if len(blocks) != 2 || live != 5 {
		t.Fatalf("expected 2 preallocated blocks and 5 live tokens, got len=%d live=%d", len(blocks), live)
	}

	// Grow layer 0 to 13 tokens -> needs ceil(13/4) = 4 blocks.
	if err := tbl.EnsureCapacity(101, 0, 13); err != nil {
		t.Fatalf("EnsureCapacity failed: %v", err)
	}
	used, free, liveTotal, err := tbl.LayerStats(0)
	if err != nil {
		t.Fatalf("LayerStats failed: %v", err)
	}
	if used != 4 || free != 4 || liveTotal != 13 {
		t.Fatalf("expected used=4 free=4 live=13, got used=%d free=%d live=%d", used, free, liveTotal)
	}

	// Evict 9 of 13 tokens on layer 0 -> 4 tokens remain -> needs 1 block, frees 3 blocks.
	keepMask := make([]bool, 13)
	for i := 0; i < 4; i++ {
		keepMask[i] = true
	}
	evicted, freed, err := tbl.FastUpdateEvict(101, 0, keepMask)
	if err != nil {
		t.Fatalf("FastUpdateEvict failed: %v", err)
	}
	if evicted != 9 || freed != 3 {
		t.Fatalf("expected evicted=9 freed=3, got evicted=%d freed=%d", evicted, freed)
	}
	used, free, liveTotal, err = tbl.LayerStats(0)
	if err != nil {
		t.Fatalf("LayerStats after evict failed: %v", err)
	}
	if used != 1 || free != 7 || liveTotal != 4 {
		t.Fatalf("expected used=1 free=7 live=4, got used=%d free=%d live=%d", used, free, liveTotal)
	}

	if err := tbl.FreeSeq(101); err != nil {
		t.Fatalf("FreeSeq failed: %v", err)
	}
	used, free, liveTotal, err = tbl.LayerStats(0)
	if err != nil || used != 0 || free != 8 || liveTotal != 0 {
		t.Fatalf("expected all blocks freed, got used=%d free=%d live=%d err=%v", used, free, liveTotal, err)
	}
}

func TestModelOptimizer13RollbackOnOOMAndErrors(t *testing.T) {
	tbl, err := NewDMSPagedBlockTable(DMSPagedCacheConfig{
		NumLayers:         2,
		BlockSize:         4,
		MaxBlocksPerLayer: 2,
	})
	if err != nil {
		t.Fatalf("NewDMSPagedBlockTable failed: %v", err)
	}
	// Requesting 12 tokens (3 blocks) exceeds MaxBlocksPerLayer=2; layer 0 must not leak.
	if err := tbl.AllocateSeq(1, 12); err == nil {
		t.Fatal("expected OOM error")
	}
	used, free, _, err := tbl.LayerStats(0)
	if err != nil || used != 0 || free != 2 {
		t.Fatalf("expected clean rollback on OOM, got used=%d free=%d err=%v", used, free, err)
	}
}
