package quantmatrix

import "testing"

func TestModelOptimizer15LearnedKVEvictionHardThreshold(t *testing.T) {
	ctrl, err := NewDMSEvictionController(DMSEvictionConfig{
		NumLayers:      1,
		NumHeads:       2,
		HeadDim:        2,
		Threshold:      0.5,
		UseSigmoid:     true,
		PreserveSink:   1,
		PreserveRecent: 1,
		Adapters: [][]DMSHeadEvictionAdapter{
			{
				{Weight: []float64{2.0, 0.0}, Bias: 0.0},
				{Weight: []float64{0.0, 2.0}, Bias: 0.0},
			},
		},
	})
	if err != nil {
		t.Fatalf("NewDMSEvictionController failed: %v", err)
	}

	// Token 0: negative logit, but protected by PreserveSink=1.
	// Token 1: negative logit (-4 -> sigmoid < 0.5) -> evicted.
	// Token 2: positive logit (+4 -> sigmoid > 0.5) -> kept.
	// Token 3: negative logit, but protected by PreserveRecent=1.
	seq := [][]float64{
		{-2.0, 0.0},
		{-2.0, 0.0},
		{2.0, 0.0},
		{-2.0, 0.0},
	}
	mask0, scores0, err := ctrl.DecideKeepMask(0, 0, seq)
	if err != nil {
		t.Fatalf("DecideKeepMask failed: %v", err)
	}
	want := []bool{true, false, true, true}
	for i := range want {
		if mask0[i] != want[i] {
			t.Fatalf("pos %d: expected keep=%v (score=%.3f), got %v", i, want[i], scores0[i], mask0[i])
		}
	}
}

func TestModelOptimizer15EvaluateAndEvictPagedTable(t *testing.T) {
	ctrl, err := NewDMSEvictionController(DMSEvictionConfig{
		NumLayers: 1,
		NumHeads:  2,
		HeadDim:   2,
		Threshold: 0.0,
		Adapters: [][]DMSHeadEvictionAdapter{
			{
				{Weight: []float64{1.0, 0.0}, Bias: 0.0},
				{Weight: []float64{0.0, 1.0}, Bias: 0.0},
			},
		},
	})
	if err != nil {
		t.Fatalf("NewDMSEvictionController failed: %v", err)
	}

	tbl, err := NewDMSPagedBlockTable(DMSPagedCacheConfig{
		NumLayers:         1,
		BlockSize:         2,
		MaxBlocksPerLayer: 8,
	})
	if err != nil {
		t.Fatalf("NewDMSPagedBlockTable failed: %v", err)
	}
	if err := tbl.AllocateSeq(7, 6); err != nil {
		t.Fatalf("AllocateSeq failed: %v", err)
	}

	// Only token 0 and token 5 have >= 0 on at least one head -> 4 evicted, 2 kept (1 block, frees 2 blocks).
	head0 := [][]float64{{1, 0}, {-1, 0}, {-2, 0}, {-3, 0}, {-4, 0}, {-1, 0}}
	head1 := [][]float64{{0, -1}, {0, -1}, {0, -2}, {0, -3}, {0, -4}, {0, 1}}
	evicted, freed, err := ctrl.EvaluateAndEvictLayer(tbl, 7, 0, [][][]float64{head0, head1})
	if err != nil {
		t.Fatalf("EvaluateAndEvictLayer failed: %v", err)
	}
	if evicted != 4 || freed != 2 {
		t.Fatalf("expected evicted=4 freed=2, got evicted=%d freed=%d", evicted, freed)
	}
}
