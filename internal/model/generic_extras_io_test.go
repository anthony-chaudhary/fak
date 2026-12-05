package model

import (
	"errors"
	"math"
	"sync"
	"testing"
)

func TestDevicePlacementPlanMultiModel(t *testing.T) {
	specs := []struct {
		name string
		spec DeviceWorkspaceSpec
	}{
		{
			name: "minimax-m4",
			spec: DeviceWorkspaceSpec{
				NumLayers:      32,
				MaxSeq:         4096,
				BlockSize:      64,
				HeadDim:        128,
				NumHeads:       32,
				ValueDim:       128,
				IndexHeadDim:   64,
				CompressFactor: 4,
				PDLEnvVar:      "FAK_M4_PDL",
			},
		},
		{
			name: "qwen3.8-longctx",
			spec: DeviceWorkspaceSpec{
				NumLayers:      48,
				MaxSeq:         8192,
				BlockSize:      128,
				HeadDim:        128,
				NumHeads:       64,
				ValueDim:       128,
				IndexHeadDim:   32,
				CompressFactor: 8,
				PDLEnvVar:      "FAK_QWEN38_PDL",
			},
		},
	}

	for _, tc := range specs {
		t.Run(tc.name, func(t *testing.T) {
			plan := NewDevicePlacementPlan(tc.spec)
			if plan.NumLayers != tc.spec.NumLayers || plan.MaxSeq != tc.spec.MaxSeq {
				t.Fatalf("unexpected plan header: %+v", plan)
			}
			wantBlocks := (tc.spec.MaxSeq + tc.spec.BlockSize - 1) / tc.spec.BlockSize
			if plan.MaxBlocks != wantBlocks {
				t.Fatalf("MaxBlocks=%d want %d", plan.MaxBlocks, wantBlocks)
			}
			wantTotal := plan.SharedKVBytes + plan.IndexKeyBytes + plan.CompIndexKeyBytes + plan.ScratchBytes
			if plan.WorkspaceBytes != wantTotal || plan.WorkspaceBytes <= 0 {
				t.Fatalf("WorkspaceBytes=%d want %d", plan.WorkspaceBytes, wantTotal)
			}
		})
	}
}

func TestHybridPagedSwapAndGPUDirectDescriptorMultiModel(t *testing.T) {
	qwenCfg := qwen35HybridTestCfg()

	jambaCfg := Config{
		NumLayers:             2,
		NumHeads:              2,
		NumKVHeads:            2,
		HeadDim:               4,
		LinearNumKeyHeads:     1,
		LinearNumValueHeads:   1,
		LinearKeyHeadDim:      2,
		LinearValueHeadDim:    2,
		LinearConvKernelDim:   2,
		FullAttentionInterval: 2,
		LayerTypes:            []string{"linear_attention", "full_attention"},
	}

	cases := []struct {
		name string
		cfg  Config
		swap *HybridPagedSwap
	}{
		{
			name: "qwen3.5-hybrid",
			cfg:  qwenCfg,
			swap: qwenHybridPagedSwap,
		},
		{
			name: "jamba-hybrid",
			cfg:  jambaCfg,
			swap: NewHybridPagedSwap(HybridPagedSwapSpec{
				Family: "jamba-hybrid",
				Magic:  "FAKJMB01",
				SliceableLayers: func(c Config) []int {
					return []int{1}
				},
			}),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := NewKVCache(tc.cfg)
			if c.linear == nil {
				c.linear = &linearAttnCache{layers: make([]linearAttnLayerState, tc.cfg.NumLayers)}
			}
			stride := tc.cfg.NumKVHeads * tc.cfg.HeadDim
			tokens := 3
			c.pos = []int{0, 1, 2}
			fullLayers := tc.swap.spec.SliceableLayers(tc.cfg)
			for _, l := range fullLayers {
				c.K[l] = make([]float32, tokens*stride)
				c.Kraw[l] = make([]float32, tokens*stride)
				c.V[l] = make([]float32, tokens*stride)
				for i := range c.K[l] {
					c.K[l][i] = float32(i + l + 1)
					c.Kraw[l][i] = float32(i + l + 2)
					c.V[l][i] = float32(i + l + 3)
				}
			}
			for l := 0; l < tc.cfg.NumLayers; l++ {
				if tc.cfg.LayerTypes[l] == "linear_attention" {
					_, _, _, _, _, _, convDim := tc.cfg.linearAttnDims()
					c.linear.layers[l].conv = [][]float32{make([]float32, convDim)}
					c.linear.layers[l].conv[0][0] = float32(l + 10)
					c.linear.layers[l].recurrent = make([][]float32, tc.cfg.LinearNumValueHeads)
					for h := range c.linear.layers[l].recurrent {
						row := make([]float32, tc.cfg.LinearKeyHeadDim*tc.cfg.LinearValueHeadDim)
						row[0] = float32(l*10 + h + 1)
						c.linear.layers[l].recurrent[h] = row
					}
				}
			}

			blob, err := tc.swap.ToHost(c, 2)
			if err != nil {
				t.Fatalf("ToHost failed: %v", err)
			}
			restored, err := tc.swap.FromHost(tc.cfg, blob)
			if err != nil {
				t.Fatalf("FromHost failed: %v", err)
			}
			if restored.Len() != tokens {
				t.Fatalf("restored len=%d want %d", restored.Len(), tokens)
			}
			for _, l := range fullLayers {
				if restored.K[l][0] != c.K[l][0] || restored.V[l][len(c.V[l])-1] != c.V[l][len(c.V[l])-1] {
					t.Fatalf("layer %d KV mismatch after restore", l)
				}
			}

			desc := (&Qwen38GPUDirectDescriptor{
				Magic:             tc.swap.spec.Magic,
				SessionID:         "sess-" + tc.name,
				TokenCount:        tokens,
				BlockTokens:       2,
				Stride:            stride,
				FullLayers:        fullLayers,
				KVBlocks:          []NVMeBlockMapping{{BlockIndex: 0, NVMeLBA: 100, SizeBytes: 256}},
				GDNConvBytes:      64,
				GDNRecurrentBytes: 128,
			}).ToGPUDirectKVDescriptor(tc.name)
			if desc.StagingCopyCount() != 0 {
				t.Fatalf("StagingCopyCount=%d want 0", desc.StagingCopyCount())
			}
			if desc.TotalBytes() != 256+64+128 {
				t.Fatalf("TotalBytes=%d want 448", desc.TotalBytes())
			}
		})
	}
}

type memAsyncKVStore struct {
	mu     sync.Mutex
	blocks map[uint64][]byte
	closed bool
}

func (s *memAsyncKVStore) Prefetch(int, []int) error { return nil }

func (s *memAsyncKVStore) GetBlock(layer, blockID int) ([]byte, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	b, ok := s.blocks[mflashKey(layer, blockID)]
	if !ok {
		return nil, errors.New("missing block")
	}
	return append([]byte(nil), b...), nil
}

func (s *memAsyncKVStore) EvictHot(int, int) {}

func (s *memAsyncKVStore) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closed = true
	return nil
}

func TestFP4MoELRUAndAsyncKVPackerMultiModel(t *testing.T) {
	families := []struct {
		name      string
		cfg       FP4MoELRUConfig
		blockToks int
		headDim   int
	}{
		{
			name:      "minimax-m4",
			cfg:       FP4MoELRUConfig{BlockSize: 16, PinnedCap: 2, LRUCap: 2, NumExperts: 384, TopK: 4},
			blockToks: 4,
			headDim:   8,
		},
		{
			name:      "deepseek-v4",
			cfg:       FP4MoELRUConfig{BlockSize: 32, PinnedCap: 1, LRUCap: 3, NumExperts: 256, TopK: 8},
			blockToks: 2,
			headDim:   16,
		},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			var q FP4MoEQuantizer = NewFP4BlockQuantizer(fam.cfg.BlockSize)
			if q.BlockSize() != fam.cfg.BlockSize {
				t.Fatalf("BlockSize=%d want %d", q.BlockSize(), fam.cfg.BlockSize)
			}
			src := make([]float32, fam.cfg.BlockSize*2)
			for i := range src {
				src[i] = float32(i%7-3) * 0.5
			}
			codes, scales := q.Quantize(src)
			dst := q.Dequantize(codes, scales, len(src))
			if len(dst) != len(src) {
				t.Fatalf("dequant len=%d want %d", len(dst), len(src))
			}
			for i := range src {
				if math.Abs(float64(dst[i]-src[i])) > 0.35 {
					t.Fatalf("idx %d: got %f want %f", i, dst[i], src[i])
				}
			}

			var ring ExpertLRU = NewFP4MoELRURing(fam.cfg)
			if !ring.Pin(0, 1) {
				t.Fatalf("Pin failed")
			}
			ring.PrefetchBatch(0, []int{2, 3})
			if !ring.Acquire(0, 1) || !ring.Acquire(0, 2) {
				t.Fatalf("expected hits on pinned/prefetched experts")
			}
			if ring.Stats().Hits != 2 {
				t.Fatalf("hits=%d want 2", ring.Stats().Hits)
			}

			kv := make([]float32, fam.blockToks*fam.headDim)
			for i := range kv {
				kv[i] = float32(i-8) * 0.25
			}
			store := &memAsyncKVStore{blocks: make(map[uint64][]byte)}
			var packer AsyncKVPacker
			asyncKV, err := NewAsyncKVPrefetcher(store, 4)
			if err != nil {
				t.Fatalf("NewAsyncKVPrefetcher failed: %v", err)
			}
			packer = asyncKV
			defer packer.Close()

			packed, scale := packer.Pack(kv, fam.blockToks, fam.headDim)
			store.blocks[mflashKey(0, 1)] = packed
			packer.PrefetchAsync(0, []int{1})
			gotPacked, err := packer.WaitAndGetBlock(0, 1)
			if err != nil {
				t.Fatalf("WaitAndGetBlock failed: %v", err)
			}
			unpacked := packer.Unpack(gotPacked, scale)
			if len(unpacked) != len(kv) {
				t.Fatalf("unpacked len=%d want %d", len(unpacked), len(kv))
			}
		})
	}
}

func TestLinearStatePrefixCacheAndDenseSnapshotMultiModel(t *testing.T) {
	families := []struct {
		name       string
		capacity   int
		pageTokens int
		layers     int
	}{
		{name: "gdn-qwen3.8", capacity: 2, pageTokens: 16, layers: 2},
		{name: "mamba2-hybrid", capacity: 3, pageTokens: 8, layers: 4},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			cache := NewLinearStatePrefixCache(LinearStatePrefixCacheConfig{
				ModelFamily: fam.name,
				Capacity:    fam.capacity,
			})
			if cache.ModelFamily() != fam.name {
				t.Fatalf("ModelFamily=%q want %q", cache.ModelFamily(), fam.name)
			}
			snap := LinearStateSnapshot{
				Layers: []LinearLayerState{{Layer: 0, Conv: []float32{1, 2}, Recurrent: []float32{3, 4}}},
			}
			if err := cache.Put("s1", []int{10, 20}, snap); err != nil {
				t.Fatalf("Put failed: %v", err)
			}
			if err := cache.Put("s1", []int{10}, snap); !errors.Is(err, ErrBackwardRewind) {
				t.Fatalf("expected ErrBackwardRewind, got %v", err)
			}
			if err := cache.Put("s1", []int{10, 99}, snap); !errors.Is(err, ErrPrefixDivergence) {
				t.Fatalf("expected ErrPrefixDivergence, got %v", err)
			}
			if err := cache.Put("s1", []int{10, 20, 30}, snap); err != nil {
				t.Fatalf("extend Put failed: %v", err)
			}
			got, ok := cache.Get("s1", []int{10, 20, 30, 40})
			if !ok || len(got.TokenIDs) != 3 {
				t.Fatalf("expected prefix hit, got ok=%v len=%d", ok, len(got.TokenIDs))
			}

			denseCfg := Config{NumLayers: fam.layers, NumHeads: 2, NumKVHeads: 2, HeadDim: 4}
			kv := NewKVCache(denseCfg)
			stride := denseCfg.NumKVHeads * denseCfg.HeadDim
			kv.pos = []int{0, 1}
			kv.lineage.ids = []uint32{10, 20}
			for l := 0; l < denseCfg.NumLayers; l++ {
				kv.K[l] = make([]float32, 2*stride)
				kv.Kraw[l] = make([]float32, 2*stride)
				kv.V[l] = make([]float32, 2*stride)
			}
			plan, ok := PlanDensePrefixCaptureWithPageTokens(kv, nil, fam.pageTokens)
			if !ok || plan == nil {
				t.Fatalf("PlanDensePrefixCaptureWithPageTokens failed")
			}
			captured := plan.Capture()
			if captured == nil {
				t.Fatalf("Capture returned nil")
			}
			mat := captured.Materialize()
			if mat == nil || mat.Len() != 2 {
				t.Fatalf("Materialize failed")
			}
			captured.Free()
		})
	}
}
