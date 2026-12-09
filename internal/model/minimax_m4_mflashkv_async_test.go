package model

import (
	"bytes"
	"math"
	"path/filepath"
	"sync"
	"testing"
)

func TestMiniMaxM4FP8BlockCodec(t *testing.T) {
	const (
		blockTokens = 16
		headDim     = 256
		n           = blockTokens * headDim
	)
	src := make([]float32, n)
	for i := range src {
		src[i] = float32(math.Sin(float64(i)*0.037)*3.5 + math.Cos(float64(i)*0.011)*1.2)
	}
	packed, scale := PackMSA2FP8Block(src, blockTokens, headDim)
	if len(packed) != n {
		t.Fatalf("len(packed) = %d, want blockTokens*headDim = %d", len(packed), n)
	}
	if scale <= 0 {
		t.Fatalf("scale = %v, want > 0", scale)
	}
	got := UnpackMSA2FP8Block(packed, scale)
	if len(got) != n {
		t.Fatalf("len(unpacked) = %d, want %d", len(got), n)
	}
	var maxErr, dot, normA, normB float64
	for i := range src {
		a, b := float64(src[i]), float64(got[i])
		if d := math.Abs(a - b); d > maxErr {
			maxErr = d
		}
		dot += a * b
		normA += a * a
		normB += b * b
	}
	cos := dot / (math.Sqrt(normA) * math.Sqrt(normB))
	if cos < 0.999 {
		t.Fatalf("cosine = %.6f < 0.999 (maxErr=%.6f)", cos, maxErr)
	}
	t.Logf("packed=%dB scale=%.6f maxErr=%.6f cosine=%.6f", len(packed), scale, maxErr, cos)
}

func TestMiniMaxM4AsyncMFlashKVLookahead(t *testing.T) {
	const (
		numLayers    = 8
		blocksPerLyr = 6
		blockTokens  = 16
		headDim      = 256
		maxHot       = 16
	)
	path := filepath.Join(t.TempDir(), "mflashkv_async.bin")
	store, err := NewMFlashKVStore(path, numLayers, blockTokens, headDim, 1)
	if err != nil {
		t.Fatalf("NewMFlashKVStore: %v", err)
	}
	defer store.Close()

	expected := make(map[uint64][]byte, numLayers*blocksPerLyr)
	for l := 0; l < numLayers; l++ {
		for b := 0; b < blocksPerLyr; b++ {
			kv := make([]float32, blockTokens*headDim)
			for i := range kv {
				kv[i] = float32(l*100+b) + float32(i)*0.001
			}
			page, _ := PackMSA2FP8Block(kv, blockTokens, headDim)
			if err := store.PutBlock(l, b, page); err != nil {
				t.Fatalf("PutBlock(%d,%d): %v", l, b, err)
			}
			expected[mflashKey(l, b)] = page
		}
	}

	asyncKV, err := NewAsyncMFlashKV(store, maxHot)
	if err != nil {
		t.Fatalf("NewAsyncMFlashKV: %v", err)
	}
	defer asyncKV.Close()

	blockIDs := []int{0, 1, 2, 3}
	asyncKV.PrefetchAsync(0, blockIDs)
	asyncKV.PrefetchAsync(1, blockIDs)

	for l := 0; l < numLayers; l++ {
		if l+2 < numLayers {
			asyncKV.PrefetchAsync(l+2, blockIDs)
		}
		for _, b := range blockIDs {
			got, err := asyncKV.WaitAndGetBlock(l, b)
			if err != nil {
				t.Fatalf("WaitAndGetBlock(%d,%d): %v", l, b, err)
			}
			want := expected[mflashKey(l, b)]
			if !bytes.Equal(got, want) {
				t.Fatalf("WaitAndGetBlock(%d,%d) payload mismatch", l, b)
			}
			if hl := asyncKV.HotLen(); hl > maxHot {
				t.Fatalf("HotLen = %d > maxHot %d", hl, maxHot)
			}
		}
	}

	st := asyncKV.Stats()
	if st.WaitMisses != 0 {
		t.Fatalf("WaitMisses = %d, want 0 (100%% hit rate)", st.WaitMisses)
	}
	if st.WaitHits != uint64(numLayers*len(blockIDs)) {
		t.Fatalf("WaitHits = %d, want %d", st.WaitHits, numLayers*len(blockIDs))
	}
	if st.Evictions == 0 {
		t.Fatalf("Evictions = 0, want > 0 for %d blocks with maxHot=%d", numLayers*len(blockIDs), maxHot)
	}

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for l := 0; l < numLayers; l++ {
				if l+2 < numLayers {
					asyncKV.PrefetchAsync(l+2, []int{4, 5})
				}
				for _, b := range []int{4, 5} {
					got, err := asyncKV.WaitAndGetBlock(l, b)
					if err != nil {
						t.Errorf("goroutine %d WaitAndGetBlock(%d,%d): %v", id, l, b, err)
						return
					}
					if !bytes.Equal(got, expected[mflashKey(l, b)]) {
						t.Errorf("goroutine %d payload mismatch (%d,%d)", id, l, b)
						return
					}
				}
			}
		}(g)
	}
	wg.Wait()

	if hl := asyncKV.HotLen(); hl > maxHot {
		t.Fatalf("concurrent HotLen = %d > maxHot %d", hl, maxHot)
	}
}

func BenchmarkMiniMaxM4MFlashKVAsync(b *testing.B) {
	const (
		numBlocks   = 128
		blockTokens = 16
		headDim     = 256
		maxHot      = 64
	)
	raw := make([][]float32, numBlocks)
	for i := 0; i < numBlocks; i++ {
		kv := make([]float32, blockTokens*headDim)
		for j := range kv {
			kv[j] = float32(math.Sin(float64(i*17+j) * 0.01))
		}
		raw[i] = kv
	}

	path := filepath.Join(b.TempDir(), "bench_mflashkv.bin")
	store, err := NewMFlashKVStore(path, 1, blockTokens, headDim, 1)
	if err != nil {
		b.Fatalf("NewMFlashKVStore: %v", err)
	}
	defer store.Close()

	for i := 0; i < numBlocks; i++ {
		page, _ := PackMSA2FP8Block(raw[i], blockTokens, headDim)
		if err := store.PutBlock(0, i, page); err != nil {
			b.Fatalf("PutBlock(%d): %v", i, err)
		}
	}

	asyncKV, err := NewAsyncMFlashKV(store, maxHot)
	if err != nil {
		b.Fatalf("NewAsyncMFlashKV: %v", err)
	}
	defer asyncKV.Close()

	b.ReportAllocs()
	b.ResetTimer()
	for iter := 0; iter < b.N; iter++ {
		for i := 0; i < numBlocks; i++ {
			_, _ = PackMSA2FP8Block(raw[i], blockTokens, headDim)
		}
		asyncKV.PrefetchAsync(0, []int{0, 1})
		for i := 0; i < numBlocks; i++ {
			if i+2 < numBlocks {
				asyncKV.PrefetchAsync(0, []int{i + 2})
			}
			if _, err := asyncKV.WaitAndGetBlock(0, i); err != nil {
				b.Fatalf("WaitAndGetBlock(%d): %v", i, err)
			}
		}
	}
}

func TestMiniMaxM4MSA2PrefetchUsesAsyncWhenAttached(t *testing.T) {
	const (
		blockTokens = 16
		headDim     = 64
	)
	path := filepath.Join(t.TempDir(), "msa2_prefetch.bin")
	store, err := NewMFlashKVStore(path, 2, blockTokens, headDim, 1)
	if err != nil {
		t.Fatalf("NewMFlashKVStore: %v", err)
	}
	defer store.Close()
	kv := make([]float32, blockTokens*headDim)
	for i := range kv {
		kv[i] = float32(i) * 0.01
	}
	page, _ := PackMSA2FP8Block(kv, blockTokens, headDim)
	if err := store.PutBlock(1, 3, page); err != nil {
		t.Fatalf("PutBlock: %v", err)
	}

	asyncKV, err := NewAsyncMFlashKV(store, 8)
	if err != nil {
		t.Fatalf("NewAsyncMFlashKV: %v", err)
	}
	defer asyncKV.Close()

	cache := &msa2KVCache{FlashKV: store, AsyncFlashKV: asyncKV}
	cache.prefetchSelectedBlocks(1, []int{3})
	got, err := asyncKV.WaitAndGetBlock(1, 3)
	if err != nil {
		t.Fatalf("WaitAndGetBlock: %v", err)
	}
	if !bytes.Equal(got, page) {
		t.Fatalf("async prefetched payload mismatch")
	}
	if st := asyncKV.Stats(); st.WaitMisses != 0 {
		t.Fatalf("WaitMisses = %d, want 0 after async prefetch", st.WaitMisses)
	}
	if st := store.Stats(); st.SSDReads != 1 {
		t.Fatalf("store SSDReads = %d, want 1 (async worker only)", st.SSDReads)
	}

	syncOnly := &msa2KVCache{FlashKV: store}
	syncOnly.prefetchSelectedBlocks(1, []int{3})
	if st := store.Stats(); st.SSDReads != 2 {
		t.Fatalf("sync fallback SSDReads = %d, want 2", st.SSDReads)
	}
	syncOnly.prefetchSelectedBlocks(1, nil)
}
