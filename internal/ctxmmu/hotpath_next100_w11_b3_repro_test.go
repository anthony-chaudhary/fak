package ctxmmu

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
)

func TestHotPathNext100Bug119_SwapBlockModeRollbackAndSwapOrderPrune(t *testing.T) {
	t.Run("rollback_on_evict_failure_from_empty", func(t *testing.T) {
		storeDir := filepath.Join(t.TempDir(), "blobfs-fail")
		store, err := blobfs.New(storeDir)
		if err != nil {
			t.Fatalf("blobfs.New: %v", err)
		}
		t.Cleanup(func() { _ = store.Close() })
		if err := os.RemoveAll(storeDir); err != nil {
			t.Fatalf("RemoveAll: %v", err)
		}
		if err := os.WriteFile(storeDir, []byte("blocker"), 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}

		pool, err := NewKVPool(KVPoolConfig{
			TokensPerPage: 4,
			NumLayers:     1,
			NumKVHeads:    1,
			HeadDim:       8,
			DType:         KVDTypeFP16,
			TotalPages:    4,
			HiCache: HiCacheTierOptions{
				Mode:        HiCacheHostModeCache,
				WritePolicy: HiCacheWriteBack,
				FixedBytes:  64,
			},
			DiskStore: store,
		})
		if err != nil {
			t.Fatalf("NewKVPool: %v", err)
		}
		if _, err := pool.CreateSequence("seq-fail"); err != nil {
			t.Fatalf("CreateSequence: %v", err)
		}
		if err := pool.AppendTokens("seq-fail", 8); err != nil {
			t.Fatalf("AppendTokens: %v", err)
		}
		wantK := bytes.Repeat([]byte{0x3a}, 16)
		wantV := bytes.Repeat([]byte{0x4b}, 16)
		if err := pool.WriteTokenKV("seq-fail", 0, 0, wantK, wantV); err != nil {
			t.Fatalf("WriteTokenKV: %v", err)
		}

		if err := pool.SwapBlock("seq-fail", 0); err == nil {
			t.Fatalf("SwapBlock succeeded unexpectedly with broken disk store")
		}
		if got := pool.SwapRAMBytes(); got != 0 {
			t.Fatalf("SwapRAMBytes() after failed SwapBlock = %d, want 0", got)
		}
		pool.swapMu.Lock()
		storeLen := len(pool.swapStore)
		metaLen := len(pool.swapMeta)
		orderLen := len(pool.swapOrder)
		pool.swapMu.Unlock()
		if storeLen != 0 || metaLen != 0 || orderLen != 0 {
			t.Fatalf("swap state leaked after failed SwapBlock: store=%d meta=%d order=%d", storeLen, metaLen, orderLen)
		}
		gotK, gotV, err := pool.ReadTokenKV("seq-fail", 0, 0)
		if err != nil {
			t.Fatalf("ReadTokenKV after failed SwapBlock: %v", err)
		}
		if !bytes.Equal(gotK, wantK) || !bytes.Equal(gotV, wantV) {
			t.Fatalf("KV payload corrupted after failed SwapBlock")
		}
	})

	t.Run("rollback_preserves_prior_swapped_entry", func(t *testing.T) {
		storeDir := filepath.Join(t.TempDir(), "blobfs-partial")
		store, err := blobfs.New(storeDir)
		if err != nil {
			t.Fatalf("blobfs.New: %v", err)
		}
		t.Cleanup(func() { _ = store.Close() })

		cfg := KVPoolConfig{
			TokensPerPage: 4,
			NumLayers:     1,
			NumKVHeads:    1,
			HeadDim:       8,
			DType:         KVDTypeFP16,
			TotalPages:    4,
			DiskStore:     store,
		}
		pageBytes := int64(cfg.PageBytes())
		cfg.HiCache = HiCacheTierOptions{
			Mode:        HiCacheHostModeCache,
			WritePolicy: HiCacheWriteBack,
			FixedBytes:  pageBytes,
		}
		pool, err := NewKVPool(cfg)
		if err != nil {
			t.Fatalf("NewKVPool: %v", err)
		}
		if _, err := pool.CreateSequence("s"); err != nil {
			t.Fatalf("CreateSequence: %v", err)
		}
		if err := pool.AppendTokens("s", 8); err != nil {
			t.Fatalf("AppendTokens: %v", err)
		}
		if err := pool.SwapBlock("s", 0); err != nil {
			t.Fatalf("SwapBlock(0): %v", err)
		}
		if got := pool.SwapRAMBytes(); got != pageBytes {
			t.Fatalf("SwapRAMBytes after page 0 = %d, want %d", got, pageBytes)
		}

		if err := os.RemoveAll(storeDir); err != nil {
			t.Fatalf("RemoveAll: %v", err)
		}
		if err := os.WriteFile(storeDir, []byte("blocker"), 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}

		if err := pool.SwapBlock("s", 1); err == nil {
			t.Fatalf("SwapBlock(1) succeeded unexpectedly with broken disk store")
		}
		if got := pool.SwapRAMBytes(); got != pageBytes {
			t.Fatalf("SwapRAMBytes after failed SwapBlock(1) = %d, want %d", got, pageBytes)
		}
		pool.swapMu.Lock()
		_, hasS1Store := pool.swapStore["s:1"]
		_, hasS1Meta := pool.swapMeta["s:1"]
		_, hasS0Store := pool.swapStore["s:0"]
		orderLen := len(pool.swapOrder)
		pool.swapMu.Unlock()
		if hasS1Store || hasS1Meta || !hasS0Store || orderLen != 1 {
			t.Fatalf("unexpected swap state: hasS1Store=%v hasS1Meta=%v hasS0Store=%v orderLen=%d", hasS1Store, hasS1Meta, hasS0Store, orderLen)
		}
		if _, _, err := pool.ReadTokenKV("s", 4, 0); err != nil {
			t.Fatalf("ReadTokenKV(page 1) after failed SwapBlock(1) = %v, want nil", err)
		}
		if _, _, err := pool.ReadTokenKV("s", 0, 0); !errors.Is(err, ErrBlockSwapped) {
			t.Fatalf("ReadTokenKV(page 0) = %v, want ErrBlockSwapped", err)
		}
	})

	t.Run("swapOrder_pruned_on_swap_in_and_release", func(t *testing.T) {
		pool, err := NewKVPool(KVPoolConfig{
			TokensPerPage: 4,
			NumLayers:     1,
			NumKVHeads:    1,
			HeadDim:       8,
			DType:         KVDTypeFP16,
			TotalPages:    8,
		})
		if err != nil {
			t.Fatalf("NewKVPool: %v", err)
		}
		if _, err := pool.CreateSequence("s-cycle"); err != nil {
			t.Fatalf("CreateSequence: %v", err)
		}
		if err := pool.AppendTokens("s-cycle", 4); err != nil {
			t.Fatalf("AppendTokens: %v", err)
		}
		for i := 0; i < 25; i++ {
			if err := pool.SwapBlock("s-cycle", 0); err != nil {
				t.Fatalf("iter %d SwapBlock: %v", i, err)
			}
			if err := pool.SwapInBlock("s-cycle", 0); err != nil {
				t.Fatalf("iter %d SwapInBlock: %v", i, err)
			}
		}
		pool.swapMu.Lock()
		cycleOrderLen := len(pool.swapOrder)
		pool.swapMu.Unlock()
		if cycleOrderLen != 0 {
			t.Fatalf("len(swapOrder) after SwapBlock/SwapInBlock cycles = %d, want 0", cycleOrderLen)
		}

		for i := 0; i < 25; i++ {
			id := fmt.Sprintf("seq-rel-%d", i)
			if _, err := pool.CreateSequence(id); err != nil {
				t.Fatalf("CreateSequence(%s): %v", id, err)
			}
			if err := pool.AppendTokens(id, 4); err != nil {
				t.Fatalf("AppendTokens(%s): %v", id, err)
			}
			if err := pool.SwapBlock(id, 0); err != nil {
				t.Fatalf("SwapBlock(%s): %v", id, err)
			}
			if err := pool.ReleaseSequence(id); err != nil {
				t.Fatalf("ReleaseSequence(%s): %v", id, err)
			}
		}
		pool.swapMu.Lock()
		relOrderLen := len(pool.swapOrder)
		pool.swapMu.Unlock()
		if relOrderLen != 0 || pool.SwapRAMBytes() != 0 {
			t.Fatalf("after ReleaseSequence cycles: len(swapOrder)=%d SwapRAMBytes=%d, want 0, 0", relOrderLen, pool.SwapRAMBytes())
		}
	})
}

func TestHotPathNext100Bug120_PagedStoreStageUpdateEnforcesMaxBytes(t *testing.T) {
	t.Run("update_evicts_older_entry_to_stay_within_maxBytes", func(t *testing.T) {
		s := NewPagedStore(100, 10)
		s.Stage("d1", make([]byte, 50))
		s.Stage("d2", make([]byte, 50))
		d1Bytes := make([]byte, 80)
		s.Stage("d1", d1Bytes)
		if got := s.Bytes(); got > 100 || got != int64(len(d1Bytes)) {
			t.Fatalf("s.Bytes() = %d, want %d (<= 100)", got, len(d1Bytes))
		}
		if s.Len() != 1 {
			t.Fatalf("s.Len() = %d, want 1", s.Len())
		}
		if _, ok := s.Get("d2"); ok {
			t.Fatalf("expected d2 to be evicted when d1 grew to 80 bytes")
		}
		if got, ok := s.Get("d1"); !ok || len(got) != len(d1Bytes) {
			t.Fatalf("Get(d1) = (len=%d, ok=%v), want (80, true)", len(got), ok)
		}
	})

	t.Run("update_unpinned_entry_over_maxBytes_is_evicted", func(t *testing.T) {
		s := NewPagedStore(100, 10)
		s.Stage("d1", make([]byte, 50))
		s.Stage("d1", make([]byte, 200))
		if got := s.Bytes(); got != 0 {
			t.Fatalf("s.Bytes() = %d, want 0", got)
		}
		if s.Len() != 0 {
			t.Fatalf("s.Len() = %d, want 0", s.Len())
		}
	})

	t.Run("update_pinned_entry_preserves_pin_and_evicts_unpinned", func(t *testing.T) {
		s := NewPagedStore(100, 10)
		s.Stage("pinned", make([]byte, 40))
		s.Pin("pinned")
		s.Stage("unpinned", make([]byte, 40))
		pinnedBytes := make([]byte, 90)
		s.Stage("pinned", pinnedBytes)
		if got := s.Bytes(); got != int64(len(pinnedBytes)) {
			t.Fatalf("s.Bytes() = %d, want %d", got, len(pinnedBytes))
		}
		if _, ok := s.Get("unpinned"); ok {
			t.Fatalf("expected unpinned entry to be evicted")
		}
		if got, ok := s.Get("pinned"); !ok || len(got) != len(pinnedBytes) {
			t.Fatalf("Get(pinned) = (len=%d, ok=%v), want (90, true)", len(got), ok)
		}
	})
}

func TestHotPathNext100Bug121_PutWithIDReplaceDoesNotEvictOtherEntries(t *testing.T) {
	t.Run("max_entries_replacement_keeps_unrelated_assistant_entry", func(t *testing.T) {
		cache := NewTieredPromptCache(TieredCacheConfig{
			MaxEntries:  2,
			BytesPerTok: 4,
		})
		tokensA1 := []int{1, 2, 3}
		tokensB := []int{10, 20, 30}
		tokensA2 := []int{1, 2, 3, 4}

		if _, err := cache.PutWithID("a", RoleUser, tokensA1, nil); err != nil {
			t.Fatalf("PutWithID(a): %v", err)
		}
		if _, err := cache.PutWithID("b", RoleAssistant, tokensB, nil); err != nil {
			t.Fatalf("PutWithID(b): %v", err)
		}
		if _, err := cache.PutWithID("a", RoleUser, tokensA2, nil); err != nil {
			t.Fatalf("PutWithID(a replace): %v", err)
		}

		if cache.Len() != 2 {
			t.Fatalf("cache.Len() = %d, want 2", cache.Len())
		}
		if !cache.ContainsID("a") || !cache.ContainsID("b") {
			t.Fatalf("expected both a and b resident: ContainsID(a)=%v ContainsID(b)=%v", cache.ContainsID("a"), cache.ContainsID("b"))
		}
		if st := cache.Stats(); st.Evictions != 0 {
			t.Fatalf("Stats.Evictions = %d, want 0", st.Evictions)
		}
		if got, ok := cache.Get(tokensA2); !ok || got == nil || got.ID != "a" {
			t.Fatalf("Get(tokensA2) = (%v, %v), want a", got, ok)
		}
		if got, ok := cache.Get(tokensA1); ok || got != nil {
			t.Fatalf("Get(tokensA1) = (%v, %v), want (nil, false)", got, ok)
		}
	})

	t.Run("max_entries_replacement_keeps_unrelated_system_entry", func(t *testing.T) {
		cache := NewTieredPromptCache(TieredCacheConfig{
			MaxEntries:  2,
			BytesPerTok: 4,
		})
		if _, err := cache.PutWithID("a", RoleUser, []int{1, 2, 3}, nil); err != nil {
			t.Fatalf("PutWithID(a): %v", err)
		}
		if _, err := cache.PutWithID("b", RoleSystem, []int{10, 20, 30}, nil); err != nil {
			t.Fatalf("PutWithID(b): %v", err)
		}
		if _, err := cache.PutWithID("a", RoleUser, []int{1, 2, 3, 4}, nil); err != nil {
			t.Fatalf("PutWithID(a replace): %v", err)
		}
		if cache.Len() != 2 || !cache.ContainsID("a") || !cache.ContainsID("b") {
			t.Fatalf("unexpected cache occupancy: len=%d a=%v b=%v", cache.Len(), cache.ContainsID("a"), cache.ContainsID("b"))
		}
		if st := cache.Stats(); st.Evictions != 0 {
			t.Fatalf("Stats.Evictions = %d, want 0", st.Evictions)
		}
	})

	t.Run("max_tokens_replacement_accounts_for_replaced_entry", func(t *testing.T) {
		cache := NewTieredPromptCache(TieredCacheConfig{
			MaxTokens:   10,
			BytesPerTok: 2,
		})
		if _, err := cache.PutWithID("a", RoleAssistant, []int{1, 2, 3, 4, 5}, nil); err != nil {
			t.Fatalf("PutWithID(a): %v", err)
		}
		if _, err := cache.PutWithID("b", RoleSystem, []int{6, 7, 8, 9, 10}, nil); err != nil {
			t.Fatalf("PutWithID(b): %v", err)
		}
		if _, err := cache.PutWithID("a", RoleAssistant, []int{11, 12, 13, 14, 15}, nil); err != nil {
			t.Fatalf("PutWithID(a replace): %v", err)
		}

		if cache.Len() != 2 || cache.TotalTokens() != 10 {
			t.Fatalf("Len=%d TotalTokens=%d, want 2, 10", cache.Len(), cache.TotalTokens())
		}
		if !cache.ContainsID("a") || !cache.ContainsID("b") {
			t.Fatalf("expected both a and b resident: ContainsID(a)=%v ContainsID(b)=%v", cache.ContainsID("a"), cache.ContainsID("b"))
		}
		if st := cache.Stats(); st.Evictions != 0 {
			t.Fatalf("Stats.Evictions = %d, want 0", st.Evictions)
		}
	})
}
