package ctxmmu_test

import (
	"bytes"
	"context"
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func TestHotPathNext100Bug45_DeletePurgesSpilledMaps(t *testing.T) {
	store, err := blobfs.New(t.TempDir())
	if err != nil {
		t.Fatalf("blobfs.New: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })

	cache, err := ctxmmu.NewTieredPromptCacheWithOptions(ctxmmu.TieredCacheConfig{
		MaxEntries:             4,
		BytesPerTok:            4,
		DiskStore:              store,
		EnableTransferChecksum: true,
	})
	if err != nil {
		t.Fatalf("NewTieredPromptCacheWithOptions: %v", err)
	}

	t1 := []int{1, 2, 3, 4}
	buf1 := ctxmmu.NewCacheBuffer(4, 4, 4)
	copy(buf1.Data, bytes.Repeat([]byte("A"), len(buf1.Data)))
	if _, err := cache.PutWithID("k1", ctxmmu.RoleUser, t1, buf1); err != nil {
		t.Fatalf("PutWithID(k1): %v", err)
	}
	if !cache.DeleteByID("k1") {
		t.Fatalf("DeleteByID(k1) = false, want true")
	}
	if got, ok := cache.GetByID("k1"); ok || got != nil {
		t.Fatalf("GetByID(k1) after DeleteByID = (%v, %v), want (nil, false)", got, ok)
	}
	if got, ok := cache.Get(t1); ok || got != nil {
		t.Fatalf("Get(t1) after DeleteByID = (%v, %v), want (nil, false)", got, ok)
	}
	if got, err := cache.RestoreByID("k1"); !errors.Is(err, ctxmmu.ErrPromptNotFound) {
		t.Fatalf("RestoreByID(k1) after DeleteByID = (%v, %v), want ErrPromptNotFound", got, err)
	}
	if sp := cache.SpillStats(); sp.SpilledEntries != 0 {
		t.Fatalf("SpilledEntries after DeleteByID = %d, want 0", sp.SpilledEntries)
	}

	t2 := []int{5, 6, 7, 8}
	if _, err := cache.PutWithID("k2", ctxmmu.RoleUser, t2, nil); err != nil {
		t.Fatalf("PutWithID(k2): %v", err)
	}
	if !cache.Delete(t2) {
		t.Fatalf("Delete(t2) = false, want true")
	}
	if got, ok := cache.Get(t2); ok || got != nil {
		t.Fatalf("Get(t2) after Delete = (%v, %v), want (nil, false)", got, ok)
	}
	if got, ok := cache.GetByID("k2"); ok || got != nil {
		t.Fatalf("GetByID(k2) after Delete = (%v, %v), want (nil, false)", got, ok)
	}
	if got, err := cache.RestoreByID("k2"); !errors.Is(err, ctxmmu.ErrPromptNotFound) {
		t.Fatalf("RestoreByID(k2) after Delete = (%v, %v), want ErrPromptNotFound", got, err)
	}
	if sp := cache.SpillStats(); sp.SpilledEntries != 0 {
		t.Fatalf("SpilledEntries after Delete = %d, want 0", sp.SpilledEntries)
	}

	evictCache, err := ctxmmu.NewTieredPromptCacheWithOptions(ctxmmu.TieredCacheConfig{
		MaxEntries:             1,
		BytesPerTok:            4,
		DiskStore:              store,
		EnableTransferChecksum: true,
	})
	if err != nil {
		t.Fatalf("NewTieredPromptCacheWithOptions(evict): %v", err)
	}
	if _, err := evictCache.PutWithID("p1", ctxmmu.RoleUser, []int{11, 12, 13}, nil); err != nil {
		t.Fatalf("PutWithID(p1): %v", err)
	}
	if _, err := evictCache.PutWithID("p2", ctxmmu.RoleUser, []int{21, 22, 23}, nil); err != nil {
		t.Fatalf("PutWithID(p2): %v", err)
	}
	if evictCache.ContainsID("p1") {
		t.Fatalf("expected p1 evicted from RAM")
	}
	if got, ok := evictCache.Get([]int{11, 12, 13}); !ok || got == nil || got.ID != "p1" {
		t.Fatalf("Get(p1) after pressure eviction = (%v, %v), want p1 recovered", got, ok)
	}
	if !evictCache.DeleteByID("p2") {
		t.Fatalf("DeleteByID(p2) for spilled entry = false, want true")
	}
	if got, ok := evictCache.Get([]int{21, 22, 23}); ok || got != nil {
		t.Fatalf("Get(p2) after DeleteByID = (%v, %v), want (nil, false)", got, ok)
	}
}

func TestHotPathNext100Bug46_PutWithIDDuplicateTokens(t *testing.T) {
	cache := ctxmmu.NewTieredPromptCache(ctxmmu.TieredCacheConfig{
		BytesPerTok: 4,
	})
	tokens := []int{10, 20, 30, 40}

	if _, err := cache.PutWithID("id1", ctxmmu.RoleAssistant, tokens, nil); err != nil {
		t.Fatalf("PutWithID(id1): %v", err)
	}
	if _, err := cache.PutWithID("id2", ctxmmu.RoleUser, tokens, nil); err != nil {
		t.Fatalf("PutWithID(id2): %v", err)
	}

	_ = cache.DeleteByID("id1")

	if cache.Len() != 1 || !cache.ContainsID("id2") {
		t.Fatalf("expected id2 to remain resident with Len()==1, got Len=%d ContainsID(id2)=%v", cache.Len(), cache.ContainsID("id2"))
	}
	got, ok := cache.Get(tokens)
	if !ok || got == nil || got.ID != "id2" {
		t.Fatalf("Get(tokens) after DeleteByID(id1) = (%v, %v), want entry id2", got, ok)
	}

	if !cache.DeleteByID("id2") {
		t.Fatalf("DeleteByID(id2) = false, want true")
	}
	if cache.Len() != 0 || cache.TotalTokens() != 0 {
		t.Fatalf("expected empty cache after deleting id2, got Len=%d TotalTokens=%d", cache.Len(), cache.TotalTokens())
	}
	if got, ok := cache.Get(tokens); ok || got != nil {
		t.Fatalf("Get(tokens) after deleting id2 = (%v, %v), want (nil, false)", got, ok)
	}

	if _, err := cache.PutWithID("short", ctxmmu.RoleAssistant, []int{1, 2}, nil); err != nil {
		t.Fatalf("PutWithID(short): %v", err)
	}
	longEntry, err := cache.PutWithID("long", ctxmmu.RoleUser, []int{1, 2, 3, 4}, nil)
	if err != nil {
		t.Fatalf("PutWithID(long): %v", err)
	}
	if err := cache.TrimEntry(longEntry, 2); err != nil {
		t.Fatalf("TrimEntry(long, 2): %v", err)
	}
	_ = cache.DeleteByID("short")
	if got, ok := cache.Get([]int{1, 2}); !ok || got == nil || got.ID != "long" {
		t.Fatalf("Get([1,2]) after trim collision + DeleteByID(short) = (%v, %v), want long", got, ok)
	}
}

func TestHotPathNext100Bug47_TrimEntryInvalidatesSpilled(t *testing.T) {
	store, err := blobfs.New(t.TempDir())
	if err != nil {
		t.Fatalf("blobfs.New: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })

	cache, err := ctxmmu.NewTieredPromptCacheWithOptions(ctxmmu.TieredCacheConfig{
		MaxEntries:             2,
		BytesPerTok:            4,
		DiskStore:              store,
		EnableTransferChecksum: true,
	})
	if err != nil {
		t.Fatalf("NewTieredPromptCacheWithOptions: %v", err)
	}

	origTokens := []int{1, 2, 3, 4}
	buf := ctxmmu.NewCacheBuffer(4, 4, 4)
	copy(buf.Data, []byte("0123456789abcdef"))
	e1, err := cache.PutWithID("e1", ctxmmu.RoleUser, origTokens, buf)
	if err != nil {
		t.Fatalf("PutWithID(e1): %v", err)
	}
	if err := cache.TrimEntry(e1, 2); err != nil {
		t.Fatalf("TrimEntry(e1, 2): %v", err)
	}

	if got, ok := cache.Get(origTokens); ok || got != nil {
		t.Fatalf("Get(untrimmed tokens) after TrimEntry = (%v, %v), want (nil, false)", got, ok)
	}
	gotTrimmed, ok := cache.Get([]int{1, 2})
	if !ok || gotTrimmed == nil || gotTrimmed.ID != "e1" || gotTrimmed.Len() != 2 {
		t.Fatalf("Get([1,2]) after TrimEntry = (%v, %v), want e1 with len 2", gotTrimmed, ok)
	}
	if cache.TotalTokens() != 2 || cache.TotalBytes() != 8 {
		t.Fatalf("cache accounting after TrimEntry = tokens:%d bytes:%d, want tokens:2 bytes:8", cache.TotalTokens(), cache.TotalBytes())
	}

	if _, err := cache.PutWithID("e2", ctxmmu.RoleSystem, []int{10, 11}, nil); err != nil {
		t.Fatalf("PutWithID(e2): %v", err)
	}
	if _, err := cache.PutWithID("e3", ctxmmu.RoleSystem, []int{20, 21}, nil); err != nil {
		t.Fatalf("PutWithID(e3): %v", err)
	}
	if cache.ContainsID("e1") {
		t.Fatalf("expected e1 to be evicted under MaxEntries=2")
	}
	if got, ok := cache.Get(origTokens); ok || got != nil {
		t.Fatalf("Get(untrimmed tokens) after eviction = (%v, %v), want (nil, false)", got, ok)
	}
	restored, err := cache.RestoreByID("e1")
	if err != nil || restored == nil || restored.Len() != 2 {
		t.Fatalf("RestoreByID(e1) after trim+eviction = (%v, %v), want len 2", restored, err)
	}

	manifestDigest, err := cache.SaveManifestToDisk(context.Background())
	if err != nil {
		t.Fatalf("SaveManifestToDisk: %v", err)
	}
	recoveredCache, err := ctxmmu.RecoverTieredPromptCacheFromDisk(context.Background(), store, ctxmmu.TieredCacheConfig{
		MaxEntries:             2,
		BytesPerTok:            4,
		DiskStore:              store,
		EnableTransferChecksum: true,
	}, manifestDigest)
	if err != nil {
		t.Fatalf("RecoverTieredPromptCacheFromDisk: %v", err)
	}
	if got, ok := recoveredCache.Get(origTokens); ok || got != nil {
		t.Fatalf("recoveredCache.Get(untrimmed tokens) = (%v, %v), want (nil, false)", got, ok)
	}
	if got, ok := recoveredCache.Get([]int{1, 2}); !ok || got == nil || got.Len() != 2 {
		t.Fatalf("recoveredCache.Get([1,2]) = (%v, %v), want len 2", got, ok)
	}

	trimCacheTokens := []int{31, 32, 33, 34}
	if _, err := cache.PutWithID("e4", ctxmmu.RoleUser, trimCacheTokens, nil); err != nil {
		t.Fatalf("PutWithID(e4): %v", err)
	}
	if _, err := cache.TrimCache(trimCacheTokens, 2); err != nil {
		t.Fatalf("TrimCache(e4, 2): %v", err)
	}
	if got, ok := cache.Get(trimCacheTokens); ok || got != nil {
		t.Fatalf("Get(untrimmed) after TrimCache = (%v, %v), want (nil, false)", got, ok)
	}
	if got, ok := cache.Get([]int{31, 32}); !ok || got == nil || got.ID != "e4" || got.Len() != 2 {
		t.Fatalf("Get([31,32]) after TrimCache = (%v, %v), want e4 len 2", got, ok)
	}
}
