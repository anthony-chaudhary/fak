package ctxmmu

import "testing"

func TestPromptTrieEpochKeyingFailClosed(t *testing.T) {
	trie := NewPromptTrie()
	tokens := []int{10, 20, 30, 40}

	k1 := PromptEpochKey{ModelRev: "rev-1", AdapterID: "lora-a", AdapterEpoch: 1}
	k2 := PromptEpochKey{ModelRev: "rev-1", AdapterID: "lora-a", AdapterEpoch: 2}
	kOtherAdapter := PromptEpochKey{ModelRev: "rev-1", AdapterID: "lora-b", AdapterEpoch: 1}
	kOtherRev := PromptEpochKey{ModelRev: "rev-2", AdapterID: "lora-a", AdapterEpoch: 1}

	e1 := &PromptEntry{ID: "e1", Tokens: tokens}
	eOther := &PromptEntry{ID: "e-other", Tokens: tokens}
	trie.InsertForEpoch(k1, tokens, e1)
	trie.InsertForEpoch(kOtherAdapter, tokens, eOther)

	if got := trie.ExactMatch(tokens); got != nil {
		t.Fatalf("default ExactMatch leaked epoch-scoped entry: %v", got.ID)
	}
	if got := trie.ExactMatchForEpoch(k1, tokens); got != e1 {
		t.Fatalf("ExactMatchForEpoch(k1) = %v, want %v", got, e1)
	}
	if got := trie.ExactMatchForEpoch(k2, tokens); got != nil {
		t.Fatalf("ExactMatchForEpoch(k2) = %v, want nil (fail-closed on epoch bump)", got)
	}
	if got := trie.ExactMatchForEpoch(kOtherRev, tokens); got != nil {
		t.Fatalf("ExactMatchForEpoch(kOtherRev) = %v, want nil (fail-closed on model_rev change)", got)
	}
	if got, n := trie.LongestPrefixForEpoch(k2, []int{10, 20, 30, 40, 50}); got != nil || n != 0 {
		t.Fatalf("LongestPrefixForEpoch(k2) = (%v, %d), want (nil, 0)", got, n)
	}
	if got, n := trie.LongestPrefixForEpoch(k1, []int{10, 20, 30, 40, 50}); got != e1 || n != 4 {
		t.Fatalf("LongestPrefixForEpoch(k1) = (%v, %d), want (%v, 4)", got, n, e1)
	}
	if _, _, _, ok := trie.FindTrimmablePrefixForEpoch(k2, tokens); ok {
		t.Fatal("FindTrimmablePrefixForEpoch(k2) matched stale epoch")
	}

	e2 := &PromptEntry{ID: "e2", Tokens: tokens}
	trie.InsertForEpoch(k2, tokens, e2)
	evicted := trie.InvalidateStaleAdapterEpochs("rev-1", "lora-a", 2)
	if len(evicted) != 1 || evicted[0] != e1 {
		t.Fatalf("InvalidateStaleAdapterEpochs evicted = %v, want [%v]", evicted, e1)
	}
	if got := trie.ExactMatchForEpoch(k1, tokens); got != nil {
		t.Fatalf("k1 survived invalidation: %v", got)
	}
	if got := trie.ExactMatchForEpoch(k2, tokens); got != e2 {
		t.Fatalf("k2 should remain after invalidating stale epochs: %v", got)
	}
	if got := trie.ExactMatchForEpoch(kOtherAdapter, tokens); got != eOther {
		t.Fatalf("other adapter should remain intact: %v", got)
	}
	if !trie.DeleteForEpoch(k2, tokens) {
		t.Fatal("DeleteForEpoch(k2) returned false")
	}
	if trie.Size() != 1 {
		t.Fatalf("Size() = %d, want 1", trie.Size())
	}
}

func TestTieredPromptCacheEpochInvalidation(t *testing.T) {
	cache := NewTieredPromptCache(TieredCacheConfig{MaxEntries: 16})
	tokens := []int{1, 2, 3, 4}

	k1 := PromptEpochKey{ModelRev: "m1", AdapterID: "a1", AdapterEpoch: 1}
	k2 := PromptEpochKey{ModelRev: "m1", AdapterID: "a1", AdapterEpoch: 2}
	kOther := PromptEpochKey{ModelRev: "m1", AdapterID: "a2", AdapterEpoch: 1}

	if _, err := cache.PutForEpoch("p1", RoleUser, k1, tokens, nil); err != nil {
		t.Fatalf("PutForEpoch(k1): %v", err)
	}
	if _, err := cache.PutForEpoch("p-other", RoleUser, kOther, tokens, nil); err != nil {
		t.Fatalf("PutForEpoch(kOther): %v", err)
	}

	if _, ok := cache.Get(tokens); ok {
		t.Fatal("unkeyed Get matched epoch-scoped entry")
	}
	if _, ok := cache.GetForEpoch(k2, tokens); ok {
		t.Fatal("GetForEpoch(k2) matched k1 entry")
	}
	if _, _, ok := cache.GetLongestPrefixForEpoch(k2, []int{1, 2, 3, 4, 5}); ok {
		t.Fatal("GetLongestPrefixForEpoch(k2) matched k1 entry")
	}
	if got, ok := cache.GetForEpoch(k1, tokens); !ok || got.ID != "p1" {
		t.Fatalf("GetForEpoch(k1) = (%v, %v), want p1", got, ok)
	}

	if _, err := cache.PutForEpoch("p2", RoleUser, k2, tokens, nil); err != nil {
		t.Fatalf("PutForEpoch(k2): %v", err)
	}
	if n := cache.InvalidateStaleAdapterEpochs("m1", "a1", 2); n != 1 {
		t.Fatalf("InvalidateStaleAdapterEpochs = %d, want 1", n)
	}
	if _, ok := cache.GetForEpoch(k1, tokens); ok {
		t.Fatal("k1 entry still present after InvalidateStaleAdapterEpochs")
	}
	if _, ok := cache.GetForEpoch(k2, tokens); !ok {
		t.Fatal("k2 entry missing after InvalidateStaleAdapterEpochs")
	}
	if _, ok := cache.GetForEpoch(kOther, tokens); !ok {
		t.Fatal("other adapter entry missing after InvalidateStaleAdapterEpochs")
	}
	if cache.Len() != 2 {
		t.Fatalf("cache.Len() = %d, want 2", cache.Len())
	}
}
