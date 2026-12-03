package quantmatrix

import "testing"

func makeDeterministicQKV(seqLen, dim int) (q, k, v [][]float64) {
	q = make([][]float64, seqLen)
	k = make([][]float64, seqLen)
	v = make([][]float64, seqLen)
	for i := 0; i < seqLen; i++ {
		q[i] = make([]float64, dim)
		k[i] = make([]float64, dim)
		v[i] = make([]float64, dim)
		for d := 0; d < dim; d++ {
			q[i][d] = float64((i*3+d)%7-3) * 0.25
			k[i][d] = float64((i*5+d*2)%9-4) * 0.2
			v[i][d] = float64((i+d*3)%11-5) * 0.15
		}
	}
	return q, k, v
}

func TestModelOptimizer14ChunkedPrefillEquivalence(t *testing.T) {
	q, k, v := makeDeterministicQKV(15, 8)
	baseCache := &DMSPrefillKVState{}
	refOut, err := PrefillUnchunked(q, k, v, baseCache, DMSCacheModeDMS)
	if err != nil {
		t.Fatalf("PrefillUnchunked failed: %v", err)
	}
	if baseCache.Len() != 15 {
		t.Fatalf("expected 15 cached tokens, got %d", baseCache.Len())
	}

	for _, chunkSize := range []int{1, 2, 4, 7, 15, 32} {
		chunkCache := &DMSPrefillKVState{}
		chunkOut, err := PrefillChunked(q, k, v, chunkCache, DMSChunkedPrefillConfig{
			ChunkSize: chunkSize,
			CacheMode: DMSCacheModeDMS,
		})
		if err != nil {
			t.Fatalf("PrefillChunked(chunkSize=%d) failed: %v", chunkSize, err)
		}
		if err := AssertPrefillEquivalent(refOut, chunkOut, 1e-12); err != nil {
			t.Fatalf("chunkSize=%d equivalence failed: %v", chunkSize, err)
		}
		if chunkCache.Len() != 15 {
			t.Fatalf("chunkSize=%d expected 15 cached tokens, got %d", chunkSize, chunkCache.Len())
		}
	}
}

func TestModelOptimizer14ReadOnlyCacheModeAndValidation(t *testing.T) {
	pq, pk, pv := makeDeterministicQKV(4, 4)
	cache := &DMSPrefillKVState{}
	if _, err := PrefillUnchunked(pq, pk, pv, cache, DMSCacheModeStandard); err != nil {
		t.Fatalf("prefix prefill failed: %v", err)
	}
	snap := cache.Clone()

	q, k, v := makeDeterministicQKV(6, 4)
	refOut, err := PrefillUnchunked(q, k, v, snap, DMSCacheModeReadOnly)
	if err != nil {
		t.Fatalf("PrefillUnchunked ReadOnly failed: %v", err)
	}
	if snap.Len() != 4 {
		t.Fatalf("ReadOnly mutated cache len to %d", snap.Len())
	}

	// Single-chunk ReadOnly must match unchunked ReadOnly without mutating cache.
	chunkOut, err := PrefillChunked(q, k, v, cache, DMSChunkedPrefillConfig{
		ChunkSize: 6,
		CacheMode: DMSCacheModeReadOnly,
	})
	if err != nil {
		t.Fatalf("PrefillChunked ReadOnly failed: %v", err)
	}
	if cache.Len() != 4 {
		t.Fatalf("ReadOnly mutated cache len to %d", cache.Len())
	}
	if err := AssertPrefillEquivalent(refOut, chunkOut, 1e-12); err != nil {
		t.Fatalf("ReadOnly equivalence failed: %v", err)
	}

	if _, err := PrefillChunked(q, k, v, cache, DMSChunkedPrefillConfig{ChunkSize: 0}); err == nil {
		t.Fatal("expected error for chunkSize=0")
	}
}
