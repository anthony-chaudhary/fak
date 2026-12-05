package model

import "testing"

func v41RecencyStream(hot, tail, rounds int) []string {
	var keys []string
	for r := 0; r < rounds; r++ {
		for i := 0; i < hot; i++ {
			keys = append(keys, "ffn.experts.hot"+itoa(i)+".w1.weight")
		}
		for i := 0; i < tail; i++ {
			keys = append(keys, "ffn.experts.tail"+itoa(r)+"_"+itoa(i)+".w1.weight")
		}
	}
	return keys
}

func v41RecencyCacheReads(budgetBytes int64, keys []string) int {
	s := &v41ProjScratch{expertLayerCacheBytes: budgetBytes}
	misses := 0
	for _, k := range keys {
		if _, ok := s.v41LayerCacheGet(k); ok {
			continue
		}
		misses++
		s.v41LayerCachePut(k, make([]float32, 1))
	}
	return misses
}

func TestV41LayerCacheKeepsHotSetAcrossTail(t *testing.T) {
	const hot, tail, rounds = 8, 2, 5
	const bound = 10 // hot <= bound < hot+rounds*tail: hot fits, but the stream exceeds the bound

	keys := v41RecencyStream(hot, tail, rounds)
	got := v41RecencyCacheReads(int64(bound)*4, keys)

	wantLRU := (hot + tail) + (rounds-1)*tail
	if got != wantLRU {
		t.Fatalf("layer cache read %d misses over %d rounds (hot=%d, tail=%d, bound=%d), want %d: "+
			"a recency policy keeps the hot set resident across the streaming tail (FIFO evicts it in insertion order)",
			got, rounds, hot, tail, bound, wantLRU)
	}

	if ceiling := (hot + tail) * rounds; got >= ceiling {
		t.Fatalf("read count %d is not below the no-reuse ceiling %d", got, ceiling)
	}
}

func TestV41LayerCacheReReadIsFreeWithinBound(t *testing.T) {
	s := &v41ProjScratch{expertLayerCacheBytes: 4 * 4} // holds 4 one-float blocks
	for _, k := range []string{"a", "b", "c"} {
		s.v41LayerCachePut(k, make([]float32, 1))
	}
	if _, ok := s.v41LayerCacheGet("a"); !ok {
		t.Fatal("key 'a' evicted with room to spare; the cache bound is wrong")
	}
	s.v41LayerCachePut("d", make([]float32, 1))
	if _, ok := s.v41LayerCacheGet("a"); !ok {
		t.Fatal("key 'a' fell out of the cache immediately after being used; recency is not refreshed on a hit")
	}
}
