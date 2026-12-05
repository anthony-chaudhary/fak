package model

import (
	"reflect"
	"testing"
)

func TestAdversarialLayerCacheReturnsExactBytes(t *testing.T) {
	s := &v41ProjScratch{expertLayerCacheBytes: 16 * 4}
	payload := []float32{1, 2, 3, 4}
	s.v41LayerCachePut("a", payload)
	s.v41LayerCachePut("b", make([]float32, 4))
	if _, ok := s.v41LayerCacheGet("a"); !ok {
		t.Fatal("'a' not resident")
	}
	got, ok := s.v41LayerCacheGet("a")
	if !ok {
		t.Fatal("second read of 'a' missed")
	}
	if !reflect.DeepEqual(got, payload) {
		t.Fatalf("hit returned %v, want %v", got, payload)
	}
	_ = got
	if !reflect.DeepEqual(s.layerExperts["a"], payload) {
		t.Fatalf("cache content changed to %v", s.layerExperts["a"])
	}
}

func TestAdversarialLayerCacheExactBoundaryEviction(t *testing.T) {
	s := &v41ProjScratch{expertLayerCacheBytes: 3 * 4} // exactly 3 one-float blocks
	s.v41LayerCachePut("a", make([]float32, 1))
	s.v41LayerCachePut("b", make([]float32, 1))
	s.v41LayerCachePut("c", make([]float32, 1))
	if _, ok := s.v41LayerCacheGet("a"); !ok {
		t.Fatal("'a' missing before refresh")
	}
	s.v41LayerCachePut("d", make([]float32, 1)) // must evict 'b' (LRU), not 'a'
	if _, ok := s.v41LayerCacheGet("a"); !ok {
		t.Fatal("refreshed key 'a' was evicted; recency not honored")
	}
	if _, ok := s.v41LayerCacheGet("b"); ok {
		t.Fatal("least-recently-used key 'b' survived; eviction is not LRU")
	}
	if _, ok := s.v41LayerCacheGet("c"); !ok {
		t.Fatal("key 'c' (more recent than 'b') was evicted")
	}
	if _, ok := s.v41LayerCacheGet("d"); !ok {
		t.Fatal("newly inserted key 'd' missing")
	}
}

func TestAdversarialLayerCacheOversizedBlockNotCached(t *testing.T) {
	s := &v41ProjScratch{expertLayerCacheBytes: 4 * 4}
	s.v41LayerCachePut("a", make([]float32, 1))
	s.v41LayerCachePut("huge", make([]float32, 100)) // > bound
	if _, ok := s.v41LayerCacheGet("huge"); ok {
		t.Fatal("oversized block was cached")
	}
	if _, ok := s.v41LayerCacheGet("a"); !ok {
		t.Fatal("oversized insert evicted a legitimate resident")
	}
}

func TestAdversarialLayerCacheDuplicateInsertKeepsBytes(t *testing.T) {
	s := &v41ProjScratch{expertLayerCacheBytes: 3 * 4}
	s.v41LayerCachePut("a", make([]float32, 1))
	s.v41LayerCachePut("b", make([]float32, 1))
	before := s.layerExpertBytes
	s.v41LayerCachePut("a", make([]float32, 1)) // duplicate
	if s.layerExpertBytes != before {
		t.Fatalf("duplicate insert changed byte count %d -> %d", before, s.layerExpertBytes)
	}
	if len(s.layerExpertFIFO) != 2 {
		t.Fatalf("duplicate insert inflated the queue to %d entries", len(s.layerExpertFIFO))
	}
	s.v41LayerCachePut("c", make([]float32, 1))
	if _, ok := s.v41LayerCacheGet("a"); !ok {
		t.Fatal("re-put key 'a' was not treated as most-recently-used")
	}
}

func TestAdversarialLayerCacheResetClearsQueue(t *testing.T) {
	s := &v41ProjScratch{expertLayerCacheBytes: 8 * 4}
	s.v41LayerCachePut("a", make([]float32, 1))
	s.v41LayerCachePut("b", make([]float32, 1))
	s.v41LayerCacheReset()
	if s.layerExperts != nil || s.layerExpertFIFO != nil || s.layerExpertBytes != 0 {
		t.Fatalf("reset left state: experts=%v fifo=%v bytes=%d", s.layerExperts, s.layerExpertFIFO, s.layerExpertBytes)
	}
	if _, ok := s.v41LayerCacheGet("a"); ok {
		t.Fatal("reset cache served a stale hit")
	}
}

func TestAdversarialLayerCacheZeroBudgetInert(t *testing.T) {
	var s v41ProjScratch // expertLayerCacheBytes == 0
	s.v41LayerCachePut("a", make([]float32, 1))
	if _, ok := s.v41LayerCacheGet("a"); ok {
		t.Fatal("zero-budget cache retained a block")
	}
}

func TestAdversarialLayerCacheNilReceiverSafe(t *testing.T) {
	var s *v41ProjScratch
	if _, ok := s.v41LayerCacheGet("a"); ok {
		t.Fatal("nil scratch served a hit")
	}
	s.v41LayerCachePut("a", make([]float32, 1))
	s.v41LayerCacheReset()
}
