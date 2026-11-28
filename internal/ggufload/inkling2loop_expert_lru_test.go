package ggufload

import "testing"

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUEvictionAndHits(t *testing.T) {
	lru := newInk2ExpertLRU(8, 3) // slots 0,1,2 initially hold experts 0,1,2
	// Access cached experts 0, 2 -> 2 hits, 0 refills.
	if refills := lru.access([]int32{0, 2}); len(refills) != 0 {
		t.Fatalf("expected 0 refills on cached experts, got %+v", refills)
	}
	// Access uncached expert 5 -> evicts 1 (LRU, since 0 and 2 were touched).
	refills := lru.access([]int32{5})
	if len(refills) != 1 || refills[0].expertID != 5 || refills[0].evicted != 1 || refills[0].slot != 1 {
		t.Fatalf("unexpected refill: %+v", refills)
	}
	// Access 5 again -> hit.
	if r2 := lru.access([]int32{5}); len(r2) != 0 {
		t.Fatalf("expected hit on 5, got %+v", r2)
	}
	h, m, rf := lru.stats()
	if h != 3 || m != 1 || rf != 1 {
		t.Fatalf("expected 3 hits, 1 miss, 1 refill, got hits=%d misses=%d refills=%d", h, m, rf)
	}
}

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUAdmitThreshold(t *testing.T) {
	lru := newInk2ExpertLRUWithAdmit(8, 2, 2) // slots 0,1 hold experts 0,1; admit=2
	// First miss on expert 5 -> should NOT evict yet.
	if refills := lru.access([]int32{5}); len(refills) != 0 {
		t.Fatalf("1st miss with admit=2 must not refill, got %+v", refills)
	}
	// Second miss on expert 5 -> should evict 0 and admit 5 into slot 0.
	refills := lru.access([]int32{5})
	if len(refills) != 1 || refills[0].expertID != 5 || refills[0].evicted != 0 || refills[0].slot != 0 {
		t.Fatalf("2nd miss with admit=2 should refill slot 0, got %+v", refills)
	}
}
