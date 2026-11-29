package radixkv

import "testing"

func TestSlotstreamDraftClockCache(t *testing.T) {
	c := NewDraftClockCache(0)
	if c.Capacity() != DefaultDraftClockSlots {
		t.Fatalf("default capacity=%d, want %d", c.Capacity(), DefaultDraftClockSlots)
	}

	// Fill all 64 slots; pin slot key 1 so CLOCK must skip it on eviction.
	for k := uint64(1); k <= 64; k++ {
		if _, _, _, ok := c.Admit(k); !ok {
			t.Fatalf("failed to admit key %d", k)
		}
	}
	if !c.Pin(1) {
		t.Fatal("expected Pin(1) to succeed")
	}

	// Admit key 65: key 1 is pinned so key 2 (first unpinned after second-chance clear) is evicted.
	_, evicted, hadEvict, ok := c.Admit(65)
	if !ok || !hadEvict || evicted != 2 {
		t.Fatalf("Admit(65) evicted=(%d, %v) ok=%v, want (2, true, true)", evicted, hadEvict, ok)
	}
	if _, hit := c.Lookup(1, false); !hit {
		t.Fatal("pinned key 1 was evicted")
	}
	c.Unpin(1)
}
