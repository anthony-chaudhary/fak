package ctxmmu

import (
	"errors"
	"reflect"
	"testing"
)

func seq(n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = i + 1
	}
	return s
}

func TestPrefixLadderInheritanceOnPartialHit(t *testing.T) {
	c := NewTieredPromptCache(TieredCacheConfig{})
	for _, n := range []int{10, 20, 40} {
		if _, err := c.Put(RoleUser, seq(n), nil); err != nil {
			t.Fatal(err)
		}
	}
	// Partial hit: request diverges after 30 tokens of the 40-token entry.
	req := append(seq(30), 999)
	entry, matched, ok := c.GetLongestPrefix(req)
	if !ok || entry == nil {
		t.Fatalf("expected a partial hit, got ok=%v", ok)
	}
	got := c.Ladder(entry, matched)
	if !reflect.DeepEqual(got, []int{10, 20}) {
		t.Fatalf("ladder at restore %d = %v, want [10 20]", matched, got)
	}
	// Trim preserves rungs at or below the new length.
	if err := c.TrimEntry(entry, 15); err != nil {
		t.Fatal(err)
	}
	if got := c.Ladder(entry, 15); !reflect.DeepEqual(got, []int{10, 15}) {
		t.Fatalf("ladder after trim = %v, want [10 15]", got)
	}
}

func TestPressureShedRetainsDeepestRungs(t *testing.T) {
	c := NewTieredPromptCache(TieredCacheConfig{LadderRetainDepth: 2})
	for _, n := range []int{10, 20, 30, 40} {
		if _, err := c.Put(RoleUser, seq(n), nil); err != nil {
			t.Fatal(err)
		}
	}
	// Flat LRU would drop the oldest (10) first; here 10 and 20 are interior only if
	// they have >=2 deeper extensions: 10 (3 deeper), 20 (2 deeper), 30 (1), 40 (0).
	if got := c.EvictUnderPressure(c.config.MaxTokens + 1); got != 0 && c.Len() == 0 {
		t.Fatalf("unbounded cache must not shed, evicted %d", got)
	}
	c.config.MaxEntries = 3
	if n := c.EvictUnderPressure(1); n != 2 { // 4 entries, room for 1 more under max 3 -> shed 2
		t.Fatalf("evicted %d, want 2", n)
	}
	if _, ok := c.Get(seq(40)); !ok {
		t.Fatal("deepest rung 40 was shed")
	}
	if _, ok := c.Get(seq(30)); !ok {
		t.Fatal("second-deepest rung 30 was shed")
	}
	// Forced shed still reaches its target even when everything is protected.
	c.config.MaxEntries = 1
	c.EvictUnderPressure(1)
	if c.Len() != 0 {
		t.Fatalf("forced shed left %d entries", c.Len())
	}
}

func TestShortPromptAdmissionGuard(t *testing.T) {
	c := NewTieredPromptCache(TieredCacheConfig{MaxEntries: 2, MinSlotTokens: 8})
	// Not full: short prompt admitted.
	if _, err := c.Put(RoleUser, seq(100), nil); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Put(RoleUser, []int{7, 7, 7}, nil); err != nil {
		t.Fatalf("short prompt must be admitted when not full: %v", err)
	}
	// Full and not uniformly long (3 < 4*3): another short prompt is admitted.
	if _, err := c.Put(RoleUser, []int{8, 8, 8}, nil); err != nil {
		t.Fatalf("short prompt must be admitted when residents are not uniformly long: %v", err)
	}
	// Full with only long residents: refuse.
	c2 := NewTieredPromptCache(TieredCacheConfig{MaxEntries: 2, MinSlotTokens: 8})
	c2.Put(RoleSystem, seq(100), nil)
	c2.Put(RoleSystem, append([]int{500}, seq(99)...), nil)
	if _, err := c2.Put(RoleUser, []int{1, 2}, nil); !errors.Is(err, ErrShortPromptRejected) {
		t.Fatalf("err = %v, want ErrShortPromptRejected", err)
	}
	if c2.Len() != 2 {
		t.Fatalf("resident anchors disturbed, len=%d", c2.Len())
	}
}
