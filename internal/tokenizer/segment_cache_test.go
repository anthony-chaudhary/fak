package tokenizer

import (
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"
)

// fak-test:runtime fast est=50ms lane=default
func TestEncodeMemoSharedSegmentCacheAcrossConversations(t *testing.T) {
	tok := memoTestTokenizer(t, 256)
	split := tok.split
	if split == nil {
		split = preTokenizeByteLevel
	}
	actualBytes := 0
	tok.split = func(text string) []string {
		actualBytes += len(text)
		return split(text)
	}
	stable := strings.Repeat("ab ", 128)
	convA := "<|im_start|>system\n" + stable + "<|im_end|>\n<|im_start|>user\nalpha<|im_end|>\n<|im_start|>assistant\n"
	convB := "<|im_start|>system\n" + stable + "<|im_end|>\n<|im_start|>user\nbeta<|im_end|>\n<|im_start|>assistant\n"

	shared := NewSegmentCache(0, 0)
	memoA := &EncodeMemo{Shared: shared}
	memoB := &EncodeMemo{Shared: shared}

	if _, _, err := memoA.Encode(tok, convA); err != nil {
		t.Fatal(err)
	}
	want, err := tok.Encode(convB)
	if err != nil {
		t.Fatal(err)
	}
	actualBytes = 0
	got, work, err := memoB.Encode(tok, convB)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("conversation B: error=%v ids_equal=%t", err, reflect.DeepEqual(got, want))
	}
	if work.OrdinaryBytesReused < len(stable) || actualBytes >= len(stable) {
		t.Fatalf("conversation B did not reuse A's shared system run: work=%+v encoded=%d", work, actualBytes)
	}
	if st := shared.Stats(); st.Hits == 0 || st.Entries == 0 {
		t.Fatalf("shared cache stats=%+v, want hits and resident entries", st)
	}

	// Without Shared the second conversation must pay for the system run itself.
	actualBytes = 0
	if _, work, err := (&EncodeMemo{}).Encode(tok, convB); err != nil || work.OrdinaryBytesReused >= len(stable) {
		t.Fatalf("unshared memo reused=%d err=%v, want less than the system run", work.OrdinaryBytesReused, err)
	}

	// A cache bound to one tokenizer is bypassed by another.
	other := memoTestTokenizer(t, 512)
	if _, work, err := (&EncodeMemo{Shared: shared}).Encode(other, convB); err != nil || work.OrdinaryBytesReused >= len(stable) {
		t.Fatalf("foreign tokenizer reused=%d err=%v, want bypass", work.OrdinaryBytesReused, err)
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestSegmentCacheEvictsLeastRecentlyUsedWithinBounds(t *testing.T) {
	tok := memoTestTokenizer(t, 256)
	c := NewSegmentCache(1<<20, 2)
	c.put(tok, "one", []int{1})
	c.put(tok, "two", []int{2})
	if _, ok := c.get(tok, "one"); !ok { // touch "one" so "two" is coldest
		t.Fatal("one missing")
	}
	c.put(tok, "three", []int{3})
	if _, ok := c.get(tok, "two"); ok {
		t.Fatal("coldest entry survived eviction")
	}
	if _, ok := c.get(tok, "one"); !ok {
		t.Fatal("recently used entry evicted")
	}
	if st := c.Stats(); st.Entries != 2 || st.Evictions != 1 {
		t.Fatalf("stats=%+v, want 2 entries and 1 eviction", st)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestSegmentCacheZeroAllocLookup(t *testing.T) {
	tok := memoTestTokenizer(t, 256)
	c := NewSegmentCache(0, 0)
	key := strings.Repeat("segment cache lookup key ", 32)
	wantIDs := []int{1, 2, 3, 4, 5}
	c.put(tok, key, wantIDs)

	hitAllocs := testing.AllocsPerRun(100, func() {
		ids, ok := c.get(tok, key)
		if !ok || len(ids) != len(wantIDs) {
			t.Fatalf("get hit failed: ok=%t len=%d", ok, len(ids))
		}
	})
	if hitAllocs != 0 {
		t.Fatalf("SegmentCache.get hit allocs = %v, want 0", hitAllocs)
	}

	missKey := strings.Repeat("missing key ", 32)
	missAllocs := testing.AllocsPerRun(100, func() {
		if _, ok := c.get(tok, missKey); ok {
			t.Fatal("unexpected hit for missing key")
		}
	})
	if missAllocs != 0 {
		t.Fatalf("SegmentCache.get miss allocs = %v, want 0", missAllocs)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestSegmentCacheZeroValueSafe(t *testing.T) {
	tok := memoTestTokenizer(t, 256)
	var c SegmentCache
	if st := c.Stats(); st.Entries != 0 || st.Hits != 0 || st.Misses != 0 {
		t.Fatalf("zero-value Stats() = %+v, want empty", st)
	}
	if _, ok := c.get(tok, "absent"); ok {
		t.Fatal("zero-value get returned hit for absent key")
	}
	c.put(tok, "hello", []int{7, 8, 9})
	ids, ok := c.get(tok, "hello")
	if !ok || !reflect.DeepEqual(ids, []int{7, 8, 9}) {
		t.Fatalf("zero-value get after put = %v, %t; want [7 8 9], true", ids, ok)
	}
	if st := c.Stats(); st.Entries != 1 || st.Hits != 1 || st.Misses != 1 {
		t.Fatalf("zero-value Stats() after put/get = %+v", st)
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestSegmentCacheConcurrentAccess(t *testing.T) {
	tok := memoTestTokenizer(t, 256)
	c := NewSegmentCache(1<<20, 512)
	const workers = 8
	const iters = 200
	var wg sync.WaitGroup
	for g := 0; g < workers; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				k := fmt.Sprintf("seg-%d-%d", id%4, i%64)
				want := []int{id%4 + 1, i % 64}
				c.put(tok, k, want)
				if got, ok := c.get(tok, k); ok && len(got) != 2 {
					t.Errorf("unexpected ids len %d for %q", len(got), k)
					return
				}
				if i%25 == 0 {
					_ = c.Stats()
				}
			}
		}(g)
	}
	wg.Wait()
	if st := c.Stats(); st.Entries == 0 || st.Hits == 0 {
		t.Fatalf("concurrent stats = %+v, want non-zero entries and hits", st)
	}
}

func BenchmarkSegmentCache(b *testing.B) {
	tok := &Tokenizer{}
	c := NewSegmentCache(0, 0)
	segIDs := []int{1, 2, 3, 4, 5, 6, 7, 8}
	keys := make([]string, 64)
	for i := range keys {
		keys[i] = fmt.Sprintf("system-prompt-segment-%03d: %s", i, strings.Repeat("token ", 64))
		c.put(tok, keys[i], segIDs)
	}
	b.Run("HitSerial", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			ids, ok := c.get(tok, keys[i&63])
			if !ok || len(ids) != len(segIDs) {
				b.Fatal("cache miss")
			}
		}
	})
	b.Run("HitParallel", func(b *testing.B) {
		b.ResetTimer()
		b.RunParallel(func(pb *testing.PB) {
			i := 0
			for pb.Next() {
				ids, ok := c.get(tok, keys[i&63])
				if !ok || len(ids) != len(segIDs) {
					b.Fatal("cache miss")
				}
				i++
			}
		})
	})
}
