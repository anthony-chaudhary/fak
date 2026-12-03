package ggufload

import (
	"slices"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type fakeStateDevice struct {
	compute.Inkling2Device
	mem map[int][]float32
}

func newFakeStateDevice() *fakeStateDevice {
	return &fakeStateDevice{mem: map[int][]float32{}}
}

func (f *fakeStateDevice) Ink2Write(dst compute.Ink2Ref, src []float32) error {
	c := make([]float32, len(src))
	copy(c, src)
	f.mem[dst.Off] = c
	return nil
}

func (f *fakeStateDevice) Ink2Read(src compute.Ink2Ref, n int) ([]float32, error) {
	buf := f.mem[src.Off]
	out := make([]float32, n)
	copy(out, buf)
	return out, nil
}

func TestInkling2ReplyStateCacheCaptureMatchAndLRU(t *testing.T) {
	cache := newInkling2ReplyStateCache(2, 0)

	if err := cache.Capture([]int{1, 2, 3}, 4, [][]float32{{1.0, 2.0}}, [][]float32{{0.5}}); err != nil {
		t.Fatalf("Capture 1: %v", err)
	}
	if err := cache.Capture([]int{1, 2, 3, 4, 5}, 6, [][]float32{{3.0, 4.0}}, [][]float32{{0.75}}); err != nil {
		t.Fatalf("Capture 2: %v", err)
	}

	// Longest prefix match selects 5-token page for a 7-token continuation.
	page, matched := cache.MatchLongestPrefix([]int{1, 2, 3, 4, 5, 99, 100})
	if page == nil || matched != 5 || page.NextToken != 6 {
		t.Fatalf("MatchLongestPrefix = (%v, %d), want matched=5 next=6", page, matched)
	}

	// Touching the 3-token page makes the 5-token page least-recently-used?
	// Actually we just touched 5-token page, so 3-token page is LRU and gets evicted on 3rd insert.
	if err := cache.Capture([]int{10, 20}, 30, [][]float32{{9.0}}, [][]float32{{1.0}}); err != nil {
		t.Fatalf("Capture 3: %v", err)
	}
	if cache.Len() != 2 {
		t.Fatalf("cache.Len() = %d, want 2", cache.Len())
	}
	if _, m := cache.MatchLongestPrefix([]int{1, 2, 3, 88}); m != 0 {
		t.Fatalf("expected evicted 3-token prefix, got match %d", m)
	}
}

func TestInkling2ReplyStateCacheResidentRoundTrip(t *testing.T) {
	dev := newFakeStateDevice()
	s := &inkling2Resident{
		dev:  dev,
		kc:   []ink2Ref{{Off: 1}},
		vc:   []ink2Ref{{Off: 2}},
		hist: []ink2Ref{{Off: 3}},
		pos:  4,
	}
	_ = dev.Ink2Write(s.kc[0], []float32{1.25, 2.5})
	_ = dev.Ink2Write(s.vc[0], []float32{3.75, 4.5})
	_ = dev.Ink2Write(s.hist[0], []float32{0.1, 0.2, 0.3})

	cache := newInkling2ReplyStateCache(4, 1<<20)
	tokens := []int{11, 22, 33, 44}
	if err := cache.CaptureFromResident(s, tokens, 55, []int{2}, 3); err != nil {
		t.Fatalf("CaptureFromResident: %v", err)
	}

	// Mutate device state and restore from captured page.
	s.pos = 0
	_ = dev.Ink2Write(s.kc[0], []float32{0, 0})
	_ = dev.Ink2Write(s.vc[0], []float32{0, 0})
	_ = dev.Ink2Write(s.hist[0], []float32{0, 0, 0})

	page, matched := cache.MatchLongestPrefix([]int{11, 22, 33, 44, 55, 66})
	if page == nil || matched != 4 {
		t.Fatalf("MatchLongestPrefix = (%v, %d), want matched=4", page, matched)
	}
	if err := cache.RestoreToResident(s, page); err != nil {
		t.Fatalf("RestoreToResident: %v", err)
	}
	if s.pos != 4 {
		t.Fatalf("restored pos = %d, want 4", s.pos)
	}
	if !slices.Equal(dev.mem[1], []float32{1.25, 2.5}) || !slices.Equal(dev.mem[2], []float32{3.75, 4.5}) || !slices.Equal(dev.mem[3], []float32{0.1, 0.2, 0.3}) {
		t.Fatalf("restored device buffers mismatch: %+v", dev.mem)
	}
}
