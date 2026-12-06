package ctxmmu

import "testing"

func TestLocateTokenBlockO1AndPartialFallback(t *testing.T) {
	b0 := &PageBlock{Tokens: []int{10, 11, 12, 13}, TokenCount: 4, Capacity: 4}
	b1 := &PageBlock{Tokens: []int{20, 21, 22, 23}, TokenCount: 4, Capacity: 4}
	b2 := &PageBlock{Tokens: []int{30, 31}, TokenCount: 2, Capacity: 4}

	dense := []*PageBlock{b0, b1, b2}
	denseCases := []struct{ tokIdx, wantIdx, wantOff int }{
		{0, 0, 0},
		{3, 0, 3},
		{4, 1, 0},
		{7, 1, 3},
		{8, 2, 0},
		{9, 2, 1},
		{10, -1, -1},
		{-1, -1, -1},
	}
	for _, tc := range denseCases {
		gotIdx, gotOff := locateTokenBlock(dense, 4, tc.tokIdx, 10)
		if gotIdx != tc.wantIdx || gotOff != tc.wantOff {
			t.Fatalf("dense tokenIndex=%d: got (%d,%d), want (%d,%d)", tc.tokIdx, gotIdx, gotOff, tc.wantIdx, tc.wantOff)
		}
	}

	p0 := &PageBlock{Tokens: []int{1, 2}, TokenCount: 2, Capacity: 4}
	p1 := &PageBlock{Tokens: []int{3, 4, 5, 6}, TokenCount: 4, Capacity: 4}
	partial := []*PageBlock{p0, p1}
	partialCases := []struct{ tokIdx, wantIdx, wantOff int }{
		{0, 0, 0},
		{1, 0, 1},
		{2, 1, 0},
		{5, 1, 3},
		{6, -1, -1},
	}
	for _, tc := range partialCases {
		gotIdx, gotOff := locateTokenBlock(partial, 4, tc.tokIdx, 6)
		if gotIdx != tc.wantIdx || gotOff != tc.wantOff {
			t.Fatalf("partial tokenIndex=%d: got (%d,%d), want (%d,%d)", tc.tokIdx, gotIdx, gotOff, tc.wantIdx, tc.wantOff)
		}
	}
}
