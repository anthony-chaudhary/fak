package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fak-test:runtime fast est=50ms lane=default
func TestV41SameRoutedTripleRunStopsAtMixedTriples(t *testing.T) {
	const H, I = 256, 256
	mk := func(seed int) compute.Tensor {
		return compute.NewQ4K(compute.Default(), []int{I, H}, buildRawQ4K(t, I, H, seed))
	}
	a := [3]compute.Tensor{mk(0x2001), mk(0x2002), mk(0x2003)}
	b := [3]compute.Tensor{mk(0x2011), mk(0x2012), mk(0x2013)}
	triples := [][3]compute.Tensor{a, a, a, b, b, a}

	cases := []struct {
		name       string
		start, end int
		want       int
	}{
		{name: "run of three identical", start: 0, end: 6, want: 3},
		{name: "run bounded by group end", start: 0, end: 2, want: 2},
		{name: "second expert run", start: 3, end: 6, want: 2},
		{name: "single row", start: 5, end: 6, want: 1},
		{name: "empty range", start: 4, end: 4, want: 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := v41SameRoutedTripleRun(triples, tc.start, tc.end); got != tc.want {
				t.Fatalf("run[%d,%d)=%d want %d", tc.start, tc.end, got, tc.want)
			}
		})
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestV41SameRoutedTensorHandleRequiresSameBufferAndDtype(t *testing.T) {
	const H, I = 256, 256
	w := compute.NewQ4K(compute.Default(), []int{I, H}, buildRawQ4K(t, I, H, 0x2101))
	other := compute.NewQ4K(compute.Default(), []int{I, H}, buildRawQ4K(t, I, H, 0x2102))
	if !v41SameRoutedTensorHandle(w, w) {
		t.Fatal("a tensor must match itself")
	}
	if v41SameRoutedTensorHandle(w, other) {
		t.Fatal("distinct buffers must not match")
	}
	if v41SameRoutedTensorHandle(compute.Tensor{}, compute.Tensor{}) {
		t.Fatal("empty tensors must not match")
	}
}
