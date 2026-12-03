package compute

import "testing"

func TestVMMSlabAlign256(t *testing.T) {
	cases := []struct {
		in, want int64
	}{
		{0, 0},
		{1, 256},
		{256, 256},
		{257, 512},
		{4096, 4096},
	}
	for _, tc := range cases {
		got := (tc.in + 255) &^ 255
		if got != tc.want {
			t.Fatalf("align256(%d) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

func TestVMMSlabInterfacesDefined(t *testing.T) {
	var _ VMMSlabBackend
	var _ SlabDMABackend
}
