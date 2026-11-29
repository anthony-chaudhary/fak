//go:build cuda && cgo

package compute

import (
	"fmt"
	"math"
	"testing"
)

// fak-test:runtime integration est=5s lane=optin
func TestCUDAInk2PackedQ8MatchesPanels(t *testing.T) {
	cb, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("CUDA backend is required")
	}
	for _, sh := range []struct{ out, in, rows, panel int }{
		{129, 2304, 14, 2}, {37, 2304, 13, 2},
		{97, 4096, 28, 4}, {17, 4096, 27, 4},
		{33, 9216, 56, 8}, {19, 9216, 51, 8},
	} {
		t.Run(fmt.Sprintf("%dx%d_T%d_C%d", sh.out, sh.in, sh.rows, sh.panel), func(t *testing.T) {
			checkPackedQ8Rows(t, cb, sh.out, sh.in, sh.rows, sh.panel)
		})
	}
}

func checkPackedQ8Rows(t *testing.T, cb *cudaBackend, out, in, rows, panel int) {
	t.Helper()
	const xoff, yoff, qoff, poison = 5, 3, 4, 0x7fc00000
	weights := make([]float32, out*in)
	for i := range weights {
		weights[i] = float32((i*17+i/49)%83-41) / 61
	}
	w := cb.Upload(NewF32(cb, []int{out, in}, weights), Q8_0)
	defer cb.Free(w)
	x := make([]float32, xoff+rows*in)
	for row := 0; row < rows; row++ {
		for j := 0; j < in; j++ {
			if j/32%7 != 0 {
				x[xoff+row*in+j] = float32(((row+7)*(j+13)+j/43)%113-56) / 89
			}
		}
		// One outlier changes the block scale without changing the exact contract.
		x[xoff+row*in+41] = -8.25
	}
	xd := mkResident(cb, []int{len(x)}, x)
	defer cb.Free(xd)
	q, err := cb.Ink2Alloc(qoff + rows*(in/4+in/32))
	if err != nil {
		t.Fatal(err)
	}
	defer cb.Free(q)
	qSmall, err := cb.Ink2Alloc(panel * (in/4 + in/32))
	if err != nil {
		t.Fatal(err)
	}
	defer cb.Free(qSmall)
	const baseline, packed, cached = 0, 1, 2
	var ys [3]Tensor
	length := yoff + rows*out + 1
	for i := range ys {
		guard := make([]float32, length)
		for j := range guard {
			guard[j] = math.Float32frombits(poison)
		}
		ys[i] = mkResident(cb, []int{length}, guard)
		defer cb.Free(ys[i])
	}
	for at := 0; at < rows; at += panel {
		n := min(panel, rows-at)
		ok, err := cb.Ink2VQ8Rows(w, Ink2At(xd, xoff+at*in), Ink2Ref{}, Ink2At(qSmall, 0),
			Ink2At(ys[baseline], yoff+at*out), n, true)
		if !ok || err != nil {
			t.Fatalf("reference panel %d/%d accepted=%v err=%v", at, n, ok, err)
		}
	}
	if ok, err := cb.Ink2VQ8Packed(w, Ink2At(xd, xoff), Ink2At(q, qoff-1), Ink2At(ys[packed], yoff), rows, true); ok || err != nil {
		t.Fatalf("misaligned scratch accepted=%v err=%v", ok, err)
	}
	if ok, err := cb.Ink2VQ8Packed(w, Ink2At(xd, xoff), Ink2At(q, qoff), Ink2At(ys[packed], yoff), rows, true); !ok || err != nil {
		t.Fatalf("packed accepted=%v err=%v", ok, err)
	}
	if ok, err := cb.Ink2VQ8Packed(w, Ink2Ref{}, Ink2At(q, qoff), Ink2At(ys[cached], yoff), rows, false); !ok || err != nil {
		t.Fatalf("cached accepted=%v err=%v", ok, err)
	}
	var values [3][]float32
	for i := range values {
		values[i], err = cb.Ink2Read(Ink2At(ys[i], 0), length)
		if err != nil || len(values[i]) != length {
			t.Fatalf("output %d length=%d err=%v", i, len(values[i]), err)
		}
	}
	for i, value := range values[baseline] {
		want, got, reused := math.Float32bits(value), math.Float32bits(values[packed][i]), math.Float32bits(values[cached][i])
		guard := i < yoff || i == length-1
		if want != got || want != reused || (want == poison) != guard || (!guard && (math.IsNaN(float64(value)) || math.IsInf(float64(value), 0))) {
			t.Fatalf("offset=%d panel=%08x packed=%08x cached=%08x guard=%v", i, want, got, reused, guard)
		}
	}
}
