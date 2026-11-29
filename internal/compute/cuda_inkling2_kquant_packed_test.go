//go:build cuda && cgo

package compute

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"
)

// fak-test:runtime integration est=5s lane=optin
func TestCUDAInk2VKQuantPackedBitwise(t *testing.T) {
	cb, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("CUDA backend is required")
	}
	for _, tc := range []struct {
		dtype Dtype
		block int
		new   func(Backend, []int, []byte) Tensor
	}{
		{Q5_K, 176, NewQ5K}, {Q6_K, 210, NewQ6K},
	} {
		for _, sh := range []struct{ out, in, rows, panel int }{
			{73, 2304, 14, 2}, {57, 2304, 13, 2},
			{1153, 4608, 28, 4}, {257, 4608, 27, 4},
			{10241, 2304, 56, 8}, {513, 2304, 51, 8},
		} {
			t.Run(fmt.Sprintf("%s_%dx%d_T%d", tc.dtype, sh.out, sh.in, sh.rows), func(t *testing.T) {
				raw := make([]byte, sh.out*(sh.in/256)*tc.block)
				for i := range raw {
					raw[i] = byte((i*37 + i/59 + 11) % 251)
				}
				for b := 0; b < len(raw); b += tc.block {
					if tc.dtype == Q5_K {
						binary.LittleEndian.PutUint16(raw[b:], 0x3001)
						binary.LittleEndian.PutUint16(raw[b+2:], 0x2c03)
					} else {
						binary.LittleEndian.PutUint16(raw[b+208:], 0x3001)
					}
				}
				w := cb.Upload(tc.new(Default(), []int{sh.out, sh.in}, raw), tc.dtype)
				defer cb.Free(w)
				checkPackedKQuant(t, cb, w, sh.rows, sh.panel)
			})
		}
	}
}

func checkPackedKQuant(t *testing.T, cb *cudaBackend, w Tensor, rows, panel int) {
	t.Helper()
	out, in := w.Shape[0], w.Shape[1]
	const xoff, yoff, poison = 3, 5, 0x7fc00000
	x := make([]float32, xoff+rows*in)
	for i := range x {
		x[i] = float32(((i+11)*(i%121+7))%157-78) / 113
	}
	xd := mkResident(cb, []int{len(x)}, x)
	defer cb.Free(xd)
	length := yoff + rows*out + 1
	makeOutput := func() Tensor {
		y := make([]float32, length)
		for i := range y {
			y[i] = math.Float32frombits(poison)
		}
		return mkResident(cb, []int{len(y)}, y)
	}
	ref := makeOutput()
	defer cb.Free(ref)
	for start := 0; start < rows; start += panel {
		n := min(panel, rows-start)
		ok, err := cb.Ink2VRows(w, Ink2At(xd, xoff+start*in), Ink2At(ref, yoff+start*out), n)
		if !ok || err != nil {
			t.Fatalf("reference panel %d/%d accepted=%v err=%v", start, n, ok, err)
		}
	}
	want, err := cb.Ink2Read(Ink2At(ref, 0), length)
	if err != nil || len(want) != length {
		t.Fatalf("reference length=%d err=%v", len(want), err)
	}
	for _, tile := range []string{"14", "28"} {
		t.Run("tile"+tile, func(t *testing.T) {
			t.Setenv("FAK_INKLING2_PACKED_KQUANT_TILE", tile)
			y := makeOutput()
			defer cb.Free(y)
			ok, err := cb.Ink2VKQuantPacked(w, Ink2At(xd, xoff), Ink2At(y, yoff), rows)
			if !ok || err != nil {
				t.Fatalf("packed accepted=%v err=%v", ok, err)
			}
			got, err := cb.Ink2Read(Ink2At(y, 0), length)
			if err != nil || len(got) != length {
				t.Fatalf("packed length=%d err=%v", len(got), err)
			}
			for i, v := range want {
				a, b := math.Float32bits(v), math.Float32bits(got[i])
				guard := i < yoff || i == length-1
				if a != b || (a == poison) != guard || (!guard && (math.IsNaN(float64(v)) || math.IsInf(float64(v), 0))) {
					t.Fatalf("offset=%d panel=%08x packed=%08x guard=%v", i, a, b, guard)
				}
			}
		})
	}
}
