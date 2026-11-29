//go:build cuda && cgo

package compute

import (
	"math"
	"testing"
)

func TestCUDAInk2DFlash2BaseOps(t *testing.T) {
	cb := cudaNVFP4OrSkip(t)
	const rows, heads, dim, capacity = 5, 2, 128, 7
	const width = heads * dim
	const eps, theta = float32(1e-6), 10000.0
	for _, tc := range []struct {
		name      string
		pos, base int
	}{
		{name: "positive_context_subchunk", pos: 2, base: 9},
		{name: "negative_base_with_valid_position", pos: 17, base: -5},
		{name: "original_cursor", pos: 7},
	} {
		t.Run(tc.name, func(t *testing.T) {
			put := func(host []float32) Ink2Ref {
				t.Helper()
				buf, err := cb.Ink2Alloc(len(host))
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { cb.Free(buf) })
				ref := Ink2At(buf, 0)
				if err := cb.Ink2Write(ref, host); err != nil {
					t.Fatal(err)
				}
				return ref
			}
			read := func(ref Ink2Ref, n int) []float32 {
				t.Helper()
				got, err := cb.Ink2Read(ref, n)
				if err != nil {
					t.Fatal(err)
				}
				return got
			}
			bitsEqual := func(name string, got, want []float32) {
				t.Helper()
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						t.Fatalf("%s[%d]=%08x want %08x", name, i, math.Float32bits(got[i]), math.Float32bits(want[i]))
					}
				}
			}
			data, wt, initial := make([]float32, rows*width), make([]float32, dim), make([]float32, capacity*width)
			for i := range data {
				data[i] = float32((i*11+3)%61-30) / 32
			}
			data[0] = math.Float32frombits(0x80000000)
			for i := range wt {
				wt[i] = 0.5 + float32(i%13)/16
			}
			for i := range initial {
				initial[i] = float32(-2 - i)
			}
			x, w := put(data), put(wt)
			pos := put([]float32{math.Float32frombits(uint32(tc.pos))})
			effective := tc.pos + tc.base
			shifted := put([]float32{math.Float32frombits(uint32(effective))})
			wrap := func(src []float32) []float32 {
				out := append([]float32(nil), initial...)
				for r := range rows {
					copy(out[((effective+r)%capacity)*width:], src[r*width:(r+1)*width])
				}
				return out
			}
			stored := put(initial)
			if err := cb.Ink2DFRingStore(x, stored, pos, rows, width, capacity, tc.base); err != nil {
				t.Fatal(err)
			}
			bitsEqual("values ring", read(stored, len(initial)), wrap(data))
			linear := put(make([]float32, len(data)))
			if err := cb.Ink2DQK(x, w, linear, shifted, rows, heads, dim, 0, false, eps, theta); err != nil {
				t.Fatal(err)
			}
			want := read(linear, len(data))
			inPlace := put(data)
			if err := cb.Ink2DFQKRope(inPlace, w, inPlace, pos, rows, heads, dim, 0, tc.base, false, eps, theta); err != nil {
				t.Fatal(err)
			}
			bitsEqual("in-place QK RoPE", read(inPlace, len(data)), want)
			rotated := put(initial)
			if err := cb.Ink2DFQKRope(x, w, rotated, pos, rows, heads, dim, capacity, tc.base, true, eps, theta); err != nil {
				t.Fatal(err)
			}
			bitsEqual("rotated-key ring", read(rotated, len(initial)), wrap(want))
			if err := cb.Ink2DFRingStore(x, stored, pos, rows, width, rows-1, tc.base); err == nil {
				t.Fatal("accepted more simultaneous source rows than destination slots")
			}
		})
	}
}
