//go:build cuda && cgo

package compute

import (
	"fmt"
	"math"
	"testing"
)

// fak-test:runtime integration est=5s lane=optin
func TestCUDAInk2VF32PackedBits(t *testing.T) {
	c, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("CUDA backend is required")
	}
	for _, shape := range []struct{ out, in, rows, panel int }{
		{48, 2304, 14, 2}, {128, 2304, 28, 4}, {511, 2304, 56, 8},
		{95, 95, 53, 8}, {97, 8192, 13, 2},
	} {
		t.Run(fmt.Sprintf("%dx%d_T%d", shape.out, shape.in, shape.rows), func(t *testing.T) {
			w := make([]float32, shape.out*shape.in)
			for i := range w {
				w[i] = float32((i*13+i/71)%263-131) / 97
			}
			const xoff, yoff = 13, 7
			x := make([]float32, xoff+shape.rows*shape.in)
			for i := range x {
				x[i] = float32((i*11+(i/41)*13)%527-261) / 173
			}
			y := make([]float32, yoff+shape.rows*shape.out+13)
			for i := range y {
				y[i] = float32(i%17 - 4)
			}
			weight := mkResident(c, []int{shape.out, shape.in}, w)
			input := mkResident(c, []int{len(x)}, x)
			want := mkResident(c, []int{len(y)}, append([]float32(nil), y...))
			got := mkResident(c, []int{len(y)}, append([]float32(nil), y...))
			for _, b := range []Tensor{weight, input, want, got} {
				defer c.Free(b)
			}
			for i := 0; i < shape.rows; i += shape.panel {
				supported, err := c.Ink2VRows(weight, Ink2At(input, xoff+i*shape.in),
					Ink2At(want, yoff+i*shape.out), min(shape.panel, shape.rows-i))
				if err != nil || !supported {
					t.Fatalf("ordinary row panel supported=%v err=%v", supported, err)
				}
			}
			supported, err := c.Ink2VF32Packed(weight, Ink2At(input, xoff), Ink2At(got, yoff), shape.rows)
			if err != nil || !supported {
				t.Fatalf("packed panel supported=%v err=%v", supported, err)
			}
			a, err := c.Ink2Read(Ink2At(want, 0), len(y))
			if err != nil {
				t.Fatal(err)
			}
			b, err := c.Ink2Read(Ink2At(got, 0), len(y))
			if err != nil {
				t.Fatal(err)
			}
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
					t.Fatalf("word %d ordinary=%08x packed=%08x", i, math.Float32bits(a[i]), math.Float32bits(b[i]))
				}
				if (i < yoff || i >= yoff+shape.rows*shape.out) && b[i] != y[i] {
					t.Fatalf("guard word %d overwritten", i)
				}
			}
		})
	}
}
