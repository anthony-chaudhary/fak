//go:build cuda && cgo

package compute

import (
	"fmt"
	"math"
	"testing"
)

func TestCUDAInk2DFlashConvBitwise(t *testing.T) {
	device := cudaOrSkip(t)
	seed := lcg(0x6cc7f32f)
	for _, shape := range []struct{ rows, hidden, group int }{{1, 64, 8}, {3, 2304, 16}, {8, 2304, 16}} {
		t.Run(fmt.Sprintf("rows%d", shape.rows), func(t *testing.T) {
			n := shape.rows * shape.hidden
			groups := shape.hidden / shape.group
			x := rscale(&seed, n, 1)
			dyn := rscale(&seed, shape.rows*4*groups, 0.25)
			base := rscale(&seed, 4*shape.hidden, 1)
			residual := rscale(&seed, n, 1)
			words := make([]float32, len(base)/2)
			for i := range words {
				a := math.Float32bits(base[2*i]) & 0xffff0000
				b := math.Float32bits(base[2*i+1]) & 0xffff0000
				base[2*i], base[2*i+1] = math.Float32frombits(a), math.Float32frombits(b)
				words[i] = math.Float32frombits(a>>16 | b)
			}
			dx := mkResident(device, []int{n}, x)
			defer device.Free(dx)
			dd := mkResident(device, []int{len(dyn)}, dyn)
			defer device.Free(dd)
			db := mkResident(device, []int{len(words)}, words)
			defer device.Free(db)
			b := db
			b.Dtype, b.Shape = BF16, []int{4, shape.hidden}
			for side := 0; side < 2; side++ {
				t.Run(fmt.Sprintf("side%d", side), func(t *testing.T) {
					initial := make([]float32, n)
					for i := range initial {
						initial[i] = math.Float32frombits(0x7fc00000)
					}
					if side == 1 {
						copy(initial, residual)
					}
					dout := mkResident(device, []int{n}, initial)
					defer device.Free(dout)
					out := Ink2At(dout, 0)
					var resid Ink2Ref
					if side == 1 {
						resid = out
					}
					if err := device.Ink2DFConv(Ink2At(dx, 0), Ink2At(dd, 0), b, resid, out,
						shape.rows, shape.hidden, shape.group, 2, side); err != nil {
						t.Fatal(err)
					}
					got, err := device.Ink2Read(out, n)
					if err != nil {
						t.Fatal(err)
					}
					for i, v := range got {
						row, ch := i/shape.hidden, i%shape.hidden
						baseOff := 2*side*shape.hidden + ch
						dynOff := (row*4+side*2)*groups + ch/shape.group
						w := float32(x[i] * float32(base[baseOff]+dyn[dynOff]))
						if row > 0 {
							prev := float32(x[i-shape.hidden] * float32(base[baseOff+shape.hidden]+dyn[dynOff+groups]))
							w = float32(w + prev)
						}
						if side == 1 {
							w = float32(w + residual[i])
						}
						if math.Float32bits(w) != math.Float32bits(v) {
							t.Fatalf("row %d channel %d: want %08x got %08x", row, ch, math.Float32bits(w), math.Float32bits(v))
						}
					}
				})
			}
		})
	}
}
