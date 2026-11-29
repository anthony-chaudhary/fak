//go:build cuda && cgo

package compute

import (
	"fmt"
	"math"
	"testing"
)

func TestCUDAInk2DFlashLinear(t *testing.T) {
	device := cudaOrSkip(t)
	for _, sh := range []struct{ rows, cols, segs, tokens int }{
		{1, 36, 1, 1}, {17, 198, 2, 5}, {19, 201, 3, 7}, {17, 9216, 4, 3}, {4096, 2304, 1, 8},
	} {
		t.Run(fmt.Sprintf("r%d_c%d_s%d_t%d", sh.rows, sh.cols, sh.segs, sh.tokens), func(t *testing.T) {
			weights := make([]float32, sh.rows*sh.cols)
			words := make([]float32, (len(weights)+1)/2)
			for i := range weights {
				weights[i] = float32((i*19+i/17)%29-14) / 8
				bits := math.Float32bits(weights[i]) >> 16
				word := math.Float32bits(words[i/2]) | bits<<uint(16*(i%2))
				words[i/2] = math.Float32frombits(word)
			}
			dw := mkResident(device, []int{len(words)}, words)
			defer device.Free(dw)
			w := dw
			w.Dtype, w.Shape = BF16, []int{sh.rows, sh.cols}
			span := sh.cols / sh.segs
			rows := make([][]float32, sh.segs)
			input := make([]Ink2Ref, sh.segs)
			for seg := range input {
				rows[seg] = make([]float32, sh.tokens*span)
				for i := range rows[seg] {
					rows[seg][i] = float32((i*13+i/33+seg*2)%37-18) / 16
				}
				dx := mkResident(device, []int{len(rows[seg])}, rows[seg])
				defer device.Free(dx)
				input[seg] = Ink2At(dx, 0)
			}
			poison := make([]float32, sh.rows*sh.tokens)
			for i := range poison {
				poison[i] = math.Float32frombits(0x7fc00000)
			}
			dy := mkResident(device, []int{len(poison)}, poison)
			defer device.Free(dy)
			y := Ink2At(dy, 0)
			if err := device.Ink2DFLinear(input, w, y, sh.tokens); err != nil {
				t.Fatal(err)
			}
			got, err := device.Ink2Read(y, len(poison))
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range got {
				tok, row := i/sh.rows, i%sh.rows
				var want float32
				for seg, input := range rows {
					at := row*sh.cols + seg*span
					for k := range span {
						want += input[tok*span+k] * weights[at+k]
					}
				}
				if math.Float32bits(v) != math.Float32bits(want) {
					t.Fatalf("token=%d output=%d: got %v (%08x), want %v (%08x)",
						tok, row, v, math.Float32bits(v), want, math.Float32bits(want))
				}
			}
		})
	}
}
