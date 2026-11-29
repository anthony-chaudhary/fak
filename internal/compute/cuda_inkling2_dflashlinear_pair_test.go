//go:build cuda && cgo

package compute

import (
	"fmt"
	"math"
	"testing"
)

// fak-test:runtime integration est=5s lane=optin
func TestCUDAInk2DFlashLinearPairBitwise(t *testing.T) {
	device, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("CUDA backend is required")
	}
	for _, sh := range []struct{ rows, cols, na, nb int }{
		{19, 67, 1, 7}, {17, 91, 6, 3}, {4096, 2304, 8, 8}, {2304, 4096, 8, 8},
	} {
		t.Run(fmt.Sprintf("rows%d_cols%d_n%d_%d", sh.rows, sh.cols, sh.na, sh.nb), func(t *testing.T) {
			words := make([]float32, (sh.rows*sh.cols+1)/2)
			for i := 0; i < sh.rows*sh.cols; i++ {
				v := float32((i*19+i/17)%29-14) / 8
				bits := math.Float32bits(v) >> 16
				word := math.Float32bits(words[i/2]) | bits<<uint(16*(i%2))
				words[i/2] = math.Float32frombits(word)
			}
			dw := mkResident(device, []int{len(words)}, words)
			defer device.Free(dw)
			w := dw
			w.Dtype, w.Shape = BF16, []int{sh.rows, sh.cols}

			const xoff, yoff, poison = 5, 3, 0x7fc00000
			var in, baseline, paired [2]Ink2Ref
			for lane, count := range [2]int{sh.na, sh.nb} {
				x := make([]float32, xoff+count*sh.cols)
				for i := range x {
					x[i] = float32(((i+19)*(i%71+5)+lane*11)%113-56) / 89
				}
				dx := mkResident(device, []int{len(x)}, x)
				defer device.Free(dx)
				in[lane] = Ink2At(dx, xoff)
				y := make([]float32, yoff+count*sh.rows+1)
				for i := range y {
					y[i] = math.Float32frombits(poison)
				}
				a := mkResident(device, []int{len(y)}, y)
				defer device.Free(a)
				b := mkResident(device, []int{len(y)}, append([]float32(nil), y...))
				defer device.Free(b)
				baseline[lane], paired[lane] = Ink2At(a, yoff), Ink2At(b, yoff)
				if err := device.Ink2DFLinear([]Ink2Ref{in[lane]}, w, baseline[lane], count); err != nil {
					t.Fatal(err)
				}
			}
			if err := device.Ink2DFLinearPair(in[0], in[1], w, paired[0], paired[1], sh.na, sh.nb); err != nil {
				t.Fatal(err)
			}
			for lane, count := range [2]int{sh.na, sh.nb} {
				length := yoff + count*sh.rows + 1
				a, err := device.Ink2Read(Ink2At(baseline[lane].T, 0), length)
				if err != nil {
					t.Fatal(err)
				}
				b, err := device.Ink2Read(Ink2At(paired[lane].T, 0), length)
				if err != nil {
					t.Fatal(err)
				}
				if len(a) != length || len(b) != length {
					t.Fatal("incomplete result")
				}
				for i := range a {
					want, got := math.Float32bits(a[i]), math.Float32bits(b[i])
					guard := i < yoff || i == length-1
					if want != got || (want == poison) != guard || (!guard && math.IsNaN(float64(a[i]))) {
						t.Fatalf("lane=%d offset=%d scalar=%08x pair=%08x guard=%v", lane, i, want, got, guard)
					}
				}
			}
		})
	}
}
