//go:build cuda && cgo

package compute

import (
	"fmt"
	"math"
	"testing"
)

// fak-test:runtime integration est=8s lane=optin
func TestCUDAInk2DFlashLinearQuadBitwise(t *testing.T) {
	device, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("CUDA backend is required")
	}
	const tokens = 8
	for _, sh := range []struct{ rows, cols int }{
		{19, 67},     // partial output CTA and odd reduction width
		{576, 2304},  // attention and MLP convolution projections
		{4096, 2304}, // query projection
		{1024, 2304}, // key and value projections
		{2304, 4096}, // attention output projection
		{6912, 2304}, // gate and up projections
		{2304, 6912}, // down projection
	} {
		t.Run(fmt.Sprintf("rows%d_cols%d", sh.rows, sh.cols), func(t *testing.T) {
			upload := func(data []float32) Tensor {
				t.Helper()
				buffer := mkResident(device, []int{len(data)}, data)
				t.Cleanup(func() { device.Free(buffer) })
				return buffer
			}
			words := make([]float32, (sh.rows*sh.cols+1)/2)
			for i := 0; i < sh.rows*sh.cols; i++ {
				weight := float32((i*19+i/17)%29-14) / 8
				code := math.Float32bits(weight) >> 16
				packed := math.Float32bits(words[i/2]) | code<<uint(16*(i%2))
				words[i/2] = math.Float32frombits(packed)
			}
			w := upload(words)
			w.Dtype, w.Shape = BF16, []int{sh.rows, sh.cols}

			const poison = 0x7fc00000
			var inputs, scalar, pair, quad [4]Ink2Ref
			for i := range inputs {
				xoff, yoff := 5+i, 3+i
				activation := make([]float32, xoff+tokens*sh.cols)
				for j := range activation {
					activation[j] = float32(((j+19)*(j%71+5)+i*11)%113-56) / 89
				}
				inputs[i] = Ink2At(upload(activation), xoff)
				for _, result := range []*[4]Ink2Ref{&scalar, &pair, &quad} {
					buffer := make([]float32, yoff+tokens*sh.rows+1)
					for j := range buffer {
						buffer[j] = math.Float32frombits(poison)
					}
					result[i] = Ink2At(upload(buffer), yoff)
				}
				if err := device.Ink2DFLinear([]Ink2Ref{inputs[i]}, w, scalar[i], tokens); err != nil {
					t.Fatal(err)
				}
			}
			for i := 0; i < len(inputs); i += 2 {
				if err := device.Ink2DFLinearPair(inputs[i], inputs[i+1], w, pair[i], pair[i+1], tokens, tokens); err != nil {
					t.Fatal(err)
				}
			}
			if err := device.Ink2DFLinearQuad(inputs, w, quad); err != nil {
				t.Fatal(err)
			}
			read := func(ref Ink2Ref) []float32 {
				t.Helper()
				n := ref.Off + tokens*sh.rows + 1
				data, err := device.Ink2Read(Ink2At(ref.T, 0), n)
				if err != nil || len(data) != n {
					t.Fatalf("read %d of %d F32 words: %v", len(data), n, err)
				}
				return data
			}
			for i := range quad {
				a, b, c := read(scalar[i]), read(pair[i]), read(quad[i])
				for j := range a {
					want, paired, got := math.Float32bits(a[j]), math.Float32bits(b[j]), math.Float32bits(c[j])
					guard := j < quad[i].Off || j == len(a)-1
					if want != paired || want != got || (want == poison) != guard ||
						(!guard && (math.IsNaN(float64(c[j])) || math.IsInf(float64(c[j]), 0))) {
						t.Fatalf("panel=%d offset=%d scalar=%08x pair=%08x quad=%08x guard=%v", i, j, want, paired, got, guard)
					}
				}
			}
		})
	}
}
