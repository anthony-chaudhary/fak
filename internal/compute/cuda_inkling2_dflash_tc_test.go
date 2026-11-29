//go:build cuda && cgo

package compute

import (
	"fmt"
	"math"
	"testing"
)

// fak-test:runtime integration est=10s lane=optin
func TestCUDAInk2DFLinearBatchTC(t *testing.T) {
	device, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("CUDA backend is required")
	}
	const tokens = 8
	shapes := []struct{ rows, cols int }{
		{19, 67},      // odd CTA tail and odd reduction width
		{2304, 2304},  // square hidden projection
		{2304, 4096},  // attention output projection
		{4096, 2304},  // query projection
		{11520, 2304}, // wide FFN / fused projection
	}
	laneCounts := []int{2, 4, 8}
	for _, lanes := range laneCounts {
		for _, sh := range shapes {
			t.Run(fmt.Sprintf("lanes%d_rows%d_cols%d", lanes, sh.rows, sh.cols), func(t *testing.T) {
				upload := func(data []float32) Tensor {
					t.Helper()
					buf := mkResident(device, []int{len(data)}, data)
					t.Cleanup(func() { device.Free(buf) })
					return buf
				}
				words := make([]float32, (sh.rows*sh.cols+1)/2)
				for i := 0; i < sh.rows*sh.cols; i++ {
					weight := float32((i*19+i/17)%29-14) / 32
					code := math.Float32bits(weight) >> 16
					packed := math.Float32bits(words[i/2]) | code<<uint(16*(i%2))
					words[i/2] = math.Float32frombits(packed)
				}
				w := upload(words)
				w.Dtype, w.Shape = BF16, []int{sh.rows, sh.cols}

				const poison = 0x7fc00000
				inputs := make([]Ink2Ref, lanes)
				scalar := make([]Ink2Ref, lanes)
				batched := make([]Ink2Ref, lanes)
				for i := 0; i < lanes; i++ {
					xoff, yoff := 5+i, 3+i
					act := make([]float32, xoff+tokens*sh.cols)
					for j := range act {
						act[j] = float32(((j+19)*(j%71+5)+i*11)%113-56) / 128
					}
					inputs[i] = Ink2At(upload(act), xoff)
					for _, dst := range [][]Ink2Ref{scalar, batched} {
						buf := make([]float32, yoff+tokens*sh.rows+1)
						for j := range buf {
							buf[j] = math.Float32frombits(poison)
						}
						dst[i] = Ink2At(upload(buf), yoff)
					}
					if err := device.Ink2DFLinear([]Ink2Ref{inputs[i]}, w, scalar[i], tokens); err != nil {
						t.Fatal(err)
					}
				}
				if lanes == 8 {
					var in8, out8 [8]Ink2Ref
					copy(in8[:], inputs)
					copy(out8[:], batched)
					if err := device.Ink2DFLinearOctetTC(in8, w, out8); err != nil {
						t.Fatal(err)
					}
				} else {
					if err := device.Ink2DFLinearBatchTC(inputs, w, batched, tokens); err != nil {
						t.Fatal(err)
					}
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
				var maxDiff float64
				for i := 0; i < lanes; i++ {
					want := read(scalar[i])
					got := read(batched[i])
					for j := range want {
						guard := j < batched[i].Off || j == len(want)-1
						wb, gb := math.Float32bits(want[j]), math.Float32bits(got[j])
						if guard {
							if wb != poison || gb != poison {
								t.Fatalf("lane=%d guard offset=%d want=%08x got=%08x", i, j, wb, gb)
							}
							continue
						}
						if math.IsNaN(float64(got[j])) || math.IsInf(float64(got[j]), 0) {
							t.Fatalf("lane=%d offset=%d non-finite got=%v", i, j, got[j])
						}
						diff := math.Abs(float64(got[j] - want[j]))
						if diff > maxDiff {
							maxDiff = diff
						}
						if diff >= 1e-2 {
							t.Fatalf("lane=%d offset=%d want=%g got=%g diff=%g >= 1e-2", i, j, want[j], got[j], diff)
						}
					}
				}
				t.Logf("lanes=%d shape=%dx%d max_abs_diff=%g", lanes, sh.rows, sh.cols, maxDiff)
			})
		}
	}
}
