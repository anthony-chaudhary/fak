//go:build cuda && cgo

package compute

import (
	"math"
	"testing"
)

func TestCUDAArgmaxRejectsInvalidLogits(t *testing.T) {
	be, ok := Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered")
	}
	am, ok := be.(interface{ Argmax(Tensor) int })
	if !ok {
		t.Fatal("cuda backend missing Argmax")
	}
	xf, hasXf := be.(interface {
		HostXferBytes() uint64
		ResetHostXfer()
	})
	nan := float32(math.NaN())
	pinf := float32(math.Inf(1))
	ninf := float32(math.Inf(-1))
	nzero := float32(math.Copysign(0, -1))

	runArgmax := func(vals []float32) (got int, nfErr *CUDAArgmaxNonFiniteError, xfer uint64) {
		dt := be.Upload(NewF32(Default(), []int{len(vals)}, vals), F32)
		defer be.Free(dt)
		if hasXf {
			xf.ResetHostXfer()
		}
		defer func() {
			if hasXf {
				xfer = xf.HostXferBytes()
			}
			if r := recover(); r != nil {
				if e, ok := r.(*CUDAArgmaxNonFiniteError); ok {
					nfErr = e
					return
				}
				panic(r)
			}
		}()
		got = am.Argmax(dt)
		return
	}

	validCases := []struct {
		name string
		vals []float32
		want int
	}{
		{"valid_max", []float32{-2.5, 1.25, 4.5, 3.0}, 2},
		{"lower_id_tie", []float32{1.0, 5.0, 5.0, 2.0}, 1},
		{"signed_zero_tie", []float32{-1.0, nzero, 0.0, -2.0}, 1},
		{"ninf_mask_with_finite", []float32{ninf, -3.5, ninf, -1.25}, 3},
		{"large_row_ninf_mask", func() []float32 {
			r := make([]float32, 1024)
			for i := range r {
				r[i] = ninf
			}
			r[513] = -0.25
			return r
		}(), 513},
	}
	for _, tc := range validCases {
		t.Run(tc.name, func(t *testing.T) {
			got, nfErr, xfer := runArgmax(tc.vals)
			if nfErr != nil {
				t.Fatalf("unexpected nonfinite error: %v", nfErr)
			}
			if got != tc.want {
				t.Fatalf("Argmax() = %d, want %d", got, tc.want)
			}
			if hasXf && xfer != 4 {
				t.Fatalf("HostXferBytes() = %d, want 4", xfer)
			}
		})
	}

	invalidCases := []struct {
		name string
		vals []float32
	}{
		{"single_nan_lane0", []float32{nan, 1.0, 5.0, 2.0}},
		{"single_nan_nonzero_lane", []float32{1.0, nan, 5.0, 2.0}},
		{"single_pinf", []float32{1.0, pinf, 5.0, 2.0}},
		{"all_ninf", []float32{ninf, ninf, ninf, ninf}},
		{"large_row_late_nan", func() []float32 {
			r := make([]float32, 1024)
			for i := range r {
				r[i] = float32(i) * 0.01
			}
			r[777] = nan
			return r
		}()},
	}
	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			got, nfErr, xfer := runArgmax(tc.vals)
			if nfErr == nil {
				t.Fatalf("expected *CUDAArgmaxNonFiniteError, got token=%d", got)
			}
			if hasXf && xfer != 4 {
				t.Fatalf("HostXferBytes() = %d, want 4", xfer)
			}
			after, afterErr, _ := runArgmax([]float32{-1.0, 2.0, 9.5, 3.0})
			if afterErr != nil || after != 2 {
				t.Fatalf("valid selection after invalid row failed: got=%d err=%v, want 2/nil", after, afterErr)
			}
		})
	}
}
