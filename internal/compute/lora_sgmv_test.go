package compute

import (
	"errors"
	"math"
	"testing"
)

func TestLoRASGMVMultiAdapterSegmentedParity(t *testing.T) {
	t.Parallel()

	be := Default()
	sgmv, ok := be.(LoRASGMVBackend)
	if !ok {
		t.Fatal("Default cpuBackend must implement LoRASGMVBackend")
	}

	const (
		totalTokens = 5
		in          = 4
		out         = 3
	)

	xHost := []float32{
		1, 2, -1, 0.5,
		0.5, -1, 2, 1,
		3, 0, -2, 1,
		-1, 1, 1, 2,
		2, -0.5, 0.25, -1,
	}
	yBase := []float32{
		0.1, 0.2, 0.3,
		-0.4, 0.5, -0.6,
		1.0, 2.0, 3.0,
		0.7, -0.8, 0.9,
		-1.1, 1.2, -1.3,
	}
	want := append([]float32(nil), yBase...)

	// Adapter 1: rank=2 on rows [0, 2)
	a1 := []float32{
		1, 0, -1, 2,
		0, 1, 0.5, -1,
	}
	b1 := []float32{
		0.5, -0.25,
		1.0, 0.5,
		-0.5, 1.5,
	}
	scale1 := float32(0.5)

	// Adapter 2: rank=1 on rows [3, 5) (row 2 is unadapted)
	a2 := []float32{0.25, -0.5, 1.0, 0.5}
	b2 := []float32{2.0, -1.0, 0.5}
	scale2 := float32(2.0)

	applyRef := func(row int, a, b []float32, rank int, scale float32) {
		tmp := make([]float32, rank)
		for r := 0; r < rank; r++ {
			var dot float32
			for i := 0; i < in; i++ {
				dot += a[r*in+i] * xHost[row*in+i]
			}
			tmp[r] = dot * scale
		}
		for o := 0; o < out; o++ {
			var acc float32
			for r := 0; r < rank; r++ {
				acc += b[o*rank+r] * tmp[r]
			}
			want[row*out+o] += acc
		}
	}
	applyRef(0, a1, b1, 2, scale1)
	applyRef(1, a1, b1, 2, scale1)
	applyRef(3, a2, b2, 1, scale2)
	applyRef(4, a2, b2, 1, scale2)

	y := be.Upload(NewF32(be, []int{totalTokens, out}, append([]float32(nil), yBase...)), F32)
	x := be.Upload(NewF32(be, []int{totalTokens, in}, xHost), F32)
	tA1 := be.Upload(NewF32(be, []int{2, in}, a1), F32)
	tB1 := be.Upload(NewF32(be, []int{out, 2}, b1), F32)
	tA2 := be.Upload(NewF32(be, []int{1, in}, a2), F32)
	tB2 := be.Upload(NewF32(be, []int{out, 1}, b2), F32)

	segs := []SGMVSegment{
		{Start: 0, Len: 2, A: tA1, B: tB1, Scale: scale1},
		{Start: 3, Len: 2, A: tA2, B: tB2, Scale: scale2},
	}
	if err := sgmv.ApplyLoRASGMV(y, x, segs, totalTokens, in, out); err != nil {
		t.Fatalf("ApplyLoRASGMV: %v", err)
	}
	got := be.Read(y)
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 {
			t.Fatalf("idx %d: got %v, want %v", i, got[i], want[i])
		}
	}
}

func TestLoRASGMVRefusesInvalidSegments(t *testing.T) {
	t.Parallel()

	be := Default()
	sgmv := be.(LoRASGMVBackend)

	y := be.Upload(NewF32(be, []int{4, 3}, make([]float32, 12)), F32)
	x := be.Upload(NewF32(be, []int{4, 4}, make([]float32, 16)), F32)
	a := be.Upload(NewF32(be, []int{2, 4}, make([]float32, 8)), F32)
	b := be.Upload(NewF32(be, []int{3, 2}, make([]float32, 6)), F32)

	cases := []struct {
		name string
		segs []SGMVSegment
	}{
		{"out_of_bounds", []SGMVSegment{{Start: 3, Len: 2, A: a, B: b, Scale: 1}}},
		{"overlapping", []SGMVSegment{{Start: 0, Len: 2, A: a, B: b, Scale: 1}, {Start: 1, Len: 2, A: a, B: b, Scale: 1}}},
		{"nan_scale", []SGMVSegment{{Start: 0, Len: 1, A: a, B: b, Scale: float32(math.NaN())}}},
		{"nil_factor", []SGMVSegment{{Start: 0, Len: 1, A: Tensor{}, B: b, Scale: 1}}},
		{"bad_shape", []SGMVSegment{{Start: 0, Len: 1, A: be.Upload(NewF32(be, []int{2, 3}, make([]float32, 6)), F32), B: b, Scale: 1}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := sgmv.ApplyLoRASGMV(y, x, tc.segs, 4, 4, 3)
			if !errors.Is(err, ErrLoRASGMVInvalidArgs) {
				t.Fatalf("got err=%v, want ErrLoRASGMVInvalidArgs", err)
			}
		})
	}
}
