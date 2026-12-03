package model

import (
	"math"
	"testing"
)

func TestNVFP4FP8BlockQDQ_FP8ScalarRoundTrip(t *testing.T) {
	exact := []float32{0.0, 0.5, 1.0, 1.5, 2.0, -3.5, 448.0, -448.0, 0.015625}
	for _, v := range exact {
		q := QuantizeFP8E4M3(v)
		dq := DequantizeFP8E4M3(q)
		if dq != v {
			t.Fatalf("FP8 round-trip mismatch for %g: encoded=0x%02x decoded=%g", v, q, dq)
		}
	}

	// Saturation above 448.0.
	if dq := DequantizeFP8E4M3(QuantizeFP8E4M3(1000.0)); dq != 448.0 {
		t.Fatalf("expected saturation to 448.0, got %g", dq)
	}
	if dq := DequantizeFP8E4M3(QuantizeFP8E4M3(-1000.0)); dq != -448.0 {
		t.Fatalf("expected saturation to -448.0, got %g", dq)
	}

	// NaN propagation.
	if dq := DequantizeFP8E4M3(QuantizeFP8E4M3(float32(math.NaN()))); !math.IsNaN(float64(dq)) {
		t.Fatalf("expected NaN, got %g", dq)
	}
}

func TestNVFP4FP8BlockQDQ_E2M1RoundToEven(t *testing.T) {
	cases := []struct {
		in   float32
		want float32
	}{
		{0.0, 0.0},
		{0.25, 0.0}, // tie between 0.0 (idx 0, even) and 0.5 (idx 1, odd) -> 0.0
		{0.75, 1.0}, // tie between 0.5 (idx 1, odd) and 1.0 (idx 2, even) -> 1.0
		{1.25, 1.0}, // tie between 1.0 (idx 2, even) and 1.5 (idx 3, odd) -> 1.0
		{1.75, 2.0}, // tie between 1.5 (idx 3, odd) and 2.0 (idx 4, even) -> 2.0
		{2.5, 2.0},  // tie between 2.0 (idx 4, even) and 3.0 (idx 5, odd) -> 2.0
		{3.5, 4.0},  // tie between 3.0 (idx 5, odd) and 4.0 (idx 6, even) -> 4.0
		{5.0, 4.0},  // tie between 4.0 (idx 6, even) and 6.0 (idx 7, odd) -> 4.0
		{-1.75, -2.0},
		{9.0, 6.0},
		{-9.0, -6.0},
	}
	for _, tc := range cases {
		got := DequantizeNVFP4Scalar(QuantizeNVFP4Scalar(tc.in))
		if got != tc.want {
			t.Fatalf("NVFP4 RTE(%g): got %g, want %g", tc.in, got, tc.want)
		}
	}
}

func TestNVFP4FP8BlockQDQ_Block16TwoLevelScale(t *testing.T) {
	// 32 elements = 2 blocks of 16.
	input := make([]float32, 32)
	for i := 0; i < 16; i++ {
		input[i] = float32(i-8) * 0.25
	}
	for i := 16; i < 32; i++ {
		input[i] = float32(i-24) * 1.5
	}

	tensor, err := QuantizeNVFP4Block16(input, 0)
	if err != nil {
		t.Fatalf("QuantizeNVFP4Block16: %v", err)
	}
	if len(tensor.BlockScales) != 2 || len(tensor.PackedData) != 16 {
		t.Fatalf("unexpected packed lengths: scales=%d data=%d", len(tensor.BlockScales), len(tensor.PackedData))
	}

	recon, err := DequantizeNVFP4Block16(tensor)
	if err != nil {
		t.Fatalf("DequantizeNVFP4Block16: %v", err)
	}
	if len(recon) != len(input) {
		t.Fatalf("recon len=%d, want %d", len(recon), len(input))
	}
	for i := range input {
		if math.Abs(float64(recon[i]-input[i])) > 2.0 {
			t.Fatalf("element %d: recon=%g input=%g error too large", i, recon[i], input[i])
		}
	}

	// Zero block must not produce NaN.
	zeros := make([]float32, 16)
	zt, err := QuantizeNVFP4Block16(zeros, 0)
	if err != nil {
		t.Fatalf("zero QuantizeNVFP4Block16: %v", err)
	}
	zRecon, err := DequantizeNVFP4Block16(zt)
	if err != nil {
		t.Fatalf("zero DequantizeNVFP4Block16: %v", err)
	}
	for i, v := range zRecon {
		if v != 0 {
			t.Fatalf("zero element %d: got %g", i, v)
		}
	}

	// Invalid length rejected.
	if _, err := QuantizeNVFP4Block16(make([]float32, 15), 0); err == nil {
		t.Fatal("expected error for non-multiple-of-16 length")
	}
}

func TestNVFP4FP8BlockQDQ_FP8BlockRoundTrip(t *testing.T) {
	input := make([]float32, 40)
	for i := range input {
		input[i] = float32(i-20) * 0.37
	}
	bt, err := QuantizeFP8Block(input, 16)
	if err != nil {
		t.Fatalf("QuantizeFP8Block: %v", err)
	}
	if len(bt.Scales) != 3 {
		t.Fatalf("expected 3 blocks for 40 elements with blockSize=16, got %d", len(bt.Scales))
	}
	recon, err := DequantizeFP8Block(bt)
	if err != nil {
		t.Fatalf("DequantizeFP8Block: %v", err)
	}
	for i := range input {
		tol := math.Abs(float64(input[i]))*0.08 + 0.05
		if math.Abs(float64(recon[i]-input[i])) > tol {
			t.Fatalf("index %d: got %g, want %g (tol=%g)", i, recon[i], input[i], tol)
		}
	}
}
