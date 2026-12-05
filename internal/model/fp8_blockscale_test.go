package model

import (
	"math"
	"testing"
)

func TestFP8E4M3ToF32Golden(t *testing.T) {
	cases := []struct {
		b    byte
		want float32
	}{
		{0x00, 0},           // +0
		{0x01, 0.001953125}, // smallest subnormal: 2^-9
		{0x04, 0.0078125},   // subnormal: 2^-6 * 4/8
		{0x07, 0.013671875}, // largest subnormal: 2^-6 * 7/8
		{0x08, 0.015625},    // smallest normal: 2^-6
		{0x30, 0.5},         // exp=6: 2^-1
		{0x38, 1.0},         // exp=7,man=0: 1.0
		{0x3A, 1.25},        // exp=7,man=2
		{0x3F, 1.875},       // exp=7,man=7
		{0x40, 2.0},         // exp=8
		{0x78, 256.0},       // exp=15,man=0
		{0x7E, 448.0},       // exp=15,man=6: max finite
		{0xB8, -1.0},        // sign,exp=7,man=0
	}
	for _, c := range cases {
		if got := fp8E4M3ToF32(c.b); got != c.want {
			t.Errorf("fp8E4M3ToF32(0x%02x) = %v, want %v", c.b, got, c.want)
		}
	}

	if got := fp8E4M3ToF32(0x80); got != 0 || !math.Signbit(float64(got)) {
		t.Errorf("fp8E4M3ToF32(0x80) = %v, want -0", got)
	}
	for _, b := range []byte{0x7f, 0xff} {
		if got := fp8E4M3ToF32(b); !math.IsNaN(float64(got)) {
			t.Errorf("fp8E4M3ToF32(0x%02x) = %v, want NaN", b, got)
		}
	}
}

func TestDecodeFP8BlockScaleSingleBlock(t *testing.T) {
	weight := []byte{0x38, 0x40, 0x30, 0xB8}
	got, err := decodeFP8BlockScale("t", 2, 2, weight, []float32{3.0})
	if err != nil {
		t.Fatalf("decodeFP8BlockScale: %v", err)
	}
	want := []float32{3.0, 6.0, 1.5, -3.0}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("out[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestDecodeFP8BlockScaleTiling(t *testing.T) {
	const O, I = 130, 130
	weight := make([]byte, O*I)
	for i := range weight {
		weight[i] = 0x38 // 1.0, so dequant == the block scale
	}
	scaleInv := []float32{10, 20, 30, 40}
	got, err := decodeFP8BlockScale("t", O, I, weight, scaleInv)
	if err != nil {
		t.Fatalf("decodeFP8BlockScale: %v", err)
	}
	for o := 0; o < O; o++ {
		for i := 0; i < I; i++ {
			want := scaleInv[(o/fp8BlockDim)*2+i/fp8BlockDim]
			if g := got[o*I+i]; g != want {
				t.Fatalf("out[%d,%d] = %v, want %v (block %d,%d)", o, i, g, want, o/fp8BlockDim, i/fp8BlockDim)
			}
		}
	}
}

func TestDecodeFP8BlockScaleFailClosed(t *testing.T) {
	cases := []struct {
		name     string
		O, I     int
		weight   []byte
		scaleInv []float32
	}{
		{"non-positive O", 0, 4, nil, nil},
		{"non-positive I", 4, 0, nil, nil},
		{"weight too short", 2, 2, []byte{0x38, 0x38}, []float32{1}},
		{"weight too long", 2, 2, []byte{0x38, 0x38, 0x38, 0x38, 0x38}, []float32{1}},
		{"scaleInv wrong count", 2, 2, []byte{0x38, 0x38, 0x38, 0x38}, []float32{1, 2}},
		{"scaleInv empty", 130, 130, make([]byte, 130*130), []float32{1}},
	}
	for _, c := range cases {
		if _, err := decodeFP8BlockScale(c.name, c.O, c.I, c.weight, c.scaleInv); err == nil {
			t.Errorf("%s: want error, got nil", c.name)
		}
	}
}
