package model

import (
	"testing"
)

func TestAWQUnpack4bit(t *testing.T) {
	tests := []struct {
		b      byte
		wantLo uint8
		wantHi uint8
	}{
		{0x00, 0, 0},     // 00000000 -> 0, 0
		{0x12, 2, 1},     // 00010010 -> 0001(2), 0002(1)
		{0xab, 0xb, 0xa}, // 10101011 -> 1011(11), 1010(10)
		{0xff, 0xf, 0xf}, // 11111111 -> 15, 15
		{0x47, 7, 4},     // 01000111 -> 0111(7), 0100(4)
		{0x89, 9, 8},     // 10001001 -> 1001(9), 1000(8)
	}

	for _, tt := range tests {
		lo, hi := unpack4bit(tt.b)
		if lo != tt.wantLo || hi != tt.wantHi {
			t.Errorf("unpack4bit(0x%02x) = (%d, %d), want (%d, %d)",
				tt.b, lo, hi, tt.wantLo, tt.wantHi)
		}
	}
}

func TestAWQDequantRowScalar(t *testing.T) {
	scale := float32(0.1)
	packed := []byte{0x12, 0xab, 0x47, 0x89} // 8 weights
	want := []float32{
		(2 - 8) * 0.1,   // 0x12 low nibble = 2
		(1 - 8) * 0.1,   // 0x12 high nibble = 1
		(0xb - 8) * 0.1, // 0xab low nibble = 11
		(0xa - 8) * 0.1, // 0xab high nibble = 10
		(7 - 8) * 0.1,   // 0x47 low nibble = 7
		(4 - 8) * 0.1,   // 0x47 high nibble = 4
		(9 - 8) * 0.1,   // 0x89 low nibble = 9
		(8 - 8) * 0.1,   // 0x89 high nibble = 8
	}

	dst := make([]float32, 8)
	awqDequantRowScalar(dst, scale, &packed[0], 8)

	for i := range want {
		if !float32Close(dst[i], want[i]) {
			t.Errorf("dst[%d] = %f, want %f", i, dst[i], want[i])
		}
	}
}

func TestAWQDotProductScalar(t *testing.T) {
	scale := float32(0.1)
	packed := []byte{0x12, 0x34, 0x56, 0x78} // 8 weights
	x := []float32{1, 2, 3, 4, 5, 6, 7, 8}

	got := awqDotProductScalar(&packed[0], scale, &x[0], len(x))
	want := float32(-8.8)

	if !float32Close(got, want) {
		t.Errorf("dot = %f, want %f", got, want)
	}
}

func TestAWQQuantizeFromRaw(t *testing.T) {
	scale := float32(1.0)
	packed := make([]byte, 16)
	scales := []float32{scale, scale, scale, scale} // 4 output channels

	qt := quantizeAWQFromRaw(packed, scales, 4, 8)

	if qt.out != 4 {
		t.Errorf("out = %d, want 4", qt.out)
	}
	if qt.in != 8 {
		t.Errorf("in = %d, want 8", qt.in)
	}
}

func TestAWQMatRows(t *testing.T) {
	out, in := 2, 4
	packed := []byte{
		0x88, 0x88, // Row 0: weights [0, 0] (both nibbles = 8 - 8 = 0)
		0x80, 0x08, // Row 1: weights [-8, 0] then [0, -8] with zero-point subtraction
	}
	scales := []float32{1.0, 1.0}

	qt := quantizeAWQFromRaw(packed, scales, out, in)

	x := []float32{1, 2, 3, 4}

	y := awqMatRows(qt, x)

	if y[0] != 0 {
		t.Errorf("y[0] = %f, want 0", y[0])
	}
	if y[1] != -40 {
		t.Errorf("y[1] = %f, want -40", y[1])
	}
}

func TestAWQCosineSimilarity(t *testing.T) {
	tests := []struct {
		a, b []float32
		want float32
	}{
		{
			[]float32{1, 0, 0},
			[]float32{1, 0, 0},
			1.0, // identical
		},
		{
			[]float32{1, 0, 0},
			[]float32{0, 1, 0},
			0.0, // orthogonal
		},
		{
			[]float32{1, 2, 3},
			[]float32{2, 4, 6}, // b = 2*a
			1.0,                // parallel
		},
		{
			[]float32{1, 1, 1},
			[]float32{-1, -1, -1},
			-1.0, // opposite
		},
	}

	for _, tt := range tests {
		got := cosineSimilarity(tt.a, tt.b)
		if !float32Close(got, tt.want) {
			t.Errorf("cosineSimilarity() = %f, want %f", got, tt.want)
		}
	}
}

func TestAWQOracleThreshold(t *testing.T) {
	f32Weights := []float32{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}

	maxAbs := float32(0)
	for _, w := range f32Weights {
		if w < 0 {
			w = -w
		}
		if w > maxAbs {
			maxAbs = w
		}
	}
	scale := maxAbs / 7.0 // Use max/7 instead of max/15 for narrower range

	packed := make([]byte, len(f32Weights)/2)
	for i := 0; i < len(f32Weights); i += 2 {
		code0 := int8((f32Weights[i] / scale) + 8)
		code1 := int8((f32Weights[i+1] / scale) + 8)
		if code0 < 0 {
			code0 = 0
		}
		if code0 > 15 {
			code0 = 15
		}
		if code1 < 0 {
			code1 = 0
		}
		if code1 > 15 {
			code1 = 15
		}
		packed[i/2] = byte(code0) | (byte(code1) << 4)
	}

	dequant := make([]float32, len(f32Weights))
	awqDequantRowScalar(dequant, scale, &packed[0], len(f32Weights))

	sim := cosineSimilarity(f32Weights, dequant)

	if sim < 0.95 {
		t.Errorf("AWQ cosine similarity = %f, want ≥0.95 (naive scale, real AWQ achieves ≥0.995)", sim)
	}
}

func TestAWQTierDetection(t *testing.T) {
	switch awqTier {
	case awqTierScalar, awqTierAVX2, awqTierAVX512:
	default:
		t.Errorf("awqTier = %d, unexpected", awqTier)
	}
}

func float32Close(a, b float32) bool {
	const epsilon = 1e-5
	if a == b {
		return true
	}
	diff := a - b
	if diff < 0 {
		diff = -diff
	}
	maxAbs := b
	if a > maxAbs {
		maxAbs = a
	}
	if maxAbs > 1 {
		return diff/maxAbs < epsilon
	}
	return diff < epsilon
}

func BenchmarkAWQMatRows(b *testing.B) {
	out, in := 4096, 4096
	packed := make([]byte, out*in/2)
	scales := make([]float32, out)
	for i := range scales {
		scales[i] = 0.1
	}
	qt := quantizeAWQFromRaw(packed, scales, out, in)
	x := make([]float32, in)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = awqMatRows(qt, x)
	}
}

func BenchmarkAWQDotProductScalar(b *testing.B) {
	n := 4096
	packed := make([]byte, n/2)
	scale := float32(0.1)
	x := make([]float32, n)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = awqDotProductScalar(&packed[0], scale, &x[0], n)
	}
}
