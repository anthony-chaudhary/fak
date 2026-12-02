package compute

import (
	"math"
	"math/rand"
	"testing"
)

// TestV41FP4UE4M3CodesRoundTrip checks every UE4M3 code up to 0x7e decodes to a
// strictly increasing value and re-encodes to itself.
func TestV41FP4UE4M3CodesRoundTrip(t *testing.T) {
	prev := float32(0)
	for c := 1; c <= v41FP4MaxScaleCode; c++ {
		v := v41FP4DecodeUE4M3(byte(c))
		if v <= prev {
			t.Fatalf("code %#x decodes to %g, not above %g", c, v, prev)
		}
		prev = v
		if got := EncodeE4M3(v); int(got) != c {
			t.Fatalf("code %#x -> %g -> %#x", c, v, got)
		}
	}
	if v := v41FP4DecodeUE4M3(v41FP4MaxScaleCode); v != 448 {
		t.Fatalf("max UE4M3 code decodes to %g, want 448", v)
	}
	if v := v41FP4DecodeUE4M3(1); v != float32(math.Ldexp(1, -9)) {
		t.Fatalf("smallest subnormal decodes to %g", v)
	}
}

// TestV41FP4RoundTripRepresentable builds weights that are exact in the layout:
// every 16-block holds E2M1 magnitudes and a 6 anchor, so the block scale is 448
// and the tensor scale is 6/2688. Dequantization must reproduce them.
func TestV41FP4RoundTripRepresentable(t *testing.T) {
	const n, k = 3, 48
	levels := []float32{0, 0.5, -0.5, 1, -1, 1.5, -1.5, 2, -2, 3, -3, 4, -4, 6, -6}
	w := make([]float32, n*k)
	for r := 0; r < n; r++ {
		for c := 0; c < k; c++ {
			w[r*k+c] = levels[(r*7+c*5)%len(levels)]
			if c%NVFP4BlockSize == 0 {
				w[r*k+c] = 6
			}
		}
	}
	packed, scales, ts := QuantizeNVFP4Rows(w, n, k)
	got, err := DequantizeNVFP4(packed, scales, ts, n, k)
	if err != nil {
		t.Fatal(err)
	}
	for i := range w {
		if d := math.Abs(float64(got[i] - w[i])); d > 1e-6*math.Max(1, math.Abs(float64(w[i]))) {
			t.Fatalf("element %d: got %g want %g", i, got[i], w[i])
		}
	}
	kPad := V41FP4PaddedK(k)
	for r := 0; r < n; r++ {
		for b := 0; b < k/NVFP4BlockSize; b++ {
			if code := scales[r*kPad/NVFP4BlockSize+b]; code != v41FP4MaxScaleCode {
				t.Fatalf("row %d block %d scale %#x, want 0x7e", r, b, code)
			}
		}
	}
}

// TestV41FP4GaussianRelRMS bounds the quantization error on gaussian weights.
func TestV41FP4GaussianRelRMS(t *testing.T) {
	const n, k = 32, 256
	rng := rand.New(rand.NewSource(7))
	w := make([]float32, n*k)
	for i := range w {
		w[i] = float32(rng.NormFloat64())
	}
	packed, scales, ts := QuantizeNVFP4Rows(w, n, k)
	got, err := DequantizeNVFP4(packed, scales, ts, n, k)
	if err != nil {
		t.Fatal(err)
	}
	var num, den float64
	for i := range w {
		d := float64(got[i] - w[i])
		num += d * d
		den += float64(w[i]) * float64(w[i])
	}
	rel := math.Sqrt(num / den)
	if rel >= 0.12 {
		t.Fatalf("relRMS %.4f, want < 0.12", rel)
	}
	t.Logf("gaussian NVFP4 relRMS %.4f", rel)
}

// TestV41FP4LayoutInvariants checks payload sizes, K padding, zero padding and
// the scale code range for a K that is not a multiple of 64.
func TestV41FP4LayoutInvariants(t *testing.T) {
	const n, k = 5, 48
	kPad := V41FP4PaddedK(k)
	if kPad != 64 {
		t.Fatalf("padded K %d, want 64", kPad)
	}
	rng := rand.New(rand.NewSource(11))
	w := make([]float32, n*k)
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * 3
	}
	packed, scales, ts := QuantizeNVFP4Rows(w, n, k)
	if len(packed) != n*kPad/2 || len(scales) != n*kPad/NVFP4BlockSize {
		t.Fatalf("payload %d/%d bytes, want %d/%d", len(packed), len(scales), n*kPad/2, n*kPad/NVFP4BlockSize)
	}
	if !(ts > 0) || math.IsInf(float64(ts), 0) {
		t.Fatalf("tensor scale %g", ts)
	}
	for r := 0; r < n; r++ {
		for b := 0; b < kPad/NVFP4BlockSize; b++ {
			code := scales[r*kPad/NVFP4BlockSize+b]
			if code > v41FP4MaxScaleCode {
				t.Fatalf("row %d block %d code %#x above 0x7e", r, b, code)
			}
			if b >= k/NVFP4BlockSize && code != 0 {
				t.Fatalf("padded block %d of row %d has scale %#x", b, r, code)
			}
		}
		for j := k / 2; j < kPad/2; j++ {
			if packed[r*kPad/2+j] != 0 {
				t.Fatalf("padded byte %d of row %d is %#x", j, r, packed[r*kPad/2+j])
			}
		}
	}
	if _, err := DequantizeNVFP4(packed[:len(packed)-1], scales, ts, n, k); err == nil {
		t.Fatal("short packed payload accepted")
	}
}

// TestV41FP4ZeroTensor checks that an all-zero tensor quantizes to zero codes.
func TestV41FP4ZeroTensor(t *testing.T) {
	const n, k = 2, 32
	packed, scales, ts := QuantizeNVFP4Rows(make([]float32, n*k), n, k)
	if ts != 1 {
		t.Fatalf("tensor scale %g for zero tensor, want 1", ts)
	}
	for _, b := range append(append([]byte{}, packed...), scales...) {
		if b != 0 {
			t.Fatalf("zero tensor produced byte %#x", b)
		}
	}
}

// TestV41FP4ReferenceGEMMMatchesDequantized checks the host oracle against a direct
// dot product of the dequantized weight and the per-row quantized activations.
func TestV41FP4ReferenceGEMMMatchesDequantized(t *testing.T) {
	const n, k, m = 4, 48, 3
	rng := rand.New(rand.NewSource(3))
	w := make([]float32, n*k)
	x := make([]float32, m*k)
	for i := range w {
		w[i] = float32(rng.NormFloat64())
	}
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	pw, sw, tw := QuantizeNVFP4Rows(w, n, k)
	y, err := ReferenceV41FP4GEMM(pw, sw, tw, n, k, x, m)
	if err != nil {
		t.Fatal(err)
	}
	wq, err := DequantizeNVFP4(pw, sw, tw, n, k)
	if err != nil {
		t.Fatal(err)
	}
	ap, as, ars := quantizeV41FP4Activations(x, m, k)
	xq, err := DequantizeNVFP4(ap, as, 1, m, k)
	if err != nil {
		t.Fatal(err)
	}
	for r := 0; r < m; r++ {
		for c := 0; c < n; c++ {
			var want float64
			for i := 0; i < k; i++ {
				want += float64(wq[c*k+i]) * float64(xq[r*k+i]) * float64(ars[r])
			}
			if d := math.Abs(float64(y[r*n+c]) - want); d > 1e-4*math.Max(1, math.Abs(want)) {
				t.Fatalf("[%d,%d] got %g want %g", r, c, y[r*n+c], want)
			}
		}
	}
	if _, err := ReferenceV41FP4GEMM(pw, sw, tw, n, k, x[:m*k-1], m); err == nil {
		t.Fatal("short activation slice accepted")
	}
}
