package kvcache

import (
	"errors"
	"fmt"
	"math"
	"testing"
)

// fak-test:runtime fast est=50ms lane=default
func TestPrecisionWHTInt4(t *testing.T) {
	for _, tok := range []string{"wht_int4", "WHT_INT4", "wht4", " wht4 "} {
		p, err := ParsePrecision(tok)
		if err != nil {
			t.Fatalf("ParsePrecision(%q): %v", tok, err)
		}
		if p != PrecisionWHTInt4 {
			t.Fatalf("ParsePrecision(%q) = %q, want %q", tok, p, PrecisionWHTInt4)
		}
		if !p.Valid() {
			t.Fatalf("%q.Valid() = false, want true", p)
		}
	}

	if got := VectorBytes(256, PrecisionWHTInt4); got != 132 {
		t.Fatalf("VectorBytes(256, wht_int4) = %d, want 132", got)
	}

	desc := LayoutDesc{
		Arch:      "qwen",
		Precision: PrecisionWHTInt4,
		Layers:    64,
		KVHeads:   8,
		HeadDim:   256,
		Layout:    LayoutContiguous,
	}
	if err := desc.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	if got := desc.PerTokenLayerBytes(); got != 2*8*132 {
		t.Fatalf("PerTokenLayerBytes = %d, want %d", got, 2*8*132)
	}
	if got := desc.TotalBytes(10); got != 10*64*2*8*132 {
		t.Fatalf("TotalBytes(10) = %d, want %d", got, 10*64*2*8*132)
	}
	ratio16 := desc.CompressionRatioVsFP16()
	want16 := 512.0 / 132.0
	if math.Abs(ratio16-want16) > 1e-6 || ratio16 < 3.87 || ratio16 > 3.89 {
		t.Fatalf("CompressionRatioVsFP16 = %.6f, want %.6f (~3.88x)", ratio16, want16)
	}
	ratio32 := desc.CompressionRatioVsFP32()
	want32 := 1024.0 / 132.0
	if math.Abs(ratio32-want32) > 1e-6 {
		t.Fatalf("CompressionRatioVsFP32 = %.6f, want %.6f", ratio32, want32)
	}

	badDesc := LayoutDesc{
		Precision: PrecisionWHTInt4,
		Layers:    4,
		KVHeads:   2,
		HeadDim:   96,
	}
	if err := badDesc.Validate(); !errors.Is(err, ErrInvalidLayout) {
		t.Fatalf("expected ErrInvalidLayout for head_dim=96, got %v", err)
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestWHTInt4RWHTInvertibility(t *testing.T) {
	for _, dim := range []int{64, 128, 192, 256, 320, 512} {
		t.Run(fmt.Sprintf("dim_%d", dim), func(t *testing.T) {
			signs, err := WHTInt4Signs(dim)
			if err != nil {
				t.Fatalf("WHTInt4Signs(%d): %v", dim, err)
			}
			orig := make([]float32, dim)
			work := make([]float32, dim)
			for i := 0; i < dim; i++ {
				orig[i] = float32(math.Sin(float64(i)*0.23)+0.5*math.Cos(float64(i)*0.71)) * 3.5
				work[i] = orig[i] * signs[i]
			}
			if err := whtInplace(work); err != nil {
				t.Fatalf("forward whtInplace: %v", err)
			}
			if err := whtInplace(work); err != nil {
				t.Fatalf("inverse whtInplace: %v", err)
			}
			for i := 0; i < dim; i++ {
				got := work[i] * signs[i]
				if diff := math.Abs(float64(got - orig[i])); diff > 1e-5 {
					t.Fatalf("dim=%d idx=%d got=%v want=%v diff=%g", dim, i, got, orig[i], diff)
				}
			}
		})
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestWHTInt4RoundTripAllSupportedDims(t *testing.T) {
	const (
		tokens  = 4
		kvHeads = 3
	)
	for _, dim := range []int{64, 128, 192, 256, 320, 512} {
		t.Run(fmt.Sprintf("dim_%d", dim), func(t *testing.T) {
			src := make([]float32, tokens*kvHeads*dim)
			for i := range src {
				src[i] = float32(math.Sin(float64(i)*0.19)+0.4*math.Cos(float64(i)*0.53)) * 5.0
			}
			src[0] = 42.0
			src[dim-1] = -37.5
			for i := 0; i < dim; i++ {
				src[dim+i] = 0
			}

			packed, scales, err := QuantizeWHTInt4(src, kvHeads, dim, tokens)
			if err != nil {
				t.Fatalf("QuantizeWHTInt4: %v", err)
			}
			if len(packed) != tokens*kvHeads*(dim/2) {
				t.Fatalf("packed len = %d, want %d", len(packed), tokens*kvHeads*(dim/2))
			}
			if len(scales) != tokens*kvHeads {
				t.Fatalf("scales len = %d, want %d", len(scales), tokens*kvHeads)
			}
			if scales[1] != WHTInt4ScaleFloor {
				t.Fatalf("zero vector scale = %g, want floor %g", scales[1], WHTInt4ScaleFloor)
			}

			decoded, err := DequantizeWHTInt4(packed, scales, kvHeads, dim, tokens)
			if err != nil {
				t.Fatalf("DequantizeWHTInt4: %v", err)
			}
			if len(decoded) != len(src) {
				t.Fatalf("decoded len = %d, want %d", len(decoded), len(src))
			}
			for i := 0; i < dim; i++ {
				if decoded[dim+i] != 0 {
					t.Fatalf("zero vector decoded[%d] = %v, want 0", i, decoded[dim+i])
				}
			}

			var dot, normA, normB float64
			for i := range src {
				dot += float64(src[i]) * float64(decoded[i])
				normA += float64(src[i]) * float64(src[i])
				normB += float64(decoded[i]) * float64(decoded[i])
			}
			cos := dot / (math.Sqrt(normA) * math.Sqrt(normB))
			if cos < 0.985 {
				t.Fatalf("dim=%d cosine = %.5f, want >= 0.985", dim, cos)
			}
		})
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestWHTInt4InvalidInputs(t *testing.T) {
	t.Run("unsupported_head_dim", func(t *testing.T) {
		if _, _, err := QuantizeWHTInt4(make([]float32, 96), 1, 96, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout, got %v", err)
		}
		if _, err := DequantizeWHTInt4(make([]byte, 48), make([]float32, 1), 1, 96, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout, got %v", err)
		}
		if _, err := WHTInt4Signs(96); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout, got %v", err)
		}
	})

	t.Run("negative_tokens_and_bad_heads", func(t *testing.T) {
		if _, _, err := QuantizeWHTInt4(nil, 1, 64, -1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for negative tokens, got %v", err)
		}
		if _, _, err := QuantizeWHTInt4(nil, 0, 64, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for zero kvHeads, got %v", err)
		}
		if _, err := DequantizeWHTInt4(nil, nil, 1, 64, -1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for negative tokens, got %v", err)
		}
		if _, err := DequantizeWHTInt4(nil, nil, 0, 64, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for zero kvHeads, got %v", err)
		}
	})

	t.Run("length_mismatch", func(t *testing.T) {
		if _, _, err := QuantizeWHTInt4(make([]float32, 63), 1, 64, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for short src, got %v", err)
		}
		if _, err := DequantizeWHTInt4(make([]byte, 31), make([]float32, 1), 1, 64, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for short packed, got %v", err)
		}
		if _, err := DequantizeWHTInt4(make([]byte, 32), make([]float32, 2), 1, 64, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for mismatched scales, got %v", err)
		}
	})

	t.Run("non_finite_and_negative_scale", func(t *testing.T) {
		badSrc := make([]float32, 64)
		badSrc[5] = float32(math.NaN())
		if _, _, err := QuantizeWHTInt4(badSrc, 1, 64, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for NaN src, got %v", err)
		}
		badSrc[5] = float32(math.Inf(1))
		if _, _, err := QuantizeWHTInt4(badSrc, 1, 64, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for Inf src, got %v", err)
		}
		if _, err := DequantizeWHTInt4(make([]byte, 32), []float32{-1}, 1, 64, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for negative scale, got %v", err)
		}
		if _, err := DequantizeWHTInt4(make([]byte, 32), []float32{float32(math.NaN())}, 1, 64, 1); !errors.Is(err, ErrInvalidLayout) {
			t.Fatalf("expected ErrInvalidLayout for NaN scale, got %v", err)
		}
	})
}
