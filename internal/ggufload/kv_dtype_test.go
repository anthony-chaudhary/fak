// fak-test:runtime fast est=1s lane=default
package ggufload

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/kvcache"
)

func TestKVDTypeDescriptorAndIngressMultiModel(t *testing.T) {
	models := []struct {
		name string
		desc KVDTypeDescriptor
	}{
		{
			name: "inkling2_loop_contiguous",
			desc: KVDTypeDescriptor{
				HeadDim: 128,
				KVHeads: 8,
				Layers:  48,
				Layout:  kvcache.LayoutContiguous,
			},
		},
		{
			name: "qwen38_gqa_paged",
			desc: KVDTypeDescriptor{
				HeadDim:    256,
				KVHeads:    4,
				Layers:     32,
				Layout:     kvcache.LayoutPaged,
				PageTokens: 16,
			},
		},
	}

	dtypes := []struct {
		dt     KVDType
		maxErr float64
	}{
		{KVDTypeF32, 1e-6},
		{KVDTypeF16, 1e-2},
		{KVDTypeQ8_0, 0.05},
		{KVDTypeFP8, 0.2},
		{KVDTypeNVFP4, 0.8},
	}

	for _, m := range models {
		for _, tc := range dtypes {
			t.Run(m.name+"_"+tc.dt.String(), func(t *testing.T) {
				desc := m.desc
				desc.DType = tc.dt
				if err := desc.Validate(); err != nil {
					t.Fatalf("Validate: %v", err)
				}
				if desc.PerTokenLayerBytes() <= 0 || desc.PerTokenBytes() <= 0 {
					t.Fatalf("expected positive byte counts, got layer=%d total=%d", desc.PerTokenLayerBytes(), desc.PerTokenBytes())
				}
				adapter, err := NewKVDTypeIngressAdapter(desc)
				if err != nil {
					t.Fatalf("NewKVDTypeIngressAdapter: %v", err)
				}
				tokens := 2
				n := tokens * desc.KVHeads * desc.HeadDim
				src := make([]float32, n)
				for i := range src {
					src[i] = float32((i%17)-8) * 0.25
				}
				codes, scales, overflow, err := adapter.Encode(src, tokens)
				if err != nil {
					t.Fatalf("Encode: %v", err)
				}
				if overflow {
					t.Fatalf("unexpected overflow for bounded inputs")
				}
				got, err := adapter.Decode(codes, scales, tokens)
				if err != nil {
					t.Fatalf("Decode: %v", err)
				}
				if len(got) != len(src) {
					t.Fatalf("len(got)=%d, want %d", len(got), len(src))
				}
				for i := range src {
					diff := math.Abs(float64(got[i] - src[i]))
					if diff > tc.maxErr {
						t.Fatalf("elem %d: got=%g want=%g diff=%g > %g", i, got[i], src[i], diff, tc.maxErr)
					}
				}
			})
		}
	}
}

func TestResolveKVDTypePolicy(t *testing.T) {
	cases := []struct {
		name string
		caps KVDTypeCapabilities
		req  KVDType
		want KVDType
	}{
		{"nvfp4_native", KVDTypeCapabilities{F16: true, FP8: true, NVFP4: true}, KVDTypeNVFP4, KVDTypeNVFP4},
		{"nvfp4_fallback_fp8", KVDTypeCapabilities{F16: true, FP8: true}, KVDTypeNVFP4, KVDTypeFP8},
		{"nvfp4_fallback_f16", KVDTypeCapabilities{F16: true}, KVDTypeNVFP4, KVDTypeF16},
		{"nvfp4_fallback_f32", KVDTypeCapabilities{}, KVDTypeNVFP4, KVDTypeF32},
		{"q8_0_native", KVDTypeCapabilities{F16: true, Q8_0: true}, KVDTypeQ8_0, KVDTypeQ8_0},
		{"q8_0_fallback_f16", KVDTypeCapabilities{F16: true}, KVDTypeQ8_0, KVDTypeF16},
		{"fp8_fallback_f32", KVDTypeCapabilities{}, KVDTypeFP8, KVDTypeF32},
		{"f16_native", KVDTypeCapabilities{F16: true}, KVDTypeF16, KVDTypeF16},
		{"q4_0_native", KVDTypeCapabilities{F16: true, Q8_0: true, Q4_0: true}, KVDTypeQ4_0, KVDTypeQ4_0},
		{"q4_0_fallback_q8_0", KVDTypeCapabilities{F16: true, Q8_0: true}, KVDTypeQ4_0, KVDTypeQ8_0},
		{"q4_0_fallback_f16", KVDTypeCapabilities{F16: true}, KVDTypeQ4_0, KVDTypeF16},
		{"q4_0_fallback_f32", KVDTypeCapabilities{}, KVDTypeQ4_0, KVDTypeF32},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ResolveKVDType(tc.caps, tc.req); got != tc.want {
				t.Fatalf("ResolveKVDType=%s, want %s", got, tc.want)
			}
		})
	}
}

func TestKVDTypeIngressQ4_0RoundTrip(t *testing.T) {
	descs := []struct {
		name string
		desc KVDTypeDescriptor
	}{
		{
			name: "contiguous_128",
			desc: KVDTypeDescriptor{
				DType:   KVDTypeQ4_0,
				HeadDim: 128,
				KVHeads: 8,
				Layers:  32,
				Layout:  kvcache.LayoutContiguous,
			},
		},
		{
			name: "paged_256",
			desc: KVDTypeDescriptor{
				DType:      KVDTypeQ4_0,
				HeadDim:    256,
				KVHeads:    4,
				Layers:     16,
				Layout:     kvcache.LayoutPaged,
				PageTokens: 16,
			},
		},
	}

	for _, tc := range descs {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.desc.Precision(); got != kvcache.PrecisionQ4_0 {
				t.Fatalf("Precision() = %q, want %q", got, kvcache.PrecisionQ4_0)
			}
			adapter, err := NewKVDTypeIngressAdapter(tc.desc)
			if err != nil {
				t.Fatalf("NewKVDTypeIngressAdapter: %v", err)
			}
			tokens := 3
			n := tokens * tc.desc.KVHeads * tc.desc.HeadDim
			src := make([]float32, n)
			for i := range src {
				if i < tc.desc.HeadDim {
					src[i] = 0
					continue
				}
				src[i] = float32((i%17)-8) * 0.25
			}
			codes, scales, overflow, err := adapter.Encode(src, tokens)
			if err != nil {
				t.Fatalf("Encode: %v", err)
			}
			if overflow {
				t.Fatalf("unexpected overflow for bounded inputs")
			}
			wantBytes := tokens * tc.desc.KVHeads * (tc.desc.HeadDim / 32) * 18
			if gotBytes := len(codes) + len(scales); gotBytes != wantBytes {
				t.Fatalf("encoded bytes = %d, want %d (0.5625 B/elem)", gotBytes, wantBytes)
			}
			got, err := adapter.Decode(codes, scales, tokens)
			if err != nil {
				t.Fatalf("Decode: %v", err)
			}
			if len(got) != len(src) {
				t.Fatalf("len(got) = %d, want %d", len(got), len(src))
			}
			var maxErr float64
			var sumSq float64
			for i := range src {
				diff := math.Abs(float64(got[i] - src[i]))
				if diff > maxErr {
					maxErr = diff
				}
				sumSq += diff * diff
			}
			if maxErr > 0.2 {
				t.Fatalf("max abs error = %g, want <= 0.2", maxErr)
			}
			rmse := math.Sqrt(sumSq / float64(len(src)))
			if rmse > 0.1 {
				t.Fatalf("rmse = %g, want <= 0.1", rmse)
			}
			for i := 0; i < tc.desc.HeadDim; i++ {
				if got[i] != 0 {
					t.Fatalf("zero-vector elem %d = %g, want 0", i, got[i])
				}
			}
			if _, err := adapter.Decode(codes[:len(codes)-1], scales, tokens); err == nil {
				t.Fatal("Decode with truncated codes succeeded, want error")
			}
		})
	}

	t.Run("q4_0_scale_clamp_and_non_mult32_tail", func(t *testing.T) {
		desc := KVDTypeDescriptor{DType: KVDTypeQ4_0, Layers: 1, KVHeads: 1, HeadDim: 45}
		adapter, err := NewKVDTypeIngressAdapter(desc)
		if err != nil {
			t.Fatalf("NewKVDTypeIngressAdapter: %v", err)
		}
		src := make([]float32, 45)
		src[0] = 600000.0
		src[1] = -600000.0
		for i := 32; i < 45; i++ {
			src[i] = float32(i-38) * 0.25
		}
		codes, scales, overflow, err := adapter.Encode(src, 1)
		if err != nil {
			t.Fatalf("Encode: %v", err)
		}
		if !overflow {
			t.Fatalf("expected overflow=true for amax=600000")
		}
		got, err := adapter.Decode(codes, scales, 1)
		if err != nil {
			t.Fatalf("Decode: %v", err)
		}
		for i, v := range got {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("got[%d] = %g, want finite value", i, v)
			}
		}
		for i := 32; i < 45; i++ {
			if diff := math.Abs(float64(got[i] - src[i])); diff > 0.25 {
				t.Fatalf("tail elem %d: got %g want %g (diff %g)", i, got[i], src[i], diff)
			}
		}
	})
}
