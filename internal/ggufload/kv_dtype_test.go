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
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ResolveKVDType(tc.caps, tc.req); got != tc.want {
				t.Fatalf("ResolveKVDType=%s, want %s", got, tc.want)
			}
		})
	}
}
