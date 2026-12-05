package metalgemm

import (
	"errors"
	"math"
	"testing"
)

func testQwen38GQALayout() MetalModelLayout {
	return MetalModelLayout{
		Family:          "qwen38_gqa",
		NumLayers:       36,
		HiddenDim:       2560,
		IntermediateDim: 9728,
		VocabSize:       151936,
		MaxSeqLen:       32768,
		NormEps:         1e-6,
		UseDeviceKV:     true,
		KVQuantQ8:       true,
		Attention: MetalAttentionLayout{
			Kind:       MetalAttentionGQA,
			NumHeads:   32,
			NumKVHeads: 8,
			HeadDim:    128,
			QKNorm:     true,
			RopeTheta:  1000000,
		},
	}
}

func testInkling2HybridMoELayout() MetalModelLayout {
	return MetalModelLayout{
		Family:             "inkling2_hybrid_moe",
		NumLayers:          48,
		HiddenDim:          2048,
		IntermediateDim:    6144,
		VocabSize:          131072,
		MaxSeqLen:          16384,
		NormEps:            1e-5,
		UseDeviceKV:        true,
		DeviceKVAttendOnly: true,
		Attention: MetalAttentionLayout{
			Kind:                MetalAttentionHybridSlidingSink,
			NumHeads:            32,
			NumKVHeads:          4,
			HeadDim:             128,
			SlidingWindow:       4096,
			SinkTokens:          4,
			GlobalLayerInterval: 4,
			AttnScale:           0.08838835,
			RopeTheta:           500000,
		},
		MoE: MetalMoELayout{
			Enabled:         true,
			NumExperts:      64,
			TopK:            8,
			SharedExperts:   1,
			ExpertHiddenDim: 1536,
			WeightDType:     RoutedMoeDTypeQ4_K,
			FusedSwiGLU:     true,
		},
	}
}

func TestMetalModelLayoutResolveFamilies(t *testing.T) {
	t.Run("qwen38_gqa", func(t *testing.T) {
		layout := testQwen38GQALayout()
		spec, err := ResolveMetalDecodeSpec(layout)
		if err != nil {
			t.Fatalf("ResolveMetalDecodeSpec(qwen38_gqa) unexpected error: %v", err)
		}
		if spec.Family != "qwen38_gqa" {
			t.Fatalf("Family = %q, want %q", spec.Family, "qwen38_gqa")
		}
		if spec.AttentionKernel != "gqa_decode_q8" {
			t.Fatalf("AttentionKernel = %q, want %q", spec.AttentionKernel, "gqa_decode_q8")
		}
		if spec.MLPKernel != "q4k_fused_gemv_swiglu" {
			t.Fatalf("MLPKernel = %q, want %q", spec.MLPKernel, "q4k_fused_gemv_swiglu")
		}
		if !spec.UseFusedSwiGLU || spec.UseRoutedMoE {
			t.Fatalf("UseFusedSwiGLU=%v UseRoutedMoE=%v, want true/false", spec.UseFusedSwiGLU, spec.UseRoutedMoE)
		}
		if spec.DeviceKVLayers != 36 || spec.DeviceKVSides != 3 {
			t.Fatalf("DeviceKVLayers=%d DeviceKVSides=%d, want 36/3", spec.DeviceKVLayers, spec.DeviceKVSides)
		}
		wantStride := 32768 * 8 * 128
		if spec.DeviceKVLayerStride != wantStride {
			t.Fatalf("DeviceKVLayerStride = %d, want %d", spec.DeviceKVLayerStride, wantStride)
		}
		wantScale := float32(1.0 / math.Sqrt(128))
		if math.Abs(float64(spec.AttnScale-wantScale)) > 1e-6 {
			t.Fatalf("AttnScale = %v, want %v", spec.AttnScale, wantScale)
		}
	})

	t.Run("inkling2_hybrid_moe", func(t *testing.T) {
		layout := testInkling2HybridMoELayout()
		spec, err := ResolveMetalDecodeSpec(layout)
		if err != nil {
			t.Fatalf("ResolveMetalDecodeSpec(inkling2_hybrid_moe) unexpected error: %v", err)
		}
		if spec.Family != "inkling2_hybrid_moe" {
			t.Fatalf("Family = %q, want %q", spec.Family, "inkling2_hybrid_moe")
		}
		if spec.AttentionKernel != "hybrid_sliding_sink_decode_f32" {
			t.Fatalf("AttentionKernel = %q, want %q", spec.AttentionKernel, "hybrid_sliding_sink_decode_f32")
		}
		if spec.MLPKernel != "kernel_mul_mv_id_q4_K_f32" {
			t.Fatalf("MLPKernel = %q, want %q", spec.MLPKernel, "kernel_mul_mv_id_q4_K_f32")
		}
		if !spec.UseRoutedMoE || !spec.UseFusedSwiGLU {
			t.Fatalf("UseRoutedMoE=%v UseFusedSwiGLU=%v, want true/true", spec.UseRoutedMoE, spec.UseFusedSwiGLU)
		}
		if spec.DeviceKVLayers != 48 || spec.DeviceKVSides != 2 {
			t.Fatalf("DeviceKVLayers=%d DeviceKVSides=%d, want 48/2", spec.DeviceKVLayers, spec.DeviceKVSides)
		}
		if spec.ExpertStreamQueueDepth != DefaultQueueDepth || spec.ExpertStreamSlotCount != DefaultSlotCount || spec.ExpertStreamSlotBytes != DefaultSlotBytes {
			t.Fatalf("expert stream defaults = (%d,%d,%d), want (%d,%d,%d)",
				spec.ExpertStreamQueueDepth, spec.ExpertStreamSlotCount, spec.ExpertStreamSlotBytes,
				DefaultQueueDepth, DefaultSlotCount, DefaultSlotBytes)
		}
		if spec.SlidingWindow != 4096 || spec.SinkTokens != 4 {
			t.Fatalf("SlidingWindow=%d SinkTokens=%d, want 4096/4", spec.SlidingWindow, spec.SinkTokens)
		}
	})

	t.Run("mla_devicekv", func(t *testing.T) {
		layout := MetalModelLayout{
			Family:          "deepseek_mla",
			NumLayers:       32,
			HiddenDim:       4096,
			IntermediateDim: 11008,
			VocabSize:       102400,
			MaxSeqLen:       8192,
			NormEps:         1e-6,
			UseDeviceKV:     true,
			Attention: MetalAttentionLayout{
				Kind:          MetalAttentionMLA,
				NumHeads:      32,
				NumKVHeads:    1,
				HeadDim:       128,
				KVLoRADim:     512,
				QKRopeHeadDim: 64,
			},
		}
		spec, err := ResolveMetalDecodeSpec(layout)
		if err != nil {
			t.Fatalf("ResolveMetalDecodeSpec(mla) unexpected error: %v", err)
		}
		if spec.AttentionKernel != "mla_decode_f32" {
			t.Fatalf("AttentionKernel = %q, want %q", spec.AttentionKernel, "mla_decode_f32")
		}
		wantStride := 8192 * (512 + 64)
		if spec.DeviceKVLayerStride != wantStride {
			t.Fatalf("DeviceKVLayerStride = %d, want %d", spec.DeviceKVLayerStride, wantStride)
		}
	})
}

func TestMetalModelLayoutValidationFailClosed(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*MetalModelLayout)
	}{
		{
			name: "empty_family",
			mutate: func(l *MetalModelLayout) {
				l.Family = "   "
			},
		},
		{
			name: "zero_layers",
			mutate: func(l *MetalModelLayout) {
				l.NumLayers = 0
			},
		},
		{
			name: "nan_norm_eps",
			mutate: func(l *MetalModelLayout) {
				l.NormEps = float32(math.NaN())
			},
		},
		{
			name: "attend_only_without_device_kv",
			mutate: func(l *MetalModelLayout) {
				l.UseDeviceKV = false
				l.DeviceKVAttendOnly = true
			},
		},
		{
			name: "unsupported_attention_kind",
			mutate: func(l *MetalModelLayout) {
				l.Attention.Kind = MetalAttentionKind("linear_unknown")
			},
		},
		{
			name: "gqa_indivisible_heads",
			mutate: func(l *MetalModelLayout) {
				l.Attention.NumHeads = 30
				l.Attention.NumKVHeads = 8
			},
		},
		{
			name: "gqa_with_kv_lora_dim",
			mutate: func(l *MetalModelLayout) {
				l.Attention.KVLoRADim = 256
			},
		},
		{
			name: "mla_missing_kv_lora_dim",
			mutate: func(l *MetalModelLayout) {
				l.Attention.Kind = MetalAttentionMLA
				l.Attention.KVLoRADim = 0
			},
		},
		{
			name: "hybrid_missing_sliding_window",
			mutate: func(l *MetalModelLayout) {
				l.Attention.Kind = MetalAttentionHybridSlidingSink
				l.Attention.SlidingWindow = 0
				l.Attention.SinkTokens = 4
			},
		},
		{
			name: "hybrid_missing_sink_tokens",
			mutate: func(l *MetalModelLayout) {
				l.Attention.Kind = MetalAttentionHybridSlidingSink
				l.Attention.SlidingWindow = 4096
				l.Attention.SinkTokens = 0
			},
		},
		{
			name: "moe_disabled_with_nonzero_experts",
			mutate: func(l *MetalModelLayout) {
				l.MoE.Enabled = false
				l.MoE.NumExperts = 16
			},
		},
		{
			name: "moe_topk_exceeds_experts",
			mutate: func(l *MetalModelLayout) {
				l.MoE.Enabled = true
				l.MoE.NumExperts = 8
				l.MoE.TopK = 16
				l.MoE.ExpertHiddenDim = 1024
			},
		},
		{
			name: "moe_refused_bf16_dtype",
			mutate: func(l *MetalModelLayout) {
				l.MoE.Enabled = true
				l.MoE.NumExperts = 8
				l.MoE.TopK = 2
				l.MoE.ExpertHiddenDim = 1024
				l.MoE.WeightDType = RoutedMoeDTypeBF16
			},
		},
		{
			name: "device_kv_stride_overflow",
			mutate: func(l *MetalModelLayout) {
				l.UseDeviceKV = true
				l.MaxSeqLen = math.MaxInt / 2
				l.Attention.NumKVHeads = 8
				l.Attention.HeadDim = 128
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			layout := testQwen38GQALayout()
			tc.mutate(&layout)
			if err := ValidateMetalModelLayout(layout); !errors.Is(err, ErrInvalidModelLayout) {
				t.Fatalf("ValidateMetalModelLayout() err = %v, want errors.Is(ErrInvalidModelLayout)", err)
			}
			if _, err := ResolveMetalDecodeSpec(layout); !errors.Is(err, ErrInvalidModelLayout) {
				t.Fatalf("ResolveMetalDecodeSpec() err = %v, want errors.Is(ErrInvalidModelLayout)", err)
			}
		})
	}
}
