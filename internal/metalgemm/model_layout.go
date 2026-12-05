package metalgemm

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

var (
	ErrInvalidModelLayout = errors.New("metalgemm: invalid metal model layout")
)

type MetalAttentionKind string

const (
	MetalAttentionGQA               MetalAttentionKind = "gqa"
	MetalAttentionMLA               MetalAttentionKind = "mla"
	MetalAttentionHybridSlidingSink MetalAttentionKind = "hybrid_sliding_sink"
)

type MetalAttentionLayout struct {
	Kind                MetalAttentionKind
	NumHeads            int
	NumKVHeads          int
	HeadDim             int
	KVLoRADim           int
	QKRopeHeadDim       int
	SlidingWindow       int
	SinkTokens          int
	GlobalLayerInterval int
	QKNorm              bool
	AttnScale           float32
	RopeTheta           float32
}

type MetalMoELayout struct {
	Enabled          bool
	NumExperts       int
	TopK             int
	SharedExperts    int
	ExpertHiddenDim  int
	StreamQueueDepth int
	StreamSlotCount  int
	StreamSlotBytes  int
	WeightDType      RoutedMoeDType
	FusedSwiGLU      bool
}

type MetalModelLayout struct {
	Family             string
	NumLayers          int
	HiddenDim          int
	IntermediateDim    int
	VocabSize          int
	MaxSeqLen          int
	NormEps            float32
	UseDeviceKV        bool
	DeviceKVAttendOnly bool
	KVQuantQ8          bool
	Attention          MetalAttentionLayout
	MoE                MetalMoELayout
}

type MetalDecodeKernelSpec struct {
	Family                 string
	AttentionKernel        string
	MLPKernel              string
	DeviceKVLayers         int
	DeviceKVLayerStride    int
	DeviceKVSides          int
	ExpertStreamQueueDepth int
	ExpertStreamSlotCount  int
	ExpertStreamSlotBytes  int
	UseFusedSwiGLU         bool
	UseRoutedMoE           bool
	AttnScale              float32
	SlidingWindow          int
	SinkTokens             int
}

func ValidateMetalModelLayout(layout MetalModelLayout) error {
	if strings.TrimSpace(layout.Family) == "" {
		return fmt.Errorf("%w: family must be non-empty", ErrInvalidModelLayout)
	}
	if layout.NumLayers <= 0 || layout.HiddenDim <= 0 || layout.IntermediateDim <= 0 || layout.VocabSize <= 0 || layout.MaxSeqLen <= 0 {
		return fmt.Errorf("%w: layer, hidden, intermediate, vocab, and max_seq_len dimensions must be positive", ErrInvalidModelLayout)
	}
	if layout.NormEps <= 0 || math.IsNaN(float64(layout.NormEps)) || math.IsInf(float64(layout.NormEps), 0) {
		return fmt.Errorf("%w: norm_eps must be finite and positive", ErrInvalidModelLayout)
	}
	if !layout.UseDeviceKV && layout.DeviceKVAttendOnly {
		return fmt.Errorf("%w: device_kv_attend_only requires use_device_kv", ErrInvalidModelLayout)
	}
	if err := validateMetalAttentionLayout(layout.Attention); err != nil {
		return err
	}
	if err := validateMetalMoELayout(layout.MoE); err != nil {
		return err
	}
	if layout.UseDeviceKV {
		if _, err := resolveDeviceKVLayerStride(layout); err != nil {
			return err
		}
	}
	return nil
}

func validateMetalAttentionLayout(attn MetalAttentionLayout) error {
	if attn.NumHeads <= 0 || attn.NumKVHeads <= 0 || attn.HeadDim <= 0 {
		return fmt.Errorf("%w: attention num_heads, num_kv_heads, and head_dim must be positive", ErrInvalidModelLayout)
	}
	if attn.SlidingWindow < 0 || attn.SinkTokens < 0 || attn.GlobalLayerInterval < 0 || attn.KVLoRADim < 0 || attn.QKRopeHeadDim < 0 {
		return fmt.Errorf("%w: attention window, sink, lora, and rope dimensions must be non-negative", ErrInvalidModelLayout)
	}
	if attn.AttnScale < 0 || math.IsNaN(float64(attn.AttnScale)) || math.IsInf(float64(attn.AttnScale), 0) {
		return fmt.Errorf("%w: attn_scale must be finite and non-negative", ErrInvalidModelLayout)
	}
	if attn.RopeTheta < 0 || math.IsNaN(float64(attn.RopeTheta)) || math.IsInf(float64(attn.RopeTheta), 0) {
		return fmt.Errorf("%w: rope_theta must be finite and non-negative", ErrInvalidModelLayout)
	}
	switch attn.Kind {
	case MetalAttentionGQA:
		if attn.NumHeads%attn.NumKVHeads != 0 {
			return fmt.Errorf("%w: gqa num_heads (%d) must be divisible by num_kv_heads (%d)", ErrInvalidModelLayout, attn.NumHeads, attn.NumKVHeads)
		}
		if attn.KVLoRADim != 0 {
			return fmt.Errorf("%w: gqa does not support kv_lora_dim (%d)", ErrInvalidModelLayout, attn.KVLoRADim)
		}
	case MetalAttentionMLA:
		if attn.KVLoRADim <= 0 {
			return fmt.Errorf("%w: mla requires positive kv_lora_dim", ErrInvalidModelLayout)
		}
	case MetalAttentionHybridSlidingSink:
		if attn.NumHeads%attn.NumKVHeads != 0 {
			return fmt.Errorf("%w: hybrid_sliding_sink num_heads (%d) must be divisible by num_kv_heads (%d)", ErrInvalidModelLayout, attn.NumHeads, attn.NumKVHeads)
		}
		if attn.SlidingWindow <= 0 {
			return fmt.Errorf("%w: hybrid_sliding_sink requires positive sliding_window", ErrInvalidModelLayout)
		}
		if attn.SinkTokens <= 0 {
			return fmt.Errorf("%w: hybrid_sliding_sink requires positive sink_tokens", ErrInvalidModelLayout)
		}
	default:
		return fmt.Errorf("%w: unsupported attention kind %q", ErrInvalidModelLayout, attn.Kind)
	}
	return nil
}

func validateMetalMoELayout(moe MetalMoELayout) error {
	if !moe.Enabled {
		if moe.NumExperts != 0 || moe.TopK != 0 || moe.SharedExperts != 0 || moe.ExpertHiddenDim != 0 {
			return fmt.Errorf("%w: moe dimensions must be zero when disabled", ErrInvalidModelLayout)
		}
		return nil
	}
	if moe.NumExperts <= 0 || moe.TopK <= 0 || moe.TopK > moe.NumExperts {
		return fmt.Errorf("%w: moe requires 0 < top_k <= num_experts", ErrInvalidModelLayout)
	}
	if moe.SharedExperts < 0 || moe.ExpertHiddenDim <= 0 {
		return fmt.Errorf("%w: moe requires expert_hidden_dim > 0 and shared_experts >= 0", ErrInvalidModelLayout)
	}
	if moe.StreamQueueDepth < 0 || moe.StreamSlotCount < 0 || moe.StreamSlotBytes < 0 {
		return fmt.Errorf("%w: moe stream settings must be non-negative", ErrInvalidModelLayout)
	}
	if moe.WeightDType != "" {
		if _, err := RoutedMoeVectorGeometry(moe.WeightDType); err != nil {
			return fmt.Errorf("%w: %v", ErrInvalidModelLayout, err)
		}
	}
	return nil
}

func resolveDeviceKVLayerStride(layout MetalModelLayout) (int, error) {
	width := layout.Attention.NumKVHeads * layout.Attention.HeadDim
	if layout.Attention.Kind == MetalAttentionMLA {
		width = layout.Attention.KVLoRADim + layout.Attention.QKRopeHeadDim
	}
	if width <= 0 {
		return 0, fmt.Errorf("%w: device_kv width must be positive", ErrInvalidModelLayout)
	}
	if layout.MaxSeqLen > math.MaxInt/width {
		return 0, fmt.Errorf("%w: device_kv layer stride overflow", ErrInvalidModelLayout)
	}
	return layout.MaxSeqLen * width, nil
}

func ResolveMetalDecodeSpec(layout MetalModelLayout) (MetalDecodeKernelSpec, error) {
	if err := ValidateMetalModelLayout(layout); err != nil {
		return MetalDecodeKernelSpec{}, err
	}
	spec := MetalDecodeKernelSpec{
		Family:        layout.Family,
		SlidingWindow: layout.Attention.SlidingWindow,
		SinkTokens:    layout.Attention.SinkTokens,
	}
	if layout.Attention.AttnScale > 0 {
		spec.AttnScale = layout.Attention.AttnScale
	} else {
		spec.AttnScale = float32(1.0 / math.Sqrt(float64(layout.Attention.HeadDim)))
	}
	suffix := "_decode_f32"
	if layout.KVQuantQ8 {
		suffix = "_decode_q8"
	}
	spec.AttentionKernel = string(layout.Attention.Kind) + suffix
	if layout.UseDeviceKV {
		stride, err := resolveDeviceKVLayerStride(layout)
		if err != nil {
			return MetalDecodeKernelSpec{}, err
		}
		spec.DeviceKVLayers = layout.NumLayers
		spec.DeviceKVLayerStride = stride
		if layout.DeviceKVAttendOnly {
			spec.DeviceKVSides = 2
		} else {
			spec.DeviceKVSides = 3
		}
	}
	if layout.MoE.Enabled {
		dtype := layout.MoE.WeightDType
		if dtype == "" {
			dtype = RoutedMoeDTypeQ4_K
		}
		geom, err := RoutedMoeVectorGeometry(dtype)
		if err != nil {
			return MetalDecodeKernelSpec{}, fmt.Errorf("%w: %v", ErrInvalidModelLayout, err)
		}
		spec.UseRoutedMoE = true
		spec.UseFusedSwiGLU = layout.MoE.FusedSwiGLU
		spec.MLPKernel = geom.VectorKernel
		spec.ExpertStreamQueueDepth = DefaultQueueDepth
		if layout.MoE.StreamQueueDepth > 0 {
			spec.ExpertStreamQueueDepth = layout.MoE.StreamQueueDepth
		}
		spec.ExpertStreamSlotCount = DefaultSlotCount
		if layout.MoE.StreamSlotCount > 0 {
			spec.ExpertStreamSlotCount = layout.MoE.StreamSlotCount
		}
		spec.ExpertStreamSlotBytes = DefaultSlotBytes
		if layout.MoE.StreamSlotBytes > 0 {
			spec.ExpertStreamSlotBytes = layout.MoE.StreamSlotBytes
		}
	} else {
		spec.UseFusedSwiGLU = true
		spec.MLPKernel = "q4k_fused_gemv_swiglu"
	}
	return spec, nil
}
