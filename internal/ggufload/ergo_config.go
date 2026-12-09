package ggufload

import (
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// Ergo GGUF keys and tensor names follow llama.cpp src/models/ergo.cpp and gguf-py constants (MIT).
const (
	ergoArch                  = "ergo"
	ergoKeyExpertGatingFunc   = "expert_gating_func"
	ergoKeySlidingWindow      = "attention.sliding_window"
	ergoKeySlidingWindowPat   = "attention.sliding_window_pattern"
	ergoGatingFuncSigmoid     = 2
	ergoDefaultGlobalEveryNth = 4
)

func archIsErgo(arch string) bool { return arch == ergoArch }

func applyErgoConfig(f *File, p string, cfg *model.Config) error {
	n := cfg.NumLayers
	if n <= 0 {
		return fmt.Errorf("gguf: ergo has no layers")
	}
	cfg.ModelType = ergoArch
	cfg.Architectures = []string{"ErgoForCausalLM"}
	cfg.BlockTopology = model.SandwichNorm
	cfg.HiddenAct = "relu2"
	cfg.QKNorm = f.hasTensor("blk.0.attn_q_norm.weight")
	if v, ok := f.Uint64(p + "attention.value_length"); ok && int(v) != cfg.HeadDim {
		return fmt.Errorf("gguf: ergo %sattention.value_length=%d, want key_length=%d", p, v, cfg.HeadDim)
	}

	dense := intValueOrZero(f, p+glmKeyLeadingDenseBlocks)
	if dense > n {
		return fmt.Errorf("gguf: ergo leading_dense_block_count %d exceeds block_count %d", dense, n)
	}
	cfg.NumDenseBlocks = dense
	cfg.FirstKDenseReplace = dense
	cfg.FirstDenseIntermediateSize = cfg.IntermediateSize

	applyMoEExpertCounts(f, p, cfg)
	if cfg.NumExperts <= 0 || cfg.NumExpertsPerTok <= 0 || cfg.MoEIntermediateSize <= 0 {
		return fmt.Errorf("gguf: ergo expert axes incomplete (expert_count=%d expert_used_count=%d expert_feed_forward_length=%d)",
			cfg.NumExperts, cfg.NumExpertsPerTok, cfg.MoEIntermediateSize)
	}
	if v := intValueOrZero(f, p+glmKeyExpertSharedCount); v > 0 {
		cfg.NSharedExperts = v
	}
	if v := intValueOrZero(f, p+glmKeyExpertSharedFFNLen); v > 0 {
		cfg.SharedIntermediateSize = v
		if cfg.NSharedExperts == 0 {
			cfg.NSharedExperts = 1
		}
	}
	if g := intValueOrZero(f, p+ergoKeyExpertGatingFunc); g != 0 && g != ergoGatingFuncSigmoid {
		return fmt.Errorf("gguf: ergo expert_gating_func %d is not sigmoid (%d)", g, ergoGatingFuncSigmoid)
	}
	cfg.MoERoutingMethod = "sigmoid_topk"
	cfg.ScoringFunc = "sigmoid"
	cfg.NormTopKProb = true
	if v, ok := f.Bool(p + glmKeyExpertWeightsNorm); ok && !v {
		return fmt.Errorf("gguf: ergo expert_weights_norm=false is not implemented (the Ergo router always renormalizes)")
	}
	cfg.MoERoutedScalingFactor = float64(model.ErgoDefaultRoutedScalingFactor)
	if v, ok := f.Float64(p + glmKeyExpertWeightsScale); ok && v > 0 {
		cfg.MoERoutedScalingFactor = v
	}
	cfg.RoutedScalingFactor = cfg.MoERoutedScalingFactor
	cfg.MoEExpertOutputRMSNorm = dense >= n || f.hasTensor(fmt.Sprintf("blk.%d.ffn_post_exp_norm.weight", dense))

	window := intValueOrZero(f, p+ergoKeySlidingWindow)
	if window <= 0 {
		return fmt.Errorf("gguf: ergo %s%s missing or non-positive", p, ergoKeySlidingWindow)
	}
	cfg.LocalAttentionWindow = window
	pattern, ok := f.BoolArray(p + ergoKeySlidingWindowPat)
	if !ok {
		pattern = make([]bool, n)
		for l := range pattern {
			pattern[l] = (l+1)%ergoDefaultGlobalEveryNth != 0
		}
	}
	if len(pattern) < n {
		return fmt.Errorf("gguf: ergo %s%s short (have %d, want %d)", p, ergoKeySlidingWindowPat, len(pattern), n)
	}
	cfg.LayerTypes = make([]string, n)
	cfg.Window = make([]int, n)
	cfg.RopeDimPerLayer = make([]int, n)
	cfg.RopeThetaPerLayer = make([]float64, n)
	for l := 0; l < n; l++ {
		if pattern[l] {
			cfg.LayerTypes[l] = "sliding_attention"
			cfg.Window[l] = window
			cfg.RopeDimPerLayer[l] = cfg.HeadDim
			cfg.RopeThetaPerLayer[l] = cfg.RopeTheta
		} else {
			cfg.LayerTypes[l] = "full_attention"
			cfg.Window[l] = -1
		}
	}
	cfg.NoPELayers = model.ErgoNoPELayers(cfg.LayerTypes)
	maxInt := uint64(int(^uint(0) >> 1))
	if v, ok := f.Uint64("tokenizer.ggml.bos_token_id"); ok && v <= maxInt {
		id := int(v)
		cfg.BOSTokenID = &id
	}
	if v, ok := f.Uint64("tokenizer.ggml.eos_token_id"); ok && v <= maxInt {
		cfg.EOSTokenID = int(v)
	}
	return nil
}

// llama.cpp runs ergo with LLAMA_ROPE_TYPE_NORM on unpermuted weights; fak rotates rotate_half, so q/k rows and q/k norm gains are un-permuted.
func normalizeErgoRotaryTensor(name string, data []float32, cfg model.Config) ([]float32, bool, error) {
	switch {
	case strings.HasSuffix(name, ".self_attn.qkv_proj.weight"):
		H, hd := cfg.HiddenSize, cfg.HeadDim
		qRows, kRows := cfg.NumHeads*hd, cfg.NumKVHeads*hd
		if H <= 0 || len(data) != (qRows+2*kRows)*H {
			return nil, true, fmt.Errorf("gguf: ergo tensor %s has %d values, want %d", name, len(data), (qRows+2*kRows)*H)
		}
		q, err := unpermuteRotaryTensor(name, data[:qRows*H], cfg.NumHeads, hd, H)
		if err != nil {
			return nil, true, err
		}
		k, err := unpermuteRotaryTensor(name, data[qRows*H:(qRows+kRows)*H], cfg.NumKVHeads, hd, H)
		if err != nil {
			return nil, true, err
		}
		out := make([]float32, 0, len(data))
		out = append(append(append(out, q...), k...), data[(qRows+kRows)*H:]...)
		return out, true, nil
	case strings.HasSuffix(name, ".self_attn.q_norm.weight"), strings.HasSuffix(name, ".self_attn.k_norm.weight"):
		out, err := unpermuteRotaryTensor(name, data, 1, cfg.HeadDim, 1)
		return out, true, err
	}
	return nil, false, nil
}

func ergoCanonicalSuffix(suffix string) (string, bool) {
	mapped, ok := map[string]string{
		"ffn_norm.weight":            "pre_feedforward_layernorm.weight",
		"attn_resid_scale.weight":    "attn_residual_scale.weight",
		"ffn_resid_scale.weight":     "ffn_residual_scale.weight",
		"exp_probs_b.bias":           model.ErgoRouterBiasSuffix,
		"ffn_post_exp_norm.weight":   model.ErgoExpertOutputNormSuffix,
		"ffn_up_shexp.weight":        "mlp.shared_experts.up_proj.weight",
		"ffn_down_shexp.weight":      "mlp.shared_experts.down_proj.weight",
		"ffn_post_shexp_norm.weight": model.ErgoSharedOutputNormSuffix,
	}[suffix]
	return mapped, ok
}
