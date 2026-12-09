package ggufload

import (
	"math"
	"slices"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func ergoOneCardMetadata() map[string]Value {
	const p = "ergo."
	pattern := make([]Value, 64)
	for l := range pattern {
		pattern[l] = Value{Type: TypeBool, Value: (l+1)%4 != 0}
	}
	u := func(v uint32) Value { return Value{Type: TypeUint32, Value: v} }
	return map[string]Value{
		"general.architecture":                  {Type: TypeString, Value: "ergo"},
		p + "block_count":                       u(64),
		p + "embedding_length":                  u(8192),
		p + "attention.head_count":              u(64),
		p + "attention.head_count_kv":           u(8),
		p + "attention.value_length":            u(128),
		p + "attention.layer_norm_rms_epsilon":  {Type: TypeFloat32, Value: float32(1e-6)},
		p + "rope.freq_base":                    {Type: TypeFloat32, Value: float32(1e6)},
		p + "feed_forward_length":               u(32768),
		p + "leading_dense_block_count":         u(1),
		p + "expert_count":                      u(256),
		p + "expert_used_count":                 u(8),
		p + "expert_feed_forward_length":        u(4096),
		p + "expert_shared_count":               u(1),
		p + "expert_shared_feed_forward_length": u(8192),
		p + "expert_gating_func":                u(2),
		p + "expert_weights_norm":               {Type: TypeBool, Value: true},
		p + "expert_weights_scale":              {Type: TypeFloat32, Value: float32(2.8284271)},
		p + "attention.sliding_window":          u(512),
		p + "attention.sliding_window_pattern":  {Type: TypeArray, Value: pattern},
	}
}

// fak-test:runtime fast est=1ms
func TestErgoGGUFConfigParse(t *testing.T) {
	f := &File{Metadata: ergoOneCardMetadata()}
	cfg, err := f.Config()
	if err != nil {
		t.Fatalf("Config(ergo): %v", err)
	}
	if !cfg.IsErgo() || cfg.ModelType != "ergo" {
		t.Fatalf("IsErgo=%v ModelType=%q, want ergo", cfg.IsErgo(), cfg.ModelType)
	}
	if kind, err := model.ClassifyForwardPath(cfg, nil); err != nil || kind != model.ForwardErgo {
		t.Fatalf("ClassifyForwardPath = (%q, %v), want ergo", kind, err)
	}
	checks := []struct {
		name      string
		got, want int
	}{
		{"NumLayers", cfg.NumLayers, 64},
		{"HiddenSize", cfg.HiddenSize, 8192},
		{"HeadDim", cfg.HeadDim, 128},
		{"NumKVHeads", cfg.NumKVHeads, 8},
		{"IntermediateSize", cfg.IntermediateSize, 32768},
		{"FirstDenseIntermediateSize", cfg.FirstDenseIntermediateSize, 32768},
		{"NumDenseBlocks", cfg.NumDenseBlocks, 1},
		{"FirstKDenseReplace", cfg.FirstKDenseReplace, 1},
		{"NumExperts", cfg.NumExperts, 256},
		{"NumExpertsPerTok", cfg.NumExpertsPerTok, 8},
		{"MoEIntermediateSize", cfg.MoEIntermediateSize, 4096},
		{"SharedIntermediateSize", cfg.SharedIntermediateSize, 8192},
		{"NSharedExperts", cfg.NSharedExperts, 1},
		{"LocalAttentionWindow", cfg.LocalAttentionWindow, 512},
	}
	for _, c := range checks {
		if c.got != c.want {
			t.Errorf("%s = %d, want %d", c.name, c.got, c.want)
		}
	}
	if cfg.BlockTopology != model.SandwichNorm || cfg.MoERoutingMethod != "sigmoid_topk" || !cfg.NormTopKProb {
		t.Errorf("topology=%v routing=%q norm=%v, want SandwichNorm/sigmoid_topk/true", cfg.BlockTopology, cfg.MoERoutingMethod, cfg.NormTopKProb)
	}
	if math.Abs(cfg.MoERoutedScalingFactor-2.8284271) > 1e-6 || cfg.RoutedScalingFactor != cfg.MoERoutedScalingFactor {
		t.Errorf("routed scale = %v/%v, want 2.8284271", cfg.MoERoutedScalingFactor, cfg.RoutedScalingFactor)
	}
	var swa, global int
	for l := 0; l < 64; l++ {
		isGlobal := (l+1)%4 == 0
		if isGlobal {
			global++
		} else {
			swa++
		}
		wantType, wantWin, wantRope := "sliding_attention", 512, 128
		if isGlobal {
			wantType, wantWin, wantRope = "full_attention", -1, 0
		}
		if cfg.LayerTypes[l] != wantType || cfg.Window[l] != wantWin || cfg.RopeDimPerLayer[l] != wantRope || cfg.NoPELayers[l] != isGlobal {
			t.Fatalf("layer %d: type=%q window=%d rope=%d nope=%v, want %q/%d/%d/%v",
				l, cfg.LayerTypes[l], cfg.Window[l], cfg.RopeDimPerLayer[l], cfg.NoPELayers[l], wantType, wantWin, wantRope, isGlobal)
		}
		if !isGlobal && cfg.RopeThetaPerLayer[l] != 1e6 {
			t.Fatalf("layer %d: SWA rope theta = %v, want 1e6", l, cfg.RopeThetaPerLayer[l])
		}
	}
	if swa != 48 || global != 16 {
		t.Fatalf("swa/global = %d/%d, want 48/16", swa, global)
	}
}

// fak-test:runtime fast est=1ms
func TestErgoGGUFConfigRefusesNonSigmoidGating(t *testing.T) {
	md := ergoOneCardMetadata()
	md["ergo.expert_gating_func"] = Value{Type: TypeUint32, Value: uint32(1)}
	if _, err := (&File{Metadata: md}).Config(); err == nil {
		t.Fatal("Config(ergo softmax gating) = nil error, want refusal")
	}
}

// fak-test:runtime fast est=1ms
func TestErgoGGUFConfigAttentionValueLength(t *testing.T) {
	f := &File{Metadata: ergoOneCardMetadata()}
	f.TraceKeyReads()
	if _, err := f.Config(); err != nil {
		t.Fatalf("Config(ergo): %v", err)
	}
	if !slices.Contains(f.ReadKeys(), "ergo.attention.value_length") {
		t.Fatal("ergo.attention.value_length was not marked read during Config()")
	}
	md := ergoOneCardMetadata()
	md["ergo.attention.value_length"] = Value{Type: TypeUint32, Value: uint32(64)}
	if _, err := (&File{Metadata: md}).Config(); err == nil {
		t.Fatal("Config(ergo mismatched value_length) = nil error, want refusal")
	}
}

// fak-test:runtime fast est=1ms
func TestErgoGGUFTensorNames(t *testing.T) {
	cases := map[string]string{
		"token_embd.weight":                "model.embed_tokens.weight",
		"output_norm.weight":               "model.norm.weight",
		"output.weight":                    "lm_head.weight",
		"blk.5.attn_norm.weight":           "model.layers.5.input_layernorm.weight",
		"blk.5.attn_q.weight":              "model.layers.5.self_attn.q_proj.weight",
		"blk.5.attn_k.weight":              "model.layers.5.self_attn.k_proj.weight",
		"blk.5.attn_v.weight":              "model.layers.5.self_attn.v_proj.weight",
		"blk.5.attn_output.weight":         "model.layers.5.self_attn.o_proj.weight",
		"blk.5.attn_q_norm.weight":         "model.layers.5.self_attn.q_norm.weight",
		"blk.5.attn_k_norm.weight":         "model.layers.5.self_attn.k_norm.weight",
		"blk.5.post_attention_norm.weight": "model.layers.5.post_attention_layernorm.weight",
		"blk.5.attn_resid_scale.weight":    "model.layers.5.attn_residual_scale.weight",
		"blk.5.ffn_norm.weight":            "model.layers.5.pre_feedforward_layernorm.weight",
		"blk.5.post_ffw_norm.weight":       "model.layers.5.post_feedforward_layernorm.weight",
		"blk.5.ffn_resid_scale.weight":     "model.layers.5.ffn_residual_scale.weight",
		"blk.0.ffn_up.weight":              "model.layers.0.mlp.up_proj.weight",
		"blk.0.ffn_down.weight":            "model.layers.0.mlp.down_proj.weight",
		"blk.5.ffn_gate_inp.weight":        "model.layers.5.mlp.gate.weight",
		"blk.5.exp_probs_b.bias":           "model.layers.5." + model.ErgoRouterBiasSuffix,
		"blk.5.ffn_post_exp_norm.weight":   "model.layers.5." + model.ErgoExpertOutputNormSuffix,
		"blk.5.ffn_up_shexp.weight":        "model.layers.5.mlp.shared_experts.up_proj.weight",
		"blk.5.ffn_down_shexp.weight":      "model.layers.5.mlp.shared_experts.down_proj.weight",
		"blk.5.ffn_post_shexp_norm.weight": "model.layers.5." + model.ErgoSharedOutputNormSuffix,
	}
	for in, want := range cases {
		got, ok := CanonicalTensorNameArch(in, "ergo")
		if !ok || got != want {
			t.Errorf("CanonicalTensorNameArch(%q, ergo) = (%q, %v), want %q", in, got, ok, want)
		}
	}
	if !archUsesGGUFBatchedMoEExperts("ergo") {
		t.Fatal("ergo must ride the batched routed-expert 1->E splitter")
	}
	for name, proj := range map[string]string{"blk.7.ffn_up_exps.weight": "up_proj", "blk.7.ffn_down_exps.weight": "down_proj"} {
		layer, gotProj, ok := glmMoeDsaBatchedExpert(name)
		if !ok || layer != 7 || gotProj != proj {
			t.Fatalf("glmMoeDsaBatchedExpert(%q) = (%d, %q, %v)", name, layer, gotProj, ok)
		}
		if got := batchedExpertCanonicalName("ergo", 7, 3, proj); got != "model.layers.7.mlp.experts.3."+proj+".weight" {
			t.Fatalf("batchedExpertCanonicalName(ergo) = %q", got)
		}
	}
	experts, err := splitGLMMoeDsaExperts("ergo", 7, "up_proj", []int{2, 3, 2}, []float32{0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15})
	if err != nil || len(experts) != 2 || experts[1].Data[0] != 10 || experts[1].Name != "model.layers.7.mlp.experts.1.up_proj.weight" {
		t.Fatalf("splitGLMMoeDsaExperts(ergo) = %+v, %v", experts, err)
	}
	if ggufArchStoresHFRotaryLayout("ergo") {
		t.Fatal("ergo Q/K are in GGML interleaved rotary-pair order and must be un-permuted")
	}
}

// fak-test:runtime fast est=1ms
func TestErgoGGUFConfigBOSEOSSPM(t *testing.T) {
	md := ergoOneCardMetadata()
	md["tokenizer.ggml.bos_token_id"] = Value{Type: TypeUint32, Value: uint32(1)}
	md["tokenizer.ggml.eos_token_id"] = Value{Type: TypeUint32, Value: uint32(2)}
	cfg, err := (&File{Metadata: md}).Config()
	if err != nil {
		t.Fatalf("Config(ergo with BOS/EOS): %v", err)
	}
	if cfg.BOSTokenID == nil || *cfg.BOSTokenID != 1 {
		t.Fatalf("BOSTokenID = %v, want 1", cfg.BOSTokenID)
	}
	if cfg.EOSTokenID != 2 {
		t.Fatalf("EOSTokenID = %d, want 2", cfg.EOSTokenID)
	}
}
