package model

import (
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"
)

const ergoSampleConfigJSON = `{
  "architectures": ["ErgoForCausalLM"],
  "model_type": "ergo",
  "hidden_size": 8192,
  "num_hidden_layers": 64,
  "num_attention_heads": 64,
  "num_kv_attention_heads": 8,
  "head_dim": 128,
  "global_attention_every_n_layers": 4,
  "local_attention_window": 512,
  "first_dense_intermediate_size": 24576,
  "num_dense_blocks": 1,
  "num_experts": 256,
  "num_experts_per_tok": 8,
  "moe_intermediate_size": 2048,
  "shared_expert_intermediate_size": 8192,
  "moe_routing_method": "sigmoid_topk",
  "moe_routed_scaling_factor": 2.8284271247461903,
  "moe_expert_output_rms_norm": true,
  "moe_load_balance_strategy": "aux_loss_free",
  "hidden_act": "relu2",
  "rms_norm_eps": 1e-12,
  "rope_theta": 1000000.0,
  "vocab_size": 131072
}`

// fak-test:runtime fast est=1ms
func TestErgoConfigParseAndHybridCadence(t *testing.T) {
	var cfg Config
	if err := json.Unmarshal([]byte(ergoSampleConfigJSON), &cfg); err != nil {
		t.Fatalf("json.Unmarshal(ergoSampleConfigJSON): %v", err)
	}
	if !cfg.IsErgo() {
		t.Fatal("IsErgo() = false, want true")
	}
	if cfg.NumLayers != 64 {
		t.Fatalf("NumLayers = %d, want 64", cfg.NumLayers)
	}
	if cfg.GlobalAttentionEveryNLayers != 4 {
		t.Fatalf("GlobalAttentionEveryNLayers = %d, want 4", cfg.GlobalAttentionEveryNLayers)
	}
	if cfg.LocalAttentionWindow != 512 {
		t.Fatalf("LocalAttentionWindow = %d, want 512", cfg.LocalAttentionWindow)
	}
	if cfg.FirstDenseIntermediateSize != 24576 {
		t.Fatalf("FirstDenseIntermediateSize = %d, want 24576", cfg.FirstDenseIntermediateSize)
	}
	if cfg.NumDenseBlocks != 1 || cfg.FirstKDenseReplace != 1 {
		t.Fatalf("NumDenseBlocks=%d FirstKDenseReplace=%d, want 1/1", cfg.NumDenseBlocks, cfg.FirstKDenseReplace)
	}
	if cfg.NumExperts != 256 || cfg.NumExpertsPerTok != 8 {
		t.Fatalf("NumExperts=%d NumExpertsPerTok=%d, want 256/8", cfg.NumExperts, cfg.NumExpertsPerTok)
	}
	if cfg.SharedIntermediateSize != 8192 {
		t.Fatalf("SharedIntermediateSize = %d, want 8192", cfg.SharedIntermediateSize)
	}
	if cfg.MoERoutingMethod != "sigmoid_topk" {
		t.Fatalf("MoERoutingMethod = %q, want %q", cfg.MoERoutingMethod, "sigmoid_topk")
	}
	if math.Abs(cfg.MoERoutedScalingFactor-2.8284271247461903) > 1e-12 || math.Abs(cfg.RoutedScalingFactor-2.8284271247461903) > 1e-12 {
		t.Fatalf("MoERoutedScalingFactor=%v RoutedScalingFactor=%v, want sqrt(8)", cfg.MoERoutedScalingFactor, cfg.RoutedScalingFactor)
	}
	if !cfg.MoEExpertOutputRMSNorm {
		t.Fatal("MoEExpertOutputRMSNorm = false, want true")
	}
	if cfg.MoELoadBalanceStrategy != "aux_loss_free" {
		t.Fatalf("MoELoadBalanceStrategy = %q, want %q", cfg.MoELoadBalanceStrategy, "aux_loss_free")
	}
	if cfg.NumKVAttentionHeads != 8 || cfg.NumKVHeads != 8 {
		t.Fatalf("NumKVAttentionHeads=%d NumKVHeads=%d, want 8/8", cfg.NumKVAttentionHeads, cfg.NumKVHeads)
	}

	if len(cfg.LayerTypes) != cfg.NumLayers || len(cfg.Window) != cfg.NumLayers || len(cfg.RopeDimPerLayer) != cfg.NumLayers || len(cfg.RopeThetaPerLayer) != cfg.NumLayers {
		t.Fatalf("derived slice lens = layer_types:%d window:%d rope_dim:%d rope_theta:%d, want all 64",
			len(cfg.LayerTypes), len(cfg.Window), len(cfg.RopeDimPerLayer), len(cfg.RopeThetaPerLayer))
	}

	var swaCount, globalCount int
	for l := 0; l < 64; l++ {
		if l%4 == 3 {
			globalCount++
			if cfg.LayerTypes[l] != "full_attention" {
				t.Fatalf("layer %d: LayerTypes=%q, want full_attention", l, cfg.LayerTypes[l])
			}
			if cfg.Window[l] != -1 {
				t.Fatalf("layer %d: Window=%d, want -1 (full causal)", l, cfg.Window[l])
			}
			if cfg.RopeDimPerLayer[l] != 0 || cfg.RopeThetaPerLayer[l] != 0 {
				t.Fatalf("layer %d: RopeDim=%d RopeTheta=%v, want 0/0 (NoPE)", l, cfg.RopeDimPerLayer[l], cfg.RopeThetaPerLayer[l])
			}
		} else {
			swaCount++
			if cfg.LayerTypes[l] != "sliding_attention" {
				t.Fatalf("layer %d: LayerTypes=%q, want sliding_attention", l, cfg.LayerTypes[l])
			}
			if cfg.Window[l] != 512 {
				t.Fatalf("layer %d: Window=%d, want 512", l, cfg.Window[l])
			}
			if cfg.RopeDimPerLayer[l] != 128 || cfg.RopeThetaPerLayer[l] != 1000000.0 {
				t.Fatalf("layer %d: RopeDim=%d RopeTheta=%v, want 128/1e6 (RoPE)", l, cfg.RopeDimPerLayer[l], cfg.RopeThetaPerLayer[l])
			}
		}
	}
	if swaCount != 48 || globalCount != 16 {
		t.Fatalf("cadence counts = swa:%d global:%d, want 48/16", swaCount, globalCount)
	}
}

// fak-test:runtime fast est=1ms
func TestErgoClassifyForwardPathRoutesNative(t *testing.T) {
	var cfg Config
	if err := json.Unmarshal([]byte(ergoSampleConfigJSON), &cfg); err != nil {
		t.Fatalf("json.Unmarshal(ergoSampleConfigJSON): %v", err)
	}

	cases := []struct {
		name string
		cfg  Config
	}{
		{"parsed ergo config", cfg},
		{"arch only ErgoForCausalLM", Config{Architectures: []string{"ErgoForCausalLM"}, NumLayers: 4}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kind, err := ClassifyForwardPath(tc.cfg, nil)
			if err != nil || kind != ForwardErgo {
				t.Fatalf("ClassifyForwardPath = (%q, %v), want (%q, nil)", kind, err, ForwardErgo)
			}
			if err := refuseUnsupportedHybridArch(tc.cfg, nil); err != nil {
				t.Fatalf("refuseUnsupportedHybridArch = %v, want nil", err)
			}
		})
	}

	bad := cfg
	bad.MoERoutingMethod = "softmax_topk"
	_, err := ClassifyForwardPath(bad, nil)
	var unsupported *UnsupportedErgoExecutionError
	if !errors.As(err, &unsupported) {
		t.Fatalf("ClassifyForwardPath(softmax ergo) error = %T (%v), want *UnsupportedErgoExecutionError", err, err)
	}
	if !strings.Contains(err.Error(), "softmax_topk") || !strings.Contains(err.Error(), "SwiGLU") {
		t.Fatalf("error message %q missing routing-method detail", err.Error())
	}

	if _, err := ClassifyForwardPath(Config{ModelType: "llama", NumLayers: 1}, nil); err != nil {
		t.Fatalf("llama ClassifyForwardPath unexpectedly refused: %v", err)
	}
}

// fak-test:runtime fast est=1ms
func TestErgoValidateBackendForwardConfigDedicated(t *testing.T) {
	var cfg Config
	if err := json.Unmarshal([]byte(ergoSampleConfigJSON), &cfg); err != nil {
		t.Fatalf("json.Unmarshal(ergoSampleConfigJSON): %v", err)
	}
	if err := ValidateBackendForwardConfig(cfg, &refusingQwen35CUDA{}); err != nil {
		t.Fatalf("ValidateBackendForwardConfig(ergo) = %v, want nil (dedicated forward)", err)
	}
}

// fak-test:runtime fast est=1ms
func TestErgoFamilySlidingWindowPattern(t *testing.T) {
	if got := familySlidingWindowPattern("ergo"); got != 4 {
		t.Fatalf("familySlidingWindowPattern(\"ergo\") = %d, want 4", got)
	}
	if got := familySlidingWindowPattern("ergoforcausallm"); got != 4 {
		t.Fatalf("familySlidingWindowPattern(\"ergoforcausallm\") = %d, want 4", got)
	}
}
