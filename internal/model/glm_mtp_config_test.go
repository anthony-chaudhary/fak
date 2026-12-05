package model

import (
	"encoding/json"
	"testing"
)

func TestConfigParsesMTPHeadDepth(t *testing.T) {
	js := `{
		"model_type": "glm_moe_dsa",
		"architectures": ["GlmMoeDsaForCausalLM"],
		"hidden_size": 2048,
		"num_attention_heads": 16,
		"num_hidden_layers": 4,
		"vocab_size": 151552,
		"intermediate_size": 6144,
		"num_nextn_predict_layers": 1
	}`
	var cfg Config
	if err := json.Unmarshal([]byte(js), &cfg); err != nil {
		t.Fatalf("unmarshal GLM MTP config: %v", err)
	}
	if cfg.NumNextNPredictLayers != 1 {
		t.Fatalf("NumNextNPredictLayers = %d, want 1 (parsed from num_nextn_predict_layers)", cfg.NumNextNPredictLayers)
	}
	if got := cfg.NumMTPLayers(); got != 1 {
		t.Fatalf("NumMTPLayers() = %d, want 1", got)
	}
	if !cfg.HasMTPHead() {
		t.Fatalf("HasMTPHead() = false, want true (config declares an MTP head)")
	}
}

func TestConfigDenseCheckpointHasNoMTPHead(t *testing.T) {
	js := `{
		"model_type": "llama",
		"architectures": ["LlamaForCausalLM"],
		"hidden_size": 4096,
		"num_attention_heads": 32,
		"num_hidden_layers": 4,
		"vocab_size": 32000,
		"intermediate_size": 11008
	}`
	var cfg Config
	if err := json.Unmarshal([]byte(js), &cfg); err != nil {
		t.Fatalf("unmarshal dense llama config: %v", err)
	}
	if got := cfg.NumMTPLayers(); got != 0 {
		t.Fatalf("NumMTPLayers() = %d, want 0 (no MTP head declared)", got)
	}
	if cfg.HasMTPHead() {
		t.Fatalf("HasMTPHead() = true, want false (dense checkpoint)")
	}
	cfg.NumNextNPredictLayers = -3
	if got := cfg.NumMTPLayers(); got != 0 {
		t.Fatalf("NumMTPLayers() with negative field = %d, want 0 (clamped)", got)
	}
	if cfg.HasMTPHead() {
		t.Fatalf("HasMTPHead() with negative field = true, want false (clamped)")
	}
}

func TestSelfSpeculationSubstrateReadyJoinsConfigAndRetention(t *testing.T) {
	glm := Config{
		ModelType:             "glm_moe_dsa",
		Architectures:         []string{"GlmMoeDsaForCausalLM"},
		NumNextNPredictLayers: 1,
	}
	dense := Config{ModelType: "llama"}

	defer func() { RetainMTP = false }()

	RetainMTP = false
	if glm.SelfSpeculationSubstrateReady() {
		t.Fatalf("RetainMTP=off: SelfSpeculationSubstrateReady()=true, want false (head declared but dropped)")
	}

	RetainMTP = true
	if !glm.SelfSpeculationSubstrateReady() {
		t.Fatalf("RetainMTP=on + MTP head: SelfSpeculationSubstrateReady()=false, want true")
	}

	if dense.SelfSpeculationSubstrateReady() {
		t.Fatalf("RetainMTP=on + no head: SelfSpeculationSubstrateReady()=true, want false (nothing to retain)")
	}
}
