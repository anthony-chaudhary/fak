package model

import "testing"

const (
	llamaResolvedGlobals  = 3
	llamaResolvedPerLayer = 9
)

func fullLlamaManifestNames(numLayers int) []string {
	names := []string{
		"model.embed_tokens.weight",
		"model.norm.weight",
		"lm_head.weight", // untied for Llama-3.1 (tie_word_embeddings=false)
	}
	for l := 0; l < numLayers; l++ {
		p := layerPrefix(l)
		names = append(names,
			p+"input_layernorm.weight",
			p+"self_attn.q_proj.weight",
			p+"self_attn.k_proj.weight",
			p+"self_attn.v_proj.weight",
			p+"self_attn.o_proj.weight",
			p+"post_attention_layernorm.weight",
			p+"mlp.gate_proj.weight",
			p+"mlp.up_proj.weight",
			p+"mlp.down_proj.weight",
		)
	}
	return names
}

func assertFullCheckpointResolves(t *testing.T, cfg Config, numLayers int) {
	t.Helper()
	if cfg.NumLayers != numLayers {
		t.Fatalf("config NumLayers = %d, want production depth %d", cfg.NumLayers, numLayers)
	}
	man := manifestKeys(fullLlamaManifestNames(numLayers)...)
	res, err := ResolveTensorNames(cfg, man)
	if err != nil {
		t.Fatalf("full %d-layer production checkpoint must resolve every tensor: %v", numLayers, err)
	}
	if res.Family != "llama" {
		t.Fatalf("family = %q, want llama", res.Family)
	}
	for canonical, src := range res.Resolved {
		if src != canonical {
			t.Errorf("identity broken at production scale: %q resolved to %q", canonical, src)
		}
	}
	want := llamaResolvedGlobals + llamaResolvedPerLayer*numLayers
	if len(res.Resolved) != want {
		t.Fatalf("resolved %d tensors for %d layers, want %d (%d globals + %d/layer)",
			len(res.Resolved), numLayers, want, llamaResolvedGlobals, llamaResolvedPerLayer)
	}
	deep := layerPrefix(numLayers - 1)
	for _, name := range []string{
		deep + "input_layernorm.weight",
		deep + "self_attn.q_proj.weight",
		deep + "self_attn.o_proj.weight",
		deep + "post_attention_layernorm.weight",
		deep + "mlp.down_proj.weight",
	} {
		if res.SourceFor(name) != name {
			t.Errorf("deepest layer tensor %q did not resolve (got %q)", name, res.SourceFor(name))
		}
	}
	missing := deep + "mlp.down_proj.weight"
	delete(man, missing)
	assertResolveError(t, cfg, man, "llama family", missing, "searched:")
}

func TestLlama31_8BInstructResolvesAllTensors(t *testing.T) {
	cfg := decodeProdConfig(t, `{
		"architectures": ["LlamaForCausalLM"],
		"model_type": "llama",
		"hidden_size": 4096,
		"num_hidden_layers": 32,
		"num_attention_heads": 32,
		"num_key_value_heads": 8,
		"intermediate_size": 14336,
		"vocab_size": 128256
	}`)
	assertFullCheckpointResolves(t, cfg, 32)
}

func TestLlama31_70BResolvesAllTensors(t *testing.T) {
	cfg := decodeProdConfig(t, `{
		"architectures": ["LlamaForCausalLM"],
		"model_type": "llama",
		"hidden_size": 8192,
		"num_hidden_layers": 80,
		"num_attention_heads": 64,
		"num_key_value_heads": 8,
		"intermediate_size": 28672,
		"vocab_size": 128256
	}`)
	assertFullCheckpointResolves(t, cfg, 80)
}
