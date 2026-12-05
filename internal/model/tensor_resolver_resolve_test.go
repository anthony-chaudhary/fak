package model

import (
	"os"
	"strings"
	"testing"
)

func manifestKeys(names ...string) map[string]tensorMeta {
	man := make(map[string]tensorMeta, len(names))
	for _, n := range names {
		man[n] = tensorMeta{Dtype: "F32"}
	}
	return man
}

func assertResolvesTo(t *testing.T, cfg Config, man map[string]tensorMeta, wantFamily string, pairs map[string]string) *Resolution {
	t.Helper()
	res, err := ResolveTensorNames(cfg, man)
	if err != nil {
		t.Fatalf("ResolveTensorNames(%s): unexpected error: %v", wantFamily, err)
	}
	if res.Family != wantFamily {
		t.Fatalf("family = %q, want %q", res.Family, wantFamily)
	}
	for canonical, wantSrc := range pairs {
		if got := res.SourceFor(canonical); got != wantSrc {
			t.Errorf("%s: canonical %q resolved to %q, want %q", wantFamily, canonical, got, wantSrc)
		}
	}
	return res
}

func assertResolveError(t *testing.T, cfg Config, man map[string]tensorMeta, wantSubstrs ...string) {
	t.Helper()
	res, err := ResolveTensorNames(cfg, man)
	if err == nil {
		t.Fatalf("expected resolve error, got nil (resolved family %q)", res.Family)
	}
	for _, sub := range wantSubstrs {
		if !strings.Contains(err.Error(), sub) {
			t.Errorf("error %q does not contain %q", err.Error(), sub)
		}
	}
}

func TestResolverLlamaIdentityNoOp(t *testing.T) {
	cfg := Config{
		HiddenSize: 8, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 2,
		IntermediateSize: 16, VocabSize: 32, ModelType: "llama",
	}
	m := NewSynthetic(cfg)
	res, err := ResolveTensorNames(m.Cfg, m.manifest)
	if err != nil {
		t.Fatalf("Llama synthetic manifest must resolve: %v", err)
	}
	if res.Family != "llama" {
		t.Fatalf("family = %q, want llama", res.Family)
	}
	if len(res.Resolved) == 0 {
		t.Fatal("no tensors resolved")
	}
	for canonical, src := range res.Resolved {
		if src != canonical {
			t.Errorf("identity broken: canonical %q resolved to source %q (expected identity)", canonical, src)
		}
	}
	for _, want := range []string{
		"model.embed_tokens.weight",
		"model.norm.weight",
		"model.layers.0.input_layernorm.weight",
		"model.layers.0.self_attn.q_proj.weight",
		"model.layers.0.self_attn.k_proj.weight",
		"model.layers.0.self_attn.v_proj.weight",
		"model.layers.0.self_attn.o_proj.weight",
		"model.layers.0.post_attention_layernorm.weight",
		"model.layers.1.mlp.gate_proj.weight",
		"model.layers.1.mlp.up_proj.weight",
		"model.layers.1.mlp.down_proj.weight",
	} {
		if res.SourceFor(want) != want {
			t.Errorf("required canonical tensor %q not resolved to itself (got %q)", want, res.SourceFor(want))
		}
	}
}

func TestResolverQwenRoutesToIdentity(t *testing.T) {
	p := layerPrefix(0)
	man := manifestKeys(
		"model.embed_tokens.weight", "model.norm.weight",
		p+"input_layernorm.weight",
		p+"self_attn.q_proj.weight", p+"self_attn.q_proj.bias",
		p+"self_attn.k_proj.weight", p+"self_attn.k_proj.bias",
		p+"self_attn.v_proj.weight", p+"self_attn.v_proj.bias",
		p+"self_attn.o_proj.weight",
		p+"post_attention_layernorm.weight",
		p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight", p+"mlp.down_proj.weight",
	)
	cfg := Config{NumLayers: 1, ModelType: "qwen2"}
	assertResolvesTo(t, cfg, man, "llama", map[string]string{
		p + "self_attn.q_proj.weight": p + "self_attn.q_proj.weight",
		p + "self_attn.q_proj.bias":   p + "self_attn.q_proj.bias", // optional bias resolves to itself
	})
}

func TestResolverGPTNeoX(t *testing.T) {
	p := layerPrefix(0)
	src := "gpt_neox.layers.0."
	fused := src + "attention.query_key_value.weight"
	man := manifestKeys(
		"gpt_neox.embed_in.weight",
		"gpt_neox.final_layer_norm.weight",
		"gpt_neox.final_layer_norm.bias",
		"embed_out.weight",
		src+"input_layernorm.weight", src+"input_layernorm.bias",
		src+"post_attention_layernorm.weight", src+"post_attention_layernorm.bias",
		fused,
		src+"attention.dense.weight", src+"attention.dense.bias",
		src+"mlp.dense_h_to_4h.weight",
		src+"mlp.dense_4h_to_h.weight",
	)
	cfg := Config{NumLayers: 1, ModelType: "gpt_neox"}
	assertResolvesTo(t, cfg, man, "gptneox", map[string]string{
		"model.embed_tokens.weight":   "gpt_neox.embed_in.weight",
		"model.norm.weight":           "gpt_neox.final_layer_norm.weight",
		"model.norm.bias":             "gpt_neox.final_layer_norm.bias",
		"lm_head.weight":              "embed_out.weight",
		p + "input_layernorm.weight":  src + "input_layernorm.weight",
		p + "self_attn.q_proj.weight": fused,
		p + "self_attn.k_proj.weight": fused,
		p + "self_attn.v_proj.weight": fused,
		p + "self_attn.o_proj.weight": src + "attention.dense.weight",
		p + "mlp.gate_proj.weight":    src + "mlp.dense_h_to_4h.weight",
		p + "mlp.down_proj.weight":    src + "mlp.dense_4h_to_h.weight",
	})
}

func TestResolverGPTNeoXMissingQKVIsPreciseError(t *testing.T) {
	src := "gpt_neox.layers.0."
	man := manifestKeys(
		"gpt_neox.embed_in.weight",
		"gpt_neox.final_layer_norm.weight",
		src+"input_layernorm.weight",
		src+"post_attention_layernorm.weight",
		src+"attention.dense.weight",
		src+"mlp.dense_h_to_4h.weight",
		src+"mlp.dense_4h_to_h.weight",
	)
	cfg := Config{NumLayers: 1, ModelType: "gpt_neox"}
	assertResolveError(t, cfg, man,
		"gptneox family",
		"model.layers.0.self_attn.q_proj.weight",
		src+"attention.query_key_value.weight",
		"searched:",
	)
}

func TestResolverFalcon(t *testing.T) {
	p := layerPrefix(0)
	src := "transformer.h.0."
	fused := src + "self_attention.query_key_value.weight"
	man := manifestKeys(
		"transformer.word_embeddings.weight",
		"transformer.ln_f.weight", "transformer.ln_f.bias",
		src+"input_layernorm.weight", src+"input_layernorm.bias",
		fused,
		src+"self_attention.dense.weight",
		src+"mlp.dense_h_to_4h.weight",
		src+"mlp.dense_4h_to_h.weight",
	)
	cfg := Config{NumLayers: 1, ModelType: "falcon"}
	assertResolvesTo(t, cfg, man, "falcon", map[string]string{
		"model.embed_tokens.weight":   "transformer.word_embeddings.weight",
		"model.norm.weight":           "transformer.ln_f.weight",
		"model.norm.bias":             "transformer.ln_f.bias",
		p + "input_layernorm.weight":  src + "input_layernorm.weight",
		p + "self_attn.q_proj.weight": fused,
		p + "self_attn.k_proj.weight": fused,
		p + "self_attn.v_proj.weight": fused,
		p + "self_attn.o_proj.weight": src + "self_attention.dense.weight",
		p + "mlp.gate_proj.weight":    src + "mlp.dense_h_to_4h.weight",
		p + "mlp.down_proj.weight":    src + "mlp.dense_4h_to_h.weight",
	})
}

func TestResolverMPT(t *testing.T) {
	p := layerPrefix(0)
	src := "transformer.blocks.0."
	fused := src + "attn.Wqkv.weight"
	man := manifestKeys(
		"transformer.wte.weight",
		"transformer.norm_f.weight",
		src+"norm_1.weight",
		src+"norm_2.weight",
		fused,
		src+"attn.out_proj.weight",
		src+"ffn.up_proj.weight",
		src+"ffn.down_proj.weight",
	)
	cfg := Config{NumLayers: 1, ModelType: "mpt"}
	assertResolvesTo(t, cfg, man, "mpt", map[string]string{
		"model.embed_tokens.weight":           "transformer.wte.weight",
		"model.norm.weight":                   "transformer.norm_f.weight",
		p + "input_layernorm.weight":          src + "norm_1.weight",
		p + "post_attention_layernorm.weight": src + "norm_2.weight",
		p + "self_attn.q_proj.weight":         fused,
		p + "self_attn.k_proj.weight":         fused,
		p + "self_attn.v_proj.weight":         fused,
		p + "self_attn.o_proj.weight":         src + "attn.out_proj.weight",
		p + "mlp.gate_proj.weight":            src + "ffn.up_proj.weight",
		p + "mlp.down_proj.weight":            src + "ffn.down_proj.weight",
	})
}

func TestResolverStableLM(t *testing.T) {
	p := layerPrefix(0)
	man := manifestKeys(
		"model.embed_tokens.weight", "model.norm.weight", "model.norm.bias",
		p+"input_layernorm.weight", p+"input_layernorm.bias",
		p+"self_attn.q_proj.weight", p+"self_attn.q_proj.bias",
		p+"self_attn.k_proj.weight", p+"self_attn.k_proj.bias",
		p+"self_attn.v_proj.weight", p+"self_attn.v_proj.bias",
		p+"self_attn.o_proj.weight",
		p+"post_attention_layernorm.weight", p+"post_attention_layernorm.bias",
		p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight", p+"mlp.down_proj.weight",
	)
	cfg := Config{NumLayers: 1, ModelType: "stablelm"}
	assertResolvesTo(t, cfg, man, "stablelm", map[string]string{
		p + "self_attn.q_proj.weight": p + "self_attn.q_proj.weight",
		p + "self_attn.q_proj.bias":   p + "self_attn.q_proj.bias",
		p + "input_layernorm.bias":    p + "input_layernorm.bias",
		"model.norm.bias":             "model.norm.bias",
	})
	delete(man, p+"self_attn.v_proj.weight")
	assertResolveError(t, cfg, man, "stablelm family", p+"self_attn.v_proj.weight", "searched:")
}

func olmo2Manifest() map[string]tensorMeta {
	p := layerPrefix(0)
	return manifestKeys(
		"model.embed_tokens.weight", "model.norm.weight",
		p+"self_attn.q_proj.weight", p+"self_attn.k_proj.weight",
		p+"self_attn.v_proj.weight", p+"self_attn.o_proj.weight",
		p+"self_attn.q_norm.weight", p+"self_attn.k_norm.weight",
		p+"post_attention_layernorm.weight", p+"post_feedforward_layernorm.weight",
		p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight", p+"mlp.down_proj.weight",
	)
}

func TestResolverOLMo2(t *testing.T) {
	p := layerPrefix(0)
	cfg := Config{NumLayers: 1, ModelType: "olmo2"}
	assertResolvesTo(t, cfg, olmo2Manifest(), "olmo2", map[string]string{
		p + "self_attn.q_norm.weight":           p + "self_attn.q_norm.weight",
		p + "self_attn.k_norm.weight":           p + "self_attn.k_norm.weight",
		p + "post_attention_layernorm.weight":   p + "post_attention_layernorm.weight",
		p + "post_feedforward_layernorm.weight": p + "post_feedforward_layernorm.weight",
	})
}

func TestResolverOLMo2MissingQKNormIsPreciseError(t *testing.T) {
	p := layerPrefix(0)
	man := olmo2Manifest()
	delete(man, p+"self_attn.q_norm.weight")
	cfg := Config{NumLayers: 1, ModelType: "olmo2"}
	assertResolveError(t, cfg, man, "olmo2 family", p+"self_attn.q_norm.weight", "searched:")
}

func TestResolverOLMo2MissingPostFFNNormIsPreciseError(t *testing.T) {
	p := layerPrefix(0)
	man := olmo2Manifest()
	delete(man, p+"post_feedforward_layernorm.weight")
	cfg := Config{NumLayers: 1, ModelType: "olmo2"}
	assertResolveError(t, cfg, man, "olmo2 family", p+"post_feedforward_layernorm.weight")
}

func gemmaManifest(withQKNorm bool) map[string]tensorMeta {
	p := layerPrefix(0)
	names := []string{
		"model.embed_tokens.weight", "model.norm.weight",
		p + "input_layernorm.weight",
		p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
		p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight",
		p + "post_attention_layernorm.weight",
		p + "pre_feedforward_layernorm.weight",
		p + "post_feedforward_layernorm.weight",
		p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight",
	}
	if withQKNorm {
		names = append(names, p+"self_attn.q_norm.weight", p+"self_attn.k_norm.weight")
	}
	return manifestKeys(names...)
}

func TestResolverGemma2(t *testing.T) {
	p := layerPrefix(0)
	cfg := Config{NumLayers: 1, ModelType: "gemma2", QKNorm: false}
	assertResolvesTo(t, cfg, gemmaManifest(false), "gemma", map[string]string{
		p + "input_layernorm.weight":            p + "input_layernorm.weight",
		p + "post_attention_layernorm.weight":   p + "post_attention_layernorm.weight",
		p + "pre_feedforward_layernorm.weight":  p + "pre_feedforward_layernorm.weight",
		p + "post_feedforward_layernorm.weight": p + "post_feedforward_layernorm.weight",
	})
	man := gemmaManifest(false)
	delete(man, p+"pre_feedforward_layernorm.weight")
	assertResolveError(t, cfg, man, "gemma family", p+"pre_feedforward_layernorm.weight", "searched:")
}

func TestResolverGemma3QKNorm(t *testing.T) {
	p := layerPrefix(0)
	cfg := Config{NumLayers: 1, ModelType: "gemma3", QKNorm: true}
	assertResolvesTo(t, cfg, gemmaManifest(true), "gemma", map[string]string{
		p + "self_attn.q_norm.weight": p + "self_attn.q_norm.weight",
		p + "self_attn.k_norm.weight": p + "self_attn.k_norm.weight",
	})
	man := gemmaManifest(true)
	delete(man, p+"self_attn.k_norm.weight")
	assertResolveError(t, cfg, man, "gemma family", p+"self_attn.k_norm.weight")
}

func cohereManifest(withQKNorm bool) map[string]tensorMeta {
	p := layerPrefix(0)
	names := []string{
		"model.embed_tokens.weight", "model.norm.weight",
		p + "input_layernorm.weight",
		p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
		p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight",
		p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight",
	}
	if withQKNorm {
		names = append(names, p+"self_attn.q_norm.weight", p+"self_attn.k_norm.weight")
	}
	return manifestKeys(names...)
}

func TestResolverCohereSharedNorm(t *testing.T) {
	p := layerPrefix(0)
	cfg := Config{NumLayers: 1, ModelType: "cohere", QKNorm: false}
	res := assertResolvesTo(t, cfg, cohereManifest(false), "cohere", map[string]string{
		p + "input_layernorm.weight": p + "input_layernorm.weight",
	})
	for _, absent := range []string{
		p + "post_attention_layernorm.weight",
		p + "self_attn.q_norm.weight",
		p + "self_attn.k_norm.weight",
	} {
		if got := res.SourceFor(absent); got != "" {
			t.Errorf("optional absent tensor %q unexpectedly resolved to %q", absent, got)
		}
	}
}

func TestResolverCohere2QKNormRequired(t *testing.T) {
	p := layerPrefix(0)
	cfg := Config{NumLayers: 1, ModelType: "cohere2", QKNorm: true}
	assertResolveError(t, cfg, cohereManifest(false), "cohere family", p+"self_attn.q_norm.weight", "searched:")
	assertResolvesTo(t, cfg, cohereManifest(true), "cohere", map[string]string{
		p + "self_attn.q_norm.weight": p + "self_attn.q_norm.weight",
		p + "self_attn.k_norm.weight": p + "self_attn.k_norm.weight",
	})
}

func TestResolverPreciseErrorNamesFamilyAndTensor(t *testing.T) {
	p := layerPrefix(0)
	man := manifestKeys(
		"model.embed_tokens.weight", "model.norm.weight",
		p+"input_layernorm.weight",
		p+"self_attn.q_proj.weight", p+"self_attn.k_proj.weight",
		p+"self_attn.o_proj.weight",
		p+"post_attention_layernorm.weight",
		p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight", p+"mlp.down_proj.weight",
	)
	cfg := Config{NumLayers: 1, ModelType: "llama"}
	assertResolveError(t, cfg, man,
		"llama family",
		p+"self_attn.v_proj.weight",
		"searched:",
		p+"self_attn.v_proj.weight", // the searched candidate is the canonical name itself
	)
}

func TestResolverGPTOSSScaffold_Skip(t *testing.T) {
	res, err := ResolveTensorNames(
		Config{NumLayers: 0, ModelType: "gpt_oss"},
		manifestKeys("model.embed_tokens.weight", "model.norm.weight"),
	)
	if err != nil {
		t.Fatalf("gpt-oss scaffold globals must resolve: %v", err)
	}
	if res.Family != "gptoss" {
		t.Fatalf("family = %q, want gptoss", res.Family)
	}
	t.Skip("#24: gpt-oss MoE expert + attention-sink tensors ship in the MXFP4 4-bit block " +
		"format #24 has not yet exposed to the loader; the per-family required-tensor table is " +
		"deferred to a real gpt-oss artifact rather than invented from memory.")
}

func TestResolverDeepSeekMLAScaffold_Skip(t *testing.T) {
	res, err := ResolveTensorNames(
		Config{NumLayers: 0, ModelType: "deepseek_v3"},
		manifestKeys("model.embed_tokens.weight", "model.norm.weight"),
	)
	if err != nil {
		t.Fatalf("deepseek scaffold globals must resolve: %v", err)
	}
	if res.Family != "deepseek-mla" {
		t.Fatalf("family = %q, want deepseek-mla", res.Family)
	}
	t.Skip("#25: DeepSeek MLA q_a/q_b/kv_a/kv_b projection + latent-cache tensor names are " +
		"gated by #25 (runtime still on the synthetic MLA layout); they are deferred to a real " +
		"DeepSeek artifact rather than invented from memory, since a wrong canonical mapping " +
		"would silently mis-load weights.")
}

// fak-exported checkpoint (config.json + manifest.json + weights.f32, the layout Load reads)
func TestResolverRealCheckpointSmoke_SkipWhenAbsent(t *testing.T) {
	dir := os.Getenv("FAK_RESOLVER_CHECKPOINT_DIR")
	if dir == "" {
		t.Skip("set FAK_RESOLVER_CHECKPOINT_DIR to a fak-exported checkpoint dir " +
			"(config.json + manifest.json + weights.f32) to run the real-checkpoint resolver smoke")
	}
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(%q): %v", dir, err)
	}
	res, err := ResolveTensorNames(m.Cfg, m.manifest)
	if err != nil {
		t.Fatalf("ResolveTensorNames on real checkpoint %q: %v", dir, err)
	}
	t.Logf("resolved %d required canonical tensors for family %q from %s", len(res.Resolved), res.Family, dir)
}
