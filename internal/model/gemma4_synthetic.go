package model

import "strings"

func NewSyntheticGemma4(cfg Config) *Model {
	if !cfg.isGemma4() {
		panic("model: NewSyntheticGemma4 needs a gemma4 Config (ModelType/Architectures)")
	}
	H, I, V, nH := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize, cfg.NumHeads

	type ts = synthTensor
	tensors := []ts{{"model.embed_tokens.weight", []int{V, H}}}

	ropeFreqHalf := 0
	for l := 0; l < cfg.NumLayers; l++ {
		if h := cfg.ropeDimForLayer(l) / 2; h > ropeFreqHalf {
			ropeFreqHalf = h
		}
	}
	if ropeFreqHalf > 0 {
		tensors = append(tensors, ts{"model.rope_freqs.weight", []int{ropeFreqHalf}})
	}

	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		hd := cfg.headDimForLayer(l)
		nKV := cfg.numKVHeadsForLayer(l)
		tensors = append(tensors,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{p + "self_attn.q_proj.weight", []int{nH * hd, H}},
			ts{p + "self_attn.k_proj.weight", []int{nKV * hd, H}},
		)
		if cfg.gemma4LayerIsSliding(l) {
			// Global layers carry no v_proj: V is the raw k_proj output (gemma4.go).
			tensors = append(tensors, ts{p + "self_attn.v_proj.weight", []int{nKV * hd, H}})
		}
		tensors = append(tensors,
			ts{p + "self_attn.o_proj.weight", []int{H, nH * hd}},
			// Per-HEAD q/k norm width (the baked-(1+w) GGUF gain), not the projection width.
			ts{p + "self_attn.q_norm.weight", []int{hd}},
			ts{p + "self_attn.k_norm.weight", []int{hd}},
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + "pre_feedforward_layernorm.weight", []int{H}},
			ts{p + "post_feedforward_layernorm.weight", []int{H}},
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
			ts{p + "layer_output_scale.weight", []int{1}},
		)
	}
	tensors = append(tensors, ts{"model.norm.weight", []int{H}})

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		if gemma4SyntheticUnitTensor(name) {
			return 1.0
		}
		return synthMatmulFill(name, next)
	})

	cfg.TieWordEmbeddings = true // synthetic head is tied to the embedding
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func gemma4SyntheticUnitTensor(name string) bool {
	switch {
	case strings.HasSuffix(name, "layernorm.weight"),
		strings.HasSuffix(name, "q_norm.weight"),
		strings.HasSuffix(name, "k_norm.weight"),
		strings.HasSuffix(name, "layer_output_scale.weight"),
		name == "model.norm.weight",
		name == "model.rope_freqs.weight":
		return true
	}
	return false
}
