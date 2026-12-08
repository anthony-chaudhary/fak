package model

import "strings"

func NewSyntheticErgo(cfg Config) *Model {
	if !cfg.IsErgo() {
		panic("model: NewSyntheticErgo needs an ergo Config (ModelType/Architectures)")
	}
	H, V := cfg.HiddenSize, cfg.VocabSize
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	E, I, Is, Id := cfg.NumExperts, cfg.expertIntermediate(), cfg.ergoSharedIntermediate(), cfg.ergoDenseIntermediate()
	dense := cfg.NumDenseBlocks
	if dense == 0 {
		dense = cfg.FirstKDenseReplace
	}

	type ts = synthTensor
	tensors := []ts{{"model.embed_tokens.weight", []int{V, H}}}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		tensors = append(tensors,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{p + "self_attn.q_proj.weight", []int{nH * hd, H}},
			ts{p + "self_attn.k_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.v_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.o_proj.weight", []int{H, nH * hd}},
			ts{p + "self_attn.q_norm.weight", []int{hd}},
			ts{p + "self_attn.k_norm.weight", []int{hd}},
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + ergoAttnResidScale, []int{H}},
			ts{p + "pre_feedforward_layernorm.weight", []int{H}},
			ts{p + "post_feedforward_layernorm.weight", []int{H}},
			ts{p + ergoFFNResidScale, []int{H}},
		)
		if l < dense {
			tensors = append(tensors,
				ts{p + "mlp.up_proj.weight", []int{Id, H}},
				ts{p + "mlp.down_proj.weight", []int{H, Id}},
			)
			continue
		}
		tensors = append(tensors,
			ts{p + "mlp.gate.weight", []int{E, H}},
			ts{p + ErgoRouterBiasSuffix, []int{E}},
			ts{p + ErgoExpertOutputNormSuffix, []int{E, H}},
			ts{p + "mlp.shared_experts.up_proj.weight", []int{Is, H}},
			ts{p + "mlp.shared_experts.down_proj.weight", []int{H, Is}},
			ts{p + ErgoSharedOutputNormSuffix, []int{H}},
		)
		for e := 0; e < E; e++ {
			tensors = append(tensors,
				ts{expertName(l, e, "up_proj.weight"), []int{I, H}},
				ts{expertName(l, e, "down_proj.weight"), []int{H, I}},
			)
		}
	}
	tensors = append(tensors, ts{"model.norm.weight", []int{H}})

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		if ergoSyntheticGainTensor(name) {
			return 1 + 0.25*next()
		}
		if strings.HasSuffix(name, ErgoRouterBiasSuffix) {
			return 0.2 * next()
		}
		if strings.HasSuffix(name, ".up_proj.weight") || strings.HasSuffix(name, ".down_proj.weight") {
			return 0.3 * next()
		}
		return synthMatmulFill(name, next)
	})
	cfg.TieWordEmbeddings = true
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func ergoSyntheticGainTensor(name string) bool {
	switch {
	case strings.HasSuffix(name, "layernorm.weight"),
		strings.HasSuffix(name, "q_norm.weight"),
		strings.HasSuffix(name, "k_norm.weight"),
		strings.HasSuffix(name, "residual_scale.weight"),
		strings.HasSuffix(name, "output_norm.weight"),
		name == "model.norm.weight":
		return true
	}
	return false
}
