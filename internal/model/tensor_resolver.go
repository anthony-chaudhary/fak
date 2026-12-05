package model

import (
	"fmt"
	"strings"
)

type tensorReq struct {
	canonical string
	aliases   []string
	optional  bool
}

func (r tensorReq) candidates() []string {
	return append([]string{r.canonical}, r.aliases...)
}

// resolve returns the first candidate present in the manifest, or ("", false).
func (r tensorReq) resolve(man map[string]tensorMeta) (string, bool) {
	for _, name := range r.candidates() {
		if _, ok := man[name]; ok {
			return name, true
		}
	}
	return "", false
}

type resolverSpec struct {
	family   string
	globals  []tensorReq
	perLayer func(layer int) []tensorReq
}

type Resolution struct {
	Family   string
	Resolved map[string]string
}

func (r *Resolution) SourceFor(canonical string) string { return r.Resolved[canonical] }

func ResolveTensorNames(cfg Config, manifest map[string]tensorMeta) (*Resolution, error) {
	return resolveAgainstSpec(resolveSpecFor(cfg), cfg.NumLayers, manifest)
}

func resolveAgainstSpec(spec resolverSpec, numLayers int, manifest map[string]tensorMeta) (*Resolution, error) {
	res := &Resolution{Family: spec.family, Resolved: make(map[string]string)}
	reqs := append([]tensorReq(nil), spec.globals...)
	if spec.perLayer != nil {
		for l := 0; l < numLayers; l++ {
			reqs = append(reqs, spec.perLayer(l)...)
		}
	}
	for _, r := range reqs {
		src, ok := r.resolve(manifest)
		if ok {
			res.Resolved[r.canonical] = src
			continue
		}
		if r.optional {
			continue
		}
		return nil, fmt.Errorf("model: %s family: required canonical tensor %q has no source in the manifest (searched: %s)",
			spec.family, r.canonical, strings.Join(r.candidates(), ", "))
	}
	return res, nil
}

func resolveSpecFor(cfg Config) resolverSpec {
	fam := cfg.archFamilyKey()
	switch {
	case strings.Contains(fam, "gptneox"):
		return gptNeoXSpec(cfg)
	case strings.Contains(fam, "falcon"):
		return falconSpec(cfg)
	case strings.Contains(fam, "mpt"):
		return mptSpec(cfg)
	case strings.Contains(fam, "stablelm"):
		return stableLMSpec(cfg)
	case strings.Contains(fam, "olmo2"):
		return olmo2Spec(cfg)
	case strings.Contains(fam, "cohere"):
		return cohereSpec(cfg)
	case strings.Contains(fam, "gemma"):
		return gemmaSpec(cfg)
	case strings.Contains(fam, "mixtral"):
		return mixtralSpec(cfg)
	case strings.Contains(fam, "gptoss"):
		return gptOSSSpec(cfg)
	case strings.Contains(fam, "deepseek"):
		if isDeepSeekV4(cfg) {
			return deepSeekV4Spec(cfg)
		}
		return deepSeekMLASpec(cfg)
	default:
		return identitySpec(cfg)
	}
}

func isDeepSeekV4(cfg Config) bool {
	if cfg.archFamilyHas("v4") {
		return true
	}
	_, _, ok := cfg.V4CompressionRates()
	return ok
}

func baseGlobals() []tensorReq {
	return []tensorReq{
		{canonical: "model.embed_tokens.weight"},
		{canonical: "model.norm.weight"},
		{canonical: "model.norm.bias", optional: true},
		{canonical: "lm_head.weight", optional: true},
	}
}

func stdAttnProjections(p string, qAlias, kAlias, vAlias, oAlias []string) []tensorReq {
	return []tensorReq{
		{canonical: p + "self_attn.q_proj.weight", aliases: qAlias},
		{canonical: p + "self_attn.q_proj.bias", optional: true},
		{canonical: p + "self_attn.k_proj.weight", aliases: kAlias},
		{canonical: p + "self_attn.k_proj.bias", optional: true},
		{canonical: p + "self_attn.v_proj.weight", aliases: vAlias},
		{canonical: p + "self_attn.v_proj.bias", optional: true},
		{canonical: p + "self_attn.o_proj.weight", aliases: oAlias},
		{canonical: p + "self_attn.o_proj.bias", optional: true},
	}
}

func swigluMLP(p string) []tensorReq {
	return []tensorReq{
		{canonical: p + "mlp.gate_proj.weight"},
		{canonical: p + "mlp.up_proj.weight"},
		{canonical: p + "mlp.down_proj.weight"},
	}
}

func qkNorm(p string, optional bool) []tensorReq {
	return []tensorReq{
		{canonical: p + "self_attn.q_norm.weight", optional: optional},
		{canonical: p + "self_attn.k_norm.weight", optional: optional},
	}
}

func mixtralSpec(cfg Config) resolverSpec {
	return resolverSpec{
		family:  "mixtral",
		globals: baseGlobals(),
		perLayer: func(l int) []tensorReq {
			p := layerPrefix(l)
			block := p + "block_sparse_moe."
			reqs := []tensorReq{{canonical: p + "input_layernorm.weight"}}
			reqs = append(reqs, stdAttnProjections(p, nil, nil, nil, nil)...)
			reqs = append(reqs,
				tensorReq{canonical: p + "post_attention_layernorm.weight"},
				tensorReq{canonical: routerName(l), aliases: []string{block + "gate.weight"}},
			)
			for e := 0; e < cfg.NumExperts; e++ {
				expert := block + "experts." + itoa(e) + "."
				reqs = append(reqs,
					tensorReq{canonical: expertName(l, e, "gate_proj.weight"), aliases: []string{expert + "w1.weight"}},
					tensorReq{canonical: expertName(l, e, "down_proj.weight"), aliases: []string{expert + "w2.weight"}},
					tensorReq{canonical: expertName(l, e, "up_proj.weight"), aliases: []string{expert + "w3.weight"}},
				)
			}
			return reqs
		},
	}
}

func identitySpec(cfg Config) resolverSpec {
	return resolverSpec{
		family:  "llama",
		globals: baseGlobals(),
		perLayer: func(l int) []tensorReq {
			p := layerPrefix(l)
			reqs := []tensorReq{{canonical: p + "input_layernorm.weight"}, {canonical: p + "input_layernorm.bias", optional: true}}
			reqs = append(reqs, stdAttnProjections(p, nil, nil, nil, nil)...)
			reqs = append(reqs,
				tensorReq{canonical: p + "post_attention_layernorm.weight"},
				tensorReq{canonical: p + "post_attention_layernorm.bias", optional: true},
			)
			reqs = append(reqs, swigluMLP(p)...)
			return reqs
		},
	}
}

func gemmaSpec(cfg Config) resolverSpec {
	return resolverSpec{
		family:  "gemma",
		globals: baseGlobals(),
		perLayer: func(l int) []tensorReq {
			p := layerPrefix(l)
			reqs := []tensorReq{{canonical: p + "input_layernorm.weight"}}
			reqs = append(reqs, stdAttnProjections(p, nil, nil, nil, nil)...)
			if cfg.QKNorm {
				reqs = append(reqs, qkNorm(p, false)...)
			}
			reqs = append(reqs,
				tensorReq{canonical: p + "post_attention_layernorm.weight"},
				tensorReq{canonical: p + "pre_feedforward_layernorm.weight"},
				tensorReq{canonical: p + "post_feedforward_layernorm.weight"},
			)
			reqs = append(reqs, swigluMLP(p)...)
			return reqs
		},
	}
}

func olmo2Spec(cfg Config) resolverSpec {
	return resolverSpec{
		family:  "olmo2",
		globals: baseGlobals(),
		perLayer: func(l int) []tensorReq {
			p := layerPrefix(l)
			reqs := stdAttnProjections(p, nil, nil, nil, nil)
			reqs = append(reqs, qkNorm(p, false)...)
			reqs = append(reqs,
				tensorReq{canonical: p + "post_attention_layernorm.weight"},
				tensorReq{canonical: p + "post_feedforward_layernorm.weight"},
			)
			reqs = append(reqs, swigluMLP(p)...)
			return reqs
		},
	}
}

func cohereSpec(cfg Config) resolverSpec {
	return resolverSpec{
		family:  "cohere",
		globals: baseGlobals(),
		perLayer: func(l int) []tensorReq {
			p := layerPrefix(l)
			reqs := []tensorReq{{canonical: p + "input_layernorm.weight"}, {canonical: p + "input_layernorm.bias", optional: true}}
			reqs = append(reqs, stdAttnProjections(p, nil, nil, nil, nil)...)
			reqs = append(reqs, qkNorm(p, !cfg.QKNorm)...) // optional unless QKNorm (Cohere2) is on
			reqs = append(reqs,
				tensorReq{canonical: p + "post_attention_layernorm.weight", optional: true},
			)
			reqs = append(reqs, swigluMLP(p)...)
			return reqs
		},
	}
}

func gptNeoXSpec(cfg Config) resolverSpec {
	return resolverSpec{
		family: "gptneox",
		globals: []tensorReq{
			{canonical: "model.embed_tokens.weight", aliases: []string{"gpt_neox.embed_in.weight"}},
			{canonical: "model.norm.weight", aliases: []string{"gpt_neox.final_layer_norm.weight"}},
			{canonical: "model.norm.bias", aliases: []string{"gpt_neox.final_layer_norm.bias"}, optional: true},
			{canonical: "lm_head.weight", aliases: []string{"embed_out.weight"}, optional: true},
		},
		perLayer: func(l int) []tensorReq {
			p := layerPrefix(l)
			src := "gpt_neox.layers." + itoa(l) + "."
			fusedQKV := []string{src + "attention.query_key_value.weight"}
			return []tensorReq{
				{canonical: p + "input_layernorm.weight", aliases: []string{src + "input_layernorm.weight"}},
				{canonical: p + "input_layernorm.bias", aliases: []string{src + "input_layernorm.bias"}, optional: true},
				{canonical: p + "post_attention_layernorm.weight", aliases: []string{src + "post_attention_layernorm.weight"}},
				{canonical: p + "post_attention_layernorm.bias", aliases: []string{src + "post_attention_layernorm.bias"}, optional: true},
				{canonical: p + "self_attn.q_proj.weight", aliases: fusedQKV},
				{canonical: p + "self_attn.k_proj.weight", aliases: fusedQKV},
				{canonical: p + "self_attn.v_proj.weight", aliases: fusedQKV},
				{canonical: p + "self_attn.o_proj.weight", aliases: []string{src + "attention.dense.weight"}},
				{canonical: p + "self_attn.o_proj.bias", aliases: []string{src + "attention.dense.bias"}, optional: true},
				{canonical: p + "mlp.gate_proj.weight", aliases: []string{src + "mlp.dense_h_to_4h.weight"}},
				{canonical: p + "mlp.down_proj.weight", aliases: []string{src + "mlp.dense_4h_to_h.weight"}},
			}
		},
	}
}

func falconSpec(cfg Config) resolverSpec {
	return resolverSpec{
		family: "falcon",
		globals: []tensorReq{
			{canonical: "model.embed_tokens.weight", aliases: []string{"transformer.word_embeddings.weight"}},
			{canonical: "model.norm.weight", aliases: []string{"transformer.ln_f.weight"}},
			{canonical: "model.norm.bias", aliases: []string{"transformer.ln_f.bias"}, optional: true},
			{canonical: "lm_head.weight", optional: true},
		},
		perLayer: func(l int) []tensorReq {
			p := layerPrefix(l)
			src := "transformer.h." + itoa(l) + "."
			fusedQKV := []string{src + "self_attention.query_key_value.weight"}
			return []tensorReq{
				{canonical: p + "input_layernorm.weight", aliases: []string{src + "input_layernorm.weight"}},
				{canonical: p + "input_layernorm.bias", aliases: []string{src + "input_layernorm.bias"}, optional: true},
				{canonical: p + "self_attn.q_proj.weight", aliases: fusedQKV},
				{canonical: p + "self_attn.k_proj.weight", aliases: fusedQKV},
				{canonical: p + "self_attn.v_proj.weight", aliases: fusedQKV},
				{canonical: p + "self_attn.o_proj.weight", aliases: []string{src + "self_attention.dense.weight"}},
				{canonical: p + "self_attn.o_proj.bias", aliases: []string{src + "self_attention.dense.bias"}, optional: true},
				{canonical: p + "mlp.gate_proj.weight", aliases: []string{src + "mlp.dense_h_to_4h.weight"}},
				{canonical: p + "mlp.down_proj.weight", aliases: []string{src + "mlp.dense_4h_to_h.weight"}},
			}
		},
	}
}

func mptSpec(cfg Config) resolverSpec {
	return resolverSpec{
		family: "mpt",
		globals: []tensorReq{
			{canonical: "model.embed_tokens.weight", aliases: []string{"transformer.wte.weight"}},
			{canonical: "model.norm.weight", aliases: []string{"transformer.norm_f.weight"}},
			{canonical: "lm_head.weight", optional: true},
		},
		perLayer: func(l int) []tensorReq {
			p := layerPrefix(l)
			src := "transformer.blocks." + itoa(l) + "."
			fusedQKV := []string{src + "attn.Wqkv.weight"}
			return []tensorReq{
				{canonical: p + "input_layernorm.weight", aliases: []string{src + "norm_1.weight"}},
				{canonical: p + "post_attention_layernorm.weight", aliases: []string{src + "norm_2.weight"}},
				{canonical: p + "self_attn.q_proj.weight", aliases: fusedQKV},
				{canonical: p + "self_attn.k_proj.weight", aliases: fusedQKV},
				{canonical: p + "self_attn.v_proj.weight", aliases: fusedQKV},
				{canonical: p + "self_attn.o_proj.weight", aliases: []string{src + "attn.out_proj.weight"}},
				{canonical: p + "mlp.gate_proj.weight", aliases: []string{src + "ffn.up_proj.weight"}},
				{canonical: p + "mlp.down_proj.weight", aliases: []string{src + "ffn.down_proj.weight"}},
			}
		},
	}
}

func stableLMSpec(cfg Config) resolverSpec {
	spec := identitySpec(cfg)
	spec.family = "stablelm"
	return spec
}

func gptOSSSpec(cfg Config) resolverSpec {
	return resolverSpec{
		family:  "gptoss",
		globals: baseGlobals(),
	}
}

func deepSeekMLASpec(cfg Config) resolverSpec {
	return resolverSpec{
		family:  "deepseek-mla",
		globals: baseGlobals(),
	}
}

func deepSeekV4Spec(cfg Config) resolverSpec {
	return resolverSpec{
		family:  "deepseek-v4",
		globals: baseGlobals(),
	}
}
