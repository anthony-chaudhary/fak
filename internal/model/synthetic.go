package model

import (
	"encoding/binary"
	"math"
	"strings"
)

// synthTensor is one (name, shape) entry in a synthetic checkpoint's tensor list.
type synthTensor struct {
	name  string
	shape []int
}

func synthBuildRaw(tensors []synthTensor, fill func(name string, next func() float32) float32) (map[string]tensorMeta, []byte) {
	return synthBuildRawResolved(tensors, func(name string) synthElemFill {
		return synthElemFill{custom: func(next func() float32) float32 { return fill(name, next) }}
	})
}

type synthElemFill struct {
	value  float32
	scale  float32
	scaled bool
	custom func(next func() float32) float32
}

// synthConstFill fills every element with v without consuming the LCG.
func synthConstFill(v float32) synthElemFill { return synthElemFill{value: v} }

// synthScaledFill fills every element with scale*next().
func synthScaledFill(scale float32) synthElemFill { return synthElemFill{scale: scale, scaled: true} }

// synthMatmulFillFor is synthMatmulFill resolved once for name.
func synthMatmulFillFor(name string) synthElemFill {
	if strings.Contains(name, "embed_tokens") {
		return synthScaledFill(0.2)
	}
	return synthScaledFill(0.1)
}

func synthBuildRawResolved(tensors []synthTensor, resolve func(name string) synthElemFill) (map[string]tensorMeta, []byte) {
	man := make(map[string]tensorMeta, len(tensors))
	off := 0
	for _, t := range tensors {
		n := 1
		for _, d := range t.shape {
			n *= d
		}
		man[t.name] = tensorMeta{Dtype: "F32", Shape: t.shape, Offset: off, Nbytes: n * 4}
		off += n * 4
	}

	raw := make([]byte, off)
	seed := uint64(0x9E3779B97F4A7C15)
	next := func() float32 {
		seed = seed*6364136223846793005 + 1442695040888963407
		u := float32(seed>>40) / float32(1<<24) // [0,1)
		return u*2 - 1                          // [-1,1)
	}
	for _, t := range tensors {
		m := man[t.name]
		dst := raw[m.Offset : m.Offset+m.Nbytes]
		f := resolve(t.name)
		switch {
		case f.custom != nil:
			for i := 0; i+4 <= len(dst); i += 4 {
				binary.LittleEndian.PutUint32(dst[i:], math.Float32bits(f.custom(next)))
			}
		case f.scaled:
			for i := 0; i+4 <= len(dst); i += 4 {
				binary.LittleEndian.PutUint32(dst[i:], math.Float32bits(f.scale*next()))
			}
		default:
			bits := math.Float32bits(f.value)
			for i := 0; i+4 <= len(dst); i += 4 {
				binary.LittleEndian.PutUint32(dst[i:], bits)
			}
		}
	}
	return man, raw
}

func synthMatmulFill(name string, next func() float32) float32 {
	scale := float32(0.1)
	if strings.Contains(name, "embed_tokens") {
		scale = 0.2 // wider so distinct ids separate cleanly
	}
	return next() * scale
}

func NewSynthetic(cfg Config) *Model {
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize

	type ts = synthTensor
	var tensors []ts
	tensors = append(tensors, ts{"model.embed_tokens.weight", []int{V, H}})
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		qRows := nH * hd
		if cfg.AttnOutputGate && !cfg.isLinearAttnLayer(l) {
			qRows *= 2
		}
		tensors = append(tensors,
			ts{p + "input_layernorm.weight", []int{H}},
		)
		if cfg.isLinearAttnLayer(l) {
			_, nV, _, vHd, _, valDim, convDim := cfg.linearAttnDims()
			K := cfg.LinearConvKernelDim
			tensors = append(tensors,
				ts{p + "linear_attn.in_proj_qkv.weight", []int{convDim, H}},
				ts{p + "linear_attn.in_proj_z.weight", []int{valDim, H}},
				ts{p + "linear_attn.in_proj_b.weight", []int{nV, H}},
				ts{p + "linear_attn.in_proj_a.weight", []int{nV, H}},
				ts{p + "linear_attn.conv1d.weight", []int{convDim * K}},
				ts{p + "linear_attn.A_log", []int{nV}},
				ts{p + "linear_attn.dt_bias", []int{nV}},
				ts{p + "linear_attn.norm.weight", []int{vHd}},
				ts{p + "linear_attn.out_proj.weight", []int{H, valDim}},
			)
		} else {
			tensors = append(tensors,
				ts{p + "self_attn.q_proj.weight", []int{qRows, H}},
				ts{p + "self_attn.k_proj.weight", []int{nKV * hd, H}},
				ts{p + "self_attn.v_proj.weight", []int{nKV * hd, H}},
				ts{p + "self_attn.o_proj.weight", []int{H, nH * hd}},
			)
			if cfg.QKNorm {
				tensors = append(tensors,
					ts{p + "self_attn.q_norm.weight", []int{nH * hd}},
					ts{p + "self_attn.k_norm.weight", []int{nKV * hd}},
				)
			}
		}
		tensors = append(tensors,
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
		)
	}
	tensors = append(tensors, ts{"model.norm.weight", []int{H}})

	man, raw := synthBuildRawResolved(tensors, func(name string) synthElemFill {
		norm := strings.HasSuffix(name, "layernorm.weight") || strings.HasSuffix(name, "linear_attn.norm.weight") || name == "model.norm.weight"
		if norm {
			return synthConstFill(1.0)
		}
		return synthMatmulFillFor(name)
	})

	cfg.TieWordEmbeddings = true
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

// NewSyntheticQwen38MTP builds a synthetic Qwen3.8 hybrid model with resident MTP head tensors.
func NewSyntheticQwen38MTP() *Model {
	cfg := Config{
		Name:                  "Qwen3.8 hybrid MTP synthetic",
		ModelType:             "qwen3_5_text",
		HiddenSize:            32,
		NumLayers:             4,
		NumHeads:              4,
		NumKVHeads:            2,
		HeadDim:               8,
		IntermediateSize:      64,
		VocabSize:             97,
		RMSNormEps:            1e-5,
		RopeTheta:             10000,
		TieWordEmbeddings:     true,
		EOSTokenID:            -1,
		LayerTypes:            []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
		LinearConvKernelDim:   3,
		LinearKeyHeadDim:      8,
		LinearNumKeyHeads:     2,
		LinearValueHeadDim:    8,
		LinearNumValueHeads:   4,
		AttnOutputGate:        true,
		FullAttentionInterval: 4,
		NormGain1p:            true,
		MTPNumHiddenLayers:    1,
	}
	m := NewSynthetic(cfg)
	shapes, err := qwen35MTPExpectedShapes(cfg)
	if err != nil {
		panic(err)
	}
	for tensorIndex, name := range qwen35MTPRequiredTensors {
		shape := shapes[name]
		elements := 1
		for _, dim := range shape {
			elements *= dim
		}
		start := len(m.raw)
		for i := 0; i < elements; i++ {
			value := float32(tensorIndex+1)/100 + float32(i)/100000
			var bits [4]byte
			binary.LittleEndian.PutUint32(bits[:], math.Float32bits(value))
			m.raw = append(m.raw, bits[:]...)
		}
		m.manifest[name] = tensorMeta{
			Dtype:  "F32",
			Shape:  append([]int(nil), shape...),
			Offset: start,
			Nbytes: elements * 4,
		}
	}
	return m
}

func NewSyntheticMoE(cfg Config) *Model {
	if cfg.NumExperts <= 0 {
		panic("model: NewSyntheticMoE needs cfg.NumExperts > 0")
	}
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V, E := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize, cfg.NumExperts

	type ts = synthTensor
	var tensors []ts
	tensors = append(tensors, ts{"model.embed_tokens.weight", []int{V, H}})
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		tensors = append(tensors,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{p + "self_attn.q_proj.weight", []int{nH * hd, H}},
			ts{p + "self_attn.k_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.v_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.o_proj.weight", []int{H, nH * hd}},
		)
		if cfg.QKNorm {
			tensors = append(tensors,
				ts{p + "self_attn.q_norm.weight", []int{nH * hd}},
				ts{p + "self_attn.k_norm.weight", []int{nKV * hd}},
			)
		}
		tensors = append(tensors,
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{routerName(l), []int{E, H}}, // router: [num_experts, hidden]
		)
		for e := 0; e < E; e++ {
			tensors = append(tensors,
				ts{expertName(l, e, "gate_proj.weight"), []int{I, H}},
				ts{expertName(l, e, "up_proj.weight"), []int{I, H}},
				ts{expertName(l, e, "down_proj.weight"), []int{H, I}},
			)
		}
	}
	tensors = append(tensors, ts{"model.norm.weight", []int{H}})

	man, raw := synthBuildRawResolved(tensors, func(name string) synthElemFill {
		norm := strings.HasSuffix(name, "layernorm.weight") || name == "model.norm.weight"
		if norm {
			return synthConstFill(1.0)
		}
		return synthMatmulFillFor(name)
	})

	cfg.TieWordEmbeddings = true
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func NewSyntheticGLMDsa(cfg Config) *Model {
	if !cfg.usesMLAMoELayout() {
		panic("model: NewSyntheticGLMDsa needs a glm_moe_dsa or deepseek2 cfg (ModelType/Architectures)")
	}
	if cfg.IndexNHeads > 0 && len(cfg.IndexerTypes) != cfg.NumLayers {
		panic("model: NewSyntheticGLMDsa needs len(IndexerTypes) == NumLayers")
	}
	if cfg.NumLayers > 0 && glmDsaIndexerIsShared(cfg, 0) {
		panic("model: NewSyntheticGLMDsa layer 0 must be a full or dense indexer (no predecessor to share)")
	}
	nH := cfg.NumHeads
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	qkHead := cfg.QKNopeHeadDim + cfg.QKRopeHeadDim

	type ts = synthTensor
	var tensors []ts
	add := func(name string, shape ...int) { tensors = append(tensors, ts{name, shape}) }

	add("model.embed_tokens.weight", V, H) // tied head; no lm_head tensor
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		ap := p + "self_attn."
		add(p+"input_layernorm.weight", H)
		add(ap+"q_a_proj.weight", cfg.QLoraRank, H)
		add(ap+"q_a_layernorm.weight", cfg.QLoraRank)
		add(ap+"q_b_proj.weight", nH*qkHead, cfg.QLoraRank)
		add(ap+"kv_a_proj_with_mqa.weight", cfg.KVLoraRank+cfg.QKRopeHeadDim, H)
		add(ap+"kv_a_layernorm.weight", cfg.KVLoraRank)
		add(ap+"kv_b_proj.weight", nH*(cfg.QKNopeHeadDim+cfg.VHeadDim), cfg.KVLoraRank)
		add(ap+"o_proj.weight", H, nH*cfg.VHeadDim)
		if cfg.IndexNHeads > 0 && glmDsaIndexerIsFull(cfg, l) {
			add(ap+"indexer.wq_b.weight", cfg.IndexNHeads*cfg.IndexHeadDim, cfg.QLoraRank)
			add(ap+"indexer.wk.weight", cfg.IndexHeadDim, H)
			add(ap+"indexer.k_norm.weight", cfg.IndexHeadDim)
			add(ap+"indexer.k_norm.bias", cfg.IndexHeadDim)
			add(ap+"indexer.weights_proj.weight", cfg.IndexNHeads, H)
		}
		add(p+"post_attention_layernorm.weight", H)
		add(p+"mlp.gate_proj.weight", I, H)
		add(p+"mlp.up_proj.weight", I, H)
		add(p+"mlp.down_proj.weight", H, I)
	}
	add("model.norm.weight", H)

	man, raw := synthBuildRawResolved(tensors, func(name string) synthElemFill {
		isOne := strings.HasSuffix(name, "layernorm.weight") ||
			strings.HasSuffix(name, "k_norm.weight") ||
			name == "model.norm.weight"
		isZero := strings.HasSuffix(name, "k_norm.bias")
		switch {
		case isOne:
			return synthConstFill(1.0)
		case isZero:
			return synthConstFill(0.0)
		}
		return synthMatmulFillFor(name)
	})

	cfg.TieWordEmbeddings = true
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}
