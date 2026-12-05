package model

import (
	"testing"
)

func phiSplitCfg() Config {
	return Config{
		HiddenSize:       16,
		NumLayers:        2,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		IntermediateSize: 24,
		VocabSize:        11,
		RMSNormEps:       1e-5,
		RopeTheta:        10000,
		EOSTokenID:       -1,
	}
}

func rampRows(base float64, rows, in int) []float32 {
	out := make([]float32, rows*in)
	for r := 0; r < rows; r++ {
		for c := 0; c < in; c++ {
			out[r*in+c] = float32(base + float64(r)*1000.0 + float64(c))
		}
	}
	return out
}

func TestFusedSplitMatchesSeparate(t *testing.T) {
	cfg := phiSplitCfg()
	nH, nKV, hd, H, I := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim, cfg.HiddenSize, cfg.IntermediateSize
	qRows, kRows, vRows := nH*hd, nKV*hd, nKV*hd

	type layerRef struct {
		q, k, v, gate, up []float32
	}
	refs := make([]layerRef, cfg.NumLayers)

	fused := []NamedTensorF32{
		{Name: "model.embed_tokens.weight", Shape: []int{cfg.VocabSize, H}, Data: rampRows(0.01, cfg.VocabSize, H)},
	}
	for l := 0; l < cfg.NumLayers; l++ {
		pre := layerPrefix(l)
		q := rampRows(1.0+float64(l)*0.1, qRows, H)
		k := rampRows(2.0+float64(l)*0.1, kRows, H)
		v := rampRows(3.0+float64(l)*0.1, vRows, H)
		gate := rampRows(4.0+float64(l)*0.1, I, H)
		up := rampRows(5.0+float64(l)*0.1, I, H)
		refs[l] = layerRef{q, k, v, gate, up}

		qkv := concatF32(q, k, v)     // rows q++k++v, axis-0
		gateUp := concatF32(gate, up) // rows gate++up, axis-0
		fused = append(fused,
			NamedTensorF32{Name: pre + "input_layernorm.weight", Shape: []int{H}, Data: rampRows(0.1, 1, H)},
			NamedTensorF32{Name: pre + suffixQKVProj, Shape: []int{qRows + kRows + vRows, H}, Data: qkv},
			NamedTensorF32{Name: pre + "self_attn.o_proj.weight", Shape: []int{H, nH * hd}, Data: rampRows(0.2, H, nH*hd)},
			NamedTensorF32{Name: pre + "post_attention_layernorm.weight", Shape: []int{H}, Data: rampRows(0.3, 1, H)},
			NamedTensorF32{Name: pre + suffixGateUpProj, Shape: []int{2 * I, H}, Data: gateUp},
			NamedTensorF32{Name: pre + "mlp.down_proj.weight", Shape: []int{H, I}, Data: rampRows(0.4, H, I)},
		)
	}
	fused = append(fused, NamedTensorF32{Name: "model.norm.weight", Shape: []int{H}, Data: rampRows(0.5, 1, H)})

	m, err := NewFromF32Tensors(cfg, fused)
	if err != nil {
		t.Fatalf("NewFromF32Tensors(fused): %v", err)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		p := func(s string) string { return layerName(l, s) }
		if m.has(p(suffixQKVProj)) {
			t.Fatalf("layer %d: fused qkv_proj still present after split", l)
		}
		if m.has(p(suffixGateUpProj)) {
			t.Fatalf("layer %d: fused gate_up_proj still present after split", l)
		}
		assertFloat32BitsEqual(t, "q_proj L"+itoa(l), refs[l].q, m.tensor(p(suffixQProj)))
		assertFloat32BitsEqual(t, "k_proj L"+itoa(l), refs[l].k, m.tensor(p(suffixKProj)))
		assertFloat32BitsEqual(t, "v_proj L"+itoa(l), refs[l].v, m.tensor(p(suffixVProj)))
		assertFloat32BitsEqual(t, "gate_proj L"+itoa(l), refs[l].gate, m.tensor(p(suffixGateProj)))
		assertFloat32BitsEqual(t, "up_proj L"+itoa(l), refs[l].up, m.tensor(p(suffixUpProj)))
	}
}

func TestFusedSplitForwardEqualsUnfused(t *testing.T) {
	cfg := phiSplitCfg()
	nH, nKV, hd, H, I := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim, cfg.HiddenSize, cfg.IntermediateSize
	qRows, kRows, vRows := nH*hd, nKV*hd, nKV*hd

	var fused, separate []NamedTensorF32
	embed := NamedTensorF32{Name: "model.embed_tokens.weight", Shape: []int{cfg.VocabSize, H}, Data: rampRows(0.01, cfg.VocabSize, H)}
	fused = append(fused, embed)
	separate = append(separate, embed)
	for l := 0; l < cfg.NumLayers; l++ {
		pre := layerPrefix(l)
		q := rampRows(1.0+float64(l)*0.1, qRows, H)
		k := rampRows(2.0+float64(l)*0.1, kRows, H)
		v := rampRows(3.0+float64(l)*0.1, vRows, H)
		gate := rampRows(4.0+float64(l)*0.1, I, H)
		up := rampRows(5.0+float64(l)*0.1, I, H)
		inLN := NamedTensorF32{Name: pre + "input_layernorm.weight", Shape: []int{H}, Data: rampRows(0.1, 1, H)}
		oProj := NamedTensorF32{Name: pre + "self_attn.o_proj.weight", Shape: []int{H, nH * hd}, Data: rampRows(0.2, H, nH*hd)}
		postLN := NamedTensorF32{Name: pre + "post_attention_layernorm.weight", Shape: []int{H}, Data: rampRows(0.3, 1, H)}
		down := NamedTensorF32{Name: pre + "mlp.down_proj.weight", Shape: []int{H, I}, Data: rampRows(0.4, H, I)}

		fused = append(fused, inLN,
			NamedTensorF32{Name: pre + suffixQKVProj, Shape: []int{qRows + kRows + vRows, H}, Data: concatF32(q, k, v)},
			oProj, postLN,
			NamedTensorF32{Name: pre + suffixGateUpProj, Shape: []int{2 * I, H}, Data: concatF32(gate, up)},
			down)
		separate = append(separate, inLN,
			NamedTensorF32{Name: pre + suffixQProj, Shape: []int{qRows, H}, Data: q},
			NamedTensorF32{Name: pre + suffixKProj, Shape: []int{kRows, H}, Data: k},
			NamedTensorF32{Name: pre + suffixVProj, Shape: []int{vRows, H}, Data: v},
			oProj, postLN,
			NamedTensorF32{Name: pre + suffixGateProj, Shape: []int{I, H}, Data: gate},
			NamedTensorF32{Name: pre + suffixUpProj, Shape: []int{I, H}, Data: up},
			down)
	}
	norm := NamedTensorF32{Name: "model.norm.weight", Shape: []int{H}, Data: rampRows(0.5, 1, H)}
	fused = append(fused, norm)
	separate = append(separate, norm)

	mf, err := NewFromF32Tensors(cfg, fused)
	if err != nil {
		t.Fatalf("fused load: %v", err)
	}
	ms, err := NewFromF32Tensors(cfg, separate)
	if err != nil {
		t.Fatalf("separate load: %v", err)
	}
	prompt := []int{1, 4, 7, 2, 9}
	got := mf.NewSession().Prefill(prompt)
	want := ms.NewSession().Prefill(prompt)
	assertFloat32BitsEqual(t, "fused-vs-separate prefill logits", want, got)
}

func TestFusedSplitRejectsRowMismatch(t *testing.T) {
	cfg := phiSplitCfg()
	H := cfg.HiddenSize
	man := map[string]tensorMeta{
		layerName(0, suffixQKVProj): {Dtype: "f32", Shape: []int{5, H}, Offset: 0, Nbytes: 5 * H * 4},
	}
	err := splitFusedProjections(cfg, man)
	if err == nil {
		t.Fatalf("expected row-mismatch error, got nil")
	}
}

func concatF32(parts ...[]float32) []float32 {
	var out []float32
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}
