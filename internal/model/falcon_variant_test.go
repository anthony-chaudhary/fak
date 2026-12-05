package model

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"
)

const falconFenceHeadDim = 4

func falconFenceFill(name string, next func() float32) float32 {
	switch {
	case strings.HasSuffix(name, "ln_attn.weight"), strings.HasSuffix(name, "ln_mlp.weight"),
		strings.HasSuffix(name, "layernorm.weight"), name == "transformer.ln_f.weight":
		return 1 + 0.25*next()
	case strings.HasSuffix(name, "ln_attn.bias"), strings.HasSuffix(name, "ln_mlp.bias"),
		strings.HasSuffix(name, "layernorm.bias"), name == "transformer.ln_f.bias":
		return 0.25 + 0.1*next()
	case strings.HasSuffix(name, "query_key_value.weight"):
		return 0.5 + next() // wide and offset: distinct rows separate cleanly
	default:
		return next() * 0.2
	}
}

func falconFenceFixture(t *testing.T, nH, nKV int, dualNorm bool) (Config, map[string]tensorMeta, []byte) {
	t.Helper()
	hd := falconFenceHeadDim
	cfg := Config{
		HiddenSize:        nH * hd,
		NumLayers:         2,
		NumHeads:          nH,
		NumKVHeads:        nKV,
		HeadDim:           hd,
		IntermediateSize:  40,
		VocabSize:         53,
		ModelType:         "falcon",
		Architectures:     []string{"FalconForCausalLM"},
		HiddenAct:         "gelu",
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
	}
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	qkvRows := (nH + 2*nKV) * hd

	type ts = synthTensor
	tensors := []ts{{"transformer.word_embeddings.weight", []int{V, H}}}
	for l := 0; l < cfg.NumLayers; l++ {
		p := "transformer.h." + itoa(l) + "."
		if dualNorm {
			tensors = append(tensors,
				ts{p + "ln_attn.weight", []int{H}}, ts{p + "ln_attn.bias", []int{H}},
				ts{p + "ln_mlp.weight", []int{H}}, ts{p + "ln_mlp.bias", []int{H}})
		} else {
			tensors = append(tensors,
				ts{p + "input_layernorm.weight", []int{H}}, ts{p + "input_layernorm.bias", []int{H}})
		}
		tensors = append(tensors,
			ts{p + "self_attention.query_key_value.weight", []int{qkvRows, H}},
			ts{p + "self_attention.dense.weight", []int{H, nH * hd}},
			ts{p + "mlp.dense_h_to_4h.weight", []int{I, H}},
			ts{p + "mlp.dense_4h_to_h.weight", []int{H, I}},
		)
	}
	tensors = append(tensors,
		ts{"transformer.ln_f.weight", []int{H}},
		ts{"transformer.ln_f.bias", []int{H}},
	)
	man, raw := synthBuildRaw(tensors, falconFenceFill)
	return cfg, man, raw
}

func falconFenceRawRow(raw []byte, meta tensorMeta, r, in int) []float32 {
	out := make([]float32, in)
	for c := 0; c < in; c++ {
		out[c] = math.Float32frombits(binary.LittleEndian.Uint32(raw[meta.Offset+(r*in+c)*4:]))
	}
	return out
}

func assertFalconSplitIsSilentlyWrong(t *testing.T, cfg Config, man map[string]tensorMeta, raw []byte, head int, hfRowFor func(head, dim int) int) {
	t.Helper()
	fused := man["transformer.h.0.self_attention.query_key_value.weight"]
	if err := materializeFalconTensors(cfg, man, &raw); err != nil {
		t.Fatalf("materializeFalconTensors: %v", err)
	}
	if err := splitFusedProjections(cfg, man); err != nil {
		t.Fatalf("splitFusedProjections rejected the fixture (%v) — the row-count guard already"+
			" catches this variant, so the fence would be redundant; re-derive the fixture", err)
	}
	q, ok := man["model.layers.0.self_attn.q_proj.weight"]
	if !ok {
		t.Fatal("split produced no model.layers.0.self_attn.q_proj.weight")
	}
	nH, hd, H := cfg.NumHeads, cfg.HeadDim, cfg.HiddenSize
	if want := nH * hd; q.Shape[0] != want {
		t.Fatalf("split q_proj rows = %d, want %d (contiguous cut)", q.Shape[0], want)
	}
	const dim = 0
	gotRow, wantRow := head*hd+dim, hfRowFor(head, dim)
	if gotRow == wantRow {
		t.Fatalf("fixture is degenerate: contiguous row %d == HF row %d, so the layouts do not differ", gotRow, wantRow)
	}
	got := falconFenceRawRow(raw, q, gotRow, H)
	hf := falconFenceRawRow(raw, fused, wantRow, H)
	if got[0] == hf[0] {
		t.Fatalf("fixture is degenerate: fused rows %d and %d hold the same value %v", gotRow, wantRow, got[0])
	}
	t.Logf("silent mis-cut confirmed: split q head=%d dim=%d took fused row %d (%.6f), HF takes row %d (%.6f);"+
		" splitFusedProjections returned nil", head, dim, gotRow, got[0], wantRow, hf[0])
}

func assertRefusedFalconVariant(t *testing.T, cfg Config, man map[string]tensorMeta, raw []byte, want FalconVariant) {
	t.Helper()
	m, err := newModel(cfg, man, raw)
	if err == nil {
		t.Fatalf("newModel ACCEPTED an unimplemented Falcon %s checkpoint (model=%p) — it would load clean"+
			" and decode wrong; want a typed *UnsupportedFalconVariantError", want, m)
	}
	var ufe *UnsupportedFalconVariantError
	if !errors.As(err, &ufe) {
		t.Fatalf("newModel error = %v (%T), want *UnsupportedFalconVariantError", err, err)
	}
	if ufe.Variant != want {
		t.Fatalf("refusal Variant = %q, want %q", ufe.Variant, want)
	}
	msg := ufe.Error()
	for _, need := range []string{string(want), "multi_query", "Falcon-7B", "INTERLEAVED"} {
		if !strings.Contains(msg, need) {
			t.Errorf("refusal message does not mention %q; got: %s", need, msg)
		}
	}
	if ufe.Witness == "" {
		t.Error("refusal carries no structural witness tensor")
	}
	t.Logf("refusal: %s", msg)
}

func TestFalconRWVariantRefusedAtLoad(t *testing.T) {
	const nH = 6
	hfRow := func(head, dim int) int { return head*3*falconFenceHeadDim + dim }

	cfg, man, raw := falconFenceFixture(t, nH, nH, false)
	if cfg.NumKVHeads != cfg.NumHeads {
		t.Fatalf("RW fixture NumKVHeads = %d, want %d (plain MHA)", cfg.NumKVHeads, cfg.NumHeads)
	}
	assertFalconSplitIsSilentlyWrong(t, cfg, man, raw, 1, hfRow)

	cfg2, man2, raw2 := falconFenceFixture(t, nH, nH, false)
	assertRefusedFalconVariant(t, cfg2, man2, raw2, FalconRW)
}

func TestFalconNewDecoderArchVariantRefusedAtLoad(t *testing.T) {
	const nH, nKV = 6, 2
	g := nH / nKV
	hfRow := func(head, dim int) int {
		return (head/g)*(g+2)*falconFenceHeadDim + (head%g)*falconFenceHeadDim + dim
	}

	cfg, man, raw := falconFenceFixture(t, nH, nKV, true)
	if _, ok := man["transformer.h.0.input_layernorm.weight"]; ok {
		t.Fatal("new_decoder_architecture fixture must NOT carry input_layernorm")
	}
	assertFalconSplitIsSilentlyWrong(t, cfg, man, raw, g, hfRow)

	cfg2, man2, raw2 := falconFenceFixture(t, nH, nKV, true)
	assertRefusedFalconVariant(t, cfg2, man2, raw2, FalconNewDecoderArch)
}

func TestFalconMultiQueryVariantStillLoads(t *testing.T) {
	cfg, man, raw := falconFenceFixture(t, 6, 1, false)
	if err := refuseUnsupportedFalconVariant(cfg, man); err != nil {
		t.Fatalf("fence fired on the SUPPORTED multi_query variant: %v", err)
	}
	m, err := newModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("newModel(falcon multi_query): %v", err)
	}
	for _, name := range []string{
		"model.layers.0.self_attn.q_proj.weight",
		"model.layers.0.self_attn.k_proj.weight",
		"model.layers.0.self_attn.v_proj.weight",
		"model.layers.0.input_layernorm.weight",
	} {
		if _, ok := m.manifest[name]; !ok {
			t.Errorf("multi_query load is missing %q", name)
		}
	}
	if got := m.manifest["model.layers.0.self_attn.k_proj.weight"].Shape[0]; got != cfg.HeadDim {
		t.Errorf("multi_query k_proj rows = %d, want %d (one shared kv head)", got, cfg.HeadDim)
	}
}

func TestFalconFenceIgnoresNonFalcon(t *testing.T) {
	cfg := Config{NumLayers: 2, NumHeads: 8, NumKVHeads: 8, HeadDim: 4, ModelType: "llama"}
	man := map[string]tensorMeta{
		"model.layers.0.self_attn.q_proj.weight": {Dtype: "F32", Shape: []int{32, 32}, Nbytes: 32 * 32 * 4},
		"model.embed_tokens.weight":              {Dtype: "F32", Shape: []int{16, 32}, Nbytes: 16 * 32 * 4},
	}
	if err := refuseUnsupportedFalconVariant(cfg, man); err != nil {
		t.Fatalf("fence fired on a non-Falcon MHA manifest: %v", err)
	}
	cfg1, man1, raw1 := falconFenceFixture(t, 1, 1, false)
	_ = raw1
	if err := refuseUnsupportedFalconVariant(cfg1, man1); err != nil {
		t.Fatalf("fence fired on a single-head Falcon (no layout divergence exists): %v", err)
	}
}

func TestFalconRWConfigDerivesMHAAndAlibi(t *testing.T) {
	const rwConfigJSON = `{
		"model_type": "falcon",
		"architectures": ["FalconForCausalLM"],
		"hidden_size": 2048,
		"num_hidden_layers": 24,
		"num_attention_heads": 32,
		"multi_query": false,
		"new_decoder_architecture": false,
		"parallel_attn": false,
		"alibi": true,
		"bias": true,
		"layer_norm_epsilon": 1e-5,
		"vocab_size": 50304
	}`
	var cfg Config
	if err := json.Unmarshal([]byte(rwConfigJSON), &cfg); err != nil {
		t.Fatalf("Unmarshal falcon-rw config: %v", err)
	}
	if cfg.NumHeads != 32 {
		t.Fatalf("NumHeads = %d, want 32", cfg.NumHeads)
	}
	if cfg.NumKVHeads != cfg.NumHeads {
		t.Errorf("NumKVHeads = %d, want %d: multi_query=false must fall through to plain MHA,"+
			" which is the tell the variant fence reads", cfg.NumKVHeads, cfg.NumHeads)
	}
	if !cfg.Alibi {
		t.Error("Config.Alibi = false for a config.json carrying \"alibi\": true —" +
			" Falcon-RW would silently run RoPE where HF runs ALiBi")
	}
	if cfg.BlockTopology == ParallelResidual {
		t.Error("BlockTopology = ParallelResidual for parallel_attn=false (Falcon-RW is the serial block)")
	}
}
