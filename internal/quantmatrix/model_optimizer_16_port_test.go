package quantmatrix

import "testing"

func TestModelOptimizer16HFQuantSidecarRoundTrip(t *testing.T) {
	cfg := &HFQuantSidecarConfig{
		Producer: HFProducerMeta{Name: "fak-quant", Version: "1.0.0"},
		Quantization: HFEmbeddedQuantizationConfig{
			QuantMethod:      "modelopt",
			QuantAlgo:        "NVFP4",
			KVCacheQuantAlgo: "FP8",
			GroupSize:        16,
			ExcludeModules:   []string{"lm_head"},
		},
		Tensors: map[string]HFTensorScaleLayout{
			"model.layers.0.self_attn.q_proj": {
				QuantAlgo:       "NVFP4",
				ScaleLayout:     HFScaleLayoutBlock1D,
				ScaleDtype:      "fp8_e4m3",
				GroupSize:       16,
				InputScaleName:  "model.layers.0.self_attn.q_proj.input_scale",
				WeightScaleName: "model.layers.0.self_attn.q_proj.weight_scale",
			},
			"lm_head": {
				Ignored: true,
			},
		},
	}

	raw, err := cfg.MarshalJSONIndented()
	if err != nil {
		t.Fatalf("MarshalJSONIndented failed: %v", err)
	}
	parsed, err := ParseHFQuantSidecarConfig(raw)
	if err != nil {
		t.Fatalf("ParseHFQuantSidecarConfig failed: %v", err)
	}
	layout, ok := parsed.LookupTensor("model.layers.0.self_attn.q_proj")
	if !ok || layout.ScaleLayout != HFScaleLayoutBlock1D || layout.GroupSize != 16 {
		t.Fatalf("unexpected tensor layout: ok=%v layout=%+v", ok, layout)
	}
	emb := parsed.EmbeddedConfig()
	if emb.Producer == nil || emb.Producer.Name != "fak-quant" || emb.KVCacheQuantAlgo != "FP8" {
		t.Fatalf("unexpected embedded config: %+v", emb)
	}
	names := parsed.SortedTensorNames()
	if len(names) != 2 || names[0] != "lm_head" {
		t.Fatalf("unexpected sorted tensor names: %v", names)
	}
}

func TestModelOptimizer16HFQuantSidecarValidation(t *testing.T) {
	bad := &HFQuantSidecarConfig{
		Producer: HFProducerMeta{Name: "fak-quant", Version: "1.0.0"},
		Quantization: HFEmbeddedQuantizationConfig{
			QuantMethod: "modelopt",
			QuantAlgo:   "FP8",
		},
		Tensors: map[string]HFTensorScaleLayout{
			"layer.0.weight": {
				QuantAlgo:   "FP8",
				ScaleLayout: HFScaleLayoutBlock2D,
				BlockShape:  []int{0, 128},
			},
		},
	}
	if err := bad.Validate(); err == nil {
		t.Fatal("expected validation error for non-positive block_2d shape")
	}
}
