package model

import (
	"context"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
)

func cohortQ8CompatibleFamilyModel(t *testing.T, family string) *Model {
	t.Helper()
	var cfg Config
	gemma := false
	switch family {
	case "qwen2", "qwen3":
		cfg = qwenOracleCfg(family)
	case "gemma2":
		cfg = gemma2OracleCfg()
		gemma = true
	case "gemma3":
		cfg = gemma3OracleCfg()
		gemma = true
	default:
		t.Fatalf("unsupported Q8 family fixture %q", family)
	}

	// Q8_0 reductions are blocked in 32s. Preserve each family's architecture
	// axes while widening only the tiny oracle's reduction dimensions.
	cfg.HiddenSize = 32
	cfg.IntermediateSize = 64
	cfg.VocabSize = 53
	if gemma {
		window := gemmaOracleWindow
		if err := cfg.deriveConfigAxes(configJSONHints{SlidingWindow: &window}); err != nil {
			t.Fatalf("derive %s axes: %v", family, err)
		}
	} else if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("derive %s axes: %v", family, err)
	}
	switch family {
	case "qwen2":
		if !cfg.AttentionBias {
			t.Fatal("qwen2 Q8 fixture lost projection-bias axis")
		}
	case "qwen3":
		if !cfg.QKNorm {
			t.Fatal("qwen3 Q8 fixture lost per-head q/k norm axis")
		}
	case "gemma2":
		if cfg.BlockTopology != SandwichNorm || !cfg.NormGain1p || cfg.AttnSoftcap == 0 || cfg.LogitSoftcap == 0 ||
			len(cfg.Window) != cfg.NumLayers || cfg.Window[0] != gemmaOracleWindow || cfg.Window[1] != -1 {
			t.Fatalf("gemma2 Q8 fixture lost architecture axes: topology=%v gain1p=%v caps=%v/%v windows=%v",
				cfg.BlockTopology, cfg.NormGain1p, cfg.AttnSoftcap, cfg.LogitSoftcap, cfg.Window)
		}
	case "gemma3":
		if cfg.BlockTopology != SandwichNorm || !cfg.NormGain1p || !cfg.QKNorm ||
			len(cfg.Window) != cfg.NumLayers || cfg.Window[0] != gemmaOracleWindow || cfg.Window[5] != -1 ||
			len(cfg.RopeThetaPerLayer) != cfg.NumLayers || cfg.RopeThetaPerLayer[0] != cfg.RopeLocalBaseFreq || cfg.RopeThetaPerLayer[5] != cfg.RopeTheta {
			t.Fatalf("gemma3 Q8 fixture lost architecture axes: topology=%v gain1p=%v qknorm=%v windows=%v rope=%v",
				cfg.BlockTopology, cfg.NormGain1p, cfg.QKNorm, cfg.Window, cfg.RopeThetaPerLayer)
		}
	}

	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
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
				ts{p + "self_attn.q_norm.weight", []int{hd}},
				ts{p + "self_attn.k_norm.weight", []int{hd}},
			)
		}
		if cfg.AttentionBias {
			tensors = append(tensors,
				ts{p + "self_attn.q_proj.bias", []int{nH * hd}},
				ts{p + "self_attn.k_proj.bias", []int{nKV * hd}},
				ts{p + "self_attn.v_proj.bias", []int{nKV * hd}},
			)
		}
		tensors = append(tensors, ts{p + "post_attention_layernorm.weight", []int{H}})
		if cfg.BlockTopology == SandwichNorm {
			tensors = append(tensors,
				ts{p + "pre_feedforward_layernorm.weight", []int{H}},
				ts{p + "post_feedforward_layernorm.weight", []int{H}},
			)
		}
		tensors = append(tensors,
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
		)
	}
	tensors = append(tensors, ts{"model.norm.weight", []int{H}})

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		if isCPUOracleNormWeight(name) {
			if cfg.NormGain1p {
				return 0.25 * next()
			}
			return 1 + 0.25*next()
		}
		return synthMatmulFill(name, next)
	})
	for name, meta := range man {
		if len(meta.Shape) == 2 && meta.Shape[1]%qBlk != 0 {
			t.Fatalf("%s Q8 fixture tensor %s reduction=%d, want multiple of %d", family, name, meta.Shape[1], qBlk)
		}
	}

	if !gemma {
		return &Model{Cfg: cfg, manifest: man, raw: raw}
	}
	m, err := newModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("new %s model: %v", family, err)
	}
	return m
}

// fak-test:runtime fast est=500ms
func TestCohortEngineArchitectureMatrixMatchesSerial(t *testing.T) {
	type familyCase struct {
		name      string
		build     func(*testing.T) *Model
		buildQ8   func(*testing.T) *Model
		sharedF32 bool
		sharedQ8  bool
	}
	families := []familyCase{
		{
			name: "llama3",
			build: func(t *testing.T) *Model {
				t.Helper()
				cfg := Config{
					ModelType:             "llama",
					HiddenSize:            32,
					NumLayers:             3,
					NumHeads:              4,
					NumKVHeads:            1,
					HeadDim:               8,
					IntermediateSize:      64,
					VocabSize:             53,
					RMSNormEps:            1e-5,
					RopeTheta:             500000,
					RopeScaling:           "llama3",
					RopeFactor:            8,
					RopeLowFreqFactor:     1,
					RopeHighFreqFactor:    4,
					RopeOrigContext:       8192,
					MaxPositionEmbeddings: 32768,
				}
				if cfg.GroupSize() != 4 || cfg.RopeScaling != "llama3" || cfg.RopeTheta != 500000 {
					t.Fatalf("llama3 fixture axes not live: %+v", cfg)
				}
				return NewSynthetic(cfg)
			},
			sharedF32: true,
			sharedQ8:  true,
		},
		{
			name: "mistral",
			build: func(t *testing.T) *Model {
				t.Helper()
				cfg := Config{
					ModelType:        "mistral",
					HiddenSize:       32,
					NumLayers:        3,
					NumHeads:         4,
					NumKVHeads:       1,
					HeadDim:          8,
					IntermediateSize: 64,
					VocabSize:        53,
					RMSNormEps:       1e-5,
					RopeTheta:        10000,
				}
				window := 3
				if err := cfg.deriveConfigAxes(configJSONHints{SlidingWindow: &window}); err != nil {
					t.Fatalf("derive mistral axes: %v", err)
				}
				if cfg.GroupSize() != 4 || !reflect.DeepEqual(cfg.Window, []int{3, 3, 3}) {
					t.Fatalf("mistral fixture axes not live: group=%d windows=%v", cfg.GroupSize(), cfg.Window)
				}
				return NewSynthetic(cfg)
			},
			sharedF32: true,
			sharedQ8:  false,
		},
		{
			name: "qwen2",
			build: func(t *testing.T) *Model {
				t.Helper()
				m := newQwenOracleModel("qwen2")
				if err := m.Cfg.deriveConfigAxes(configJSONHints{}); err != nil {
					t.Fatalf("derive qwen2 axes: %v", err)
				}
				return m
			},
			buildQ8:   func(t *testing.T) *Model { return cohortQ8CompatibleFamilyModel(t, "qwen2") },
			sharedF32: true,
			sharedQ8:  true,
		},
		{
			name: "qwen3",
			build: func(t *testing.T) *Model {
				t.Helper()
				m := newQwenOracleModel("qwen3")
				if err := m.Cfg.deriveConfigAxes(configJSONHints{}); err != nil {
					t.Fatalf("derive qwen3 axes: %v", err)
				}
				return m
			},
			buildQ8:   func(t *testing.T) *Model { return cohortQ8CompatibleFamilyModel(t, "qwen3") },
			sharedF32: true,
			sharedQ8:  true,
		},
		{
			name:      "gemma2",
			build:     func(t *testing.T) *Model { return newGemmaOracleModel(t, false) },
			buildQ8:   func(t *testing.T) *Model { return cohortQ8CompatibleFamilyModel(t, "gemma2") },
			sharedF32: false,
			sharedQ8:  false,
		},
		{
			name:      "gemma3",
			build:     func(t *testing.T) *Model { return newGemmaOracleModel(t, true) },
			buildQ8:   func(t *testing.T) *Model { return cohortQ8CompatibleFamilyModel(t, "gemma3") },
			sharedF32: false,
			sharedQ8:  false,
		},
	}
	precisions := []struct {
		name  string
		quant bool
	}{
		{name: "f32"},
		{name: "q8", quant: true},
	}

	for _, family := range families {
		for _, precision := range precisions {
			t.Run(family.name+"/"+precision.name, func(t *testing.T) {
				var m *Model
				if precision.quant && family.buildQ8 != nil {
					m = family.buildQ8(t)
				} else {
					m = family.build(t)
				}
				wantShared := family.sharedF32
				if precision.quant {
					wantShared = family.sharedQ8
				}
				if got := BatchDecodeFastPathOK(m.Cfg, precision.quant); got != wantShared {
					t.Fatalf("shared decode eligibility = %v, want %v", got, wantShared)
				}
				if precision.quant {
					m.Quantize()
				}

				prompts := [][]int{
					cohortPrompt(m.Cfg.VocabSize, 5, 17),
					cohortPrompt(m.Cfg.VocabSize, 7, 29),
				}
				want := make([][]int, len(prompts))
				for i := range prompts {
					want[i] = serialGreedyTokens(m, prompts[i], 4, precision.quant)
				}

				ce := NewCohortEngine(m, CohortEngineConfig{
					Admission: cohortbatch.AdmissionConfig{
						Gap:      15 * time.Millisecond,
						MaxWait:  50 * time.Millisecond,
						MaxWidth: len(prompts),
					},
					Quant: precision.quant,
				})
				defer ce.Close()

				got := make([][]int, len(prompts))
				errs := make([]error, len(prompts))
				ready := make(chan struct{})
				var wg sync.WaitGroup
				for i := range prompts {
					wg.Add(1)
					go func(i int) {
						defer wg.Done()
						<-ready
						_, errs[i] = ce.Generate(context.Background(), CohortRequest{
							Prompt:    prompts[i],
							MaxTokens: 4,
						}, func(tok int) bool {
							got[i] = append(got[i], tok)
							return true
						})
					}(i)
				}
				close(ready)
				wg.Wait()

				for i := range prompts {
					if errs[i] != nil {
						t.Fatalf("lane %d: %v", i, errs[i])
					}
					if !reflect.DeepEqual(got[i], want[i]) {
						t.Fatalf("lane %d tokens = %v, want serial %v", i, got[i], want[i])
					}
				}
				if st := ce.Stats(); st.PeakWidth != int32(len(prompts)) || st.BatchGroups < 1 {
					t.Fatalf("cohort admission stats = %+v, want peak width %d", st, len(prompts))
				}
			})
		}
	}
}
