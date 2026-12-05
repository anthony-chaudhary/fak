package model

import (
	"testing"
)

type familyConformanceRow struct {
	name        string
	cfg         Config
	supported   bool // true = assert forward runs; false = skip pending real oracle
	expectPanic bool // true = assert forward panics (the fence is real)
}

var familyConformanceTable = []familyConformanceRow{
	{
		name: "llama",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "llama",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
		},
		supported: true,
	},
	{
		name: "gptneox",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "gpt_neox",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
		},
		supported: true,
	},
	{
		name: "falcon",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "falcon",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
		},
		supported: true,
	},
	{
		name: "mpt",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "mpt",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
		},
		supported: true,
	},
	{
		name: "stablelm",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "stablelm",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
		},
		supported: true,
	},
	{
		name: "olmo2",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "olmo2",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
			QKNorm:            true, // OLMo2 always carries qk-norms
		},
		supported: true,
	},
	{
		name: "cohere",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "cohere",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
		},
		supported: true,
	},
	{
		name: "gemma",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "gemma2",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: false,
		},
		supported: true,
	},
	{
		name: "mixtral",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "mixtral",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
			NumExperts:        4, // Mixtral is MoE
			NumExpertsPerTok:  2, // Top-2 routing
		},
		supported: true,
	},
	{
		name: "gptoss",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "gpt_oss",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
			NumExperts:        4,
			NumExpertsPerTok:  2,
		},
		supported: false, // #24: MXFP4 not exposed; needs real checkpoint
	},
	{
		name: "deepseek",
		cfg: Config{
			HiddenSize:        8,
			NumLayers:         1,
			NumHeads:          2,
			NumKVHeads:        2,
			HeadDim:           4,
			IntermediateSize:  16,
			VocabSize:         64,
			ModelType:         "deepseek_v3",
			RMSNormEps:        1e-5,
			RopeTheta:         10000,
			TieWordEmbeddings: true,
		},
		supported: false, // #25: MLA tensor names gated; needs real checkpoint
	},
}

func TestWeightFreeFamilyConformance(t *testing.T) {
	for _, row := range familyConformanceTable {
		t.Run(row.name, func(t *testing.T) {
			if !row.supported {
				t.Skipf("family %q not yet weight-free-supported; needs real checkpoint oracle (#%s: %s)",
					row.name, "474", "per-family oracle matrix")
			}

			m := NewSynthetic(row.cfg)

			if err := m.Cfg.deriveConfigAxes(configJSONHints{}); err != nil {
				t.Fatalf("deriveConfigAxes: %v", err)
			}

			prompt := []int{3, 5, 11, 2}
			s := m.NewSession()
			logits := s.Prefill(prompt)

			wantLogitSize := m.Cfg.VocabSize
			if len(logits) != wantLogitSize {
				t.Fatalf("prefill logits len = %d, want %d", len(logits), wantLogitSize)
			}

			nextToken := 11
			logits = s.Step(nextToken)

			if len(logits) != wantLogitSize {
				t.Fatalf("decode logits len = %d, want %d", len(logits), wantLogitSize)
			}
		})
	}
}
