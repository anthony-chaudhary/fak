package model

import "testing"

func TestSharedAttnGeomEnvFallback(t *testing.T) {
	t.Setenv("FAK_MODEL_SHARED_ATTN_GEOM", "1")
	m := &Model{
		Cfg: Config{
			HiddenSize: 64,
			NumHeads:   4,
			NumKVHeads: 3,
			HeadDim:    16,
			RopeTheta:  10000,
			NumLayers:  1,
			VocabSize:  16,
			RMSNormEps: 1e-5,
		},
	}
	_, err := m.ForwardTP([]int{1}, TPConfig{AttnRanks: 1, FFNRanks: 1})
	if err == nil {
		t.Fatal("expected shared attention geometry validation error when FAK_MODEL_SHARED_ATTN_GEOM=1")
	}
}
