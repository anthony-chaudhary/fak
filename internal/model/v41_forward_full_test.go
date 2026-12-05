package model

import (
	"errors"
	"testing"
)

func TestV41FullGeometryForward(t *testing.T) {
	_, cfg := readDeepSeekV41Config(t)

	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		t.Fatalf("v41ForwardGeometry(published) error = %v, want nil", err)
	}
	if !full {
		t.Fatal("published V4.1 config did not select the full forward geometry")
	}
	if got, err := v41ForwardKVLatentRank(cfg); err != nil || got != v41KVLoraRank {
		t.Fatalf("full KV latent rank = (%d,%v), want (%d,nil)", got, err, v41KVLoraRank)
	}

	fullCfg := v41FullGeometryConfig(t)
	rank, err := v41ForwardKVLatentRank(fullCfg)
	if err != nil {
		t.Fatalf("v41ForwardKVLatentRank(full) error = %v", err)
	}
	if rank != v41KVLoraRank {
		t.Fatalf("full KV latent rank = %d, want %d", rank, v41KVLoraRank)
	}
	if err := v41BuildFullModel(fullCfg, v41KVLoraRank).v41ForwardAdmitted(); err != nil {
		t.Fatalf("full model (wkv at %d) admission error = %v, want nil", v41KVLoraRank, err)
	}
	if err := v41BuildFullModel(fullCfg, standInWidth).v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("full model with reduced %d-wide wkv admission error = %v, want ErrV41ForwardStage", standInWidth, err)
	}

	live := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	streams := makeFullStreams(live)
	if allZero32(streams[0][0]) {
		t.Fatal("stream 0 was zero, so the distinctness assertion is vacuous")
	}
	for h := 1; h < 4; h++ {
		if !equalFloat32Slices(streams[0][h], streams[0][0]) {
			t.Fatalf("stream %d did not repeat embedding", h)
		}
		if &streams[0][h][0] == &streams[0][0][0] {
			t.Fatalf("stream %d aliases stream zero", h)
		}
	}

}

func TestV41FullGeometryMissingAxisFailsClosed(t *testing.T) {
	_, cfg := readDeepSeekV41Config(t)

	if full, err := v41ForwardGeometry(cfg); err != nil || !full {
		t.Fatalf("control published geometry = (%v,%v), want (true,nil)", full, err)
	}

	mismatched := cfg
	mismatched.NumLayers = cfg.DeepSeekV41.Attention.NumLayers + 1
	full, err := v41ForwardGeometry(mismatched)
	if full {
		t.Fatal("mismatched envelope was classified full")
	}
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("mismatched-axis geometry error = %v, want ErrV41ForwardStage", err)
	}
	if err := (&Model{Cfg: mismatched, manifest: map[string]tensorMeta{"model.embed_tokens.weight": {Dtype: "F32", Shape: []int{1}}}}).v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("mismatched-axis v41ForwardAdmitted error = %v, want ErrV41ForwardStage", err)
	}

	badEnvelope := cfg
	badEnvelope.HeadDim = 32
	badEnvelope.DeepSeekV41 = &DeepSeekV41Config{Attention: DeepSeekV41AttentionGeometry{
		NumLayers: cfg.NumLayers, HiddenSize: cfg.HiddenSize,
		NumHeads: cfg.NumHeads, NumKVHeads: cfg.NumKVHeads, HeadDim: 32,
	}}
	if full, err := v41ForwardGeometry(badEnvelope); full || !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("non-published self-consistent envelope = (%v,%v), want (false, ErrV41ForwardStage)", full, err)
	}

	drifted := cfg
	drifted.HeadDim = 64
	if full, err := v41ForwardGeometry(drifted); full || !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("lone-axis head_dim drift = (%v,%v), want (false, ErrV41ForwardStage)", full, err)
	}
	if rank, err := v41ForwardKVLatentRank(drifted); err == nil {
		t.Fatalf("lone-axis drift resolved rank %d with nil error; want a typed refusal", rank)
	} else if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("lone-axis drift error = %v, want ErrV41ForwardStage", err)
	}

	fixture := v41TestReducedConfig(t, 1, V41RouterExperts)
	if full, err := v41ForwardGeometry(fixture); full || err != nil {
		t.Fatalf("reduced fixture geometry = (%v,%v), want (false,nil)", full, err)
	}

	rank, rankErr := v41ForwardKVLatentRank(badEnvelope)
	if rankErr == nil || !errors.Is(rankErr, ErrV41ForwardStage) {
		t.Fatalf("v41ForwardKVLatentRank(non-published envelope) = (%d,%v), want (_, ErrV41ForwardStage)", rank, rankErr)
	}
	if rank == v41KVLoraRankReduced(badEnvelope) {
		t.Fatal("v41ForwardKVLatentRank silently degraded to the reduced KV latent width")
	}
}

const standInWidth = 32

func v41FullGeometryConfig(t *testing.T) Config {
	t.Helper()
	_, cfg := readDeepSeekV41Config(t)
	cfg.NumLayers = 1
	cfg.HiddenSize = 64
	cfg.NumHeads = 1
	cfg.NumKVHeads = 1
	cfg.HeadDim = v41KVLoraRank
	cfg.QLoraRank = 32
	cfg.OLoraRank = 16
	cfg.OGroups = 2
	cfg.MoEIntermediateSize = 32
	cfg.VocabSize = 8
	cfg.NumExperts = V41RouterExperts
	cfg.NumExpertsPerTok = V41RouterTopK
	cfg.NSharedExperts = V41RouterSharedCount
	cfg.RoutedScalingFactor = float64(V41RouterRouteScale)
	cfg.DeepSeekV41.Attention = DeepSeekV41AttentionGeometry{}
	return cfg
}

func v41BuildFullModel(cfg Config, kvRank int) *Model {
	H := cfg.HiddenSize
	man := map[string]tensorMeta{
		"model.embed_tokens.weight":                      {Dtype: "F32", Shape: []int{cfg.VocabSize, H}},
		"lm_head.weight":                                 {Dtype: "F32", Shape: []int{cfg.VocabSize, H}},
		"model.norm.weight":                              {Dtype: "F32", Shape: []int{H}},
		layerName(0, "attn_norm.weight"):                 {Dtype: "F32", Shape: []int{H}},
		layerName(0, "ffn_norm.weight"):                  {Dtype: "F32", Shape: []int{H}},
		layerName(0, "mhc.mixes.weight"):                 {Dtype: "F32", Shape: []int{v41MHCMixWidth, 4 * H}},
		layerName(0, "mhc.ffn_mixes.weight"):             {Dtype: "F32", Shape: []int{v41MHCMixWidth, 4 * H}},
		layerName(0, "mhc.ffn_base"):                     {Dtype: "F32", Shape: []int{v41MHCMixWidth}},
		layerName(0, "mhc.ffn_scale"):                    {Dtype: "F32", Shape: []int{3}},
		layerName(0, "mhc.base"):                         {Dtype: "F32", Shape: []int{v41MHCMixWidth}},
		layerName(0, "mhc.scale"):                        {Dtype: "F32", Shape: []int{3}},
		layerName(0, "attn.wq_a.weight"):                 {Dtype: "F32", Shape: []int{cfg.QLoraRank, H}},
		layerName(0, "attn.wq_a_norm.weight"):            {Dtype: "F32", Shape: []int{cfg.QLoraRank}},
		layerName(0, "attn.wq_b.weight"):                 {Dtype: "F32", Shape: []int{cfg.NumHeads * cfg.HeadDim, cfg.QLoraRank}},
		layerName(0, "attn.wkv.weight"):                  {Dtype: "F32", Shape: []int{kvRank, H}},
		layerName(0, "attn.kv_norm.weight"):              {Dtype: "F32", Shape: []int{kvRank}},
		layerName(0, "attn.wo_a.weight"):                 {Dtype: "F32", Shape: []int{cfg.OLoraRank, cfg.NumHeads * cfg.HeadDim}},
		layerName(0, "attn.wo_b.weight"):                 {Dtype: "F32", Shape: []int{H, cfg.OLoraRank * cfg.OGroups}},
		layerName(0, "attn.sink"):                        {Dtype: "F32", Shape: []int{cfg.NumHeads}},
		layerName(0, "ffn.gate.weight"):                  {Dtype: "F32", Shape: []int{cfg.NumExperts, H}},
		layerName(0, "ffn.gate.e_score_correction_bias"): {Dtype: "F32", Shape: []int{cfg.NumExperts}},
		layerName(0, "ffn.shared_experts.w1.weight"):     {Dtype: "F32", Shape: []int{cfg.MoEIntermediateSize, H}},
		layerName(0, "ffn.shared_experts.w3.weight"):     {Dtype: "F32", Shape: []int{cfg.MoEIntermediateSize, H}},
		layerName(0, "ffn.shared_experts.w2.weight"):     {Dtype: "F32", Shape: []int{H, cfg.MoEIntermediateSize}},
	}
	for e := 0; e < cfg.NumExperts; e++ {
		stem := "ffn.experts." + itoa(e)
		man[layerName(0, stem+".w1.weight")] = tensorMeta{Dtype: "F32", Shape: []int{cfg.MoEIntermediateSize, H}}
		man[layerName(0, stem+".w3.weight")] = tensorMeta{Dtype: "F32", Shape: []int{cfg.MoEIntermediateSize, H}}
		man[layerName(0, stem+".w2.weight")] = tensorMeta{Dtype: "F32", Shape: []int{H, cfg.MoEIntermediateSize}}
	}
	return &Model{Cfg: cfg, manifest: man}
}

func makeFullStreams(live []float32) [][][]float32 {
	set := make([][]float32, 4)
	set[0] = v41LatentNormOracleBF16(live)
	for h := 1; h < 4; h++ {
		set[h] = v41LatentNormOracleBF16(live)
	}
	return [][][]float32{set}
}

func allZero32(v []float32) bool {
	for _, x := range v {
		if x != 0 {
			return false
		}
	}
	return true
}

func equalFloat32Slices(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
