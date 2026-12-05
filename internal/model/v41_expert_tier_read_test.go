package model

import (
	"bytes"
	"math"
	"testing"
)

const v41TierWidth = qkK

func v41TierOnlyModel(t *testing.T, quant ExpertCheckpointQuant) *Model {
	t.Helper()
	cfg := v41TestReducedConfig(t, 1, V41RouterExperts)
	cfg.NumExpertsPerTok = V41RouterTopK
	cfg.NSharedExperts = 1
	cfg.RoutedScalingFactor = 1.5
	cfg.HiddenSize = v41TierWidth
	cfg.MoEIntermediateSize = v41TierWidth
	cfg.RopeScaling = ""
	cfg.LongRope = nil
	cfg.RopeFactor = 0
	cfg.RopeOrigContext = 0
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}

	H := cfg.HiddenSize
	I := cfg.MoEIntermediateSize
	hd := cfg.HeadDim
	nH := cfg.NumHeads
	qHeadDim := nH * hd
	oDim := cfg.OLoraRank * cfg.OGroups

	type ts = synthTensor
	tensors := []ts{
		{"model.embed_tokens.weight", []int{cfg.VocabSize, H}},
		{"lm_head.weight", []int{cfg.VocabSize, H}},
		{"model.norm.weight", []int{H}},
	}
	for l := 0; l < cfg.NumLayers; l++ {
		tensors = append(tensors,
			ts{layerName(l, "attn_norm.weight"), []int{H}},
			ts{layerName(l, "ffn_norm.weight"), []int{H}},
			ts{layerName(l, "mhc.mixes.weight"), []int{v41MHCMixWidth, H}},
			ts{layerName(l, "mhc.base"), []int{v41MHCMixWidth}},
			ts{layerName(l, "mhc.scale"), []int{3}},
			ts{layerName(l, "attn.wq_a.weight"), []int{cfg.QLoraRank, H}},
			ts{layerName(l, "attn.wq_b.weight"), []int{qHeadDim, cfg.QLoraRank}},
			ts{layerName(l, "attn.wkv.weight"), []int{v41KVLoraRankReduced(cfg), H}},
			ts{layerName(l, "attn.wo_a.weight"), []int{cfg.OLoraRank, qHeadDim}},
			ts{layerName(l, "attn.wo_b.weight"), []int{H, oDim}},
			ts{layerName(l, "attn.sink"), []int{nH}},
			ts{layerName(l, "ffn.gate.weight"), []int{cfg.NumExperts, H}},
			ts{layerName(l, "ffn.gate.e_score_correction_bias"), []int{cfg.NumExperts}},
			ts{layerName(l, "ffn.shared_experts.w1.weight"), []int{I, H}},
			ts{layerName(l, "ffn.shared_experts.w3.weight"), []int{I, H}},
			ts{layerName(l, "ffn.shared_experts.w2.weight"), []int{H, I}},
		)
	}

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		switch {
		case name == "model.norm.weight" || hasSuffix(name, "attn_norm.weight") || hasSuffix(name, "ffn_norm.weight"):
			return 1.0
		case hasSuffix(name, "mhc.scale"):
			return 1.0
		case hasSuffix(name, "mhc.base"):
			return 0.0
		case hasSuffix(name, "attn.sink"):
			return 0.25 * next()
		default:
			return synthMatmulFill(name, next)
		}
	})
	m := &Model{Cfg: cfg, manifest: man, raw: raw}

	blockWeights, blockBytes, ok := quant.blockGeometry()
	if !ok {
		t.Fatalf("fixture quant %s reports no block geometry", quant)
	}
	projs := []struct {
		proj string
		rows int
		cols int
	}{
		{"gate_proj", I, H},
		{"up_proj", I, H},
		{"down_proj", H, I},
	}
	tier := NewExpertCheckpointTier(0)
	for _, p := range projs {
		if p.cols%blockWeights != 0 {
			t.Fatalf("fixture projection %s cols %d is not a multiple of %d", p.proj, p.cols, blockWeights)
		}
		perExpert := p.rows * (p.cols / blockWeights) * blockBytes
		blob := make([]byte, perExpert*V41RouterExperts)
		for e := 0; e < V41RouterExperts; e++ {
			expertBytes := buildRawQ4K(t, p.rows, p.cols, 7000+e)
			if len(expertBytes) != perExpert {
				t.Fatalf("%s expert stride = %d bytes, want %d", p.proj, len(expertBytes), perExpert)
			}
			copy(blob[e*perExpert:], expertBytes)
		}
		if err := tier.AddShard(bytes.NewReader(blob), int64(len(blob)), []FusedExpertTensor{{
			Name: "blk.0.ffn_" + p.proj + "_exps.weight", Layer: 0, Proj: p.proj,
			Arch: "deepseek41", Quant: quant, Offset: 0,
			Experts: V41RouterExperts, Rows: p.rows, Cols: p.cols,
		}}); err != nil {
			t.Fatalf("AddShard over the %s slab: %v", p.proj, err)
		}
	}
	m.expertCheckpoint = tier
	return m
}

func TestV41ExpertTierRead(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)

	for e := 0; e < V41RouterExperts; e++ {
		for _, leaf := range []string{"w1", "w3", "w2"} {
			name := layerName(0, "ffn.experts."+itoa(e)+"."+leaf+".weight")
			if _, ok := m.residentF32Mat(name); ok {
				t.Fatalf("fixture still resolves %s from a resident store; the tier read is not exercised", name)
			}
			if !m.expertCheckpoint.Has(name) {
				t.Fatalf("fixture tier does not index %s; the read cannot resolve", name)
			}
		}
	}

	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("tier-only admission error = %v, want nil", err)
	}

	act, err := m.forwardV41([]int{1, 3}, nil)
	if err != nil {
		t.Fatalf("tier-only routed-expert forward error = %v, want nil", err)
	}
	if len(act.Logits) != 2 {
		t.Fatalf("forward produced %d logit rows, want 2", len(act.Logits))
	}
	for r, row := range act.Logits {
		for i, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("logits[%d][%d] = %v, want finite", r, i, v)
			}
		}
	}
}

func TestV41ExpertTierReadFailsClosed(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	m.expertCheckpoint = nil

	if err := m.v41ForwardAdmitted(); err == nil {
		t.Fatal("admission admitted a tier-only model after the tier was detached; want a named refusal")
	}
}
