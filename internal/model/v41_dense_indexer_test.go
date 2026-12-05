package model

import (
	"math"
	"testing"
)

func TestV41DenseIndexerClassifiesAndBands(t *testing.T) {
	cfg := Config{IndexerTypes: []string{"dense", "full", "shared", "causal"}}
	cases := []struct {
		layer int
		dense bool
		full  bool
		share bool
	}{
		{0, true, false, false},
		{1, false, true, false},
		{2, false, false, true},
		{3, true, false, false}, // "causal" is a dense alias
	}
	for _, c := range cases {
		if got := glmDsaIndexerIsDense(cfg, c.layer); got != c.dense {
			t.Errorf("layer %d dense = %v, want %v", c.layer, got, c.dense)
		}
		if got := glmDsaIndexerIsFull(cfg, c.layer); got != c.full {
			t.Errorf("layer %d full = %v, want %v", c.layer, got, c.full)
		}
		if got := glmDsaIndexerIsShared(cfg, c.layer); got != c.share {
			t.Errorf("layer %d shared = %v, want %v", c.layer, got, c.share)
		}
		wantBand := !c.share
		if got := glmDsaBandStartOK(cfg, c.layer); got != wantBand {
			t.Errorf("layer %d bandStartOK = %v, want %v", c.layer, got, wantBand)
		}
	}
}

func TestV41DenseLayerZeroDecodeBandStarts(t *testing.T) {
	dir, cfg := writeTinyGLMDsaShardedSafetensorsDirN(t, "BF16", 3,
		[]string{"dense", "full", "shared"}, false, false, true, true)
	m, err := LoadSafetensorsQuantDir(dir, cfg)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if !glmDsaIndexerIsDense(m.Cfg, 0) {
		t.Fatalf("fixture layer 0 = %q, want dense", m.Cfg.IndexerTypes[0])
	}
	s := m.NewSession()
	h, err := s.decodeBandGLMDsa(3, nil, 0, 1, 0, true, false)
	if err != nil {
		t.Fatalf("decodeBandGLMDsa on a dense layer-0 band must start, got: %v", err)
	}
	for i, v := range h {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("dense layer-0 band hidden[%d] non-finite: %v", i, v)
		}
	}
}

func TestV41DenseSchedulePrefillReachesFiniteLogits(t *testing.T) {
	dir, cfg := writeTinyGLMDsaShardedSafetensorsDirN(t, "BF16", 4,
		[]string{"dense", "dense", "full", "shared"}, false, false, true, true)
	m, err := LoadSafetensorsQuantDir(dir, cfg)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	s := m.NewSession()
	logits := s.Prefill([]int{3, 1, 4, 1, 5})
	if len(logits) != m.Cfg.VocabSize {
		t.Fatalf("prefill logits len = %d, want vocab %d", len(logits), m.Cfg.VocabSize)
	}
	assertFiniteGLM(t, "dense-schedule prefill logits", logits)

	step := s.Step(9)
	assertFiniteGLM(t, "dense-schedule step logits", step)

	var sum float64
	for _, v := range step {
		sum += float64(v)
	}
	if sum == 0 {
		t.Fatal("step logits are all zero -- the forward did not run")
	}
}

func TestV41DenseIndexSharePublishesNothing(t *testing.T) {
	fullByLayer := map[int][][]int{1: {{0, 1}}}
	got, ok := dsaIndexShare([]string{"dense", "full", "shared"}, fullByLayer)
	if !ok {
		t.Fatal("dsaIndexShare rejected a legal dense->full->shared schedule")
	}
	if got[0] != nil {
		t.Errorf("dense layer 0 decision = %v, want nil (publishes no sparse set)", got[0])
	}
	if len(got[2]) != 1 || len(got[2][0]) != 2 {
		t.Errorf("shared layer 2 decision = %v, want the layer-1 full selection", got[2])
	}
	if _, ok := dsaIndexShare([]string{"dense", "shared"}, nil); ok {
		t.Fatal("dsaIndexShare accepted dense->shared; a dense layer publishes no selection to share")
	}
}

func TestV41DenseClearsBatchedShareSource(t *testing.T) {
	cfg := Config{
		HiddenSize: 32, NumLayers: 3, NumHeads: 4, NumKVHeads: 4, HeadDim: 8,
		IntermediateSize: 64, VocabSize: 41, RMSNormEps: 1e-5, RopeTheta: 10000,
		ModelType: "glm_moe_dsa", Architectures: []string{"GlmMoeDsaForCausalLM"},
		QLoraRank: 32, KVLoraRank: 32, QKNopeHeadDim: 4, QKRopeHeadDim: 4, VHeadDim: 8,
		IndexNHeads: 4, IndexHeadDim: 8, IndexTopK: 2,
		IndexerTypes: []string{"full", "dense", "shared"},
		NumExperts:   4, NumExpertsPerTok: 2, NormTopKProb: true,
		EOSTokenID: -1,
	}
	m := NewSyntheticGLMDsa(cfg)
	seq := 3
	xn := splitFlatRows(deterministicRows(seq, cfg.HiddenSize, 7), seq, cfg.HiddenSize)

	var sharedTopK [][]int
	_ = m.glmDsaAttnSeqShared(0, xn, &sharedTopK)
	if sharedTopK == nil {
		t.Fatal("layer 0 (full) must seed the share source")
	}

	out := m.glmDsaAttnSeqShared(1, xn, &sharedTopK)
	if len(out) != seq {
		t.Fatalf("dense layer output rows = %d, want %d", len(out), seq)
	}
	if sharedTopK != nil {
		t.Fatalf("dense layer left a stale share source: %v", sharedTopK)
	}

	defer func() {
		if r := recover(); r == nil {
			t.Fatal("a shared layer after a dense layer must panic (no share source), got no panic")
		}
	}()
	m.glmDsaAttnSeqShared(2, xn, &sharedTopK)
}

func TestV41DenseUnknownIndexerStillFailsClosed(t *testing.T) {
	cfg := Config{IndexerTypes: []string{"bogus"}}
	if got := glmDsaIndexerKind(cfg, 0); got != "unknown" {
		t.Fatalf("unknown type classified %q, want unknown", got)
	}
	if glmDsaIndexerIsFull(cfg, 0) || glmDsaIndexerIsShared(cfg, 0) || glmDsaIndexerIsDense(cfg, 0) {
		t.Fatal("an unknown indexer type must not satisfy full/shared/dense")
	}
	if _, ok := dsaIndexShare([]string{"bogus"}, nil); ok {
		t.Fatal("dsaIndexShare accepted an unknown indexer type")
	}
}
