package model

import (
	"slices"
	"testing"
)

func cpuModelCacheTestConfig() Config {
	return Config{
		HiddenSize: 64, NumLayers: 1, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		IntermediateSize: 128, VocabSize: 64, RMSNormEps: 1e-5, RopeTheta: 10000,
		TieWordEmbeddings: true, EOSTokenID: -1,
	}
}

func assertCPUModelKeyRotation(t *testing.T, s *Session, pos int) {
	t.Helper()
	cfg := s.M.Cfg
	width := cfg.NumKVHeads * cfg.HeadDim
	cos, sin := ropeRow(cfg, pos)
	start := pos * width
	expected := slices.Clone(s.Cache.Kraw[0][start : start+width])
	for h := range cfg.NumKVHeads {
		applyRopeRow(expected[h*cfg.HeadDim:(h+1)*cfg.HeadDim], cos, sin)
	}
	actual := s.Cache.K[0][start : start+width]
	if !slices.Equal(actual, expected) {
		t.Fatalf("position %d: rotated key = %v, want %v", pos, actual, expected)
	}
}

func TestCPUModelPartialRotaryPreservesUnrotatedKey(t *testing.T) {
	cfg := cpuModelCacheTestConfig()
	cfg.PartialRotaryFactor = 0.5
	m := NewSynthetic(cfg)
	m.Quantize()
	t.Run("f32_batch_decode", func(t *testing.T) {
		batch := m.NewBatchSession(2)
		batch.PrefillEach([][]int{{1}, {2}})
		batch.StepBatch([]int{3, 4})
		assertCPUModelKeyRotation(t, batch.Seqs[0], 1)
	})
	t.Run("q8_packed_prefill", func(t *testing.T) {
		batch := m.NewBatchSession(2)
		batch.SetQuant(true)
		batch.PrefillEach([][]int{{1, 3}, {2, 4}})
		assertCPUModelKeyRotation(t, batch.Seqs[0], 1)
	})
	t.Run("q8_batch_decode", func(t *testing.T) {
		batch := m.NewBatchSession(2)
		batch.SetQuant(true)
		batch.Seqs[0].Prefill([]int{1})
		batch.Seqs[1].Prefill([]int{2})
		batch.StepBatch([]int{3, 4})
		assertCPUModelKeyRotation(t, batch.Seqs[0], 1)
	})
	t.Run("q8_token_decode", func(t *testing.T) {
		session := m.NewSession()
		session.Quant = true
		session.Prefill([]int{1})
		session.Step(3)
		assertCPUModelKeyRotation(t, session, 1)
	})
}

func TestCPUModelBatchDecodeUsesYarnAttentionFactor(t *testing.T) {
	cfg := cpuModelCacheTestConfig()
	cfg.RopeScaling = "yarn"
	cfg.RopeFactor = 4
	cfg.RopeOrigContext = 4096
	batch := NewSynthetic(cfg).NewBatchSession(2)
	batch.PrefillEach([][]int{{1}, {2}})
	batch.StepBatch([]int{3, 4})
	assertCPUModelKeyRotation(t, batch.Seqs[0], 1)
}

func TestCPUModelBatchDecodeAppendsPackedKV(t *testing.T) {
	m := NewSynthetic(cpuModelCacheTestConfig())
	prefix := m.NewSessionWithKVPrecision(KVPrecisionQ8_0)
	prefix.Prefill([]int{1, 2})
	batch := m.NewBatchFromPrefix(prefix.Cache, 2)
	ids := []int{3, 4}
	batch.StepBatch(ids)
	if batch.LastStepSharedPanels() == 0 {
		t.Fatal("decode did not use the shared batch path")
	}
	for lane, id := range ids {
		want := m.NewSessionWithKVPrecision(KVPrecisionQ8_0)
		want.Prefill([]int{1, 2})
		want.Step(id)
		got := batch.Seqs[lane].Cache
		if got.kvLen(0) != got.Len() || len(got.K[0]) != 0 || len(got.V[0]) != 0 {
			t.Fatalf("lane %d: inconsistent packed cache at position %d", lane, got.Len())
		}
		gotK, gotV := got.attentionRows(0)
		wantK, wantV := want.Cache.attentionRows(0)
		if !slices.Equal(gotK, wantK) || !slices.Equal(gotV, wantV) {
			t.Fatalf("lane %d: attended K/V differ from independent decode", lane)
		}
	}
}

func TestCPUModelRollbackPreservesTokenLineage(t *testing.T) {
	session := NewSynthetic(cpuModelCacheTestConfig()).NewSession()
	session.Prefill([]int{1, 2, 3})
	session.RollbackSpeculative(2)
	if _, err := session.VerifyTokenLineage([]int{1}); err != nil {
		t.Fatal(err)
	}
	session.Step(4)
	if _, err := session.VerifyTokenLineage([]int{1, 4}); err != nil {
		t.Fatal(err)
	}
}

func TestCPUModelYarnCacheDistinguishesEffectiveParameters(t *testing.T) {
	base := Config{
		HeadDim: 64, RopeTheta: 17439, RopeScaling: "yarn",
		RopeFactor: 2, RopeOrigContext: 2048,
	}
	makeConfig := func(factor float64, orig int, correctionTheta float64) Config {
		cfg := base
		cfg.RopeParameters = RopeParameters{
			"default": {
				Factor: factor, OriginalMaxPositionEmbeddings: orig, RopeTheta: correctionTheta,
			},
		}
		return cfg
	}
	configs := []Config{
		makeConfig(4, 8192, 10000),
		makeConfig(8, 8192, 10000),
		makeConfig(4, 1024, 10000),
		makeConfig(4, 8192, 1000000),
	}
	first := invFreq(configs[0], 0)
	for i, cfg := range configs {
		want := invFreq(cfg, 0)
		if i > 0 && slices.Equal(want, first) {
			t.Fatalf("configuration %d did not change the direct frequency table", i)
		}
		if got := cachedInvFreq(cfg, 0); !slices.Equal(got, want) {
			t.Fatalf("configuration %d reused another model's frequency table", i)
		}
	}
}
