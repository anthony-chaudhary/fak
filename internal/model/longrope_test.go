package model

import (
	"math"
	"testing"
)

func longropeCfg() Config {
	return Config{
		HiddenSize:            16,
		NumLayers:             2,
		NumHeads:              4,
		NumKVHeads:            2,
		HeadDim:               8,
		IntermediateSize:      24,
		VocabSize:             11,
		RMSNormEps:            1e-5,
		RopeTheta:             10000,
		EOSTokenID:            -1,
		MaxPositionEmbeddings: 131072,
		LongRope: &RopeScaling{
			Type:                          "longrope",
			OriginalMaxPositionEmbeddings: 4096,
			ShortFactor:                   []float64{1.0, 1.1, 1.2, 1.3},
			LongFactor:                    []float64{1.5, 2.0, 3.0, 4.0},
		},
	}
}

func TestLongropeInvFreqAppliesFactorPerDim(t *testing.T) {
	cfg := longropeCfg()
	half := cfg.HeadDim / 2
	long := cfg.LongRope.LongFactor

	got := invFreq(cfg, 0)
	if len(got) != half {
		t.Fatalf("inv_freq len = %d, want %d", len(got), half)
	}
	for j := 0; j < half; j++ {
		base := 1.0 / math.Pow(cfg.RopeTheta, float64(2*j)/float64(cfg.HeadDim))
		want := base / long[j]
		if got[j] != want {
			t.Errorf("inv_freq[%d] = %v, want base(%v)/factor(%v) = %v", j, got[j], base, long[j], want)
		}
	}
}

func TestLongropeSelectsLongVsShort(t *testing.T) {
	long := longropeCfg()
	if got := ropeLongFactor(long); !float64sEqual(got, long.LongRope.LongFactor) {
		t.Errorf("expected long factor for max>orig, got %v", got)
	}

	short := longropeCfg()
	short.MaxPositionEmbeddings = short.LongRope.OriginalMaxPositionEmbeddings // not extended
	if got := ropeLongFactor(short); !float64sEqual(got, short.LongRope.ShortFactor) {
		t.Errorf("expected short factor for max<=orig, got %v", got)
	}
}

func TestLongropeFactorPinnedGuard(t *testing.T) {
	if !longropeFactorPinned(longropeCfg()) {
		t.Fatalf("well-formed longrope config should be pinned")
	}
	bad := longropeCfg()
	bad.LongRope.LongFactor = []float64{1.0, 2.0} // wrong length (half=4)
	if longropeFactorPinned(bad) {
		t.Fatalf("malformed factor length should NOT pass the pinned guard")
	}
}

func TestLongropeAttnScaleTemperature(t *testing.T) {
	cfg := longropeCfg()
	orig := float64(cfg.LongRope.OriginalMaxPositionEmbeddings)
	maxp := float64(cfg.MaxPositionEmbeddings)
	rotaryScale := math.Sqrt(1.0 + math.Log(maxp/orig)/math.Log(orig))
	wantMul := rotaryScale * rotaryScale
	if got := longropeAttnScaleMul(cfg); got != wantMul {
		t.Errorf("attn-scale mul = %v, want %v", got, wantMul)
	}
	wantScale := float32((1.0 / math.Sqrt(float64(cfg.HeadDim))) * wantMul)
	if got := cfg.attnScale(); got != wantScale {
		t.Errorf("attnScale = %v, want %v", got, wantScale)
	}
	if wantMul <= 1.0 {
		t.Fatalf("longrope temperature should warm the score (>1), got %v", wantMul)
	}
}

func TestLongropeLlamaNoOp(t *testing.T) {
	cfg := Config{HeadDim: 8, RopeTheta: 10000} // no RopeScaling
	if ropeLongFactor(cfg) != nil {
		t.Fatalf("non-longrope config must have nil factor")
	}
	if longropeAttnScaleMul(cfg) != 1.0 {
		t.Fatalf("non-longrope attn-scale mul must be identity 1.0")
	}
	half := cfg.HeadDim / 2
	got := invFreq(cfg, 0)
	for j := 0; j < half; j++ {
		want := 1.0 / math.Pow(cfg.RopeTheta, float64(2*j)/float64(cfg.HeadDim))
		if got[j] != want {
			t.Errorf("Llama inv_freq[%d] = %v, want plain %v", j, got[j], want)
		}
	}
	wantScale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	if got := cfg.attnScale(); got != wantScale {
		t.Errorf("Llama attnScale = %v, want base %v", got, wantScale)
	}
}

func TestLongropeEvictRepositionBitExact(t *testing.T) {
	cfg := longropeCfg()
	m := NewSynthetic(cfg)

	prefix := []int{1, 4, 7}
	poison := []int{2, 9}
	tail := []int{3, 6, 8, 5}
	all := append(append(append([]int{}, prefix...), poison...), tail...)

	s := m.NewSession()
	s.Prefill(all)
	if s.Cache.Len() != len(all) {
		t.Fatalf("pre-evict len %d != %d", s.Cache.Len(), len(all))
	}
	removed := s.Cache.Evict(len(prefix), len(poison))
	if removed != len(poison) || s.Cache.Len() != len(prefix)+len(tail) {
		t.Fatalf("evict removed %d, len %d", removed, s.Cache.Len())
	}

	w, hd, nKV := s.Cache.kvStride(), cfg.HeadDim, cfg.NumKVHeads
	for i := 0; i < s.Cache.Len(); i++ {
		for l := 0; l < cfg.NumLayers; l++ {
			c, sn := ropeRowForLayer(cfg, l, i) // the SAME pinned longrope inv_freq as prefill
			for h := 0; h < nKV; h++ {
				want := append([]float32(nil), s.Cache.Kraw[l][i*w+h*hd:i*w+(h+1)*hd]...)
				applyRopeRow(want, c, sn)
				got := s.Cache.K[l][i*w+h*hd : i*w+(h+1)*hd]
				assertFloat32BitsEqual(t, "longrope reposition L"+itoa(l)+" h"+itoa(h)+" pos"+itoa(i), want, got)
			}
		}
	}
}

func TestLongropeEvictEqualsNeverSaw(t *testing.T) {
	cfg := longropeCfg()
	m := NewSynthetic(cfg)
	prefix := []int{1, 4, 7}
	poison := []int{2, 9}
	query := []int{3, 6}

	a := m.NewSession()
	a.Prefill(prefix)
	a.Prefill(poison)
	a.Cache.Evict(len(prefix), len(poison))
	gotLogits := a.Prefill(query)

	b := m.NewSession()
	b.Prefill(prefix)
	wantLogits := b.Prefill(query)

	assertFloat32BitsEqual(t, "longrope evict==never logits", wantLogits, gotLogits)
}

func float64sEqual(a, b []float64) bool {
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
