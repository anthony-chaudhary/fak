package model

import "testing"

func materializedMLAKVRef(m *Model, hv []float32, pos int) (k, v []float32) {
	cfg := m.Cfg
	mla := m.MLA
	H, hd, nKV := cfg.HiddenSize, cfg.HeadDim, cfg.NumKVHeads
	w := nKV * hd

	cKV := mlaMatRows(mla.DownKV, hv, mla.KVLatentDim, H)
	k = mlaMatRows(mla.UpK, cKV, w, mla.KVLatentDim)
	v = mlaMatRows(mla.UpV, cKV, w, mla.KVLatentDim)

	kR := mlaMatRows(mla.DownR, hv, mla.RopeDim, H)
	cos, sin := ropeRowFromInv(mlaRopeInv(mla.RopeDim, cfg.RopeTheta), pos)
	applyRopeRow(kR, cos, sin)
	for h := 0; h < nKV; h++ {
		copy(k[h*hd:h*hd+mla.RopeDim], kR)
	}
	return k, v
}

func TestLatentMLAKVReconstructMatchesMaterialized(t *testing.T) {
	cfg := Config{
		HiddenSize:        16,
		NumLayers:         1,
		NumHeads:          4,
		NumKVHeads:        2, // GQA: reconstruction fills NumKVHeads*HeadDim, shared across query heads
		HeadDim:           6,
		IntermediateSize:  32,
		VocabSize:         40,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		EOSTokenID:        -1,
	}
	const latent, ropeDim = 6, 2
	m := newSyntheticMLA(cfg, latent, ropeDim)
	c := NewLatentMLAKVCache(m)

	hiddens := [][]float32{
		makeVec(cfg.HiddenSize, 0.11, 1),
		makeVec(cfg.HiddenSize, -0.07, 2),
		makeVec(cfg.HiddenSize, 0.05, 3),
		makeVec(cfg.HiddenSize, -0.03, 4),
	}
	positions := []int{0, 1, 2, 3}

	for j, hv := range hiddens {
		if got := c.AppendHidden(hv, positions[j]); got != j {
			t.Fatalf("AppendHidden returned index %d, want %d", got, j)
		}
	}
	if c.Len() != len(hiddens) {
		t.Fatalf("cache Len()=%d, want %d", c.Len(), len(hiddens))
	}

	if c.ResidentFloatsPerToken() != latent+ropeDim {
		t.Fatalf("ResidentFloatsPerToken()=%d, want %d", c.ResidentFloatsPerToken(), latent+ropeDim)
	}
	if c.ResidentFloatsPerToken() >= c.MaterializedFloatsPerToken() {
		t.Fatalf("resident %d not smaller than materialized %d — fixture not exercising the shrink",
			c.ResidentFloatsPerToken(), c.MaterializedFloatsPerToken())
	}

	for j, hv := range hiddens {
		kGot, vGot := c.ReconstructKV(j)
		kWant, vWant := materializedMLAKVRef(m, hv, positions[j])

		if len(kGot) != len(kWant) || len(vGot) != len(vWant) {
			t.Fatalf("token %d width mismatch: K %d/%d V %d/%d", j, len(kGot), len(kWant), len(vGot), len(vWant))
		}
		dk, ik := maxAbsDiff(kWant, kGot)
		dv, iv := maxAbsDiff(vWant, vGot)
		t.Logf("token %d: reconstructed vs materialized — max|dK|=%.3e@%d max|dV|=%.3e@%d", j, dk, ik, dv, iv)
		if dk != 0 {
			t.Fatalf("token %d reconstructed K != materialized K: max|d|=%.3e at lane %d", j, dk, ik)
		}
		if dv != 0 {
			t.Fatalf("token %d reconstructed V != materialized V: max|d|=%.3e at lane %d", j, dv, iv)
		}
	}

	rows, pos := c.Rows()
	if len(rows) != c.Len() || len(pos) != c.Len() {
		t.Fatalf("Rows() returned %d rows / %d positions, want %d", len(rows), len(pos), c.Len())
	}
	if pos[len(pos)-1] != positions[len(positions)-1] {
		t.Fatalf("Rows() last position = %d, want %d", pos[len(pos)-1], positions[len(positions)-1])
	}
}

func TestLatentMLAKVCompressionRatioAtDeepSeekGeometry(t *testing.T) {
	m := &Model{
		Cfg: Config{NumKVHeads: 128, HeadDim: 128},
		MLA: &MLAConfig{KVLatentDim: 512, RopeDim: 64},
	}
	c := NewLatentMLAKVCache(m)

	if got := c.ResidentFloatsPerToken(); got != 576 {
		t.Errorf("ResidentFloatsPerToken()=%d, want 576 (512 latent + 64 rope)", got)
	}
	if got := c.MaterializedFloatsPerToken(); got != 32768 {
		t.Errorf("MaterializedFloatsPerToken()=%d, want 32768 (2 x 128 x 128)", got)
	}
	ratio := c.CompressionRatio()
	t.Logf("latent-resident MLA KV compression: %.1fx (resident %d f32/tok vs materialized %d f32/tok)",
		ratio, c.ResidentFloatsPerToken(), c.MaterializedFloatsPerToken())
	if ratio < 56 || ratio > 58 {
		t.Errorf("CompressionRatio()=%.2f, want ~57 (in [56,58])", ratio)
	}

	for i := 0; i < 10; i++ {
		c.AppendRow(make([]float32, c.ResidentFloatsPerToken()), i)
	}
	if c.ResidentFloats() != 10*576 || c.MaterializedFloats() != 10*32768 {
		t.Errorf("totals over 10 tokens: resident=%d materialized=%d, want %d/%d",
			c.ResidentFloats(), c.MaterializedFloats(), 10*576, 10*32768)
	}
}
