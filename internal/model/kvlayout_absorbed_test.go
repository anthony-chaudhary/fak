package model

import "testing"

func TestMLAAbsorbedMatchesNaive(t *testing.T) {
	cfg := Config{
		HiddenSize:        24,
		NumLayers:         1,
		NumHeads:          4,
		NumKVHeads:        2, // GQA: grp = 2, so multiple query heads share a kv head
		HeadDim:           8,
		IntermediateSize:  48,
		VocabSize:         50,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		EOSTokenID:        -1,
	}
	const latent, ropeDim = 6, 4
	m := newSyntheticMLA(cfg, latent, ropeDim)

	hiddens := [][]float32{
		makeVec(cfg.HiddenSize, 0.13, 1),
		makeVec(cfg.HiddenSize, -0.09, 2),
		makeVec(cfg.HiddenSize, 0.04, 3),
		makeVec(cfg.HiddenSize, -0.02, 4),
	}
	positions := []int{0, 1, 2, 3}

	rows := make([][]float32, len(hiddens))
	for j, hv := range hiddens {
		rows[j] = m.mlaProject(hv, positions[j])
	}
	q := buildMLAQuery(m, hiddens[len(hiddens)-1], positions[len(positions)-1])

	naive := attendOne(m, mlaKVLayout{}, 0, q, rows, positions)
	absorbed := attendOneAbsorbed(m, 0, q, rows, positions)

	if len(absorbed) != len(naive) {
		t.Fatalf("absorbed output width = %d, want %d", len(absorbed), len(naive))
	}
	d, idx := maxAbsDiff(naive, absorbed)
	t.Logf("absorbed vs naive MLA attention: max|Δ|=%.3e at lane %d", d, idx)
	if d > 1e-5 {
		t.Fatalf("absorbed MLA attention != naive: max|Δ|=%.3e at lane %d\n absorbed=%v\n    naive=%v",
			d, idx, absorbed, naive)
	}

	if w := cfg.NumKVHeads * cfg.HeadDim; latent+ropeDim >= w {
		t.Fatalf("fixture not exercising the shrink: latent+rope=%d >= per-head K width=%d",
			latent+ropeDim, w)
	}
}

func TestAbsorbedMLASelected(t *testing.T) {
	cfg := Config{
		HiddenSize: 24, NumLayers: 1, NumHeads: 4, NumKVHeads: 2, HeadDim: 8,
		IntermediateSize: 48, VocabSize: 50, RMSNormEps: 1e-5, RopeTheta: 10000,
		TieWordEmbeddings: true, EOSTokenID: -1,
	}
	mla := newSyntheticMLA(cfg, 6, 4)

	cases := []struct {
		name      string
		m         *Model
		batchSize int
		want      bool
	}{
		{"decode-batch-1", mla, 1, true},
		{"verify-batch-4", mla, 4, true},
		{"prefill-batch-5", mla, 5, false},
		{"prefill-large-batch", mla, 64, false},
		{"non-mla-model", NewSynthetic(cfg), 1, false},
	}
	for _, tc := range cases {
		if got := absorbedMLASelected(tc.m, tc.batchSize); got != tc.want {
			t.Errorf("absorbedMLASelected(%s, S=%d) = %v, want %v",
				tc.name, tc.batchSize, got, tc.want)
		}
	}

	wide := newSyntheticMLA(cfg, 513, 4)
	if absorbedMLASelected(wide, 1) {
		t.Errorf("absorbedMLASelected wide latent (KVLatentDim=513) = true, want false")
	}
}
