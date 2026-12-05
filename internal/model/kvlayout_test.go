package model

import (
	"math"
	"reflect"
	"testing"
)

func TestStandardLayoutNoOp(t *testing.T) {
	cfg := Config{
		HiddenSize:        32,
		NumLayers:         2,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           8,
		IntermediateSize:  64,
		VocabSize:         97,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		EOSTokenID:        -1,
	}
	m := NewSynthetic(cfg)

	if got := m.modelLayout().name(); got != "standard" {
		t.Fatalf("Llama model selected layout %q, want standard", got)
	}
	if str := m.modelLayout().cacheStride(m); str != cfg.NumKVHeads*cfg.HeadDim {
		t.Fatalf("standard cacheStride = %d, want %d", str, cfg.NumKVHeads*cfg.HeadDim)
	}

	prompt := []int{3, 17, 5, 23, 41, 2, 19}
	s := m.NewSession()
	s.Prefill(prompt)

	layout := standardKVLayout{}
	w := cfg.NumKVHeads * cfg.HeadDim
	nPos := s.Cache.Len()

	var maxD float64
	for l := 0; l < cfg.NumLayers; l++ {
		q := make([]float32, cfg.NumHeads*cfg.HeadDim)
		for i := range q {
			q[i] = float32(math.Sin(float64(i+1)*0.37 + float64(l)))
		}

		ref := inlineStandardAttention(m, l, q, s.Cache, nPos)

		rows := make([][]float32, nPos)
		positions := make([]int, nPos)
		for j := 0; j < nPos; j++ {
			row := make([]float32, 2*w)
			copy(row[:w], s.Cache.K[l][j*w:(j+1)*w])
			copy(row[w:], s.Cache.V[l][j*w:(j+1)*w])
			rows[j] = row
			positions[j] = s.Cache.pos[j]
		}
		got := attendOne(m, layout, l, q, rows, positions)

		d, _ := maxAbsDiff(ref, got)
		if d > maxD {
			maxD = d
		}
	}
	t.Logf("standard kvLayout vs inline blockStep attention: max|Δ|=%.3e", maxD)
	if maxD != 0 {
		t.Fatalf("standard kvLayout attention drifted from inline path: max|Δ|=%.3e, want 0", maxD)
	}
}

func inlineStandardAttention(m *Model, l int, q []float32, cache *KVCache, nPos int) []float32 {
	cfg := m.Cfg
	nH, hd := cfg.NumHeads, cfg.HeadDim
	grp := cfg.GroupSize()
	w := cfg.NumKVHeads * hd
	scale := float32(1.0 / math.Sqrt(float64(hd)))

	out := make([]float32, nH*hd)
	for h := 0; h < nH; h++ {
		kvh := h / grp
		qh := q[h*hd : (h+1)*hd]
		scores := make([]float32, nPos)
		for j := 0; j < nPos; j++ {
			kh := cache.K[l][j*w+kvh*hd : j*w+(kvh+1)*hd]
			scores[j] = dot(qh, kh) * scale
		}
		softmaxInPlace(scores)
		oh := out[h*hd : (h+1)*hd]
		for j := 0; j < nPos; j++ {
			vh := cache.V[l][j*w+kvh*hd : j*w+(kvh+1)*hd]
			wj := scores[j]
			for d := 0; d < hd; d++ {
				oh[d] += wj * vh[d]
			}
		}
	}
	return out
}

func newSyntheticMLA(cfg Config, latent, ropeDim int) *Model {
	m := NewSynthetic(cfg)
	H := cfg.HiddenSize
	w := cfg.NumKVHeads * cfg.HeadDim

	seed := uint64(0xD1B54A32D192ED03)
	next := func() float32 {
		seed = seed*6364136223846793005 + 1442695040888963407
		u := float32(seed>>40) / float32(1<<24)
		return (u*2 - 1) * 0.1
	}
	fill := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = next()
		}
		return v
	}
	m.MLA = &MLAConfig{
		KVLatentDim: latent,
		RopeDim:     ropeDim,
		DownKV:      fill(latent * H),
		UpK:         fill(w * latent),
		UpV:         fill(w * latent),
		DownR:       fill(ropeDim * H),
	}
	return m
}

func TestMLANaiveMatchesReference(t *testing.T) {
	cfg := Config{
		HiddenSize:        16,
		NumLayers:         1,
		NumHeads:          2,
		NumKVHeads:        2, // MHA (grp=1) keeps the reference maximally simple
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

	if got := m.modelLayout().name(); got != "mla" {
		t.Fatalf("MLA model selected layout %q, want mla", got)
	}
	if str := m.modelLayout().cacheStride(m); str != latent+ropeDim {
		t.Fatalf("MLA cacheStride = %d, want %d", str, latent+ropeDim)
	}

	H, hd, nKV, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumKVHeads, cfg.NumHeads
	w := nKV * hd

	hiddens := [][]float32{
		makeVec(H, 0.11, 1),
		makeVec(H, -0.07, 2),
		makeVec(H, 0.05, 3),
	}
	positions := []int{0, 1, 2}

	layout := mlaKVLayout{}

	rows := make([][]float32, len(hiddens))
	for j, hv := range hiddens {
		rows[j] = m.mlaProject(hv, positions[j])
		if len(rows[j]) != latent+ropeDim {
			t.Fatalf("mlaProject row width = %d, want %d", len(rows[j]), latent+ropeDim)
		}
	}
	q := buildMLAQuery(m, hiddens[len(hiddens)-1], positions[len(positions)-1])
	got := attendOne(m, layout, 0, q, rows, positions)

	want := mlaNaiveReference(m, q, hiddens, positions)

	d, idx := maxAbsDiff(want, got)
	t.Logf("MLA naive path vs hand reference: max|Δ|=%.3e at lane %d", d, idx)
	if d > 1e-6 {
		t.Fatalf("MLA naive attention != reference: max|Δ|=%.3e at lane %d\n got=%v\nwant=%v",
			d, idx, got, want)
	}

	if latent+ropeDim >= w {
		t.Fatalf("fixture not exercising the shrink: latent+rope=%d >= per-head K width=%d",
			latent+ropeDim, w)
	}
	_ = nH
}

func buildMLAQuery(m *Model, hv []float32, pos int) []float32 {
	cfg := m.Cfg
	mla := m.MLA
	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads

	q := mlaMatRows(m.tensor(layerName(0, "self_attn.q_proj.weight")), hv, nH*hd, H)
	qR := mlaMatRows(mla.DownR, hv, mla.RopeDim, H)
	cos, sin := ropeRowFromInv(mlaRopeInv(mla.RopeDim, cfg.RopeTheta), pos)
	applyRopeRow(qR, cos, sin)
	for h := 0; h < nH; h++ {
		copy(q[h*hd:h*hd+mla.RopeDim], qR)
	}
	return q
}

func mlaNaiveReference(m *Model, q []float32, hiddens [][]float32, positions []int) []float32 {
	cfg := m.Cfg
	mla := m.MLA
	H, hd, nKV, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumKVHeads, cfg.NumHeads
	grp := cfg.GroupSize()
	w := nKV * hd
	scale := float32(1.0 / math.Sqrt(float64(hd)))
	nPos := len(hiddens)

	ks := make([][]float32, nPos)
	vs := make([][]float32, nPos)
	for j := 0; j < nPos; j++ {
		cKV := mlaMatRows(mla.DownKV, hiddens[j], mla.KVLatentDim, H)
		k := mlaMatRows(mla.UpK, cKV, w, mla.KVLatentDim)
		v := mlaMatRows(mla.UpV, cKV, w, mla.KVLatentDim)
		kR := mlaMatRows(mla.DownR, hiddens[j], mla.RopeDim, H)
		cos, sin := ropeRowFromInv(mlaRopeInv(mla.RopeDim, cfg.RopeTheta), positions[j])
		applyRopeRow(kR, cos, sin)
		for h := 0; h < nKV; h++ {
			copy(k[h*hd:h*hd+mla.RopeDim], kR)
		}
		ks[j], vs[j] = k, v
	}

	out := make([]float32, nH*hd)
	for h := 0; h < nH; h++ {
		kvh := h / grp
		qh := q[h*hd : (h+1)*hd]
		scores := make([]float32, nPos)
		for j := 0; j < nPos; j++ {
			scores[j] = dot(qh, ks[j][kvh*hd:(kvh+1)*hd]) * scale
		}
		softmaxInPlace(scores)
		oh := out[h*hd : (h+1)*hd]
		for j := 0; j < nPos; j++ {
			vh := vs[j][kvh*hd : (kvh+1)*hd]
			for d := 0; d < hd; d++ {
				oh[d] += scores[j] * vh[d]
			}
		}
	}
	return out
}

func makeVec(n int, base float32, salt int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = base + float32(math.Sin(float64((i+1)*(salt+1))*0.21))*0.1
	}
	return v
}

func TestSM100FP8SparseIndexScorerWitness(t *testing.T) {

	depth := 128
	headConfigs := []int{4, 8, 32, 64}
	keyCounts := []int{128, 256, 512} // page boundaries (multiples of 128)
	topK := 8

	qScale := float32(0.01)
	kScale := float32(0.01)

	qFP8 := make([]int8, depth)
	qF32 := make([]float32, depth)
	for d := 0; d < depth; d++ {
		val := int8((d%10 - 5) * 8)
		qFP8[d] = val
		qF32[d] = float32(val) * qScale
	}

	for _, nHeads := range headConfigs {
		for _, nKeys := range keyCounts {
			req := sparseIndexScorerRequest{
				SMVersion:   100,
				QueryDType:  sparseIndexDTypeFP8E4M3FN,
				KeyDType:    sparseIndexDTypeFP8E4M3FN,
				Depth:       depth,
				NumHeads:    nHeads,
				PageSize:    128,
				SparseTopK:  topK,
				KeysPerPool: 1,
			}

			if path := selectSparseIndexScorer(req); path != sparseIndexScorerSM100FP8 {
				t.Fatalf("heads=%d keys=%d expected SM100FP8 scorer path, got %v", nHeads, nKeys, path)
			}

			keysFP8 := make([]int8, nKeys*depth)
			keysF32 := make([][]float32, nKeys)
			for i := 0; i < nKeys; i++ {
				keysF32[i] = make([]float32, depth)
				for d := 0; d < depth; d++ {
					val := int8(((i+d)%15 - 7) * 6)
					keysFP8[i*depth+d] = val
					keysF32[i][d] = float32(val) * kScale
				}
			}

			topSM100, scoresSM100 := executeSparseIndexScorer(req, qFP8, keysFP8, nKeys, qScale, kScale, qF32, keysF32)

			wantScores := scoreSparseIndexF32(qF32, keysF32, depth)
			wantTop := topSparseIndexF32(wantScores, topK)

			if len(scoresSM100) != nKeys {
				t.Fatalf("scores length %d != nKeys %d", len(scoresSM100), nKeys)
			}
			for i := 0; i < nKeys; i++ {
				if math.Abs(float64(scoresSM100[i]-wantScores[i])) > 1e-4 {
					t.Fatalf("score mismatch at key %d: got %v, want %v", i, scoresSM100[i], wantScores[i])
				}
			}

			if !reflect.DeepEqual(topSM100, wantTop) {
				t.Fatalf("top-k indices mismatch:\ngot =%v\nwant=%v", topSM100, wantTop)
			}
		}
	}
}
