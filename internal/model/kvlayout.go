package model

import "math"

type kvLayout interface {
	// name identifies the layout for diagnostics.
	name() string

	cacheStride(m *Model) int

	reconstructKV(m *Model, layer int, row []float32, pos int) (k, v []float32)
}

type standardKVLayout struct{}

func (standardKVLayout) name() string { return "standard" }

func (standardKVLayout) cacheStride(m *Model) int { return m.Cfg.NumKVHeads * m.Cfg.HeadDim }

func (standardKVLayout) reconstructKV(m *Model, _ int, row []float32, _ int) (k, v []float32) {
	w := m.Cfg.NumKVHeads * m.Cfg.HeadDim
	return row[:w], row[w : 2*w]
}

type MLAConfig struct {
	KVLatentDim int
	RopeDim     int

	DownKV []float32 // [KVLatentDim, H]
	UpK    []float32 // [NumKVHeads*HeadDim, KVLatentDim]
	UpV    []float32 // [NumKVHeads*HeadDim, KVLatentDim]
	DownR  []float32 // [RopeDim, H]
}

type mlaKVLayout struct{}

func (mlaKVLayout) name() string { return "mla" }

func (mlaKVLayout) cacheStride(m *Model) int {
	return m.MLA.KVLatentDim + m.MLA.RopeDim
}

func (mlaKVLayout) reconstructKV(m *Model, _ int, row []float32, pos int) (k, v []float32) {
	cfg := m.Cfg
	mla := m.MLA
	nKV, hd := cfg.NumKVHeads, cfg.HeadDim
	w := nKV * hd

	latent := row[:mla.KVLatentDim]
	rRaw := row[mla.KVLatentDim : mla.KVLatentDim+mla.RopeDim]

	k = mlaMatRows(mla.UpK, latent, w, mla.KVLatentDim)
	v = mlaMatRows(mla.UpV, latent, w, mla.KVLatentDim)

	kR := append([]float32(nil), rRaw...)
	cos, sin := ropeRowFromInv(mlaRopeInv(mla.RopeDim, cfg.RopeTheta), pos)
	applyRopeRow(kR, cos, sin)
	for h := 0; h < nKV; h++ {
		copy(k[h*hd:h*hd+mla.RopeDim], kR)
	}
	return k, v
}

func (m *Model) mlaProject(xn []float32, _ int) (cacheRow []float32) {
	mla := m.MLA
	cKV := mlaMatRows(mla.DownKV, xn, mla.KVLatentDim, m.Cfg.HiddenSize)
	rRaw := mlaMatRows(mla.DownR, xn, mla.RopeDim, m.Cfg.HiddenSize)
	cacheRow = make([]float32, 0, mla.KVLatentDim+mla.RopeDim)
	cacheRow = append(cacheRow, cKV...)
	cacheRow = append(cacheRow, rRaw...)
	return cacheRow
}

func mlaRopeInv(ropeDim int, theta float64) []float64 {
	half := ropeDim / 2
	inv := make([]float64, half)
	for j := 0; j < half; j++ {
		inv[j] = 1.0 / math.Pow(theta, float64(2*j)/float64(ropeDim))
	}
	return inv
}

func (m *Model) modelLayout() kvLayout {
	if m.MLA != nil {
		return mlaKVLayout{}
	}
	return standardKVLayout{}
}

func attendOne(m *Model, layout kvLayout, layer int, q []float32, rows [][]float32, positions []int) []float32 {
	cfg := m.Cfg
	nH, hd := cfg.NumHeads, cfg.HeadDim
	grp := cfg.GroupSize()
	scale := float32(1.0 / math.Sqrt(float64(hd)))
	nPos := len(rows)

	// Reconstruct every cached position's per-head K/V once (naive: full decompress).
	ks := make([][]float32, nPos)
	vs := make([][]float32, nPos)
	for j := 0; j < nPos; j++ {
		ks[j], vs[j] = layout.reconstructKV(m, layer, rows[j], positions[j])
	}

	out := make([]float32, nH*hd)
	for h := 0; h < nH; h++ {
		kvh := h / grp
		qh := q[h*hd : (h+1)*hd]
		scores := make([]float32, nPos)
		for j := 0; j < nPos; j++ {
			kh := ks[j][kvh*hd : (kvh+1)*hd]
			scores[j] = dot(qh, kh) * scale
		}
		softmaxInPlace(scores)
		oh := out[h*hd : (h+1)*hd]
		for j := 0; j < nPos; j++ {
			vh := vs[j][kvh*hd : (kvh+1)*hd]
			wj := scores[j]
			saxpy(oh, vh, wj)
		}
	}
	return out
}

type sparseIndexScorerPath uint8

const (
	sparseIndexScorerF32 sparseIndexScorerPath = iota
	sparseIndexScorerSM100FP8
)

type sparseIndexDType uint8

const (
	sparseIndexDTypeF32 sparseIndexDType = iota
	sparseIndexDTypeFP8E4M3FN
)

type sparseIndexScorerRequest struct {
	SMVersion   int
	QueryDType  sparseIndexDType
	KeyDType    sparseIndexDType
	Depth       int
	NumHeads    int
	PageSize    int
	SparseTopK  int
	KeysPerPool int
}

func isBlackwellSparseIndexSM(sm int) bool {
	return sm == 100 || sm == 103 || sm == 120
}

func selectSparseIndexScorer(req sparseIndexScorerRequest) sparseIndexScorerPath {
	if !isBlackwellSparseIndexSM(req.SMVersion) ||
		req.QueryDType != sparseIndexDTypeFP8E4M3FN ||
		req.KeyDType != sparseIndexDTypeFP8E4M3FN ||
		req.Depth != 128 ||
		!sm100SparseIndexHeadCount(req.NumHeads) ||
		(req.PageSize != 0 && req.PageSize%128 != 0) ||
		req.SparseTopK <= 0 ||
		req.KeysPerPool != 1 {
		return sparseIndexScorerF32
	}
	return sparseIndexScorerSM100FP8
}

func sm100SparseIndexHeadCount(n int) bool {
	return n == 4 || n == 8 || n == 32 || n == 64
}

// scoreSparseIndexSM100FP8 computes depth-128 FP8 dot-product scores matching the SM100 128-row load contract.
func scoreSparseIndexSM100FP8(qFP8 []int8, keysFP8 []int8, numKeys int, depth int, qScale, kScale float32) []float32 {
	if depth != 128 || len(qFP8) != depth || len(keysFP8) != numKeys*depth {
		return nil
	}
	combinedScale := float64(qScale) * float64(kScale)
	scores := make([]float32, numKeys)
	for i := 0; i < numKeys; i++ {
		kOffset := i * depth
		var dot int32
		for d := 0; d < depth; d++ {
			dot += int32(qFP8[d]) * int32(keysFP8[kOffset+d])
		}
		scores[i] = float32(float64(dot) * combinedScale)
	}
	return scores
}

// executeSparseIndexScorer executes scoring according to the selected scorer path.
func executeSparseIndexScorer(
	req sparseIndexScorerRequest,
	qFP8 []int8,
	keysFP8 []int8,
	numKeys int,
	qScale, kScale float32,
	qF32 []float32,
	keysF32 [][]float32,
) ([]int, []float32) {
	path := selectSparseIndexScorer(req)
	var scores []float32
	if path == sparseIndexScorerSM100FP8 {
		scores = scoreSparseIndexSM100FP8(qFP8, keysFP8, numKeys, req.Depth, qScale, kScale)
	} else {
		scores = scoreSparseIndexF32(qF32, keysF32, req.Depth)
	}
	topIndices := topSparseIndexF32(scores, req.SparseTopK)
	return topIndices, scores
}

func scoreSparseIndexF32(q []float32, keys [][]float32, depth int) []float32 {
	if depth <= 0 || len(q) != depth {
		return nil
	}
	scores := make([]float32, len(keys))
	for i, key := range keys {
		if len(key) != depth {
			return nil
		}
		var score float32
		for d := 0; d < depth; d++ {
			score += q[d] * key[d]
		}
		scores[i] = score
	}
	return scores
}

func topSparseIndexF32(scores []float32, topK int) []int {
	if topK <= 0 || topK > len(scores) {
		return nil
	}
	indices := make([]int, len(scores))
	for i := range indices {
		indices[i] = i
	}
	for i := 0; i < topK; i++ {
		best := i
		for j := i + 1; j < len(indices); j++ {
			if scores[indices[j]] > scores[indices[best]] ||
				(scores[indices[j]] == scores[indices[best]] && indices[j] < indices[best]) {
				best = j
			}
		}
		indices[i], indices[best] = indices[best], indices[i]
	}
	return indices[:topK]
}

func attendOneAbsorbed(m *Model, _ int, q []float32, rows [][]float32, positions []int) []float32 {
	cfg := m.Cfg
	mla := m.MLA
	nH, hd := cfg.NumHeads, cfg.HeadDim
	grp := cfg.GroupSize()
	latent, ropeDim := mla.KVLatentDim, mla.RopeDim
	scale := float32(1.0 / math.Sqrt(float64(hd)))
	nPos := len(rows)

	latents := make([][]float32, nPos)
	kRs := make([][]float32, nPos)
	inv := mlaRopeInv(ropeDim, cfg.RopeTheta)
	for j := 0; j < nPos; j++ {
		latents[j] = rows[j][:latent]
		kR := append([]float32(nil), rows[j][latent:latent+ropeDim]...)
		cos, sin := ropeRowFromInv(inv, positions[j])
		applyRopeRow(kR, cos, sin)
		kRs[j] = kR
	}

	out := make([]float32, nH*hd)
	for h := 0; h < nH; h++ {
		kvh := h / grp
		qh := q[h*hd : (h+1)*hd]
		qR := qh[:ropeDim]

		qPrime := make([]float32, latent)
		for d := ropeDim; d < hd; d++ {
			qd := qh[d]
			row := mla.UpK[(kvh*hd+d)*latent : (kvh*hd+d+1)*latent]
			for c := 0; c < latent; c++ {
				qPrime[c] += qd * row[c]
			}
		}

		// Score directly against the latent: decoupled q_R·k_R plus folded q'·c_KV.
		scores := make([]float32, nPos)
		for j := 0; j < nPos; j++ {
			scores[j] = (dot(qR, kRs[j]) + dot(qPrime, latents[j])) * scale
		}
		softmaxInPlace(scores)

		ctx := make([]float32, latent)
		for j := 0; j < nPos; j++ {
			wj := scores[j]
			cj := latents[j]
			saxpy(ctx, cj, wj)
		}
		oh := out[h*hd : (h+1)*hd]
		for d := 0; d < hd; d++ {
			oh[d] = dot(mla.UpV[(kvh*hd+d)*latent:(kvh*hd+d+1)*latent], ctx)
		}
	}
	return out
}

func absorbedMLASelected(m *Model, batchSize int) bool {
	return m.MLA != nil && batchSize <= 4 && m.MLA.KVLatentDim <= 512
}

func mlaMatRows(w, x []float32, out, in int) []float32 {
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		y[o] = dot(w[o*in:o*in+in], x)
	}
	return y
}
