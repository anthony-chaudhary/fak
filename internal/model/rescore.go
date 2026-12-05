package model

import (
	"errors"
	"fmt"
)

var ErrReScoreUnsupported = errors.New("model: ReScoreSpans unsupported for this model/cache layout")

func (s *Session) ReScoreSpans(probe []int, spans [][2]int) ([]float64, error) {
	if s == nil || s.M == nil || s.Cache == nil {
		return nil, errors.New("model: ReScoreSpans: nil session or cache")
	}
	m, cfg := s.M, s.M.Cfg
	if len(probe) == 0 {
		return nil, errors.New("model: ReScoreSpans: empty probe query")
	}
	if len(spans) == 0 {
		return nil, errors.New("model: ReScoreSpans: no candidate spans")
	}
	const l = 0 // the one layer whose Q is computable without a forward pass
	switch {
	case cfg.usesMLAMoELayout():
		return nil, fmt.Errorf("%w: MLA/DSA cache keeps no dense Kraw rows", ErrReScoreUnsupported)
	case cfg.Alibi:
		return nil, fmt.Errorf("%w: ALiBi scoring needs the position bias this path drops", ErrReScoreUnsupported)
	case cfg.isLinearAttnLayer(l):
		return nil, fmt.Errorf("%w: layer 0 is recurrent (no Kraw rows)", ErrReScoreUnsupported)
	case !m.has(layerName(l, "self_attn.q_proj.weight")):
		return nil, fmt.Errorf("%w: no f32 q_proj resident to project the probe", ErrReScoreUnsupported)
	}

	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	w := nKV * hd
	cached := s.Cache.Len()

	T := 0
	for i, sp := range spans {
		from, n := sp[0], sp[1]
		if from < 0 || n <= 0 || from+n > cached {
			return nil, fmt.Errorf("model: ReScoreSpans: span %d [%d,+%d) outside cache of %d positions", i, from, n, cached)
		}
		T += n
	}
	scratchK := make([]float32, T*w)
	spanOf := make([]int, T) // scoring position -> index into spans
	t0 := 0
	for si, sp := range spans {
		from, n := sp[0], sp[1]
		for i := 0; i < n; i++ {
			row := scratchK[(t0+i)*w : (t0+i+1)*w]
			copy(row, s.Cache.Kraw[l][(from+i)*w:(from+i+1)*w])
			cos, sin := ropeRowForLayer(cfg, l, t0+i)
			for h := 0; h < nKV; h++ {
				applyRopeRow(row[h*hd:(h+1)*hd], cos, sin)
			}
			spanOf[t0+i] = si
		}
		t0 += n
	}

	embed := m.embedRows()
	eps := float32(cfg.RMSNormEps)
	attnNorm := m.attentionNorms(l)
	mat := f32Kernel{m}
	pn := func(str string) string { return layerName(l, str) }
	scale := cfg.attnScale()
	attnCap := float32(cfg.AttnSoftcap)
	qWidth := nH * hd

	rel := make([]float64, len(spans))
	scores := make([]float32, T)
	for j, id := range probe {
		if id < 0 || (id+1)*H > len(embed) {
			return nil, fmt.Errorf("model: ReScoreSpans: probe token %d out of vocabulary", id)
		}
		x := append([]float32(nil), embed[id*H:(id+1)*H]...)
		scaleEmbedInPlace(x, cfg)
		xn := normCfg(x, attnNorm.pre, attnNorm.preBias, eps, cfg)
		xp := mat.prep(xn)
		var q []float32
		if cfg.AttnOutputGate {
			// doubled q_proj: [query|gate] interleaved per head; scoring needs only the query half.
			qf := mat.mul(pn("self_attn.q_proj.weight"), xp, 2*qWidth, H)
			q = make([]float32, qWidth)
			for h := 0; h < nH; h++ {
				copy(q[h*hd:(h+1)*hd], qf[h*2*hd:h*2*hd+hd])
			}
		} else {
			q = mat.mul(pn("self_attn.q_proj.weight"), xp, qWidth, H)
		}
		kd, vd := make([]float32, w), make([]float32, w)
		m.applyProjBias(l, q, kd, vd)
		m.applyLayerQKNorm(l, q, kd)
		cos, sin := ropeRowForLayer(cfg, l, T+j)
		for h := 0; h < nH; h++ {
			applyRopeRow(q[h*hd:(h+1)*hd], cos, sin)
		}

		for h := 0; h < nH; h++ {
			kvh := h / grp
			qh := q[h*hd : (h+1)*hd]
			for t := 0; t < T; t++ {
				kh := scratchK[t*w+kvh*hd : t*w+(kvh+1)*hd]
				scores[t] = dot(qh, kh) * scale
			}
			softcapInPlace(scores, attnCap)
			m.softmaxAttentionScores(l, h, scores)
			for t := 0; t < T; t++ {
				rel[spanOf[t]] += float64(scores[t])
			}
		}
	}
	// Each (probe row, head) softmax contributed mass 1; average so Σ rel ≈ 1.0.
	den := float64(len(probe) * nH)
	for i := range rel {
		rel[i] /= den
	}
	return rel, nil
}

func (b kvBackend) ReScoreSpans(probe []int, spans [][2]int) ([]float64, error) {
	return b.s.ReScoreSpans(probe, spans)
}
