package model

import "github.com/anthony-chaudhary/fak/internal/model/norm"

func (s *Session) prefillBatched(ids []int) []float32 {
	dispatchWorkers := currentWorkerCount()
	m, cfg := s.M, s.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	w := nKV * hd
	scale := cfg.attnScale()
	attnCap := float32(cfg.AttnSoftcap)
	P := len(ids)
	base := s.Cache.Len() // absolute position of the first new token

	// embeddings: X is flat [P*H], X[t] is position t's working hidden vector.
	embed := m.embedRows()
	X := make([]float32, P*H)
	for t, id := range ids {
		copy(X[t*H:(t+1)*H], embed[id*H:(id+1)*H])
		scaleEmbedInPlace(X[t*H:(t+1)*H], cfg) // Gemma; no-op for Llama
	}

	// precompute RoPE rows for the P absolute positions once.
	cosP := make([][]float32, P)
	sinP := make([][]float32, P)
	for t := 0; t < P; t++ {
		cosP[t], sinP[t] = ropeRow(cfg, base+t)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		lp := func(str string) string { return layerName(l, str) }

		Xn := make([]float32, P*H)
		parFor(P, dispatchWorkers, func(lo, hi int) {
			wIn := m.tensor(lp("input_layernorm.weight"))
			bIn := m.tensorOptional(lp("input_layernorm.bias"))
			for t := lo; t < hi; t++ {
				prefillNormIntoDisjoint(Xn[t*H:(t+1)*H], X[t*H:(t+1)*H], wIn, bIn, eps, cfg)
			}
		})

		// batched q/k/v projections: each [P, *].
		Q := matMulBatch(m.tensor(lp("self_attn.q_proj.weight")), Xn, nH*hd, H, P)
		K := matMulBatch(m.tensor(lp("self_attn.k_proj.weight")), Xn, w, H, P)
		V := matMulBatch(m.tensor(lp("self_attn.v_proj.weight")), Xn, w, H, P)
		for t := 0; t < P; t++ {
			m.applyProjBias(l, Q[t*nH*hd:(t+1)*nH*hd], K[t*w:(t+1)*w], V[t*w:(t+1)*w])
			// qk-norm AFTER projection, BEFORE RoPE; no-op for Llama.
			m.applyLayerQKNorm(l, Q[t*nH*hd:(t+1)*nH*hd], K[t*w:(t+1)*w])
		}

		Kraw := append([]float32(nil), K...)
		parFor(P, dispatchWorkers, func(lo, hi int) {
			for t := lo; t < hi; t++ {
				ropeRowQKInto(Q[t*nH*hd:(t+1)*nH*hd], K[t*w:(t+1)*w], cosP[t], sinP[t], hd, nH, nKV)
			}
		})

		// append all P positions' K/V (and pre-RoPE Kraw) to the kernel-owned cache.
		Kl, Vl, Wl, attnOut := preparePrefillAttention(s.Cache, l, Kraw, K, V, cfg, P, nH, hd)

		parFor(P, dispatchWorkers, func(lo, hi int) {
			if lo >= hi {
				return
			}
			maxPos := base + hi
			scoreScratch := make([]float32, maxPos-windowLoContig(maxPos, maxPos-1, Wl))
			for t := lo; t < hi; t++ {
				nPos := base + t + 1
				j0 := windowLoContig(nPos, base+t, Wl)
				for h := 0; h < nH; h++ {
					kvh := h / grp
					qh := packedHead(Q, t, nH*hd, h, hd)
					scores := scoreScratch[:nPos-j0]
					fillAttentionScores(scores, qh, Kl, j0, nPos, w, kvh, hd, scale, dot)
					softcapInPlace(scores, attnCap)
					softmaxInPlace(scores)
					if m.attnObs != nil { // #852: emit the post-softmax row (copy-out, math untouched)
						emitAttnRow(m.attnObs, l, base+t, h, j0, scores)
					}
					out := packedHead(attnOut, t, nH*hd, h, hd)
					accumulateAttentionValues(out, Vl, scores, j0, nPos, w, kvh, hd)
				}
			}
		})

		O := matMulBatch(m.tensor(lp("self_attn.o_proj.weight")), attnOut, H, nH*hd, P)
		for t := 0; t < P; t++ {
			m.addBiasIfPresent(O[t*H:(t+1)*H], lp("self_attn.o_proj.bias"))
		}
		for i := range X {
			X[i] += O[i]
		}

		if cfg.IsMoE() {
			m.prefillRowFFN(l, X, P, H, eps, cfg, f32Kernel{m})
			continue
		}

		// MLP (SwiGLU), batched + residual.
		Xn2 := make([]float32, P*H)
		parFor(P, dispatchWorkers, func(lo, hi int) {
			wPost := m.tensor(lp("post_attention_layernorm.weight"))
			bPost := m.tensorOptional(lp("post_attention_layernorm.bias"))
			for t := lo; t < hi; t++ {
				prefillNormIntoDisjoint(Xn2[t*H:(t+1)*H], X[t*H:(t+1)*H], wPost, bPost, eps, cfg)
			}
		})
		Down := m.batchedGatedMLP(lp, Xn2, P, H, cfg.IntermediateSize, cfg)
		for i := range X {
			X[i] += Down[i]
		}
	}

	// record the P new absolute positions, then return the LAST token's normed hidden.
	for t := 0; t < P; t++ {
		s.Cache.appendPosition(base+t, ids[t])
	}
	last := X[(P-1)*H : P*H]
	return m.finalNorm(last)
}

func (m *Model) prefillRowFFN(l int, X []float32, P, H int, eps float32, cfg Config, mat matKernel) {
	norms := m.mlpNorms(l)
	layerFFN := m.ffnForLayer(l)
	body := func(xn []float32) []float32 { return layerFFN.apply(m, l, mat.prep(xn), mat) }
	for t := 0; t < P; t++ {
		composeSublayer(PreNorm, X[t*H:(t+1)*H], norms, eps, cfg, body)
	}
}

func prefillNormIntoDisjoint(dst, x, w, bias []float32, eps float32, cfg Config) {
	if cfg.LayerNorm || cfg.NormGain1p {
		copy(dst, normCfg(x, w, bias, eps, cfg))
		return
	}
	norm.SerialRMSNormIntoDisjoint(dst, x, w, eps)
}
