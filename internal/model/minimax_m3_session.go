package model

type minimaxKVCache struct {
	IndexK    [][]float32 // [layer] -> flat IndexHeadDim per cached position (post k_norm + partial RoPE)
	IndexKraw [][]float32 // [layer] -> the SAME entries post-k_norm, PRE-RoPE, so Evict can re-RoPE a survivor
}

func newMinimaxKVCache(cfg Config) *minimaxKVCache {
	if !cfg.isMiniMaxSparseAttn() {
		return nil
	}
	return &minimaxKVCache{
		IndexK:    make([][]float32, cfg.NumLayers),
		IndexKraw: make([][]float32, cfg.NumLayers),
	}
}

func (c *minimaxKVCache) cloneWithReserve(cfg Config, extraPositions int) *minimaxKVCache {
	if c == nil {
		return nil
	}
	if extraPositions < 0 {
		extraPositions = 0
	}
	idxExtra := extraPositions * cfg.IndexHeadDim
	out := &minimaxKVCache{
		IndexK:    make([][]float32, len(c.IndexK)),
		IndexKraw: make([][]float32, len(c.IndexKraw)),
	}
	for l := range c.IndexK {
		out.IndexK[l] = cloneFloat32WithReserve(c.IndexK[l], idxExtra)
		out.IndexKraw[l] = cloneFloat32WithReserve(c.IndexKraw[l], idxExtra)
	}
	return out
}

func (c *minimaxKVCache) reserve(cfg Config, extraPositions int) {
	if c == nil || extraPositions <= 0 {
		return
	}
	idxExtra := extraPositions * cfg.IndexHeadDim
	for l := range c.IndexK {
		c.IndexK[l] = reserveFloat32(c.IndexK[l], idxExtra)
		c.IndexKraw[l] = reserveFloat32(c.IndexKraw[l], idxExtra)
	}
}

func (c *minimaxKVCache) truncate(cfg Config, targetLen int) {
	if c == nil || targetLen < 0 {
		return
	}
	idxStride := cfg.IndexHeadDim
	for l := range c.IndexK {
		if l < len(c.IndexK) && len(c.IndexK[l]) >= targetLen*idxStride {
			c.IndexK[l] = c.IndexK[l][:targetLen*idxStride]
		}
		if l < len(c.IndexKraw) && len(c.IndexKraw[l]) >= targetLen*idxStride {
			c.IndexKraw[l] = c.IndexKraw[l][:targetLen*idxStride]
		}
	}
}

func (c *minimaxKVCache) evict(cfg Config, from, end int) {
	if c == nil {
		return
	}
	idxStride := cfg.IndexHeadDim
	for l := range c.IndexK {
		c.IndexK[l] = evictRows(c.IndexK[l], from, end, idxStride)
		c.IndexKraw[l] = evictRows(c.IndexKraw[l], from, end, idxStride)
	}
}

func (c *minimaxKVCache) rerotateSurvivor(cfg Config, pos int) {
	if c == nil {
		return
	}
	rot := cfg.rotaryDim()
	idxStride := cfg.IndexHeadDim
	for l := range c.IndexK {
		if len(c.IndexKraw[l]) == 0 {
			continue
		}
		cos, sin := ropeRowForLayer(cfg, l, pos)
		off := pos * idxStride
		dst := c.IndexK[l][off : off+idxStride]
		copy(dst, c.IndexKraw[l][off:off+idxStride]) // post-k_norm, pre-RoPE
		applyRopeRow(dst[:rot], cos, sin)            // single rotation at the new position
	}
}

func (s *Session) requireMiniMaxSession() {
	if s.Quant || s.Q4 || s.Q4K || s.Backend != nil || s.Metal || s.MetalQ4K || s.PrecisionPolicy != nil {
		panic("model: MiniMax-M3 MSA Session: only the CPU f32 resident path is wired " +
			"(Quant/Q4/Q4K/Backend/Metal/PrecisionPolicy unsupported)")
	}
	if s.Cache.msa == nil {
		s.Cache.msa = newMinimaxKVCache(s.M.Cfg)
	}
}

func (s *Session) tokenHiddenMiniMax(id, pos int) []float32 {
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	eps := float32(cfg.RMSNormEps)
	embed := m.embedRows()
	x := append([]float32(nil), embed[id*H:(id+1)*H]...)
	scaleEmbedInPlace(x, cfg) // Gemma sqrt(hidden); no-op for MiniMax
	mat := residentKernel{m}
	for l := 0; l < cfg.NumLayers; l++ {
		layer := l
		cos, sin := ropeRowForLayer(cfg, l, pos)
		attnBody := func(xn []float32) []float32 {
			if cfg.isMSALayer(layer) {
				out, ok := m.minimaxMSAStep(s.Cache, layer, pos, xn, cos, sin)
				if !ok {
					panic("model: minimax_m3 MSA session step failed")
				}
				return out
			}
			return m.minimaxDenseAttnStep(s.Cache, layer, pos, xn, cos, sin)
		}
		mlpBody := func(xn []float32) []float32 {
			return m.ffnForLayer(layer).apply(m, layer, mat.prep(xn), mat)
		}
		composeSublayer(cfg.BlockTopology, x, m.attentionNorms(layer), eps, cfg, attnBody)
		composeSublayer(cfg.BlockTopology, x, m.mlpNorms(layer), eps, cfg, mlpBody)
	}
	s.Cache.appendPosition(pos, id)
	return m.finalNorm(x)
}

func (m *Model) minimaxDenseAttnStep(cache *KVCache, layer, pos int, xn, cos, sin []float32) []float32 {
	cfg := m.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	scale := cfg.attnScale()
	w := nKV * hd
	p := func(s string) string { return layerName(layer, s) }

	q := m.residentMatRows(p("self_attn.q_proj.weight"), xn, nH*hd, H)
	k := m.residentMatRows(p("self_attn.k_proj.weight"), xn, w, H)
	v := m.residentMatRows(p("self_attn.v_proj.weight"), xn, w, H)
	m.applyProjBias(layer, q, k, v)
	m.applyLayerQKNorm(layer, q, k)
	kraw := append([]float32(nil), k...) // post-qk-norm, pre-RoPE (Evict reposition source)
	ropeRowQKInto(q, k, cos, sin, hd, nH, nKV)
	cache.K[layer] = append(cache.K[layer], k...)
	cache.Kraw[layer] = append(cache.Kraw[layer], kraw...)
	cache.V[layer] = append(cache.V[layer], v...)

	nPos := len(cache.K[layer]) / w
	attnOut := make([]float32, nH*hd)
	for h := 0; h < nH; h++ {
		kvh := h / grp
		qh := q[h*hd : (h+1)*hd]
		scores := make([]float32, nPos)
		for j := 0; j < nPos; j++ {
			kh := cache.K[layer][j*w+kvh*hd : j*w+(kvh+1)*hd]
			scores[j] = dot(qh, kh) * scale
		}
		m.softmaxAttentionScores(layer, h, scores)
		o := attnOut[h*hd : (h+1)*hd]
		for j := 0; j < nPos; j++ {
			vh := cache.V[layer][j*w+kvh*hd : j*w+(kvh+1)*hd]
			wj := scores[j]
			saxpy(o, vh, wj)
		}
	}
	out := m.residentMatRows(p("self_attn.o_proj.weight"), attnOut, H, nH*hd)
	m.addBiasIfPresent(out, p("self_attn.o_proj.bias"))
	return out
}

func (m *Model) minimaxMSAStep(cache *KVCache, layer, pos int, xn, cos, sin []float32) ([]float32, bool) {
	cfg := m.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	if cache == nil || cache.msa == nil || len(xn) != H {
		return nil, false
	}
	w := nKV * hd
	p := func(s string) string { return layerName(layer, s) }

	q := m.residentMatRows(p("self_attn.q_proj.weight"), xn, nH*hd, H)
	k := m.residentMatRows(p("self_attn.k_proj.weight"), xn, w, H)
	v := m.residentMatRows(p("self_attn.v_proj.weight"), xn, w, H)
	m.applyProjBias(layer, q, k, v)
	m.applyLayerQKNorm(layer, q, k)
	kraw := append([]float32(nil), k...)
	ropeRowQKInto(q, k, cos, sin, hd, nH, nKV)
	cache.K[layer] = append(cache.K[layer], k...)
	cache.Kraw[layer] = append(cache.Kraw[layer], kraw...)
	cache.V[layer] = append(cache.V[layer], v...)

	if !m.minimaxIndexerAppendKey(cache.msa, layer, pos, xn, cos, sin) {
		return nil, false
	}
	admitted, ok := m.minimaxSelectCachedKeys(cache.msa, layer, pos, xn, cos, sin)
	if !ok {
		return nil, false
	}

	scale := cfg.attnScale()
	attnOut := make([]float32, nH*hd)
	for h := 0; h < nH; h++ {
		kvh := h / grp
		qh := q[h*hd : (h+1)*hd]
		scores := make([]float32, len(admitted))
		for i, kp := range admitted {
			kh := cache.K[layer][kp*w+kvh*hd : kp*w+(kvh+1)*hd]
			scores[i] = dot(qh, kh) * scale
		}
		softmaxInPlace(scores)
		o := attnOut[h*hd : (h+1)*hd]
		for i, kp := range admitted {
			vh := cache.V[layer][kp*w+kvh*hd : kp*w+(kvh+1)*hd]
			wt := scores[i]
			saxpy(o, vh, wt)
		}
	}
	out := m.residentMatRows(p("self_attn.o_proj.weight"), attnOut, H, nH*hd)
	m.addBiasIfPresent(out, p("self_attn.o_proj.bias"))
	return out, true
}

func (m *Model) minimaxIndexerAppendKey(msa *minimaxKVCache, layer, pos int, xn, cos, sin []float32) bool {
	cfg := m.Cfg
	H := cfg.HiddenSize
	idxDim := cfg.IndexHeadDim
	rot := cfg.rotaryDim()
	eps := float32(cfg.RMSNormEps)
	ip := func(s string) string { return layerName(layer, "self_attn.indexer."+s) }
	kf := m.residentMatRows(ip("k_proj.weight"), xn, idxDim, H)
	applyRMSNormInPlaceCfg(kf, m.tensor(ip("k_norm.weight")), eps, cfg)
	kraw := append([]float32(nil), kf...) // post-k_norm, pre-RoPE
	applyRopeRow(kf[:rot], cos, sin)
	msa.IndexK[layer] = append(msa.IndexK[layer], kf...)
	msa.IndexKraw[layer] = append(msa.IndexKraw[layer], kraw...)
	return len(msa.IndexK[layer]) == (pos+1)*idxDim && len(msa.IndexKraw[layer]) == (pos+1)*idxDim
}

func (m *Model) minimaxSelectCachedKeys(msa *minimaxKVCache, layer, pos int, xn, cos, sin []float32) ([]int, bool) {
	cfg := m.Cfg
	H := cfg.HiddenSize
	nIdx := cfg.IndexNHeads
	idxDim := cfg.IndexHeadDim
	rot := cfg.rotaryDim()
	eps := float32(cfg.RMSNormEps)
	blockSize := cfg.IndexBlockSize
	ip := func(s string) string { return layerName(layer, "self_attn.indexer."+s) }
	qNorm := m.tensor(ip("q_norm.weight"))

	qf := m.residentMatRows(ip("q_proj.weight"), xn, nIdx*idxDim, H)
	idxQ := make([][]float32, nIdx)
	for h := 0; h < nIdx; h++ {
		head := qf[h*idxDim : (h+1)*idxDim]
		applyRMSNormInPlaceCfg(head, qNorm, eps, cfg)
		applyRopeRow(head[:rot], cos, sin)
		idxQ[h] = head
	}

	nKeys := pos + 1
	keyPos := make([]int, nKeys)
	for i := range keyPos {
		keyPos[i] = i
	}
	merged := map[int]float64{}
	for g := 0; g < nIdx; g++ {
		scores := make([]float64, nKeys)
		for kk := 0; kk < nKeys; kk++ {
			key := msa.IndexK[layer][kk*idxDim : (kk+1)*idxDim]
			scores[kk] = float64(dot(idxQ[g], key))
		}
		bs, ok := msaBlockScores(scores, keyPos, pos, blockSize)
		if !ok {
			return nil, false
		}
		mergeMaxBlockScores(merged, bs)
	}
	blocks := minimaxSelectBlocks(merged, pos, blockSize, cfg.IndexTopKBlocks, cfg.IndexLocalBlocks)
	admitted, ok := msaSelectedKeyPositions(keyPos, pos, blockSize, blocks)
	if !ok {
		return nil, false
	}
	return admitted, true
}
