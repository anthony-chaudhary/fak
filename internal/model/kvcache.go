package model

type KVCache struct {
	cfg     Config
	K       [][]float32 // [layer] -> flat, NumKVHeads*HeadDim per cached position (post-RoPE)
	Kraw    [][]float32 // [layer] -> the SAME entries pre-RoPE, so a span can be repositioned
	V       [][]float32
	pos     []int // absolute position of each cached entry (shared across layers)
	lineage tokenLineage
	linear  *linearAttnCache
	glm     *glmDsaKVCache
	msa     *minimaxKVCache // MiniMax-M3 lightning-indexer key cache (sparse layers only)
	msa2    *msa2KVCache    // MiniMax-M4 MSA2 shared-KV + compressed indexer key cache

	prec KVPrecision
	kQ8  []kvPackedRow
	vQ8  []kvPackedRow

	mutGen uint64
}

// bumpMutation records a non-append row mutation (see mutGen).
func (c *KVCache) bumpMutation() {
	if c != nil {
		c.mutGen++
	}
}

// mutationGeneration reports the non-append mutation counter; 0 for a nil cache.
func (c *KVCache) mutationGeneration() uint64 {
	if c == nil {
		return 0
	}
	return c.mutGen
}

func NewKVCache(cfg Config) *KVCache {
	return NewKVCacheWithPrecision(cfg, KVPrecisionFP32)
}

func NewKVCacheWithPrecision(cfg Config, prec KVPrecision) *KVCache {
	return newKVCacheWithLinearInitializer(cfg, prec, newLinearAttnCache)
}

func newKVCacheWithLinearInitializer(cfg Config, prec KVPrecision, initLinear func(Config) *linearAttnCache) *KVCache {
	if prec == "" {
		prec = KVPrecisionFP32
	}
	c := &KVCache{
		cfg:    cfg,
		K:      make([][]float32, cfg.NumLayers),
		Kraw:   make([][]float32, cfg.NumLayers),
		V:      make([][]float32, cfg.NumLayers),
		prec:   prec,
		linear: initLinear(cfg),
		glm:    newGLMDsaKVCache(cfg),
		msa:    newMinimaxKVCache(cfg),
		msa2:   newMSA2KVCache(cfg),
	}
	if c.quantized() {
		c.kQ8 = make([]kvPackedRow, cfg.NumLayers)
		c.vQ8 = make([]kvPackedRow, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			c.kQ8[l].width = c.kvStride()
			c.vQ8[l].width = c.kvStride()
		}
	}
	return c
}

// Precision reports this cache's realized KV storage tier.
func (c *KVCache) Precision() KVPrecision {
	if c == nil {
		return KVPrecisionFP32
	}
	return c.prec
}

func (c *KVCache) quantized() bool {
	return c != nil && c.prec == KVPrecisionQ8_0
}

// Len is the number of cached positions.
func (c *KVCache) Len() int { return len(c.pos) }

// kvStride is the per-position width of one layer's K (and V) row.
func (c *KVCache) kvStride() int { return c.cfg.NumKVHeads * c.cfg.HeadDim }

type RecurrentEvictUnsupportedError struct {
	// Layers are the linear-attention (recurrent) layer indices whose state blocks eviction.
	Layers []int
}

// Error reports that KVCache.Evict cannot quarantine a hybrid Gated-DeltaNet cache, naming the recurrent layers and advising a rebuild from a clean prefix.
func (e *RecurrentEvictUnsupportedError) Error() string {
	return "model: KVCache.Evict does not support Gated-DeltaNet recurrent state " +
		"(hybrid linear-attention layers " + itoaSlice(e.Layers) + " hold an accumulated " +
		"recurrence with no per-token journal); rebuild from a clean prefix instead"
}

func (c *KVCache) CanEvict() error {
	if c.linear != nil {
		return &RecurrentEvictUnsupportedError{Layers: c.linear.recurrentLayers()}
	}
	return nil
}

func (c *KVCache) Evict(from, n int) int {
	removed, err := c.TryEvict(from, n)
	if err != nil {
		panic(err)
	}
	return removed
}

func (c *KVCache) TryEvict(from, n int) (int, error) {
	if err := c.CanEvict(); err != nil {
		return 0, err
	}
	return c.evictSupported(from, n), nil
}

func (c *KVCache) evictSupported(from, n int) int {
	if from < 0 || n <= 0 || from >= len(c.pos) {
		return 0
	}
	end := len(c.pos)
	if n < len(c.pos)-from {
		end = from + n
	}
	if c.cfg.usesMLAMoELayout() {
		return c.evictGLMDsa(from, end)
	}
	if c.cfg.isMiniMaxM4() {
		return c.evictMSA2(from, end)
	}
	w := c.kvStride()
	hd, nKV := c.cfg.HeadDim, c.cfg.NumKVHeads
	for l := 0; l < c.cfg.NumLayers; l++ {
		c.Kraw[l] = append(c.Kraw[l][:from*w], c.Kraw[l][end*w:]...)
		if c.quantized() {
			c.kQ8[l].dropSpan(from, end)
			c.vQ8[l].dropSpan(from, end)
			continue
		}
		c.K[l] = append(c.K[l][:from*w], c.K[l][end*w:]...)
		c.V[l] = append(c.V[l][:from*w], c.V[l][end*w:]...)
	}
	if c.msa != nil {
		c.msa.evict(c.cfg, from, end)
	}
	return c.compactPositions(from, end, func(i int) {
		for l := 0; l < c.cfg.NumLayers; l++ {
			if c.cfg.Alibi {
				c.rewriteKRow(l, i, c.Kraw[l][i*w:(i+1)*w])
				continue
			}
			cos, sin := ropeRowForLayer(c.cfg, l, i)
			row := make([]float32, w)
			for h := 0; h < nKV; h++ {
				dst := row[h*hd : (h+1)*hd]
				copy(dst, c.Kraw[l][i*w+h*hd:i*w+(h+1)*hd]) // raw (pre-RoPE)
				applyRopeRow(dst, cos, sin)                 // single rotation at new pos
			}
			c.rewriteKRow(l, i, row)
		}
		c.msa.rerotateSurvivor(c.cfg, i) // nil-safe: re-RoPE the survivor's index key
	})
}

func (c *KVCache) evictGLMDsa(from, end int) int {
	if c.glm != nil {
		c.glm.evict(c.cfg, from, end)
	}
	return c.compactPositions(from, end, func(i int) {
		if c.glm != nil {
			c.glm.rerotateSurvivor(c.cfg, i)
		}
	})
}

func (c *KVCache) evictMSA2(from, end int) int {
	if c.msa2 != nil {
		c.msa2.evict(c.cfg, from, end)
	}
	return c.compactPositions(from, end, func(i int) {
		if c.msa2 != nil {
			c.msa2.rerotateSurvivor(c.cfg, i)
		}
	})
}

func (c *KVCache) compactPositions(from, end int, onMoved func(i int)) int {
	c.bumpMutation()
	residentLen := len(c.pos)
	c.lineage.evict(from, end, residentLen)
	c.pos = append(c.pos[:from], c.pos[end:]...)
	for i := range c.pos {
		if c.pos[i] != i {
			onMoved(i)
		}
		c.pos[i] = i
	}
	return end - from
}

func (c *KVCache) Clone() *KVCache {
	return c.CloneWithReserve(0)
}

func (c *KVCache) CloneWithReserve(extraPositions int) *KVCache {
	if extraPositions < 0 {
		extraPositions = 0
	}
	extraFloats := extraPositions * c.kvStride()
	n := &KVCache{
		cfg:     c.cfg,
		K:       make([][]float32, len(c.K)),
		Kraw:    make([][]float32, len(c.Kraw)),
		V:       make([][]float32, len(c.V)),
		prec:    c.prec,
		pos:     cloneIntsWithReserve(c.pos, extraPositions),
		lineage: c.lineage.clone(extraPositions),
		linear:  c.linear.clone(),
		mutGen:  c.mutGen,
	}
	if c.quantized() {
		n.kQ8 = make([]kvPackedRow, len(c.kQ8))
		n.vQ8 = make([]kvPackedRow, len(c.vQ8))
		for l := range c.kQ8 {
			reserve := extraPositions
			if !c.reserveTokenKVLayer(l) {
				reserve = 0
			}
			n.kQ8[l] = *clonePacked(&c.kQ8[l], reserve)
			n.vQ8[l] = *clonePacked(&c.vQ8[l], reserve)
		}
	}
	if c.glm != nil {
		n.glm = c.glm.cloneWithReserve(c.cfg, extraPositions)
	}
	if c.msa != nil {
		n.msa = c.msa.cloneWithReserve(c.cfg, extraPositions)
	}
	if c.msa2 != nil {
		n.msa2 = c.msa2.cloneWithReserve(c.cfg, extraPositions)
	}
	for l := range c.K {
		reserve := extraFloats
		if !c.reserveTokenKVLayer(l) {
			reserve = 0
		}
		n.Kraw[l] = cloneFloat32WithReserve(c.Kraw[l], reserve)
		if c.quantized() {
			continue
		}
		n.K[l] = cloneFloat32WithReserve(c.K[l], reserve)
		n.V[l] = cloneFloat32WithReserve(c.V[l], reserve)
	}
	return n
}

func (c *KVCache) Reserve(extraPositions int) {
	if extraPositions <= 0 {
		return
	}
	extraFloats := extraPositions * c.kvStride()
	c.pos = reserveInts(c.pos, extraPositions)
	c.lineage.reserve(extraPositions)
	for l := range c.K {
		if !c.reserveTokenKVLayer(l) {
			continue
		}
		c.Kraw[l] = reserveFloat32(c.Kraw[l], extraFloats)
		if c.quantized() {
			c.kQ8[l].reserve(extraPositions)
			c.vQ8[l].reserve(extraPositions)
			continue
		}
		c.K[l] = reserveFloat32(c.K[l], extraFloats)
		c.V[l] = reserveFloat32(c.V[l], extraFloats)
	}
	if c.glm != nil {
		c.glm.reserve(c.cfg, extraPositions)
	}
	if c.msa != nil {
		c.msa.reserve(c.cfg, extraPositions)
	}
	if c.msa2 != nil {
		c.msa2.reserve(c.cfg, extraPositions)
	}
}

func (c *KVCache) reserveTokenKVLayer(layer int) bool {
	if !c.cfg.IsQwen35Hybrid() || !c.cfg.isLinearAttnLayer(layer) {
		return true
	}
	return len(c.K[layer]) > 0 || len(c.Kraw[layer]) > 0 || len(c.V[layer]) > 0
}

func cloneFloat32WithReserve(src []float32, extra int) []float32 {
	if src == nil && extra == 0 {
		return nil
	}
	dst := make([]float32, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func cloneIntsWithReserve(src []int, extra int) []int {
	dst := make([]int, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func reserveFloat32(src []float32, extra int) []float32 {
	if cap(src) >= len(src)+extra {
		return src
	}
	dst := make([]float32, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func reserveInts(src []int, extra int) []int {
	if cap(src) >= len(src)+extra {
		return src
	}
	dst := make([]int, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func cloneFloat64WithReserve(src []float64, extra int) []float64 {
	dst := make([]float64, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func reserveFloat64(src []float64, extra int) []float64 {
	if cap(src) >= len(src)+extra {
		return src
	}
	dst := make([]float64, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func (c *KVCache) Truncate(targetLen int) {
	if c == nil || targetLen >= len(c.pos) || targetLen < 0 {
		return
	}
	c.bumpMutation()
	w := c.kvStride()
	for l := 0; l < c.cfg.NumLayers; l++ {
		if c.quantized() {
			if l < len(c.kQ8) {
				c.kQ8[l].truncate(targetLen)
			}
			if l < len(c.vQ8) {
				c.vQ8[l].truncate(targetLen)
			}
		} else {
			if l < len(c.K) && len(c.K[l]) >= targetLen*w {
				c.K[l] = c.K[l][:targetLen*w]
			}
			if l < len(c.V) && len(c.V[l]) >= targetLen*w {
				c.V[l] = c.V[l][:targetLen*w]
			}
		}
		if l < len(c.Kraw) && len(c.Kraw[l]) >= targetLen*w {
			c.Kraw[l] = c.Kraw[l][:targetLen*w]
		}
	}
	c.glm.truncate(c.cfg, targetLen)
	c.msa.truncate(c.cfg, targetLen)
	c.msa2.truncate(c.cfg, targetLen)
	c.lineage.evict(targetLen, len(c.pos), len(c.pos))
	c.pos = c.pos[:targetLen]
}
