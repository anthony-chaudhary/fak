package model

import "fmt"

func KVCacheToPaged(pool *PagedKVPool, c *KVCache) (*PagedKV, error) {
	if pool == nil {
		return nil, fmt.Errorf("model: cannot snapshot KVCache into nil PagedKVPool")
	}
	if c == nil {
		return nil, fmt.Errorf("model: cannot snapshot nil KVCache")
	}
	if !pool.SupportsRaw() {
		return nil, fmt.Errorf("model: KVCacheToPaged requires a Kraw-capable PagedKVPool")
	}
	if c.cfg.usesMLAMoELayout() || c.cfg.isMiniMaxSparseAttn() || c.cfg.IsQwen35Hybrid() {
		return nil, fmt.Errorf("model: KVCacheToPaged supports dense softmax KV only")
	}
	if pool.nLayers != c.cfg.NumLayers || pool.stride != c.kvStride() {
		return nil, fmt.Errorf("model: KVCacheToPaged geometry mismatch: pool layers=%d stride=%d, cache layers=%d stride=%d",
			pool.nLayers, pool.stride, c.cfg.NumLayers, c.kvStride())
	}
	nL, w := pool.nLayers, c.kvStride()
	seq := pool.NewSequence()
	for pos := 0; pos < c.Len(); pos++ {
		k := make([][]float32, nL)
		kraw := make([][]float32, nL)
		v := make([][]float32, nL)
		for l := 0; l < nL; l++ {
			start, end := pos*w, (pos+1)*w
			if len(c.K[l]) < end || len(c.Kraw[l]) < end || len(c.V[l]) < end {
				seq.Free()
				return nil, fmt.Errorf("model: KVCacheToPaged layer %d has short KV rows for position %d", l, pos)
			}
			k[l] = append([]float32(nil), c.K[l][start:end]...)
			kraw[l] = append([]float32(nil), c.Kraw[l][start:end]...)
			v[l] = append([]float32(nil), c.V[l][start:end]...)
		}
		seq.AppendRaw(k, kraw, v)
	}
	return seq, nil
}

func (s *PagedKV) ToKVCache(cfg Config) *KVCache {
	return s.copyKVRows(cfg, nil)
}

func (s *PagedKV) copyKVRows(cfg Config, observed *pagedReadCollector) *KVCache {
	c := NewKVCache(cfg)
	nL := s.pool.nLayers
	for l := 0; l < nL && l < len(c.K); l++ {
		c.K[l] = s.gatherPageRows(l, 0, observed)
		c.V[l] = s.gatherPageRows(l, 1, observed)
		if s.pool.SupportsRaw() {
			c.Kraw[l] = s.gatherPageRows(l, planeKraw, observed)
		}
	}
	c.pos = make([]int, s.nTokens)
	for i := range c.pos {
		c.pos[i] = i
	}
	return c
}
