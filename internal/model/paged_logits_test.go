package model

import "testing"

func pagedLogitsCfg() Config {
	return Config{
		HiddenSize:       32,
		NumLayers:        2,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		IntermediateSize: 64,
		VocabSize:        97,
		RMSNormEps:       1e-5,
		RopeTheta:        10000,
		BlockTopology:    PreNorm,
	}
}

func pagedLogitsChurn(pool *PagedKVPool) {
	var decoy []int
	for i := 0; i < 6; i++ {
		decoy = append(decoy, pool.alloc())
	}
	for i, id := range decoy {
		if i%2 == 0 {
			pool.release(id) // free the even ids; the LIFO free list pops them in reverse
		}
	}
}

func pagedLogitsTableAscending(table []int) bool {
	for i := 1; i < len(table); i++ {
		if table[i] < table[i-1] {
			return false
		}
	}
	return true
}

func pagedLogitsMirror(pool *PagedKVPool, c *KVCache) *PagedKV {
	nL, w := pool.nLayers, c.kvStride()
	s := pool.NewSequence()
	for pos := 0; pos < c.Len(); pos++ {
		k := make([][]float32, nL)
		kraw := make([][]float32, nL)
		v := make([][]float32, nL)
		for l := 0; l < nL; l++ {
			k[l] = append([]float32(nil), c.K[l][pos*w:(pos+1)*w]...)
			kraw[l] = append([]float32(nil), c.Kraw[l][pos*w:(pos+1)*w]...)
			v[l] = append([]float32(nil), c.V[l][pos*w:(pos+1)*w]...)
		}
		s.AppendRaw(k, kraw, v)
	}
	return s
}

func TestPagedGatherLogitsBitIdenticalToContiguous(t *testing.T) {
	cfg := pagedLogitsCfg()
	m := NewSynthetic(cfg)

	prompt := []int{3, 17, 5, 23, 41, 2, 19, 8, 11} // 9 tokens -> 3 paged blocks at blockTokens=4

	cs := m.NewSession()
	wantFirst := cs.Prefill(prompt)

	pool := NewPagedKVPoolWithRaw(cfg, 4)
	pagedLogitsChurn(pool)
	seq := pagedLogitsMirror(pool, cs.Cache)
	if pagedLogitsTableAscending(seq.table) {
		t.Fatalf("weak setup: page table %v is physically contiguous; the gather must cross non-contiguous blocks", seq.table)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		assertFloat32BitsEqual(t, "gather K l"+itoa(l), cs.Cache.K[l], seq.GatherK(l))
		assertFloat32BitsEqual(t, "gather V l"+itoa(l), cs.Cache.V[l], seq.GatherV(l))
		assertFloat32BitsEqual(t, "gather Kraw l"+itoa(l), cs.Cache.Kraw[l], seq.GatherKraw(l))
	}

	ps := &Session{M: m, Cache: seq.ToKVCache(cfg)}
	if ps.Cache.Len() != cs.Cache.Len() {
		t.Fatalf("materialized len %d != contiguous len %d", ps.Cache.Len(), cs.Cache.Len())
	}

	tok := argmaxF32(wantFirst)
	for step := 0; step < 6; step++ {
		want := cs.Step(tok)
		got := ps.Step(tok)
		assertFloat32BitsEqual(t, "decode logits step "+itoa(step), want, got)
		tok = argmaxF32(want)
	}
}
