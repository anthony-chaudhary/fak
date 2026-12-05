package model

import "github.com/anthony-chaudhary/fak/internal/cachemeta"

const (
	planeK    = 0
	planeV    = 1
	planeKraw = 2
)

func NewPagedKVPoolWithRaw(cfg Config, blockTokens int) *PagedKVPool {
	p := NewPagedKVPool(cfg, blockTokens)
	p.planes = 3
	return p
}

func (p *PagedKVPool) SupportsRaw() bool { return p.planes >= 3 }

func (s *PagedKV) AppendRaw(k, kraw, v [][]float32) {
	if !s.pool.SupportsRaw() {
		panic("model: PagedKV.AppendRaw requires a NewPagedKVPoolWithRaw pool (no Kraw plane)")
	}
	s.appendPlanes([][][]float32{k, v, kraw})
}

func (s *PagedKV) AppendLayerRaw(layer int, k, kraw, v []float32) {
	if !s.pool.SupportsRaw() {
		panic("model: PagedKV.AppendLayerRaw requires a NewPagedKVPoolWithRaw pool (no Kraw plane)")
	}
	s.appendLayerPlanes(layer, [][]float32{k, v, kraw})
}

func (s *PagedKV) GatherKraw(layer int) []float32 { return s.gather(layer, planeKraw) }

func (s *PagedKV) Evict(from, n int, cfg Config) int {
	if !s.pool.SupportsRaw() {
		panic("model: PagedKV.Evict requires a NewPagedKVPoolWithRaw pool (no Kraw plane to re-rotate from)")
	}
	if from < 0 || n <= 0 || from >= s.nTokens {
		return 0
	}
	end := s.nTokens
	if n < s.nTokens-from {
		end = from + n
	}
	nL, stride := s.pool.nLayers, s.pool.stride

	// Gather the whole sequence out first (read-only — safe even if blocks are COW-shared).
	K := make([][]float32, nL)
	Kraw := make([][]float32, nL)
	V := make([][]float32, nL)
	for l := 0; l < nL; l++ {
		K[l] = s.GatherK(l)
		Kraw[l] = s.GatherKraw(l)
		V[l] = s.GatherV(l)
	}

	// Survivor logical positions, in order: [0,from) then [end,nTokens).
	survivors := make([]int, 0, s.nTokens-(end-from))
	for p := 0; p < from; p++ {
		survivors = append(survivors, p)
	}
	for p := end; p < s.nTokens; p++ {
		survivors = append(survivors, p)
	}

	s.Free()
	row := func(src []float32, pos int) []float32 {
		return append([]float32(nil), src[pos*stride:(pos+1)*stride]...)
	}
	for i, op := range survivors {
		k := make([][]float32, nL)
		kraw := make([][]float32, nL)
		v := make([][]float32, nL)
		for l := 0; l < nL; l++ {
			kraw[l] = row(Kraw[l], op)
			v[l] = row(V[l], op)
			if op == i {
				k[l] = row(K[l], op)
			} else {
				// Shifted survivor: re-derive K from pre-RoPE Kraw in ONE rotation at new pos i.
				k[l] = reropeRowFromRaw(cfg, l, i, kraw[l])
			}
		}
		s.AppendRaw(k, kraw, v)
	}
	return end - from
}

func (s *PagedKV) EvictGoverned(from, n int, cfg Config, target cachemeta.EntryID, gov cachemeta.KVGovernance) (int, cachemeta.KVEvictionAttestation) {
	att := cachemeta.DefaultKVGovernanceReferee.AttestEviction(cachemeta.ExternalInvalidateKVSpan, target, cachemeta.KVEvictionScopeExactSpan, true, "", gov)
	if !att.RefereeAdmitted {
		return 0, att
	}
	removed := s.Evict(from, n, cfg)
	return removed, att
}

func reropeRowFromRaw(cfg Config, l, pos int, kraw []float32) []float32 {
	out := append([]float32(nil), kraw...)
	if cfg.Alibi {
		return out
	}
	hd, nKV := cfg.HeadDim, cfg.NumKVHeads
	cos, sin := ropeRowForLayer(cfg, l, pos)
	for h := 0; h < nKV; h++ {
		applyRopeRow(out[h*hd:(h+1)*hd], cos, sin)
	}
	return out
}
