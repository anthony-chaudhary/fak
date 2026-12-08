package model

func (s *Session) requireErgoSession() {
	if s.Metal || s.MetalQ4K || s.PrecisionPolicy != nil {
		panic("model: Ergo Session: Metal/PrecisionPolicy paths are unwired " +
			"(CPU resident or compute.Backend matmul offload only)")
	}
	if s.Backend != nil {
		s.ensureOpenBackendSession()
	}
}

func (s *Session) ergoMatKernel() matKernel {
	return s.glmDsaMatKernel()
}

func (s *Session) ergoEmbed(id int) []float32 {
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	if m.Q2KEmbedding != nil {
		x := make([]float32, H)
		if err := m.Q2KEmbedding.GatherRow(id, x, cfg.embedScale()); err != nil {
			panic(err)
		}
		return x
	}
	embed := m.embedRows()
	x := append([]float32(nil), embed[id*H:(id+1)*H]...)
	scaleEmbedInPlace(x, cfg)
	return x
}

func (s *Session) tokenHiddenErgo(id, pos int) []float32 {
	m, cfg := s.M, s.M.Cfg
	x := s.ergoEmbed(id)
	mat := s.ergoMatKernel()
	for l := 0; l < cfg.NumLayers; l++ {
		cos, sin := ropeRowForLayer(cfg, l, pos)
		x = s.blockStep(l, pos, x, cos, sin, mat)
	}
	s.Cache.appendPosition(pos, id)
	if s.ergoLRU != nil {
		s.ergoLRU.endToken()
	}
	s.rememberTargetHidden(pos, id, x)
	if r, ok := s.Backend.(interface{ Recycle() }); ok {
		r.Recycle()
	}
	return m.finalNorm(x)
}

func (s *Session) ergoHead(xf []float32) []float32 {
	if s.Backend != nil {
		return s.glmDsaHead(xf)
	}
	return s.headResident(xf)
}
