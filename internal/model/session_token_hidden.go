package model

func (s *Session) tokenHidden(id, pos int) (out []float32) {
	if s.Quant {
		return s.tokenHiddenQ(id, pos)
	}
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	var x []float32
	if m.Q2KEmbedding != nil {
		x = make([]float32, H)
		if err := m.Q2KEmbedding.GatherRow(id, x, cfg.embedScale()); err != nil {
			panic(err)
		}
	} else {
		embed := m.embedRows()
		x = append([]float32(nil), embed[id*H:(id+1)*H]...)
		scaleEmbedInPlace(x, cfg) // Gemma sqrt(hidden); no-op for Llama
	}
	return s.tokenHiddenRow(id, pos, x)
}

func (s *Session) tokenHiddenRow(lineageID, pos int, x []float32) (out []float32) {
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	tap := s.activeTap()
	if tap != nil && !tap.wants(pos) {
		tap = nil
	}
	prevTap := s.tapActive
	s.tapActive = tap
	defer func() { s.tapActive = prevTap }()

	for l := 0; l < cfg.NumLayers; l++ {
		cos, sin := ropeRowForLayer(cfg, l, pos)
		x = s.blockStep(l, pos, x, cos, sin, f32Kernel{m})
		if capture := s.qwen35TargetLayerCapture; capture != nil {
			capture.record(lineageID, pos, l, x)
		}
	}
	s.Cache.appendPosition(pos, lineageID)
	if tap != nil {
		tap.writeMeta(cfg, H, pos)
	}
	s.rememberTargetHidden(pos, lineageID, x)
	out = m.finalNorm(x)
	return out
}
