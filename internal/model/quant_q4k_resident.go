package model

func IsQuantWeight(name string) bool { return isQuantWeight(name) }

func (m *Model) HasQ4K(name string) bool { return m.q4kw != nil && m.q4kw[name] != nil }
func (m *Model) HasQ8(name string) bool  { return m.q8w != nil && m.q8w[name] != nil }

func (m *Model) Q4KRaw(name string) ([]byte, bool) {
	if m.q4kw == nil {
		return nil, false
	}
	qt := m.q4kw[name]
	if qt == nil {
		return nil, false
	}
	return qt.raw, true
}
func (m *Model) q4kHeadName() string {
	if _, ok := m.q4kw["lm_head.weight"]; ok {
		return "lm_head.weight"
	}
	return "model.embed_tokens.weight"
}

func (m *Model) kqHeadName() string {
	if m.kqw != nil && m.kqw["lm_head.weight"] != nil {
		return "lm_head.weight"
	}
	if m.tiedQ6KHead() != nil {
		return tiedEmbeddingName
	}
	return ""
}

func (s *Session) headKQuant(xf []float32) []float32 {
	y, t := s.headLogitsBuf()
	name := s.M.kqHeadName()
	qt := s.M.kqw[name]
	s.kQuantMatRowsIntoDispatch(name, qt, s.M.prismProjectInput(name, xf), y)
	logitScaleInPlace(y, s.M.Cfg)
	s.phaseEnd("lm_head_kquant", t)
	return y
}

// headQ4K applies the resident Q4_K LM head to a post-final-norm hidden vector.
func (s *Session) headQ4K(xf []float32) []float32 {
	y, t := s.headLogitsBuf()
	qt := s.M.q4khead
	if qt == nil {
		qt = s.M.q4kw[s.M.q4kHeadName()]
	}
	q4kMatRowsInto(qt, s.M.prismProjectInput(s.M.q4kHeadName(), xf), y)
	logitScaleInPlace(y, s.M.Cfg)
	s.phaseEnd("lm_head_q4k", t)
	return y
}

func (s *Session) headQ2(xf []float32) []float32 {
	y, t := s.headLogitsBuf()
	name := s.M.residentHeadName()
	q2MatRowsInto(s.M.q2w[name], s.M.prismProjectInput(name, xf), y)
	logitScaleInPlace(y, s.M.Cfg)
	s.phaseEnd("lm_head_q2", t)
	return y
}

func (s *Session) headResident(xf []float32) []float32 {
	m := s.M
	if m.q4khead != nil || m.q4kw[m.q4kHeadName()] != nil {
		return s.headQ4K(xf)
	}
	if m.kqHeadName() != "" {
		return s.headKQuant(xf)
	}
	if m.q2w[m.residentHeadName()] != nil {
		return s.headQ2(xf)
	}
	if m.q4head != nil {
		return s.headQ4(xf)
	}
	if _, hasQ8 := m.q8w[m.headName()]; hasQ8 || m.q8head != nil {
		return s.headQ(xf)
	}
	if m.hasGPTQ("lm_head.weight") {
		return s.headGPTQ(xf)
	}
	return s.head(xf)
}
