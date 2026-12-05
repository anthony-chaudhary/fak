package model

func (s *v41ProjScratch) v41LayerCacheGet(name string) ([]float32, bool) {
	if s == nil || s.layerExperts == nil {
		return nil, false
	}
	w, ok := s.layerExperts[name]
	if !ok {
		return nil, false
	}
	s.v41LayerCacheTouch(name)
	return w, true
}

func (s *v41ProjScratch) v41LayerCacheTouch(name string) {
	if s == nil || len(s.layerExpertFIFO) == 0 {
		return
	}
	if s.layerExpertFIFO[len(s.layerExpertFIFO)-1] == name {
		return
	}
	for i, v := range s.layerExpertFIFO {
		if v == name {
			s.layerExpertFIFO = append(s.layerExpertFIFO[:i], s.layerExpertFIFO[i+1:]...)
			s.layerExpertFIFO = append(s.layerExpertFIFO, name)
			return
		}
	}
}

func (s *v41ProjScratch) v41LayerCachePut(name string, w []float32) {
	if s == nil || s.expertLayerCacheBytes <= 0 || len(w) == 0 {
		return
	}
	sz := int64(len(w)) * 4
	if sz > s.expertLayerCacheBytes {
		return
	}
	if s.layerExperts == nil {
		s.layerExperts = map[string][]float32{}
	}
	if _, dup := s.layerExperts[name]; dup {
		// Already resident: refresh recency, do not double-count bytes.
		s.v41LayerCacheTouch(name)
		return
	}
	for s.layerExpertBytes+sz > s.expertLayerCacheBytes && len(s.layerExpertFIFO) > 0 {
		old := s.layerExpertFIFO[0]
		s.layerExpertFIFO = s.layerExpertFIFO[1:]
		if prev, ok := s.layerExperts[old]; ok {
			s.layerExpertBytes -= int64(len(prev)) * 4
			delete(s.layerExperts, old)
		}
	}
	s.layerExperts[name] = w
	s.layerExpertFIFO = append(s.layerExpertFIFO, name)
	s.layerExpertBytes += sz
}

func (s *v41ProjScratch) v41LayerCacheReset() {
	if s == nil {
		return
	}
	s.layerExperts = nil
	s.layerExpertFIFO = nil
	s.layerExpertBytes = 0
}

func (s *v41ProjScratch) v41SizeExpertLayerBudget(m *Model) {
	if s.expertLayerCacheBytes != 0 {
		return
	}
	if v41TestLayerCacheBudgetOverride > 0 {
		s.expertLayerCacheBytes = v41TestLayerCacheBudgetOverride
	} else {
		s.expertLayerCacheBytes = m.v41LayerExpertCacheBudget()
	}
}
