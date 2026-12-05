package model

func (s *Session) v41HoldResidentExpertTriple(gate, up, down string) func() {
	if s == nil || s.expertRing == nil {
		return func() {}
	}
	r := s.expertRing
	done := s.ringEnter(r)
	defer done()
	names := [3]string{gate, up, down}
	var held [3]string
	n := 0
	for _, name := range names {
		if w, ok := s.resolveExpertWeight(name); ok && r.isResident(w.halKey()) {
			held[n] = w.halKey()
			n++
		}
	}
	if n == 0 || !s.v41RoutedLayerRingFits(r, [][3]string{names}) {
		return func() {}
	}
	for _, key := range held[:n] {
		r.hold(key)
	}
	return func() {
		done := s.ringEnter(r)
		defer done()
		for n > 0 {
			n--
			r.release(held[n])
		}
	}
}
