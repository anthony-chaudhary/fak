package model

import "github.com/anthony-chaudhary/fak/internal/compute"

func (s *Session) v41RoutedPrefetchMisses(names [][3]string) []string {
	if s == nil || s.M == nil || s.M.expertCheckpoint == nil {
		return nil
	}
	misses := make([]string, 0, 3*len(names))
	for _, triple := range names {
		for _, name := range triple {
			w, ok := s.resolveExpertWeight(name)
			if !ok || w.ck == nil {
				continue
			}
			if r := s.routedExpertRing(name); r != nil {
				done := s.ringEnter(r)
				resident := r.isResident(w.ck.key)
				done()
				if resident {
					continue
				}
			}
			misses = append(misses, name)
		}
	}
	return misses
}

func (s *Session) prefetchV41RoutedPicks(names [][3]string) (int, func()) {
	misses := s.v41RoutedPrefetchMisses(names)
	if len(misses) == 0 {
		return 0, func() {}
	}
	return s.M.expertCheckpoint.prefetchJoined(misses)
}

func (s *Session) readAheadV41RoutedPicks(r *pagedRing, names [][3]string) {
	if s == nil || s.M == nil || s.M.expertCheckpoint == nil || r == nil ||
		s.ExpertPrefetch == ExpertPrefetchOnDemand || s.M.Cfg.ActGeluTanh || s.M.Cfg.ActGeluErf {
		return
	}
	for _, triple := range names {
		for _, name := range triple {
			w, ok := s.resolveExpertWeight(name)
			if !ok || w.ck == nil || !expertReadAheadDtypeEnabled(w.ck.dt) ||
				!compute.BackendSupportsDeviceWeightDtype(s.Backend, w.ck.dt) ||
				s.M.has(name[:len(name)-len("weight")]+"bias") {
				return
			}
		}
	}
	if expertMappedReadaheadQualification {
		var misses []string
		for _, triple := range names {
			for _, name := range triple {
				w, _ := s.resolveExpertWeight(name)
				if !r.isResident(w.ck.key) {
					misses = append(misses, name)
				}
			}
		}
		s.M.expertCheckpoint.readAheadCoalesced(misses)
		return
	}
	seen := make(map[string]bool, 3*len(names))
	for _, triple := range names {
		for _, name := range triple {
			if seen[name] {
				continue
			}
			seen[name] = true
			w, _ := s.resolveExpertWeight(name)
			if !r.isResident(w.ck.key) {
				s.M.expertCheckpoint.readAhead(name)
			}
		}
	}
}
