package model

func (s *ggufExpertSource) adviseRange(name string, e int, advice PageAdvice) bool {
	if s == nil {
		return false
	}
	data, ok := s.mappedData()
	if !ok {
		return false
	}
	entry, ok := s.tensors[name]
	if !ok || e < 0 || e >= entry.desc.Experts {
		return false
	}
	start := entry.desc.Offset + int64(e)*entry.stride
	end := start + entry.stride
	if start < 0 || end < start || end > int64(len(data)) {
		return false
	}
	return madviseAdvice(data, int(start), int(entry.stride), advice)
}

func (s *ggufExpertSource) mappedData() ([]byte, bool) {
	if s == nil || s.page == nil {
		return nil, false
	}
	st := s.page
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.mode != PageCacheMapped || st.data == nil {
		return nil, false
	}
	return st.data, true
}
