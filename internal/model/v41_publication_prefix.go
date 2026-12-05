package model

type v41PublicationPrefix struct {
	kv, index           map[v41AttentionPublicationKey][]float32
	kvBytes, indexBytes int64
}

func (s *V41AttentionState) sealPublications() {
	if s == nil || s.kvPublications == nil || s.indexPublications == nil ||
		s.kvPublishedEnd == nil || s.indexPublishedEnd == nil {
		return // Preserve malformed/absent stores and their existing refusals.
	}
	if len(s.kvPublications) == 0 && len(s.indexPublications) == 0 {
		return
	}
	kv, index := s.kvPublications, s.indexPublications
	if s.publicationPrefix != nil {
		kv = mergeV41PublicationMaps(s.publicationPrefix.kv, kv)
		index = mergeV41PublicationMaps(s.publicationPrefix.index, index)
	}
	next := &v41PublicationPrefix{
		kv: kv, index: index,
		kvBytes: v41PublicationBytes(kv), indexBytes: v41PublicationBytes(index),
	}
	mutableKV := make(map[v41AttentionPublicationKey][]float32)
	mutableIndex := make(map[v41AttentionPublicationKey][]float32)
	s.publicationPrefix = next
	s.kvPublications, s.indexPublications = mutableKV, mutableIndex
}

func mergeV41PublicationMaps(base, overlay map[v41AttentionPublicationKey][]float32) map[v41AttentionPublicationKey][]float32 {
	out := make(map[v41AttentionPublicationKey][]float32, len(base)+len(overlay))
	for key, row := range base {
		out[key] = row
	}
	for key, row := range overlay {
		out[key] = row
	}
	return out
}

func (s *V41AttentionState) kvPublication(key v41AttentionPublicationKey) ([]float32, bool) {
	if s == nil || s.kvPublications == nil {
		return nil, false
	}
	if row, ok := s.kvPublications[key]; ok {
		return row, true
	}
	if s.publicationPrefix != nil {
		row, ok := s.publicationPrefix.kv[key]
		return row, ok
	}
	return nil, false
}

func (s *V41AttentionState) indexPublication(key v41AttentionPublicationKey) ([]float32, bool) {
	if s == nil || s.indexPublications == nil {
		return nil, false
	}
	if row, ok := s.indexPublications[key]; ok {
		return row, true
	}
	if s.publicationPrefix != nil {
		row, ok := s.publicationPrefix.index[key]
		return row, ok
	}
	return nil, false
}

func cloneV41PublicationView(base, overlay map[v41AttentionPublicationKey][]float32) map[v41AttentionPublicationKey][]float32 {
	if overlay == nil {
		return nil
	}
	out := cloneV41PublicationRows(base)
	if out == nil {
		out = make(map[v41AttentionPublicationKey][]float32, len(overlay))
	}
	for key, row := range overlay {
		out[key] = append([]float32(nil), row...)
	}
	return out
}

func v41PublicationViewBytes(base map[v41AttentionPublicationKey][]float32, baseBytes int64, overlay map[v41AttentionPublicationKey][]float32) int64 {
	if overlay == nil {
		return 0
	}
	bytes := baseBytes
	for key, row := range overlay {
		bytes += int64(len(row)) * 4
		if previous, ok := base[key]; ok {
			bytes -= int64(len(previous)) * 4
		}
	}
	return bytes
}
