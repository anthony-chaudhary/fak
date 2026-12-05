package model

type v41StepStats struct {
	LayerCalls       int
	LayersRolledBack int
	Committed        bool
}

func (m *Model) forwardV41Step(id int, st *v41ForwardState, scratch *v41ProjScratch) ([]float32, v41StepStats, error) {
	return m.forwardV41StepCore(id, st, scratch, false, true)
}

func (m *Model) forwardV41StepAdmitted(id int, st *v41ForwardState, scratch *v41ProjScratch) ([]float32, v41StepStats, error) {
	return m.forwardV41StepCore(id, st, scratch, true, true)
}

func (m *Model) forwardV41StepCore(id int, st *v41ForwardState, scratch *v41ProjScratch, admitted, wantLogits bool) (logits []float32, stats v41StepStats, err error) {
	var tx *v41StepTransaction
	if admitted {
		tx, err = m.beginV41StepAdmitted(id, st, scratch)
	} else {
		tx, err = m.beginV41Step(id, st, scratch)
	}
	if err != nil {
		return nil, tx.stats, err
	}
	defer tx.abort()
	for tx.nextLayer < tx.layers {
		if err := tx.advanceLayer(); err != nil {
			return nil, tx.stats, err
		}
	}
	if !wantLogits {
		err = tx.finalizeNoLogits()
		return nil, tx.stats, err
	}
	logits, err = tx.finalize()
	return logits, tx.stats, err
}

type v41StepPublicationUndo struct {
	rows   map[v41AttentionPublicationKey][]float32
	ends   map[int]int
	key    v41AttentionPublicationKey
	row    []float32
	end    int
	rowSet bool
	endSet bool
}

func stageV41StepPublication(rows map[v41AttentionPublicationKey][]float32, ends map[int]int, layer int) v41StepPublicationUndo {
	end, endSet := ends[layer]
	key := v41AttentionPublicationKey{sourceLayer: layer, start: end, end: end + 1}
	row, rowSet := rows[key]
	return v41StepPublicationUndo{rows: rows, ends: ends, key: key, row: row, end: end, rowSet: rowSet, endSet: endSet}
}

func (s v41StepPublicationUndo) restore() {
	if s.rowSet {
		s.rows[s.key] = s.row
	} else {
		delete(s.rows, s.key)
	}
	if s.endSet {
		s.ends[s.key.sourceLayer] = s.end
	} else {
		delete(s.ends, s.key.sourceLayer)
	}
}

type v41StepRegistryUndo struct {
	state          *V41AttentionState
	kv, index      []v41StepPublicationUndo
	topk           [][]int32
	topkRatio      int
	topkSet        bool
	candidates     []bool
	candidateRatio int
	candidatesSet  bool
}

func stageV41StepRegistry(state *V41AttentionState, layers int) v41StepRegistryUndo {
	u := v41StepRegistryUndo{
		state: state,
		kv:    make([]v41StepPublicationUndo, layers),
		index: make([]v41StepPublicationUndo, layers),
		topk:  state.topk, topkRatio: state.topkRatio, topkSet: state.topkSet,
		candidates: state.candidates, candidateRatio: state.candidateRatio, candidatesSet: state.candidatesSet,
	}
	for layer := 0; layer < layers; layer++ {
		u.kv[layer] = stageV41StepPublication(state.kvPublications, state.kvPublishedEnd, layer)
		u.index[layer] = stageV41StepPublication(state.indexPublications, state.indexPublishedEnd, layer)
	}
	return u
}

func (u v41StepRegistryUndo) restore() {
	for layer := len(u.kv) - 1; layer >= 0; layer-- {
		u.kv[layer].restore()
		u.index[layer].restore()
	}
	u.state.topk, u.state.topkRatio, u.state.topkSet = u.topk, u.topkRatio, u.topkSet
	u.state.candidates, u.state.candidateRatio, u.state.candidatesSet = u.candidates, u.candidateRatio, u.candidatesSet
}

type v41StepRegistryView struct {
	topk           [][]int32
	topkRatio      int
	topkSet        bool
	candidates     []bool
	candidateRatio int
	candidatesSet  bool
}

func captureV41StepRegistryView(s *V41AttentionState) v41StepRegistryView {
	if s == nil {
		return v41StepRegistryView{}
	}
	return v41StepRegistryView{s.topk, s.topkRatio, s.topkSet, s.candidates, s.candidateRatio, s.candidatesSet}
}

func (v v41StepRegistryView) restore(s *V41AttentionState) {
	if s == nil {
		return
	}
	s.topk, s.topkRatio, s.topkSet = v.topk, v.topkRatio, v.topkSet
	s.candidates, s.candidateRatio, s.candidatesSet = v.candidates, v.candidateRatio, v.candidatesSet
}

func (u *v41StepRegistryUndo) stageLayer(layer int) {
	u.kv[layer] = stageV41StepPublication(u.state.kvPublications, u.state.kvPublishedEnd, layer)
	u.index[layer] = stageV41StepPublication(u.state.indexPublications, u.state.indexPublishedEnd, layer)
}
