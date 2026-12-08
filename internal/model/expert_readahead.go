package model

import (
	"fmt"
	"sort"
	"sync"
)

var (
	crossLayerGatePrefetchMu      sync.Mutex
	crossLayerGatePrefetchEnabled bool
)

func SetCrossLayerGatePrefetch(on bool) {
	crossLayerGatePrefetchMu.Lock()
	crossLayerGatePrefetchEnabled = on
	crossLayerGatePrefetchMu.Unlock()
}

// crossLayerGatePrefetchOn reports the current opt-in under the same lock.
func crossLayerGatePrefetchOn() bool {
	crossLayerGatePrefetchMu.Lock()
	on := crossLayerGatePrefetchEnabled
	crossLayerGatePrefetchMu.Unlock()
	return on
}

type CrossLayerPrefetchStats struct {
	Predicted   int   `json:"predicted"` // total predicted expert slots across layers
	Actual      int   `json:"actual"`    // total realized activated expert slots
	Hits        int   `json:"hits"`      // predicted intersect actual (per slot)
	HintedBytes int64 `json:"hinted_bytes,omitempty"`
	HashRouted  int   `json:"hash_routed,omitempty"`
}

func (s CrossLayerPrefetchStats) Precision() float64 {
	if s.Predicted == 0 {
		return 0
	}
	return float64(s.Hits) / float64(s.Predicted)
}

func (s CrossLayerPrefetchStats) Recall() float64 {
	if s.Actual == 0 {
		return 0
	}
	return float64(s.Hits) / float64(s.Actual)
}

var crossLayerGateState = struct {
	mu      sync.Mutex
	stats   map[*Session]CrossLayerPrefetchStats
	pending map[*Session]map[int]map[int]struct{}
}{
	stats:   map[*Session]CrossLayerPrefetchStats{},
	pending: map[*Session]map[int]map[int]struct{}{},
}

func CrossLayerPrefetchStatsFor(s *Session) CrossLayerPrefetchStats {
	if s == nil {
		return CrossLayerPrefetchStats{}
	}
	crossLayerGateState.mu.Lock()
	defer crossLayerGateState.mu.Unlock()
	return crossLayerGateState.stats[s]
}

func ResetCrossLayerPrefetchStats(s *Session) {
	if s == nil {
		return
	}
	crossLayerGateState.mu.Lock()
	delete(crossLayerGateState.stats, s)
	delete(crossLayerGateState.pending, s)
	crossLayerGateState.mu.Unlock()
}

// addCrossLayerPrefetchStats adds delta's HintedBytes and HashRouted to s's ledger.
func addCrossLayerPrefetchStats(s *Session, delta CrossLayerPrefetchStats) {
	if s == nil {
		return
	}
	crossLayerGateState.mu.Lock()
	st := crossLayerGateState.stats[s]
	st.HintedBytes += delta.HintedBytes
	st.HashRouted += delta.HashRouted
	crossLayerGateState.stats[s] = st
	crossLayerGateState.mu.Unlock()
}

func predictNextLayerExperts(m *Model, layer int, xn any, mat matKernel) []routePick {
	if m == nil || !crossLayerGatePrefetchOn() {
		return nil
	}
	if layer+1 >= m.Cfg.NumLayers || m.Cfg.isGPTOSS() || !routedExpertKQuantActive(mat) {
		return nil
	}
	E, K := m.Cfg.NumExperts, m.Cfg.NumExpertsPerTok
	if E <= 0 || K <= 0 {
		return nil
	}
	logits := mat.mul(routerName(layer+1), xn, E, m.Cfg.HiddenSize)
	if len(logits) < E {
		return nil
	}
	idx := make([]int, E)
	for e := range idx {
		idx[e] = e
	}
	sort.SliceStable(idx, func(a, b int) bool {
		return logits[idx[a]] > logits[idx[b]]
	})
	if K > E {
		K = E
	}
	picks := make([]routePick, K)
	for i := 0; i < K; i++ {
		picks[i] = routePick{expert: idx[i], weight: logits[idx[i]]}
	}
	return picks
}

func (s *Session) prefetchNextLayerGateExperts(layer int, predicted []routePick) {
	if s == nil || s.M == nil || len(predicted) == 0 || s.ExpertRingBytes <= 0 || s.ExpertPrefetch == ExpertPrefetchOnDemand {
		return
	}
	target := layer + 1
	r := s.routedExpertRing(expertRingProbeName(s.M.Cfg, target, predicted[0].expert))
	if r == nil {
		return
	}

	plans := make([]activatedExpertPlan, 0, len(predicted))
	for _, pk := range predicted {
		if s.expertSpilledTransient(expertRingProbeName(s.M.Cfg, target, pk.expert)) {
			continue // a graded spilled layer never enters the device ring, not even as a hint (#ds41 ncpumoe)
		}
		ws, ok := s.activatedExpertWeights(target, pk.expert)
		if !ok {
			continue
		}
		p := activatedExpertPlan{expert: pk.expert, stage: make([]activatedExpertStage, len(ws))}
		for i, w := range ws {
			key, mk, dt, b, ok := w.ringStaging()
			if !ok || b <= 0 {
				p.bytes = -1
				break
			}
			p.stage[i].key, p.stage[i].mk, p.stage[i].dt, p.stage[i].bytes = key, mk, dt, b
			p.bytes += b
		}
		if p.bytes <= 0 {
			continue
		}
		plans = append(plans, p)
	}
	if len(plans) == 0 {
		return
	}

	recordCrossLayerPrediction(s, target, predicted)

	// Under a shared ring every ring touch runs inside one span; reentrant, and a no-op privately.
	release := s.ringEnter(r)
	defer release()

	r.prefetching = true
	defer func() { r.prefetching = false }()

	budget := r.budget()
	var reserved int64
	for _, p := range plans {
		if reserved+p.bytes > budget {
			break
		}
		pinned := r.isExpertPinned(target, p.expert)
		staged := 0
		for _, d := range p.stage {
			if r.isResident(d.key) {
				staged++
				continue
			}
			if _, ok := r.stage(d.key, d.mk, d.dt, d.bytes, pinned); !ok {
				break
			}
			r.prefetched++
			staged++
		}
		if staged < len(p.stage) {
			break
		}
		reserved += p.bytes
	}
}

func (s *Session) recordNextLayerActual(layer int, actual []routePick) {
	if s == nil {
		return
	}
	actualSet := make(map[int]struct{}, len(actual))
	for _, pk := range actual {
		actualSet[pk.expert] = struct{}{}
	}

	crossLayerGateState.mu.Lock()
	defer crossLayerGateState.mu.Unlock()
	byLayer := crossLayerGateState.pending[s]
	predicted, ok := byLayer[layer]
	if !ok {
		return
	}
	delete(byLayer, layer)
	if len(byLayer) == 0 {
		delete(crossLayerGateState.pending, s)
	}

	st := crossLayerGateState.stats[s]
	st.Predicted += len(predicted)
	st.Actual += len(actualSet)
	for e := range predicted {
		if _, hit := actualSet[e]; hit {
			st.Hits++
		}
	}
	crossLayerGateState.stats[s] = st
}

func recordCrossLayerPrediction(s *Session, target int, predicted []routePick) {
	set := make(map[int]struct{}, len(predicted))
	for _, pk := range predicted {
		set[pk.expert] = struct{}{}
	}
	crossLayerGateState.mu.Lock()
	defer crossLayerGateState.mu.Unlock()
	byLayer := crossLayerGateState.pending[s]
	if byLayer == nil {
		byLayer = map[int]map[int]struct{}{}
		crossLayerGateState.pending[s] = byLayer
	}
	byLayer[target] = set
}

func (sf *safetensorsFile) expertSliceBounds(base int64, e, expertCount int, stride int64) (start, end int64, err error) {
	if e < 0 || expertCount <= 0 || e >= expertCount {
		return 0, 0, fmt.Errorf("model: expert %d out of range [0,%d)", e, expertCount)
	}
	if base < 0 || stride <= 0 {
		return 0, 0, fmt.Errorf("model: invalid expert slice base=%d stride=%d", base, stride)
	}
	start = base + int64(e)*stride
	end = start + stride
	if end < start || start < sf.dataBase || end > sf.size {
		return 0, 0, fmt.Errorf("model: expert slice [%d,%d) outside data region [%d,%d)", start, end, sf.dataBase, sf.size)
	}
	return start, end, nil
}

func (sf *safetensorsFile) readExpertSlice(base int64, e, expertCount int, stride int64) ([]byte, error) {
	start, end, err := sf.expertSliceBounds(base, e, expertCount, stride)
	if err != nil {
		return nil, err
	}
	if sf.data != nil {
		return sf.data[start:end:end], nil
	}
	b := make([]byte, end-start)
	if _, err := sf.r.ReadAt(b, start); err != nil {
		return nil, fmt.Errorf("model: expert slice read: %w", err)
	}
	return b, nil
}

func (sf *safetensorsFile) willneedExpertSlice(base int64, e, expertCount int, stride int64) bool {
	if sf.data == nil {
		return false
	}
	start, end, err := sf.expertSliceBounds(base, e, expertCount, stride)
	if err != nil || end > int64(len(sf.data)) {
		return false
	}
	return madviseWillneed(sf.data, int(start), int(end-start))
}

func crossLayerGatePrefetch(m *Model, layer int, picks []routePick, xn any, mat matKernel) {
	if m == nil || !crossLayerGatePrefetchOn() {
		return
	}
	var sess *Session
	switch mk := mat.(type) {
	case sessionQ4KKernel:
		sess = mk.s
	case backendKernel:
		sess = mk.s
	}
	if sess == nil {
		return
	}
	sess.recordNextLayerActual(layer, picks)
	sess.prefetchNextLayerGateExperts(layer, predictNextLayerExperts(m, layer, xn, mat))
}
