package model

import "os"

const v41CrossLayerPrefetchEnv = "FAK_V41_XLAYER_PREFETCH"

func (s *Session) v41CrossLayerPrefetchEnabled() bool {
	if s == nil || s.ExpertPrefetch == ExpertPrefetchOnDemand {
		return false
	}
	return s.ExpertPrefetch == ExpertPrefetchCrossLayer || os.Getenv(v41CrossLayerPrefetchEnv) == "1"
}

func (s *Session) v41CrossLayerPrefetch(layer int, picks []routePick, x []float32) {
	if s == nil || s.M == nil {
		return
	}
	s.recordNextLayerActual(layer, picks)
	next := layer + 1
	if next >= s.M.Cfg.NumLayers {
		return
	}
	if s.M.v41HashRoutedLayer(next) {
		addCrossLayerPrefetchStats(s, CrossLayerPrefetchStats{HashRouted: 1})
		return
	}
	s.v41HintPredictedPicks(next, s.M.v41PredictLayerPicks(next, x))
}

func (m *Model) v41HashRoutedLayer(layer int) bool {
	_, ok := m.manifest[v4HashTensorName(layer)]
	return ok
}

func (m *Model) v41PredictLayerPicks(layer int, x []float32) []routePick {
	cfg := m.Cfg
	E, H := cfg.NumExperts, cfg.HiddenSize
	if E <= 0 || H <= 0 || len(x) != H {
		return nil
	}
	name := layerName(layer, "ffn.gate.weight")
	if out, in, ok := m.residentShape(name); !ok || out != E || in != H {
		return nil
	}
	routeCfg, err := v41RouterConfigFullGeometry(cfg)
	if err != nil {
		return nil
	}
	var bias []float32
	if m.has(m.v41LeafName(layer, v41LeafGateBias)) {
		bias = m.v41LeafTensor(layer, v41LeafGateBias)
	}
	picks, err := v41RouteForGeometry(m.residentMatRows(name, x, E, H), bias, routeCfg, true)
	if err != nil {
		return nil
	}
	return picks
}

func (s *Session) v41HintPredictedPicks(target int, predicted []routePick) {
	if s == nil || s.M == nil || len(predicted) == 0 {
		return
	}
	recordCrossLayerPrediction(s, target, predicted)
	if s.ExpertRingBytes <= 0 {
		return
	}
	names := make([][3]string, len(predicted))
	for slot, pick := range predicted {
		if routed := s.M.v41RoutedNames(target, pick.expert); routed != nil {
			names[slot] = routed.weights
		} else {
			stem := "ffn.experts." + itoa(pick.expert)
			names[slot] = [3]string{layerName(target, stem+".w1.weight"), layerName(target, stem+".w3.weight"), layerName(target, stem+".w2.weight")}
		}
	}
	r := s.routedExpertRing(names[0][0])
	if r == nil || s.M.expertCheckpoint == nil {
		return
	}
	done := s.ringEnter(r)
	defer done()
	n := len(names)
	for n > 0 && !s.v41RoutedLayerRingFits(r, names[:n]) {
		n--
	}
	if n == 0 {
		return
	}
	before := s.M.expertCheckpoint.Stats().Readahead.Bytes
	s.readAheadV41RoutedPicks(r, names[:n])
	if hinted := s.M.expertCheckpoint.Stats().Readahead.Bytes - before; hinted > 0 {
		addCrossLayerPrefetchStats(s, CrossLayerPrefetchStats{HintedBytes: hinted})
	}
}
