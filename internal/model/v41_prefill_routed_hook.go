package model

import (
	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	v41PrefillReasonNoBlobSource = "no_raw_blob"
	v41PrefillReasonBlobError    = "blob_source_error"
)

type v41PrefillRoutedSource struct {
	Dtype      compute.Dtype
	LayerDtype map[int]compute.Dtype
	Blob       func(layer int, experts []int) ([]byte, error)
}

func (s *v41PrefillRoutedSource) dtypeForLayer(layer int) (compute.Dtype, bool) {
	if s == nil {
		return 0, false
	}
	if s.LayerDtype != nil {
		dt, ok := s.LayerDtype[layer]
		return dt, ok
	}
	return s.Dtype, true
}

func (m *Model) v41PrefillRoutedFused(in v41LayerMoEInput, st *v41ForwardState, ffnInputs [][]float32, perTokenPicks [][]routePick) ([][]float32, bool, error) {
	if !v41PrefillRoutedOptedIn() || st == nil {
		return nil, false, nil
	}
	if st.prefillRouted == nil {
		st.prefillRouted = &v41PrefillRoutedStats{}
	}
	stats := st.prefillRouted
	src := st.prefillRoutedSource
	if src == nil || src.Blob == nil {
		stats.fallback(v41PrefillReasonNoBlobSource)
		return nil, false, nil
	}
	dt, layerOK := src.dtypeForLayer(in.l)
	if !layerOK {
		stats.fallback(v41PrefillReasonDtype)
		return nil, false, nil
	}
	var backend compute.Backend
	if st.callbackOwner != nil {
		backend = st.callbackOwner.Backend
	}
	ops, reason := v41PrefillRoutedAdmit(backend, len(ffnInputs), dt)
	if reason != "" {
		stats.fallback(reason)
		return nil, false, nil
	}
	cfg := m.Cfg
	groups, err := v41PrefillRoutedGroups(perTokenPicks, cfg.NumExperts)
	if err != nil {
		stats.fallback(v41PrefillReasonBadRoutes)
		return nil, false, nil
	}
	groups = v41PrefillExpandGroups(groups, cfg.NumExperts)
	blob, err := src.Blob(in.l, groups.Experts)
	if err != nil {
		stats.fallback(v41PrefillReasonBlobError)
		return nil, false, nil
	}
	if len(blob) == 0 {
		stats.fallback(v41PrefillReasonNoBlobSource)
		return nil, false, nil
	}
	pipe := st.prefillRoutedPipeline(ops, stats, v41PrefillUbatch())
	all := v41PrefillAllExperts(cfg.NumExperts)
	var next func() ([]byte, error)
	if in.l+1 < cfg.NumLayers {
		if _, nextOK := src.dtypeForLayer(in.l + 1); nextOK {
			next = func() ([]byte, error) { return src.Blob(in.l+1, all) }
		}
	}
	if err := pipe.advance(in.l, len(ffnInputs), next); err != nil {
		return nil, false, err
	}
	return pipe.compute(v41PrefillRoutedLayerPlan{
		Layer:  in.l,
		Dtype:  dt,
		H:      in.H,
		I:      cfg.MoEIntermediateSize,
		E:      cfg.NumExperts,
		Limit:  float32(cfg.SwigluLimit),
		Groups: groups,
		Blob:   blob,
		X:      ffnInputs,
	})
}
