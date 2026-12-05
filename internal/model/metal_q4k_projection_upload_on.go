//go:build darwin && arm64 && cgo

package model

import "github.com/anthony-chaudhary/fak/internal/metalgemm"

func (m *Model) metalQ4KWeights() map[string]bool {
	if !metalgemm.Available() {
		return nil
	}
	kquantMulMMOnce.Do(func() { metalgemm.SetGEMMUseMulMM(!kquantMulMMDisabled) })
	q4kMMOnce.Do(func() { metalgemm.SetGEMMUseMM(q4kMMOptIn()) })
	q4kM5Once.Do(func() { metalgemm.SetGEMMUseM5(q4kM5OptIn()) })
	uploaded := map[string]bool{}
	cfg := m.Cfg
	for l := 0; l < cfg.NumLayers; l++ {
		lp := func(str string) string { return layerName(l, str) }
		names := denseProjectionNames(lp)
		if cfg.isLinearAttnLayer(l) {
			names = append(names, lp("linear_attn.in_proj_qkv.weight"), lp("linear_attn.in_proj_z.weight"),
				lp("linear_attn.in_proj_b.weight"), lp("linear_attn.in_proj_a.weight"))
		}
		for _, name := range names {
			qt := m.q4kw[name]
			if qt == nil {
				continue // Q8 minority — not a q4_k-resident projection
			}
			if qt.lazy != nil {
				uploaded[name] = true // lazy weights stage at the operation seam
				continue
			}
			w := m.metalQ4KWeight(name, qt)
			uploaded[name] = w != nil
		}
	}
	return uploaded
}

func (m *Model) metalQ8Weights() map[string]bool {
	if !metalgemm.Available() {
		return nil
	}
	if names, err := m.metalQ8BandNames(); err == nil {
		if m.promoteMetalQ8Residency() != nil {
			return nil
		}
		uploaded := make(map[string]bool, len(names))
		for _, name := range names {
			uploaded[name] = true
		}
		return uploaded
	}
	if !m.metalQ8UploadAllowed() {
		return nil
	}
	uploaded := map[string]bool{}
	add := func(name string) {
		if m.q4kw[name] != nil || m.kqw[name] != nil {
			return
		}
		qt := m.q8w[name]
		if qt == nil {
			return
		}
		w := m.metalQ8Weight(name, qt)
		uploaded[name] = w != nil
	}
	cfg := m.Cfg
	for l := 0; l < cfg.NumLayers; l++ {
		lp := func(str string) string { return layerName(l, str) }
		for _, name := range denseProjectionNames(lp) {
			add(name)
		}
		if cfg.isLinearAttnLayer(l) {
			for _, name := range []string{
				lp("linear_attn.in_proj_qkv.weight"), lp("linear_attn.in_proj_z.weight"),
				lp("linear_attn.in_proj_b.weight"), lp("linear_attn.in_proj_a.weight"),
				lp("linear_attn.out_proj.weight"),
			} {
				add(name)
			}
		}
	}
	return uploaded
}

func denseProjectionNames(lp func(string) string) []string {
	return []string{
		lp("self_attn.q_proj.weight"), lp("self_attn.k_proj.weight"),
		lp("self_attn.v_proj.weight"), lp("self_attn.o_proj.weight"),
		lp("mlp.gate_proj.weight"), lp("mlp.up_proj.weight"), lp("mlp.down_proj.weight"),
	}
}
