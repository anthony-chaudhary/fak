package model

import "math"

type qwen35PrefillRopeRows struct {
	base, rows int
	table      rope
	inv        []float64
	scale      float64
}

func (s *Session) newQwen35PrefillRopeRows(base, rows int) *qwen35PrefillRopeRows {
	if !qwen35PrefillRopeRowsQualification || s.Backend != nil || s.Metal || s.MetalQ4K {
		return nil
	}
	cfg := s.M.Cfg
	if !cfg.IsQwen35Hybrid() || cfg.hasLayerSpecificRopeTheta() || rows <= 0 || base < 0 ||
		rows-1 > int(^uint(0)>>1)-base || cfg.rotaryDim() < 2 {
		return nil
	}
	full := 0
	for l := 0; l < cfg.NumLayers; l++ {
		if !cfg.isLinearAttnLayer(l) {
			full++
		}
	}
	if full < 2 {
		return nil
	}
	return &qwen35PrefillRopeRows{base: base, rows: rows}
}

func (r *qwen35PrefillRopeRows) prepare(cfg Config, layer, base, rows int) bool {
	if r == nil || base != r.base || rows != r.rows || rows <= 0 ||
		layer < 0 || layer >= cfg.NumLayers || cfg.hasLayerSpecificRopeTheta() {
		return false
	}
	inv := cachedInvFreq(cfg, layer)
	scale := cfg.ropeAttentionFactor()
	if len(inv) == 0 {
		return false
	}
	if r.table.cos == nil {
		r.inv, r.scale = inv, scale
		r.table = rope{cos: make([][]float32, rows), sin: make([][]float32, rows)}
		return true
	}
	if len(inv) != len(r.inv) || math.Float64bits(scale) != math.Float64bits(r.scale) {
		return false
	}
	for i, v := range inv {
		if math.Float64bits(v) != math.Float64bits(r.inv[i]) {
			return false
		}
	}
	return true
}

func (r *qwen35PrefillRopeRows) row(index int) (cos, sin []float32) {
	if r.table.cos[index] == nil {
		r.table.cos[index], r.table.sin[index] = ropeRowFromInvScaled(r.inv, r.base+index, r.scale)
	}
	return r.table.cos[index], r.table.sin[index]
}
