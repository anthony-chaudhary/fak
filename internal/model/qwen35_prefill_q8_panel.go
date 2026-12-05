package model

type hybridQ4KQuantize func(x []float32, rows, width int, names ...string) *q8Panel

func (s *Session) qwen35PrefillQ8PanelUnused(x []float32, rows, width int, names []string) bool {
	if s == nil || s.M == nil || s.Backend != nil || s.MetalQ4K || s.PhaseProfiler != nil ||
		s.tapActive != nil || s.M.attnObs != nil || s.M.lora != nil || q8PanelBuildHook != nil || qprofOn ||
		qgemmMode == qgemmModeLegacy || qgemmMode == qgemmModeAccel || rows <= 1 || width <= 0 ||
		width%qBlk != 0 || len(x)%width != 0 || len(x)/width != rows || len(names) == 0 {
		return false
	}
	m := s.M
	for _, name := range names {
		if qt := m.q4kw[name]; qt != nil {
			if qt.in != width {
				return false
			}
			continue
		}
		if qt := m.kqw[name]; qt != nil {
			if qt.in != width {
				return false
			}
			continue
		}
		if qt := m.q2w[name]; qt != nil {
			if qt.in != width {
				return false
			}
			continue
		}
		if m.prism != nil && m.prism.weightWidth[name] != 0 {
			if m.prism.weightWidth[name] != width {
				return false
			}
			continue
		}
		return false
	}
	return true
}
