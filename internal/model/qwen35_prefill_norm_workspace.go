package model

type qwen35PrefillNormWorkspace struct {
	rows, width int
	normalized  []float32
}

func (s *Session) newQwen35PrefillNormWorkspace(rows int) *qwen35PrefillNormWorkspace {
	if !qwen35PrefillNormWorkspaceQualification || s == nil || s.M == nil ||
		s.Backend != nil || s.Metal || s.MetalQ4K || s.M.prism != nil {
		return nil
	}
	cfg := s.M.Cfg
	if !cfg.IsQwen35Hybrid() || cfg.NumLayers <= 0 || rows <= 0 ||
		cfg.HiddenSize <= 0 || rows > int(^uint(0)>>1)/cfg.HiddenSize {
		return nil
	}
	return &qwen35PrefillNormWorkspace{rows: rows, width: cfg.HiddenSize}
}

func (w *qwen35PrefillNormWorkspace) panel(rows, width int) []float32 {
	if w == nil || rows != w.rows || width != w.width {
		return make([]float32, rows*width)
	}
	if w.normalized == nil {
		w.normalized = make([]float32, rows*width)
	}
	return w.normalized
}
