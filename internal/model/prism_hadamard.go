package model

import "fmt"

type PrismHadamardSpec struct {
	BlockSize    int
	SignWidths   []int
	SignValues   []int
	WeightNames  []string
	InverseNames []string
	GDNVGrouped  bool
}

type prismHadamardState struct {
	blockSize    int
	signs        map[int][]int8
	weightWidth  map[string]int
	inverseWidth map[string]int
	gdnVGrouped  bool
}

func (m *Model) HasPrismHadamard() bool { return m != nil && m.prism != nil }

func (m *Model) SetPrismHadamard(spec PrismHadamardSpec) error {
	if m == nil || m.prism != nil {
		return fmt.Errorf("model: Prism Hadamard requires an unconfigured model")
	}
	if !isPowerOfTwo(spec.BlockSize) || len(spec.WeightNames) == 0 ||
		len(spec.SignWidths) == 0 || len(spec.SignValues) == 0 {
		return fmt.Errorf("model: malformed Prism Hadamard geometry")
	}
	state := &prismHadamardState{
		blockSize: spec.BlockSize, signs: make(map[int][]int8),
		weightWidth: make(map[string]int), inverseWidth: make(map[string]int),
		gdnVGrouped: spec.GDNVGrouped,
	}
	offset := 0
	for _, width := range spec.SignWidths {
		if width <= 0 || width%spec.BlockSize != 0 || width > len(spec.SignValues)-offset || state.signs[width] != nil {
			return fmt.Errorf("model: malformed Prism Hadamard sign width %d", width)
		}
		signs := make([]int8, width)
		for i, v := range spec.SignValues[offset : offset+width] {
			if v != -1 && v != 1 {
				return fmt.Errorf("model: Prism Hadamard sign %d at width %d index %d", v, width, i)
			}
			signs[i] = int8(v)
		}
		state.signs[width] = signs
		offset += width
	}
	if offset != len(spec.SignValues) {
		return fmt.Errorf("model: Prism Hadamard sign payload has %d trailing entries", len(spec.SignValues)-offset)
	}
	for _, name := range spec.WeightNames {
		if name == "" {
			return fmt.Errorf("model: empty Prism Hadamard weight name")
		}
		if _, duplicate := state.weightWidth[name]; duplicate {
			return fmt.Errorf("model: duplicate Prism Hadamard weight %s", name)
		}
		_, in, ok := m.residentShape(name)
		if !ok {
			return fmt.Errorf("model: Prism Hadamard weight %s is missing", name)
		}
		if state.signs[in] == nil {
			return fmt.Errorf("model: Prism Hadamard weight %s has undeclared input width %d", name, in)
		}
		state.weightWidth[name] = in
	}
	for _, name := range spec.InverseNames {
		if name != "model.embed_tokens.weight" {
			return fmt.Errorf("model: Prism Hadamard inverse %s has no row-gather execution seam", name)
		}
		if _, duplicate := state.inverseWidth[name]; duplicate {
			return fmt.Errorf("model: duplicate Prism Hadamard inverse %s", name)
		}
		width := 0
		if name == "model.embed_tokens.weight" && m.Q2KEmbedding != nil {
			width = m.Q2KEmbedding.Hidden()
		} else if meta, ok := m.manifest[name]; ok && len(meta.Shape) == 2 && (meta.Dtype == "f32" || meta.Dtype == "F32") {
			width = meta.Shape[1]
		}
		if width == 0 {
			return fmt.Errorf("model: Prism Hadamard inverse %s needs resident packed or f32 rows", name)
		}
		if state.signs[width] == nil || width%spec.BlockSize != 0 {
			return fmt.Errorf("model: Prism Hadamard inverse %s has undeclared width %d", name, width)
		}
		if _, forward := state.weightWidth[name]; forward {
			return fmt.Errorf("model: Prism Hadamard weight %s declared forward and inverse", name)
		}
		state.inverseWidth[name] = width
	}
	m.prism = state
	if state.inverseWidth["model.embed_tokens.weight"] != 0 && m.Q2KEmbedding != nil {
		m.Q2KEmbedding.prism = state
	}
	return nil
}

func (m *Model) prismInverseEmbeddingRow(name string, row []float32) {
	if m == nil || m.prism == nil {
		return
	}
	width := m.prism.inverseWidth[name]
	if width == 0 {
		return
	}
	m.prism.inverseRow(row, width)
}

func (p *prismHadamardState) inverseEmbeddingRow(row []float32) {
	p.inverseRow(row, p.inverseWidth["model.embed_tokens.weight"])
}

func (p *prismHadamardState) inverseRow(row []float32, width int) {
	if len(row) != width {
		panic(fmt.Sprintf("model: Prism Hadamard inverse embedding row width %d, want %d", len(row), width))
	}
	for start := 0; start < width; start += p.blockSize {
		_ = HadamardTransform(row[start : start+p.blockSize]) // prevalidated power of two
	}
	signs := p.signs[width]
	for i := range row {
		row[i] *= float32(signs[i])
	}
}

func (m *Model) prismProjectInput(name string, x []float32) []float32 {
	x = m.qwen35TiledOutProjInput(name, x, 1)
	if m == nil || m.prism == nil {
		return x
	}
	width := m.prism.weightWidth[name]
	if width == 0 {
		return x
	}
	if len(x) != width {
		panic(fmt.Sprintf("model: Prism Hadamard %s activation width %d, want %d", name, len(x), width))
	}
	y := append([]float32(nil), x...)
	signs := m.prism.signs[width]
	for i := range y {
		y[i] *= float32(signs[i])
	}
	for start := 0; start < width; start += m.prism.blockSize {
		_ = HadamardTransform(y[start : start+m.prism.blockSize]) // prevalidated power of two
	}
	return y
}

// prismProjectPanel is the batched [rows,width] twin used by resident prefill.
func (m *Model) prismProjectPanel(name string, x []float32, rows int) []float32 {
	x = m.qwen35TiledOutProjInput(name, x, rows)
	if m == nil || m.prism == nil || m.prism.weightWidth[name] == 0 {
		return x
	}
	width := m.prism.weightWidth[name]
	if len(x) != rows*width {
		panic(fmt.Sprintf("model: Prism Hadamard %s panel shape [%d,%d] needs %d elements, got %d", name, rows, width, rows*width, len(x)))
	}
	y := make([]float32, len(x))
	signs := m.prism.signs[width]
	parForRange(rows, len(x), func(lo, hi int) {
		for row := lo; row < hi; row++ {
			base := row * width
			for i := 0; i < width; i++ {
				y[base+i] = x[base+i] * float32(signs[i])
			}
			for start := 0; start < width; start += m.prism.blockSize {
				_ = HadamardTransform(y[base+start : base+start+m.prism.blockSize])
			}
		}
	})
	return y
}

func (s *Session) prismPrefillGroupPanel(names []string, x []float32, rows int) []float32 {
	if s == nil || s.M == nil || s.Backend != nil || s.MetalQ4K || s.PhaseProfiler != nil ||
		s.tapActive != nil || s.M.attnObs != nil || s.M.lora != nil || q8PanelBuildHook != nil ||
		qprofOn || !qgemmGroup || qgemmMode == qgemmModeLegacy || qgemmMode == qgemmModeAccel ||
		rows <= 1 || len(names) < 2 || s.M.prism == nil {
		return nil
	}
	m, state := s.M, s.M.prism
	width, block := state.weightWidth[names[0]], state.blockSize
	signs := state.signs[width]
	if width <= 0 || block <= 0 || len(signs) != width || len(x)%width != 0 || len(x)/width != rows {
		return nil
	}
	for _, name := range names {
		next := m.prism
		if next != state || m.Qwen35OutProjTiled(name) || next.blockSize != block || next.weightWidth[name] != width {
			return nil
		}
		other := next.signs[next.weightWidth[name]]
		if len(other) != len(signs) || &other[0] != &signs[0] {
			return nil
		}
	}
	return m.prismProjectPanel(names[0], x, rows)
}
