package model

import "fmt"

func spElementPlan(sp TPPlan, H int) TPPlan {
	el := TPPlan{Dim: sp.Dim * H, Shards: make([]TPShard, len(sp.Shards))}
	for r, s := range sp.Shards {
		el.Shards[r] = TPShard{Rank: s.Rank, Lo: s.Lo * H, Hi: s.Hi * H}
	}
	return el
}

func spGatherBands(bands [][][]float32, sp TPPlan, H int, coll Collective) ([][]float32, error) {
	if err := sp.Validate(); err != nil {
		return nil, err
	}
	if len(bands) != len(sp.Shards) {
		return nil, fmt.Errorf("model: sequence-parallel gather got %d bands, plan has %d shards", len(bands), len(sp.Shards))
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	parts := make([][]float32, len(bands))
	for r, s := range sp.Shards {
		flat := flatten(bands[r])
		if len(flat) != s.Width()*H {
			return nil, fmt.Errorf("model: sequence-parallel gather band %d has %d elements, want %d (width %d x hidden %d)", r, len(flat), s.Width()*H, s.Width(), H)
		}
		parts[r] = flat
	}
	full, err := coll.AllGather(parts, spElementPlan(sp, H))
	if err != nil {
		return nil, fmt.Errorf("model: sequence-parallel gather: %w", err)
	}
	if len(full) != sp.Dim*H {
		return nil, fmt.Errorf("model: sequence-parallel gather produced %d elements, want %d (seq %d x hidden %d)", len(full), sp.Dim*H, sp.Dim, H)
	}
	out := make([][]float32, sp.Dim)
	for t := range out {
		out[t] = full[t*H : (t+1)*H]
	}
	return out, nil
}

func spSliceBands(full [][]float32, sp TPPlan) [][][]float32 {
	bands := make([][][]float32, len(sp.Shards))
	for r, s := range sp.Shards {
		w := s.Width()
		bands[r] = make([][]float32, w)
		for t := 0; t < w; t++ {
			row := make([]float32, len(full[s.Lo+t]))
			copy(row, full[s.Lo+t])
			bands[r][t] = row
		}
	}
	return bands
}

func spPreNorm(band [][]float32, n normWeights, eps float32, cfg Config) [][]float32 {
	out := make([][]float32, len(band))
	for t := range band {
		out[t] = normCfg(band[t], n.pre, n.preBias, eps, cfg)
	}
	return out
}

func spPostNorm(band [][]float32, n normWeights, eps float32, cfg Config) [][]float32 {
	out := make([][]float32, len(band))
	for t := range band {
		out[t] = normCfg(band[t], n.post, n.postBias, eps, cfg)
	}
	return out
}

func spTopologySupported(t BlockTopology) error {
	switch t {
	case PreNorm, PostNorm, SandwichNorm:
		return nil
	default:
		return fmt.Errorf("model: sequence-parallel ForwardTP supports PreNorm/PostNorm/SandwichNorm only (got %s; the shared-norm two-branch residual is a later lever)", t)
	}
}

func (m *Model) spSublayer(t BlockTopology, spPlan TPPlan, bands [][][]float32, n normWeights, eps float32, cfg Config, coll Collective, body func(xn [][]float32) ([][]float32, error)) error {
	if err := spTopologySupported(t); err != nil {
		return err
	}
	H := cfg.HiddenSize
	in := make([][][]float32, len(bands))
	switch t {
	case PostNorm:
		for r := range bands {
			in[r] = bands[r] // the sub-layer reads the RAW residual stream, band-local
		}
	default: // PreNorm, SandwichNorm
		for r := range bands {
			in[r] = spPreNorm(bands[r], n, eps, cfg)
		}
	}
	full, err := spGatherBands(in, spPlan, H, coll)
	if err != nil {
		return err
	}
	outFull, err := body(full)
	if err != nil {
		return err
	}
	out := spSliceBands(outFull, spPlan)
	if t == PostNorm || t == SandwichNorm {
		for r := range out {
			out[r] = spPostNorm(out[r], n, eps, cfg)
		}
	}
	for r := range bands {
		for p := range bands[r] {
			for i := range bands[r][p] {
				bands[r][p][i] += out[r][p][i]
			}
		}
	}
	return nil
}

func (m *Model) forwardTPSP(x0 [][]float32, spPlan, attnPlan, ffnPlan TPPlan, coll Collective, act *Activations) ([][]float32, error) {
	cfg := m.Cfg
	H := cfg.HiddenSize
	eps := float32(cfg.RMSNormEps)
	seq := len(x0)

	bands := spSliceBands(x0, spPlan)

	var subErr error
	for l := 0; l < cfg.NumLayers; l++ {
		rp := newRopeForLayer(cfg, l, seq)
		attnBody := func(xn [][]float32) ([][]float32, error) {
			return m.tpAttnLayer(l, xn, rp, attnPlan, coll)
		}
		mlpBody := func(xn [][]float32) ([][]float32, error) {
			return m.tpFFNLayer(l, xn, ffnPlan, coll)
		}
		if err := m.spSublayer(cfg.BlockTopology, spPlan, bands, m.attentionNorms(l), eps, cfg, coll, attnBody); err != nil {
			subErr = fmt.Errorf("model: ForwardTP sequence-parallel layer %d attention: %w", l, err)
			break
		}
		if err := m.spSublayer(cfg.BlockTopology, spPlan, bands, m.mlpNorms(l), eps, cfg, coll, mlpBody); err != nil {
			subErr = fmt.Errorf("model: ForwardTP sequence-parallel layer %d mlp: %w", l, err)
			break
		}
		full, err := spGatherBands(bands, spPlan, H, coll)
		if err != nil {
			subErr = fmt.Errorf("model: ForwardTP sequence-parallel layer %d snapshot: %w", l, err)
			break
		}
		act.Hidden = append(act.Hidden, flatten(full))
	}
	if subErr != nil {
		return nil, subErr
	}
	// The tail runs on the AllGather-ed final full sequence (existing tail, unchanged).
	return spGatherBands(bands, spPlan, H, coll)
}
