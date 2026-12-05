package model

import "fmt"

type EPConfig struct {
	Ranks int
	Coll  Collective
}

func (m *Model) forwardEPSupported() error {
	cfg := m.Cfg
	switch {
	case !cfg.isGLMMoeDsa():
		return fmt.Errorf("model: ForwardEP is the glm_moe_dsa expert-parallel sub-lever (use ForwardTP for dense/standard-attention models)")
	case !cfg.IsMoE():
		return fmt.Errorf("model: ForwardEP requires an MoE config (NumExperts>0); this glm_moe_dsa config is dense")
	}
	return nil
}

func (m *Model) epMoeLayer(l int, xn [][]float32, mat matKernel, plan TPPlan, coll Collective) ([][]float32, error) {
	if !(l >= m.Cfg.FirstKDenseReplace && m.hasWeight(routerName(l))) {
		return m.mlpSeq(l, xn), nil
	}
	out := make([][]float32, len(xn))
	for t := range xn {
		xp := mat.prep(xn[t])
		picks := glmRoute(m, l, xp, mat)
		delta, err := m.expertParallelGLMMoEDelta(l, xp, mat, picks, plan, coll)
		if err != nil {
			return nil, err
		}
		out[t] = delta
	}
	return out, nil
}

func (m *Model) ForwardEP(ids []int, ep EPConfig) (*Activations, error) {
	if err := m.forwardEPSupported(); err != nil {
		return nil, err
	}
	cfg := m.Cfg
	H := cfg.HiddenSize
	eps := float32(cfg.RMSNormEps)
	seq := len(ids)
	coll := ep.Coll
	if coll == nil {
		coll = LocalCollective{}
	}
	plan, err := ExpertParallelPlan(cfg.NumExperts, clampRanks(ep.Ranks, cfg.NumExperts))
	if err != nil {
		return nil, fmt.Errorf("model: ForwardEP expert plan: %w", err)
	}

	x := m.embedBand(ids)
	act := &Activations{Seq: seq, Hidden: [][]float32{flatten(x)}}

	mat := residentKernel{m}
	topo := cfg.BlockTopology
	var glmDsaSharedTopK [][]int // threaded across layers: a shared-indexer layer reuses the prior full layer's top-k
	var subErr error
	for l := 0; l < cfg.NumLayers; l++ {
		attnNorm := m.attentionNorms(l)
		attnSub := func(xn [][]float32) [][]float32 {
			return m.glmDsaAttnSeqShared(l, xn, &glmDsaSharedTopK)
		}
		// FFN is EXPERT-PARALLEL on routed MoE layers, monolith on dense first-k layers.
		mlpSub := guardedSublayer(&subErr, seq, H, func(xn [][]float32) ([][]float32, error) {
			return m.epMoeLayer(l, xn, mat, plan, coll)
		})

		m.composeSeqBlock(l, topo, x, attnNorm, eps, cfg, attnSub, mlpSub)
		if subErr != nil {
			return nil, subErr
		}
		act.Hidden = append(act.Hidden, flatten(x))
	}

	m.fillSeqLogits(act, x)
	return act, nil
}
