package model

import "fmt"

func ExpertParallelPlan(numExperts, ranks int) (TPPlan, error) {
	if numExperts <= 0 {
		return TPPlan{}, fmt.Errorf("model: ExpertParallelPlan numExperts = %d, want > 0 (not an MoE config?)", numExperts)
	}
	return NewTPPlan(numExperts, ranks)
}

func (m *Model) expertParallelPartials(layer int, xn any, mat matKernel, picks []routePick, plan TPPlan) ([][]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if plan.Dim != m.Cfg.NumExperts {
		return nil, fmt.Errorf("model: expertParallelPartials plan.Dim = %d, want NumExperts = %d", plan.Dim, m.Cfg.NumExperts)
	}
	if m.Cfg.isGPTOSS() {
		return nil, fmt.Errorf("model: expert-parallel does not shard gptoss experts (they use the expertGPTOSS form, not expertSwiGLU — a separate sub-lever)")
	}
	H := m.Cfg.HiddenSize
	parts := make([][]float32, len(plan.Shards))
	for r, s := range plan.Shards {
		p := make([]float32, H)
		for _, pk := range picks {
			if pk.expert < s.Lo || pk.expert >= s.Hi {
				continue
			}
			out := expertSwiGLU(m, layer, pk.expert, xn, mat)
			for i := 0; i < H; i++ {
				p[i] += pk.weight * out[i]
			}
		}
		parts[r] = p
	}
	return parts, nil
}

func (m *Model) expertParallelRankPartial(layer int, xn any, mat matKernel, picks []routePick, plan TPPlan, rank int) ([]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if plan.Dim != m.Cfg.NumExperts {
		return nil, fmt.Errorf("model: expertParallelRankPartial plan.Dim = %d, want NumExperts = %d", plan.Dim, m.Cfg.NumExperts)
	}
	if m.Cfg.isGPTOSS() {
		return nil, fmt.Errorf("model: expert-parallel does not shard gptoss experts (they use the expertGPTOSS form, not expertSwiGLU — a separate sub-lever)")
	}
	if rank < 0 || rank >= len(plan.Shards) {
		return nil, fmt.Errorf("model: expertParallelRankPartial rank %d outside [0,%d)", rank, len(plan.Shards))
	}
	H := m.Cfg.HiddenSize
	s := plan.Shards[rank]
	p := make([]float32, H)
	owned := make([]routePick, 0, len(picks))
	for _, pk := range picks {
		if pk.expert < s.Lo || pk.expert >= s.Hi {
			continue
		}
		if !m.hasWeight(expertName(layer, pk.expert, "gate_proj.weight")) {
			return nil, fmt.Errorf("model: expert-parallel rank %d missing resident band expert %d at layer %d (sharded load did not admit [%d,%d))", rank, pk.expert, layer, s.Lo, s.Hi)
		}
		owned = append(owned, pk)
	}
	if xf, ok := xn.([]float32); ok && len(owned) > 0 &&
		!routedExpertKQuantActive(mat) && m.hostBatchedGLMExperts(layer, xf, p, owned) {
		return p, nil
	}
	for _, pk := range owned {
		out := expertSwiGLU(m, layer, pk.expert, xn, mat)
		for i := 0; i < H; i++ {
			p[i] += pk.weight * out[i]
		}
	}
	return p, nil
}

func (m *Model) ExpertParallelDelta(layer int, xn any, mat matKernel, picks []routePick, plan TPPlan, coll Collective) ([]float32, error) {
	parts, err := m.expertParallelPartials(layer, xn, mat, picks, plan)
	if err != nil {
		return nil, err
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	return coll.AllReduceSum(parts)
}

func (m *Model) expertParallelReference(layer int, xn any, mat matKernel, picks []routePick, plan TPPlan) ([]float32, error) {
	parts, err := m.expertParallelPartials(layer, xn, mat, picks, plan)
	if err != nil {
		return nil, err
	}
	return sumPartialsRankOrder(parts), nil
}

func (m *Model) expertParallelGLMMoEDelta(layer int, xn any, mat matKernel, picks []routePick, plan TPPlan, coll Collective) ([]float32, error) {
	if m.has(qwen35SharedExpertName(layer, "gate.weight")) {
		return m.overlapQwen35SharedExpertEP(
			func() ([]float32, error) { return m.ExpertParallelDelta(layer, xn, mat, picks, plan, coll) },
			layer, xn, mat,
		)
	}
	delta, err := m.ExpertParallelDelta(layer, xn, mat, picks, plan, coll)
	if err != nil {
		return nil, err
	}
	return m.addGLMSharedExpertsOnce(layer, xn, mat, delta), nil
}

func (m *Model) addGLMSharedExpertsOnce(layer int, xn any, mat matKernel, delta []float32) []float32 {
	if m.Cfg.NSharedExperts > 0 && m.hasWeight(layerName(layer, "mlp.shared_experts.gate_proj.weight")) {
		shared := glmSharedExperts(m, layer, xn, mat)
		for i := range delta {
			delta[i] += shared[i]
		}
	}
	return delta
}

func (m *Model) expertParallelRankLocalGLMMoEDelta(layer int, xn any, mat matKernel, picks []routePick, plan TPPlan, rank int, coll Collective) ([]float32, error) {
	if m.has(qwen35SharedExpertName(layer, "gate.weight")) {
		return m.overlapQwen35SharedExpertEP(
			func() ([]float32, error) {
				part, err := m.expertParallelRankPartial(layer, xn, mat, picks, plan, rank)
				if err != nil {
					return nil, err
				}
				if coll == nil {
					coll = LocalCollective{}
				}
				return coll.AllReduceSum([][]float32{part})
			},
			layer, xn, mat,
		)
	}
	part, err := m.expertParallelRankPartial(layer, xn, mat, picks, plan, rank)
	if err != nil {
		return nil, err
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	delta, err := coll.AllReduceSum([][]float32{part})
	if err != nil {
		return nil, err
	}
	return m.addGLMSharedExpertsOnce(layer, xn, mat, delta), nil
}

func (m *Model) overlapQwen35SharedExpertEP(routedFn func() ([]float32, error), layer int, xn any, mat matKernel) ([]float32, error) {
	sharedFn := func() ([]float32, error) {
		return qwen35SharedExpert(m, layer, xn, mat), nil
	}
	out, _, err := OverlappedMoeExecution(routedFn, sharedFn, m.Cfg.HiddenSize)
	return out, err
}

func (m *Model) SetExpertParallelRanks(ranks int) { m.epRanks = ranks }

// ExpertParallelRanks reports the configured expert-parallel rank count (0/1 == monolith).
func (m *Model) ExpertParallelRanks() int { return m.epRanks }

func (m *Model) SetExpertParallelRank(rank int) { m.epRank, m.epRankSet = rank, true }

func (m *Model) expertParallelRankLocal() (int, bool) { return m.epRank, m.epRankSet }

func (m *Model) IsExpertParallelRankLocal() bool { return m.epRankSet }

func (m *Model) SetExpertParallelCollective(coll Collective) { m.epColl = coll }

func (m *Model) expertParallelCollective() Collective {
	if m.epColl != nil {
		return m.epColl
	}
	return LocalCollective{}
}
