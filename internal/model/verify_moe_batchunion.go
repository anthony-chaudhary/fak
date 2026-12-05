package model

import "sort"

func (m *Model) verifyMoEPanelDelta(layer int, Xn [][]float32) [][]float32 {
	P := len(Xn)
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.expertIntermediate()
	mat := f32Kernel{m}

	deltas := make([][]float32, P)
	for q := range deltas {
		deltas[q] = make([]float32, H)
	}

	type routedPos struct {
		pos    int
		weight float32
	}
	gathered := map[int][]routedPos{}
	for q := 0; q < P; q++ {
		for _, pk := range glmRoute(m, layer, Xn[q], mat) {
			gathered[pk.expert] = append(gathered[pk.expert], routedPos{q, pk.weight})
		}
	}
	experts := make([]int, 0, len(gathered))
	for e := range gathered {
		experts = append(experts, e)
	}
	sort.Ints(experts) // ascending — matches glmRoute's per-position accumulation order

	for _, e := range experts {
		grp := gathered[e]
		n := len(grp)
		Xg := make([]float32, n*H)
		for r, g := range grp {
			copy(Xg[r*H:(r+1)*H], Xn[g.pos])
		}
		G := matMulBatch(m.tensor(expertName(layer, e, "gate_proj.weight")), Xg, I, H, n)
		U := matMulBatch(m.tensor(expertName(layer, e, "up_proj.weight")), Xg, I, H, n)
		for i := range G {
			G[i] = act(G[i], cfg) * U[i]
		}
		D := matMulBatch(m.tensor(expertName(layer, e, "down_proj.weight")), G, H, I, n)
		for r, g := range grp {
			drow := D[r*H : (r+1)*H]
			dst := deltas[g.pos]
			w := g.weight
			for i := 0; i < H; i++ {
				dst[i] += w * drow[i]
			}
		}
	}

	if cfg.NSharedExperts > 0 && m.hasWeight(layerName(layer, "mlp.shared_experts.gate_proj.weight")) {
		for q := 0; q < P; q++ {
			shared := glmSharedExperts(m, layer, Xn[q], mat)
			for i := 0; i < H; i++ {
				deltas[q][i] += shared[i]
			}
		}
	}
	return deltas
}
