package model

import (
	"fmt"
	"math"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/model/ffn"
	"github.com/anthony-chaudhary/fak/internal/model/softmax"
)

type ffnKind interface {
	apply(m *Model, layer int, xn any, mat matKernel) []float32
}

func ffnFor(cfg Config) ffnKind {
	if cfg.IsMoE() {
		return moeFFN{}
	}
	if cfg.DenseMLP {
		return denseActivationMLP{}
	}
	return denseSwiGLU{}
}

func (m *Model) ffnForLayer(layer int) ffnKind {
	if m.Cfg.IsErgo() {
		return m.ergoFFNForLayer(layer)
	}
	if !m.Cfg.IsMoE() {
		return ffnFor(m.Cfg)
	}
	if m.Cfg.usesMLAMoELayout() && layer >= m.Cfg.FirstKDenseReplace && m.hasWeight(routerName(layer)) {
		if m.epRanks > 1 {
			if plan, err := ExpertParallelPlan(m.Cfg.NumExperts, m.epRanks); err == nil {
				if rank, ok := m.expertParallelRankLocal(); ok {
					return glmMoeEPFFN{plan: plan, coll: m.expertParallelCollective(), rankLocal: true, rank: rank}
				}
				return glmMoeEPFFN{plan: plan, coll: m.expertParallelCollective()}
			}
		}
		return glmMoeFFN{}
	}
	if m.Cfg.isMiniMaxM4() {
		if m.hasWeight(routerName(layer)) {
			return glmMoeFFN{}
		}
		if m.hasWeight(layerName(layer, "mlp.gate_proj.weight")) {
			return minimaxM4DenseFFN{}
		}
	}
	if m.Cfg.isMiniMaxSparseAttn() {
		if m.hasWeight(routerName(layer)) {
			return minimaxMoeFFN{}
		}
		if m.hasWeight(layerName(layer, "mlp.gate_proj.weight")) {
			return minimaxDenseFFN{}
		}
	}
	if m.hasWeight(routerName(layer)) {
		return moeFFN{}
	}
	if m.hasWeight(layerName(layer, "mlp.gate_proj.weight")) {
		if m.Cfg.DenseMLP {
			return denseActivationMLP{}
		}
		return denseSwiGLU{}
	}
	return moeFFN{}
}

// siluGatedMLP reports the plain-SiLU activation policy (neither GELU flag).
func siluGatedMLP(cfg Config) bool { return !cfg.ActGeluTanh && !cfg.ActGeluErf }

func (m *Model) biasFreeGatedMLP(gateBias, upBias, downBias string) bool {
	return !m.has(gateBias) && !m.has(upBias) && !m.has(downBias)
}

type denseSwiGLU struct{}

func (denseSwiGLU) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	p := func(s string) string { return layerName(layer, s) }
	if siluGatedMLP(cfg) && m.biasFreeGatedMLP(p("mlp.gate_proj.bias"), p("mlp.up_proj.bias"), p("mlp.down_proj.bias")) {
		if sk, ok := mat.(sessionQ4KKernel); ok {
			if xf, ok2 := xn.([]float32); ok2 {
				if out := sk.s.q4kFusedMLP(p("mlp.gate_proj.weight"), p("mlp.up_proj.weight"), p("mlp.down_proj.weight"), xf); out != nil {
					return out
				}
			}
		}
	}
	gu := mulGroup(mat, []string{p("mlp.gate_proj.weight"), p("mlp.up_proj.weight")}, xn, []int{I, I}, H)
	g, u := gu[0], gu[1]
	m.addBiasIfPresent(g, p("mlp.gate_proj.bias"))
	m.addBiasIfPresent(u, p("mlp.up_proj.bias"))
	out, err := ffn.Gated(g, u, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
		return mat.mul(p("mlp.down_proj.weight"), mat.prep(activated), H, I), nil
	})
	if err != nil {
		panic(err)
	}
	m.addBiasIfPresent(out, p("mlp.down_proj.bias"))
	return out
}

type denseActivationMLP struct{}

func (denseActivationMLP) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	p := func(s string) string { return layerName(layer, s) }
	h := mat.mul(p("mlp.gate_proj.weight"), xn, I, H)
	m.addBiasIfPresent(h, p("mlp.gate_proj.bias"))
	for i := 0; i < I; i++ {
		h[i] = act(h[i], cfg)
	}
	out := mat.mul(p("mlp.down_proj.weight"), mat.prep(h), H, I)
	m.addBiasIfPresent(out, p("mlp.down_proj.bias"))
	return out
}

func (c Config) expertIntermediate() int {
	if c.MoEIntermediateSize > 0 {
		return c.MoEIntermediateSize
	}
	return c.IntermediateSize
}

func (c Config) ScratchFFNWidth() int {
	if c.IntermediateSize <= 0 && c.MoEIntermediateSize > 0 {
		return c.MoEIntermediateSize
	}
	return c.IntermediateSize
}

func routedExpertKQuantActive(mat matKernel) bool {
	var sess *Session
	switch mk := mat.(type) {
	case sessionQ4KKernel:
		sess = mk.s
	case backendKernel:
		sess = mk.s
	}
	return sess.supportsRoutedExpertKQuant()
}

func expertSwiGLU(m *Model, layer, expert int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.expertIntermediate()
	gn := expertName(layer, expert, "gate_proj.weight")
	un := expertName(layer, expert, "up_proj.weight")
	dn := expertName(layer, expert, "down_proj.weight")
	var sess *Session
	switch mk := mat.(type) {
	case sessionQ4KKernel:
		sess = mk.s
	case backendKernel:
		sess = mk.s
	}
	if siluGatedMLP(cfg) &&
		m.biasFreeGatedMLP(expertName(layer, expert, "gate_proj.bias"), expertName(layer, expert, "up_proj.bias"), expertName(layer, expert, "down_proj.bias")) {
		if sess != nil {
			if xf, ok := xn.([]float32); ok {
				if out, ok := sess.expertSwiGLUHAL(gn, un, dn, xf); ok {
					sess.recordRoutedExpertDeviceHAL(1)
					return out
				}
			}
		}
		if sk, ok := mat.(splitKernel); ok {
			if _, ok := xn.([]float32); ok {
				if ds, out, ok := sk.splitDeviceExpertInput(layer, expert, xn); ok {
					out2 := mat.mul(dn, mat.prep(out), H, I)
					m.addBiasIfPresent(out2, expertName(layer, expert, "down_proj.bias"))
					ds.recordRoutedExpertDeviceHAL(1)
					return out2
				}
			}
		}
	}
	sess.recordRoutedExpertOffHAL(1)
	q6Down := false
	if dq := m.kqw[dn]; dq != nil && dq.kind == kindQ6K {
		q6Down = true
	}
	if siluGatedMLP(cfg) &&
		m.biasFreeGatedMLP(expertName(layer, expert, "gate_proj.bias"), expertName(layer, expert, "up_proj.bias"), expertName(layer, expert, "down_proj.bias")) {
		if sk, ok := mat.(sessionQ4KKernel); ok {
			if xf, ok2 := xn.([]float32); ok2 {
				if out := sk.s.q4kFusedMLP(gn, un, dn, xf); out != nil {
					if q6Down {
						sk.s.recordMetalFusedQ6KDownExperts(1, false)
					}
					return out
				}
				if q6Down {
					sk.s.recordMetalFusedQ6KDownFallback(1)
				}
			}
		}
	}
	if sk, ok := mat.(sessionQ4KKernel); ok {
		if out, ok := q4kExpertGateUpDownHAL(sk.s, gn, un, dn, xn, I, H); ok {
			return out
		}
	}
	g, residentInput := q4kExpertInputHAL(func() *Session { sk, _ := mat.(sessionQ4KKernel); return sk.s }(), gn, un, xn, I, H)
	var out []float32
	if !residentInput {
		gu := mulGroup(mat, []string{gn, un}, xn, []int{I, I}, H)
		var u []float32
		g, u = gu[0], gu[1]
		m.addBiasIfPresent(g, expertName(layer, expert, "gate_proj.bias"))
		m.addBiasIfPresent(u, expertName(layer, expert, "up_proj.bias"))
		fused, err := ffn.Gated(g, u, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
			return mat.mul(dn, mat.prep(activated), H, I), nil
		})
		if err != nil {
			panic(err)
		}
		out = fused
	} else {
		out = mat.mul(dn, mat.prep(g), H, I)
	}
	m.addBiasIfPresent(out, expertName(layer, expert, "down_proj.bias"))
	return out
}

func expertGPTOSS(m *Model, layer, expert int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	g := mat.mul(expertName(layer, expert, "gate_proj.weight"), xn, I, H)
	u := mat.mul(expertName(layer, expert, "up_proj.weight"), xn, I, H)
	m.addBiasIfPresent(g, expertName(layer, expert, "gate_proj.bias"))
	m.addBiasIfPresent(u, expertName(layer, expert, "up_proj.bias"))
	for i := 0; i < I; i++ {
		gate := g[i]
		if gate > 7 {
			gate = 7
		}
		up := u[i]
		if up > 7 {
			up = 7
		} else if up < -7 {
			up = -7
		}
		glu := gate * sigmoid(1.702*gate)
		g[i] = (up + 1) * glu
	}
	out := mat.mul(expertName(layer, expert, "down_proj.weight"), mat.prep(g), H, I)
	m.addBiasIfPresent(out, expertName(layer, expert, "down_proj.bias"))
	return out
}

func routerName(layer int) string {
	return layerName(layer, "mlp.gate.weight")
}

func routerBiasName(layer int) string {
	return layerName(layer, "mlp.gate.bias")
}

func expertName(layer, expert int, suffix string) string {
	return expertNameArch("", layer, expert, suffix)
}

func expertNameArch(arch string, layer, expert int, suffix string) string {
	if arch == "deepseek41" {
		if leaf, ok := v41ExpertLeaf(suffix); ok {
			return layerName(layer, "ffn.experts."+itoa(expert)+"."+leaf)
		}
	}
	return layerName(layer, "mlp.experts."+itoa(expert)+"."+suffix)
}

func v41ExpertLeaf(suffix string) (string, bool) {
	for proj, leaf := range v41ExpertLeafMap {
		if suffix == proj {
			return leaf, true
		}
		if len(suffix) > len(proj) && suffix[:len(proj)] == proj && suffix[len(proj)] == '.' {
			return leaf + suffix[len(proj):], true
		}
	}
	return "", false
}

var v41ExpertLeafMap = map[string]string{
	"gate_proj": "w1",
	"up_proj":   "w3",
	"down_proj": "w2",
}

// routePick is one selected (expert, gate-weight) pair from the router.
type routePick struct {
	expert int
	weight float32
}

func route(m *Model, layer int, xn any, mat matKernel) []routePick {
	cfg := m.Cfg
	E, K := cfg.NumExperts, cfg.NumExpertsPerTok
	logits := mat.mul(routerName(layer), xn, E, cfg.HiddenSize)
	m.addBiasIfPresent(logits, routerBiasName(layer))
	if cfg.isGPTOSS() {
		picks := routeTopKSoftmax(logits, K)
		m.emitExpertRoute(layer, picks)
		m.emitRouteObserved(layer, picks)
		return picks
	}
	probs := softmaxOf(logits)

	// Index list sorted by (prob desc, index asc) — torch.topk's stable order.
	idx := make([]int, E)
	for e := range idx {
		idx[e] = e
	}
	sort.SliceStable(idx, func(a, b int) bool {
		return probs[idx[a]] > probs[idx[b]]
	})

	picks := make([]routePick, K)
	var sum float32
	for i := 0; i < K; i++ {
		e := idx[i]
		picks[i] = routePick{expert: e, weight: probs[e]}
		sum += probs[e]
	}
	if cfg.NormTopKProb && sum != 0 {
		for i := range picks {
			picks[i].weight /= sum
		}
	}
	m.emitExpertRoute(layer, picks)
	m.emitRouteObserved(layer, picks)
	return picks
}

func routeTopKSoftmax(logits []float32, k int) []routePick {
	idx := make([]int, len(logits))
	for e := range idx {
		idx[e] = e
	}
	sort.SliceStable(idx, func(a, b int) bool {
		return logits[idx[a]] > logits[idx[b]]
	})
	if k > len(idx) {
		k = len(idx)
	}
	picks := make([]routePick, k)
	top := make([]float32, k)
	for i := 0; i < k; i++ {
		top[i] = logits[idx[i]]
	}
	probs := softmaxOf(top)
	for i := 0; i < k; i++ {
		picks[i] = routePick{expert: idx[i], weight: probs[i]}
	}
	return picks
}

func softmaxOf(z []float32) []float32 { return softmax.Copy(z) }

func sigmoid(z float32) float32 {
	return 1 / (1 + float32(math.Exp(float64(-z))))
}

func (m *Model) moeHybridRoutedDelta(layer int, xf, delta []float32, picks []routePick) bool {
	if out, handled, err := m.v41HybridHostRouted(layer, xf, picks); handled {
		if err != nil {
			panic(fmt.Sprintf("model: moe hybrid routed failed at layer %d: %v", layer, err))
		}
		copy(delta, out)
		return true
	}
	if out, handled, err := m.v41HybridDeviceRouted(layer, xf, picks); handled {
		if err != nil {
			panic(fmt.Sprintf("model: moe hybrid routed failed at layer %d: %v", layer, err))
		}
		copy(delta, out)
		return true
	}
	return false
}

type moeFFN struct{}

func (moeFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	H := m.Cfg.HiddenSize
	picks := route(m, layer, xn, mat)
	if sk, ok := mat.(sessionQ4KKernel); ok {
		sk.s.recordQ4KExpertRoute(len(picks))
		delta := make([]float32, H)
		prefetchActivatedExperts(m, layer, picks, mat)
		crossLayerGatePrefetch(m, layer, picks, xn, mat)
		batched := false
		if !m.Cfg.isGPTOSS() {
			if xf, ok := xn.([]float32); ok {
				batched = m.moeHybridRoutedDelta(layer, xf, delta, picks)
				if !batched {
					batched = m.batchedMetalExperts(sk.s, layer, xf, delta, picks)
				}
			}
		}
		if !batched {
			for _, pk := range picks {
				var out []float32
				if m.Cfg.isGPTOSS() {
					out = expertGPTOSS(m, layer, pk.expert, xn, mat)
				} else {
					out = expertSwiGLU(m, layer, pk.expert, xn, mat)
				}
				_ = ffn.AddScaled(delta, out, pk.weight)
			}
		}
		if m.has(qwen35SharedExpertName(layer, "gate.weight")) {
			shared := qwen35SharedExpert(m, layer, xn, mat)
			for i := 0; i < H; i++ {
				delta[i] += shared[i]
			}
		}
		return delta
	}
	prefetchActivatedExperts(m, layer, picks, mat)
	crossLayerGatePrefetch(m, layer, picks, xn, mat)
	routedWork := func() ([]float32, error) {
		localDelta := make([]float32, H)
		batched := false
		if !m.Cfg.isGPTOSS() {
			if xf, ok := xn.([]float32); ok {
				batched = m.moeHybridRoutedDelta(layer, xf, localDelta, picks)
				if !batched {
					switch mat.(type) {
					case residentKernel:
						batched = m.hostBatchedGLMExperts(layer, xf, localDelta, picks)
					case splitKernel:
						if splitHostResidentExperts(mat, layer, picks) {
							batched = m.hostBatchedGLMExperts(layer, xf, localDelta, picks)
						}
					default:
						// Unknown kernel: no batched host primitive models it, so take the proven loop.
					}
				}
			}
		}
		if !batched {
			for _, pk := range picks {
				var out []float32
				if m.Cfg.isGPTOSS() {
					out = expertGPTOSS(m, layer, pk.expert, xn, mat)
				} else {
					out = expertSwiGLU(m, layer, pk.expert, xn, mat)
				}
				_ = ffn.AddScaled(localDelta, out, pk.weight)
			}
		}
		return localDelta, nil
	}
	if m.has(qwen35SharedExpertName(layer, "gate.weight")) {
		if overlapped, _, err := OverlappedMoeExecution(routedWork, func() ([]float32, error) {
			return qwen35SharedExpert(m, layer, xn, mat), nil
		}, H); err == nil {
			return overlapped
		}
		delta, _ := routedWork()
		shared := qwen35SharedExpert(m, layer, xn, mat)
		for i := 0; i < H; i++ {
			delta[i] += shared[i]
		}
		return delta
	}
	delta, _ := routedWork()
	return delta
}

func qwen35SharedExpertName(layer int, suffix string) string {
	if suffix == "gate.weight" {
		return layerName(layer, "mlp.shared_expert_gate.weight")
	}
	return layerName(layer, "mlp.shared_expert."+suffix)
}

func qwen35SharedExpert(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.SharedIntermediateSize
	if I == 0 {
		I = cfg.expertIntermediate()
	}
	gn := qwen35SharedExpertName(layer, "gate_proj.weight")
	un := qwen35SharedExpertName(layer, "up_proj.weight")
	dn := qwen35SharedExpertName(layer, "down_proj.weight")
	if siluGatedMLP(cfg) &&
		m.biasFreeGatedMLP(qwen35SharedExpertName(layer, "gate_proj.bias"), qwen35SharedExpertName(layer, "up_proj.bias"), qwen35SharedExpertName(layer, "down_proj.bias")) {
		if sk, ok := mat.(sessionQ4KKernel); ok {
			if xf, ok2 := xn.([]float32); ok2 {
				if out := sk.s.q4kFusedMLP(gn, un, dn, xf); out != nil {
					gate := sigmoid(mat.mul(qwen35SharedExpertName(layer, "gate.weight"), xn, 1, H)[0])
					for i := 0; i < H; i++ {
						out[i] *= gate
					}
					return out
				}
			}
		}
	}
	g := mat.mul(gn, xn, I, H)
	u := mat.mul(un, xn, I, H)
	out, err := ffn.Gated(g, u, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
		return mat.mul(dn, mat.prep(activated), H, I), nil
	})
	if err != nil {
		panic(err)
	}
	// Scalar sigmoid gate: shared_expert_gate is a hidden->1 projection.
	gate := sigmoid(mat.mul(qwen35SharedExpertName(layer, "gate.weight"), xn, 1, H)[0])
	for i := 0; i < H; i++ {
		out[i] *= gate
	}
	return out
}

type glmMoeFFN struct{}

func (glmMoeFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	delta := make([]float32, H)
	picks := glmRoute(m, layer, xn, mat)
	// R3/#5614: same-step activated-set prefetch — see moeFFN.apply. Inert without a ring.
	prefetchActivatedExperts(m, layer, picks, mat)
	crossLayerGatePrefetch(m, layer, picks, xn, mat)
	if shared, ok := m.overlapGLMSharedExpert(layer, xn, picks, mat); ok {
		return shared
	}
	batched := false
	if xf, ok := xn.([]float32); ok {
		batched = m.moeHybridRoutedDelta(layer, xf, delta, picks)
		if !batched {
			if _, host := mat.(residentKernel); host {
				batched = m.hostBatchedGLMExperts(layer, xf, delta, picks)
			} else if splitHostResidentExperts(mat, layer, picks) {
				batched = m.hostBatchedGLMExperts(layer, xf, delta, picks)
			}
		}
	}
	if !batched {
		for _, pk := range picks {
			out := expertSwiGLU(m, layer, pk.expert, xn, mat)
			for i := 0; i < H; i++ {
				delta[i] += pk.weight * out[i]
			}
		}
	}
	if cfg.NSharedExperts > 0 && m.hasWeight(layerName(layer, "mlp.shared_experts.gate_proj.weight")) {
		shared := glmSharedExperts(m, layer, xn, mat)
		for i := 0; i < H; i++ {
			delta[i] += shared[i]
		}
	}
	return delta
}

type glmMoeEPFFN struct {
	plan      TPPlan
	coll      Collective
	rankLocal bool
	rank      int
}

func (k glmMoeEPFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	picks := glmRoute(m, layer, xn, mat)
	if k.rankLocal {
		delta, err := m.expertParallelRankLocalGLMMoEDelta(layer, xn, mat, picks, k.plan, k.rank, k.coll)
		if err != nil {
			panic(fmt.Sprintf("model: rank-local EP forward failed at layer %d rank %d: %v", layer, k.rank, err))
		}
		return delta
	}
	delta, err := m.expertParallelGLMMoEDelta(layer, xn, mat, picks, k.plan, k.coll)
	if err != nil {
		return glmMoeFFN{}.apply(m, layer, xn, mat)
	}
	return delta
}

func glmRoute(m *Model, layer int, xn any, mat matKernel) []routePick {
	cfg := m.Cfg
	E, K := cfg.NumExperts, cfg.NumExpertsPerTok
	logits := mat.mul(routerName(layer), xn, E, cfg.HiddenSize)
	rawWeights := make([]float32, E)
	choice := make([]float32, E)
	correction := m.tensorOptional(layerName(layer, "mlp.gate.e_score_correction_bias"))
	for e, z := range logits {
		w := sigmoid(z)
		rawWeights[e] = w
		choice[e] = w
		if correction != nil {
			choice[e] += correction[e]
		}
	}

	nGroup := cfg.NGroup
	if nGroup <= 0 {
		nGroup = 1
	}
	if nGroup > E {
		nGroup = E
	}
	perGroup := E / nGroup
	topKGroup := cfg.TopKGroup
	if topKGroup <= 0 || topKGroup > nGroup {
		topKGroup = nGroup
	}
	groupScores := make([]float32, nGroup)
	for g := 0; g < nGroup; g++ {
		start := g * perGroup
		end := start + perGroup
		if g == nGroup-1 {
			end = E
		}
		groupScores[g] = sumTopK(choice[start:end], 2)
	}
	groups := make([]int, nGroup)
	for g := range groups {
		groups[g] = g
	}
	sort.SliceStable(groups, func(i, j int) bool {
		return groupScores[groups[i]] > groupScores[groups[j]]
	})
	allowedGroup := make([]bool, nGroup)
	for i := 0; i < topKGroup; i++ {
		allowedGroup[groups[i]] = true
	}

	candidates := make([]int, 0, E)
	for e := 0; e < E; e++ {
		g := e / perGroup
		if g >= nGroup {
			g = nGroup - 1
		}
		if allowedGroup[g] {
			candidates = append(candidates, e)
		}
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		return choice[candidates[i]] > choice[candidates[j]]
	})
	if K > len(candidates) {
		K = len(candidates)
	}
	picks := make([]routePick, K)
	var sum float32
	for i := 0; i < K; i++ {
		e := candidates[i]
		picks[i] = routePick{expert: e, weight: rawWeights[e]}
		sum += picks[i].weight
	}
	if cfg.NormTopKProb && sum != 0 {
		for i := range picks {
			picks[i].weight /= sum
		}
	}
	scale := float32(cfg.RoutedScalingFactor)
	if scale == 0 {
		scale = 1
	}
	for i := range picks {
		picks[i].weight *= scale
	}
	sort.SliceStable(picks, func(i, j int) bool {
		return picks[i].expert < picks[j].expert
	})
	m.emitExpertRoute(layer, picks)
	m.emitRouteObserved(layer, picks)
	return picks
}

func sumTopK(xs []float32, k int) float32 {
	if k > len(xs) {
		k = len(xs)
	}
	idx := make([]int, len(xs))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool {
		return xs[idx[i]] > xs[idx[j]]
	})
	var sum float32
	for i := 0; i < k; i++ {
		sum += xs[idx[i]]
	}
	return sum
}

func glmSharedExperts(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.MoEIntermediateSize * cfg.NSharedExperts
	if I == 0 {
		I = cfg.IntermediateSize
	}
	prefix := layerName(layer, "mlp.shared_experts.")
	g := mat.mul(prefix+"gate_proj.weight", xn, I, H)
	u := mat.mul(prefix+"up_proj.weight", xn, I, H)
	out, err := ffn.Gated(g, u, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
		return mat.mul(prefix+"down_proj.weight", mat.prep(activated), H, I), nil
	})
	if err != nil {
		panic(err)
	}
	return out
}
