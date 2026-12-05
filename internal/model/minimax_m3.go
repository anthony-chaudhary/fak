package model

import (
	"fmt"
	"math"
	"sort"
)

func materializeMiniMaxSharedExperts(cfg Config, man map[string]tensorMeta) error {
	if !cfg.isMiniMax() {
		return nil
	}
	I := cfg.SharedIntermediateSize
	if I == 0 {
		I = cfg.IntermediateSize
	}
	H := cfg.HiddenSize
	for l := 0; l < cfg.NumLayers; l++ {
		name := layerName(l, "mlp.shared_experts.gate_up_proj.weight")
		meta, ok := man[name]
		if !ok {
			continue
		}
		wantShape := []int{2 * I, H}
		if !sameShape(meta.Shape, wantShape) {
			return fmt.Errorf("model: MiniMax shared expert %s has shape %v, want %v", name, meta.Shape, wantShape)
		}
		partBytes := I * H * 4
		if meta.Nbytes != 2*partBytes {
			return fmt.Errorf("model: MiniMax shared expert %s has %d bytes, shape %v f32 implies %d",
				name, meta.Nbytes, meta.Shape, 2*partBytes)
		}
		gateName := layerName(l, "mlp.shared_experts.gate_proj.weight")
		upName := layerName(l, "mlp.shared_experts.up_proj.weight")
		if _, exists := man[gateName]; exists {
			return fmt.Errorf("model: cannot split %s: component %s already present", name, gateName)
		}
		if _, exists := man[upName]; exists {
			return fmt.Errorf("model: cannot split %s: component %s already present", name, upName)
		}
		man[gateName] = tensorMeta{Dtype: meta.Dtype, Shape: []int{I, H}, Offset: meta.Offset, Nbytes: partBytes}
		man[upName] = tensorMeta{Dtype: meta.Dtype, Shape: []int{I, H}, Offset: meta.Offset + partBytes, Nbytes: partBytes}
		delete(man, name)
	}
	return nil
}

func (m *Model) layerMiniMax(l int, x [][]float32, rp rope) {
	cfg := m.Cfg
	eps := float32(cfg.RMSNormEps)
	attnNorm := m.attentionNorms(l)
	mlpNorm := m.mlpNorms(l)
	attnSub := func(xn [][]float32) [][]float32 { return m.minimaxAttnSeq(l, xn, rp) }
	mlpSub := func(xn [][]float32) [][]float32 { return m.mlpSeq(l, xn) }
	composeSeqSublayer(cfg.BlockTopology, x, attnNorm, eps, cfg, attnSub)
	composeSeqSublayer(cfg.BlockTopology, x, mlpNorm, eps, cfg, mlpSub)
}

func (m *Model) minimaxAttnSeq(l int, xn [][]float32, rp rope) [][]float32 {
	if m.Cfg.isMSALayer(l) {
		return m.minimaxMSAAttnSeq(l, xn, rp)
	}
	return m.attnSeq(l, xn, rp)
}

func (m *Model) minimaxMSAAttnSeq(l int, xn [][]float32, rp rope) [][]float32 {
	cfg := m.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	seq := len(xn)
	p := func(s string) string { return layerName(l, s) }

	q := make([][]float32, seq)
	k := make([][]float32, seq)
	v := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		q[t] = m.residentMatRows(p("self_attn.q_proj.weight"), xn[t], nH*hd, H)
		k[t] = m.residentMatRows(p("self_attn.k_proj.weight"), xn[t], nKV*hd, H)
		v[t] = m.residentMatRows(p("self_attn.v_proj.weight"), xn[t], nKV*hd, H)
		m.applyProjBias(l, q[t], k[t], v[t])
		m.applyLayerQKNorm(l, q[t], k[t])
		ropeRowQKInto(q[t], k[t], rp.cos[t], rp.sin[t], hd, nH, nKV)
	}

	// lightning-indexer block selection, one admitted-key set per (GQA group, query).
	sel := m.minimaxIndexerSelect(l, xn, rp)

	scale := cfg.attnScale()
	attnOut := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		attnOut[t] = make([]float32, nH*hd)
		for h := 0; h < nH; h++ {
			kvh := h / grp
			admitted := sel[t]
			qh := q[t][h*hd : (h+1)*hd]
			scores := make([]float32, len(admitted))
			for i, kp := range admitted {
				scores[i] = dot(qh, k[kp][kvh*hd:(kvh+1)*hd]) * scale
			}
			softmaxInPlace(scores)
			o := attnOut[t][h*hd : (h+1)*hd]
			for i, kp := range admitted {
				vh := v[kp][kvh*hd : (kvh+1)*hd]
				w := scores[i]
				saxpy(o, vh, w)
			}
		}
		attnOut[t] = m.residentMatRows(p("self_attn.o_proj.weight"), attnOut[t], H, nH*hd)
		m.addBiasIfPresent(attnOut[t], p("self_attn.o_proj.bias"))
	}
	return attnOut
}

// iotaInts returns the identity index slice [0, 1, …, n-1].
func iotaInts(n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = i
	}
	return s
}

func (m *Model) minimaxIndexerSelect(l int, xn [][]float32, rp rope) [][]int {
	blocks := m.minimaxIndexerSelectBlocks(l, xn, rp)
	seq := len(xn)
	blockSize := m.Cfg.IndexBlockSize
	keyPos := iotaInts(seq)
	out := make([][]int, seq)
	for qpos := 0; qpos < seq; qpos++ {
		keys, ok := msaSelectedKeyPositions(keyPos, qpos, blockSize, blocks[qpos])
		if !ok {
			panic("model: minimax_m3 indexer key broadcast failed")
		}
		out[qpos] = keys
	}
	return out
}

func (m *Model) minimaxIndexerSelectBlocks(l int, xn [][]float32, rp rope) [][]int {
	cfg := m.Cfg
	nIdx := cfg.IndexNHeads
	seq := len(xn)
	blockSize := cfg.IndexBlockSize
	topK := cfg.IndexTopKBlocks
	local := cfg.IndexLocalBlocks
	idxQ, idxK := m.minimaxIndexerProject(l, xn, rp)

	keyPos := iotaInts(seq)
	out := make([][]int, seq)
	for qpos := 0; qpos < seq; qpos++ {
		merged := map[int]float64{}
		for g := 0; g < nIdx; g++ {
			scores := make([]float64, seq) // entries > qpos are unused (causal skip in msaBlockScores)
			for kk := 0; kk <= qpos; kk++ {
				scores[kk] = float64(dot(idxQ[qpos][g], idxK[kk]))
			}
			bs, ok := msaBlockScores(scores, keyPos, qpos, blockSize)
			if !ok {
				panic("model: minimax_m3 indexer block-score failed")
			}
			mergeMaxBlockScores(merged, bs)
		}
		out[qpos] = minimaxSelectBlocks(merged, qpos, blockSize, topK, local)
	}
	return out
}

func mergeMaxBlockScores(dst, src map[int]float64) {
	for block, score := range src {
		if current, seen := dst[block]; !seen || score > current {
			dst[block] = score
		}
	}
}

func minimaxSelectBlocks(blockScores map[int]float64, qpos, blockSize, topKBlocks, localBlocks int) []int {
	qb := qpos / blockSize
	type cand struct {
		b int
		s float64
	}
	cands := make([]cand, 0, len(blockScores))
	for b, s := range blockScores {
		if localBlocks > 0 && b <= qb && b >= qb-localBlocks+1 {
			s = math.Inf(1) // always-on local window forced visible
		}
		cands = append(cands, cand{b, s})
	}
	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].s == cands[j].s {
			return cands[i].b < cands[j].b
		}
		return cands[i].s > cands[j].s
	})
	n := topKBlocks
	if n > len(cands) {
		n = len(cands)
	}
	out := make([]int, 0, n)
	for i := 0; i < n; i++ {
		out = append(out, cands[i].b)
	}
	sort.Ints(out)
	return out
}

func (m *Model) minimaxIndexerProject(l int, xn [][]float32, rp rope) ([][][]float32, [][]float32) {
	cfg := m.Cfg
	H := cfg.HiddenSize
	nIdx := cfg.IndexNHeads
	idxDim := cfg.IndexHeadDim
	rot := cfg.rotaryDim()
	seq := len(xn)
	eps := float32(cfg.RMSNormEps)
	ip := func(s string) string { return layerName(l, "self_attn.indexer."+s) }
	qNorm := m.tensor(ip("q_norm.weight"))
	kNorm := m.tensor(ip("k_norm.weight"))

	idxQ := make([][][]float32, seq)
	idxK := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		qf := m.residentMatRows(ip("q_proj.weight"), xn[t], nIdx*idxDim, H)
		kf := m.residentMatRows(ip("k_proj.weight"), xn[t], idxDim, H)
		idxQ[t] = make([][]float32, nIdx)
		for h := 0; h < nIdx; h++ {
			head := qf[h*idxDim : (h+1)*idxDim]
			applyRMSNormInPlaceCfg(head, qNorm, eps, cfg)
			applyRopeRow(head[:rot], rp.cos[t], rp.sin[t])
			idxQ[t][h] = head
		}
		applyRMSNormInPlaceCfg(kf, kNorm, eps, cfg)
		applyRopeRow(kf[:rot], rp.cos[t], rp.sin[t])
		idxK[t] = kf
	}
	return idxQ, idxK
}

func (m *Model) minimaxIndexerNormalizedBlocks(l int, hidden []float32, seq int) [][]int {
	cfg := m.Cfg
	H := cfg.HiddenSize
	w := m.tensor(layerName(l, "input_layernorm.weight"))
	xn := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		xn[t] = normCfg(hidden[t*H:(t+1)*H], w, m.tensorOptional(layerName(l, "input_layernorm.bias")), float32(cfg.RMSNormEps), cfg)
	}
	return m.minimaxIndexerSelectBlocks(l, xn, newRopeForLayer(cfg, l, seq))
}

type minimaxMoeFFN struct{}

func (minimaxMoeFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	delta := make([]float32, H)
	for _, pk := range glmRoute(m, layer, xn, mat) {
		out := expertMiniMaxOAI(m, layer, pk.expert, xn, mat)
		for i := 0; i < H; i++ {
			delta[i] += pk.weight * out[i]
		}
	}
	if cfg.NSharedExperts > 0 && m.has(layerName(layer, "mlp.shared_experts.gate_proj.weight")) {
		shared := minimaxSharedExpertOAI(m, layer, xn, mat)
		for i := 0; i < H; i++ {
			delta[i] += shared[i]
		}
	}
	return delta
}

func expertMiniMaxOAI(m *Model, layer, expert int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	g := mat.mul(expertName(layer, expert, "gate_proj.weight"), xn, I, H)
	u := mat.mul(expertName(layer, expert, "up_proj.weight"), xn, I, H)
	m.addBiasIfPresent(g, expertName(layer, expert, "gate_proj.bias"))
	m.addBiasIfPresent(u, expertName(layer, expert, "up_proj.bias"))
	swigluOAIInPlace(g, u, cfg)
	out := mat.mul(expertName(layer, expert, "down_proj.weight"), mat.prep(g), H, I)
	m.addBiasIfPresent(out, expertName(layer, expert, "down_proj.bias"))
	return out
}

type minimaxDenseFFN struct{}

func (minimaxDenseFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.DenseIntermediateSize
	if I == 0 {
		I = cfg.IntermediateSize
	}
	p := func(s string) string { return layerName(layer, s) }
	g := mat.mul(p("mlp.gate_proj.weight"), xn, I, H)
	u := mat.mul(p("mlp.up_proj.weight"), xn, I, H)
	m.addBiasIfPresent(g, p("mlp.gate_proj.bias"))
	m.addBiasIfPresent(u, p("mlp.up_proj.bias"))
	swigluOAIInPlace(g, u, cfg)
	out := mat.mul(p("mlp.down_proj.weight"), mat.prep(g), H, I)
	m.addBiasIfPresent(out, p("mlp.down_proj.bias"))
	return out
}

func minimaxSharedExpertOAI(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.SharedIntermediateSize
	if I == 0 {
		I = cfg.IntermediateSize
	}
	prefix := layerName(layer, "mlp.shared_experts.")
	g := mat.mul(prefix+"gate_proj.weight", xn, I, H)
	u := mat.mul(prefix+"up_proj.weight", xn, I, H)
	swigluOAIInPlace(g, u, cfg)
	return mat.mul(prefix+"down_proj.weight", mat.prep(g), H, I)
}

func swigluOAIInPlace(g, u []float32, cfg Config) {
	limit := float32(cfg.SwigluLimit)
	alpha := float32(cfg.SwigluAlpha)
	if alpha == 0 {
		alpha = 1.702
	}
	for i := range g {
		gate := g[i]
		up := u[i]
		if limit > 0 {
			if gate > limit {
				gate = limit
			}
			if up > limit {
				up = limit
			} else if up < -limit {
				up = -limit
			}
		}
		glu := gate * sigmoid(gate*alpha)
		g[i] = (up + 1) * glu
	}
}
