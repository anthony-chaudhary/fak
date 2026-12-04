package model

import (
	"math"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

func (m *Model) layerMiniMaxM4(l int, x [][]float32, postAttn [][][]float32, rp rope) [][]float32 {
	cfg := m.Cfg
	eps := float32(cfg.RMSNormEps)
	attnNorm := m.attentionNorms(l)
	mlpNorm := m.mlpNorms(l)
	lookahead := cfg.msa2LookaheadLayers()

	xn := make([][]float32, len(x))
	for t := range x {
		xn[t] = normCfg(x[t], attnNorm.pre, attnNorm.preBias, eps, cfg)
	}

	idxInput := xn
	if lookahead > 0 && l >= lookahead && postAttn[l-lookahead] != nil {
		prev := postAttn[l-lookahead]
		idxInput = make([][]float32, len(prev))
		for t := range prev {
			idxInput[t] = normCfg(prev[t], attnNorm.pre, attnNorm.preBias, eps, cfg)
		}
	}

	attnOut := m.minimaxM4AttnSeq(l, xn, idxInput, rp)
	post := make([][]float32, len(x))
	for t := range x {
		for i := range x[t] {
			x[t][i] += attnOut[t][i]
		}
		post[t] = append([]float32(nil), x[t]...)
	}

	mlpSub := func(mn [][]float32) [][]float32 { return m.mlpSeq(l, mn) }
	composeSeqSublayer(cfg.BlockTopology, x, mlpNorm, eps, cfg, mlpSub)
	return post
}

func (m *Model) minimaxM4KVProjName(l int) string {
	kvName := layerName(l, "self_attn.kv_proj.weight")
	if m.has(kvName) {
		return kvName
	}
	return layerName(l, "self_attn.k_proj.weight")
}

func (m *Model) minimaxM4AttnSeq(l int, xn, idxInput [][]float32, rp rope) [][]float32 {
	cfg := m.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH := cfg.NumHeads
	rot := cfg.rotaryDim()
	vDim := cfg.msa2ValueDim()
	seq := len(xn)
	p := func(s string) string { return layerName(l, s) }
	kvWeight := m.minimaxM4KVProjName(l)

	q := make([][]float32, seq)
	k := make([][]float32, seq)
	v := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		q[t] = m.residentMatRows(p("self_attn.q_proj.weight"), xn[t], nH*hd, H)
		c := m.residentMatRows(kvWeight, xn[t], hd, H)
		m.applyLayerQKNorm(l, q[t], c)
		ropeRowQKInto(q[t], c, rp.cos[t], rp.sin[t], hd, nH, 1)
		k[t] = c
		v[t] = c[rot : rot+vDim]
	}

	sel := m.minimaxM4IndexerSelect(l, idxInput, rp)
	scale := cfg.attnScale()
	attnOut := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		attnOut[t] = make([]float32, nH*vDim)
		admitted := sel[t]
		for h := 0; h < nH; h++ {
			qh := q[t][h*hd : (h+1)*hd]
			scores := make([]float32, len(admitted))
			for i, kp := range admitted {
				scores[i] = dot(qh, k[kp]) * scale
			}
			softmaxInPlace(scores)
			o := attnOut[t][h*vDim : (h+1)*vDim]
			for i, kp := range admitted {
				saxpy(o, v[kp], scores[i])
			}
		}
		attnOut[t] = m.residentMatRows(p("self_attn.o_proj.weight"), attnOut[t], H, nH*vDim)
		m.addBiasIfPresent(attnOut[t], p("self_attn.o_proj.bias"))
	}
	return attnOut
}

func (m *Model) minimaxM4PoolQuery(l int) []float32 {
	if w := m.tensorOptional(layerName(l, "self_attn.indexer.pool_q.weight")); len(w) > 0 {
		return w
	}
	if w := m.tensorOptional(layerName(l, "self_attn.indexer.compress_q.weight")); len(w) > 0 {
		return w
	}
	return nil
}

func msa2CompressWindow(keys [][]float32, qHat []float32, idxDim int) []float32 {
	n := len(keys)
	if n == 0 {
		return nil
	}
	if n == 1 || len(qHat) == 0 {
		out := make([]float32, idxDim)
		if n == 1 {
			copy(out, keys[0])
			return out
		}
		inv := float32(1.0 / float64(n))
		for _, k := range keys {
			saxpy(out, k, inv)
		}
		return out
	}
	scale := float32(1.0 / math.Sqrt(float64(idxDim)))
	weights := make([]float32, n)
	for i, k := range keys {
		weights[i] = dot(qHat, k) * scale
	}
	softmaxInPlace(weights)
	out := make([]float32, idxDim)
	for i, k := range keys {
		saxpy(out, k, weights[i])
	}
	return out
}

func msa2SelectBlocks(blockScores map[int]float64, qpos, blockSize, topKBlocks, localBlocks, initBlocks int) []int {
	qb := qpos / blockSize
	type cand struct {
		b int
		s float64
	}
	cands := make([]cand, 0, len(blockScores))
	for b, s := range blockScores {
		if (initBlocks > 0 && b < initBlocks) || (localBlocks > 0 && b <= qb && b >= qb-localBlocks+1) {
			s = math.Inf(1)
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

func (m *Model) minimaxM4IndexerSelect(l int, idxInput [][]float32, rp rope) [][]int {
	cfg := m.Cfg
	nIdx := cfg.IndexNHeads
	idxDim := cfg.IndexHeadDim
	blockSize := cfg.IndexBlockSize
	topK := cfg.IndexTopKBlocks
	local := cfg.IndexLocalBlocks
	initBlocks := cfg.IndexInitBlocks
	compress := cfg.msa2CompressFactor()
	seq := len(idxInput)

	idxQ, idxK := m.minimaxIndexerProject(l, idxInput, rp)
	qHat := m.minimaxM4PoolQuery(l)
	scale := float64(1.0 / math.Sqrt(float64(idxDim)))
	keyPos := iotaInts(seq)

	out := make([][]int, seq)
	for qpos := 0; qpos < seq; qpos++ {
		nCausal := qpos + 1
		nWin := (nCausal + compress - 1) / compress
		compKeys := make([][]float32, nWin)
		winBlock := make([]int, nWin)
		for w := 0; w < nWin; w++ {
			start := w * compress
			end := start + compress
			if end > nCausal {
				end = nCausal
			}
			compKeys[w] = msa2CompressWindow(idxK[start:end], qHat, idxDim)
			winBlock[w] = start / blockSize
		}
		blockScores := make(map[int]float64, nCausal/blockSize+1)
		for w := 0; w < nWin; w++ {
			b := winBlock[w]
			for h := 0; h < nIdx; h++ {
				sc := float64(dot(idxQ[qpos][h], compKeys[w])) * scale
				if cur, ok := blockScores[b]; !ok || sc > cur {
					blockScores[b] = sc
				}
			}
		}
		blocks := msa2SelectBlocks(blockScores, qpos, blockSize, topK, local, initBlocks)
		keys, ok := msaSelectedKeyPositions(keyPos, qpos, blockSize, blocks)
		if !ok {
			panic("model: minimax_m4 indexer key broadcast failed")
		}
		out[qpos] = keys
	}
	return out
}

type minimaxM4DenseFFN struct{}

func (minimaxM4DenseFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.DenseIntermediateSize
	if I == 0 {
		I = cfg.IntermediateSize
	}
	p := func(s string) string { return layerName(layer, s) }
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
