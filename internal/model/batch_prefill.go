package model

import (
	"fmt"
	"runtime"
	"sync"
	"weak"
)

type lmHeadProjectionMode uint8

const (
	lmHeadProjectUnspecified lmHeadProjectionMode = iota
	lmHeadProjectFullSequence
	lmHeadProjectSampledRows
)

func selectLMHeadProjectionRows(dst, hidden []float32, hiddenSize int, sampledRows []int, mode lmHeadProjectionMode) ([]float32, error) {
	if hiddenSize <= 0 {
		return nil, fmt.Errorf("model: lm_head hidden size must be positive, got %d", hiddenSize)
	}
	if len(hidden)%hiddenSize != 0 {
		return nil, fmt.Errorf("model: lm_head hidden panel length %d is not divisible by hidden size %d", len(hidden), hiddenSize)
	}

	switch mode {
	case lmHeadProjectFullSequence:
		if len(sampledRows) != 0 {
			return nil, fmt.Errorf("model: full-sequence lm_head projection cannot also specify sampled rows")
		}
		return hidden, nil
	case lmHeadProjectSampledRows:
		if len(sampledRows) == 0 {
			return nil, fmt.Errorf("model: sampled lm_head projection requires at least one row")
		}
	default:
		return nil, fmt.Errorf("model: unknown lm_head projection mode %d", mode)
	}

	panelRows := len(hidden) / hiddenSize
	previous := -1
	for i, row := range sampledRows {
		if row < 0 || row >= panelRows {
			return nil, fmt.Errorf("model: sampled lm_head row %d at index %d is outside [0,%d)", row, i, panelRows)
		}
		if i > 0 && row <= previous {
			return nil, fmt.Errorf("model: sampled lm_head rows must be strictly increasing: row %d follows %d", row, previous)
		}
		previous = row
	}

	needed := len(sampledRows) * hiddenSize // bounded by the validated distinct panel rows
	if cap(dst) < needed {
		dst = make([]float32, needed)
	} else {
		dst = dst[:needed]
	}
	for outRow, sourceRow := range sampledRows {
		copy(dst[outRow*hiddenSize:(outRow+1)*hiddenSize], hidden[sourceRow*hiddenSize:(sourceRow+1)*hiddenSize])
	}
	return dst, nil
}

func lmHeadProjectedRows(selected []float32, hiddenSize int) int {
	if hiddenSize <= 0 || len(selected)%hiddenSize != 0 {
		panic("model: invalid selected lm_head panel")
	}
	return len(selected) / hiddenSize
}

type prefillExpertWarmArm struct {
	enabled bool
	hook    func(layer int)
	// warmer is set when the env-armed next-layer warmer owns hook (prefill_expert_warm.go).
	warmer *prefillNextLayerWarmer
}

var prefillExpertWarmArms sync.Map // map[weak.Pointer[Session]]*prefillExpertWarmArm

func (s *Session) SetPrefillExpertWarm(enabled bool, hook func(layer int)) {
	if s == nil {
		return
	}
	key := weak.Make(s)
	if !enabled {
		prefillExpertWarmArms.Delete(key)
		runtime.KeepAlive(s)
		return
	}
	if _, loaded := prefillExpertWarmArms.Swap(key, &prefillExpertWarmArm{enabled: true, hook: hook}); !loaded {
		runtime.AddCleanup(s, func(k weak.Pointer[Session]) { prefillExpertWarmArms.Delete(k) }, key)
	}
	runtime.KeepAlive(s)
}

func (bs *BatchSession) prefillExpertWarmFire() func(int) {
	for _, s := range bs.Seqs {
		v, ok := prefillExpertWarmArms.Load(weak.Make(s))
		runtime.KeepAlive(s)
		if !ok {
			continue
		}
		a, _ := v.(*prefillExpertWarmArm)
		if a != nil && a.enabled && a.hook != nil {
			return a.hook
		}
	}
	return nil
}

func (bs *BatchSession) PrefillEach(prompts [][]int) [][]float32 {
	if len(prompts) != len(bs.Seqs) {
		panic("model: PrefillEach prompt count != batch size")
	}
	if P, ok := rectangularPrefillLen(prompts); ok && batchRectFastPathOK(bs.M.Cfg, bs.Quant) {
		if bs.Quant {
			return bs.prefillEachRectQ(prompts, P, true)
		}
		return bs.prefillEachRectF32(prompts, P, true)
	}
	out := make([][]float32, len(prompts))
	for b, p := range prompts {
		out[b] = bs.Seqs[b].Prefill(p)
	}
	return out
}

func (bs *BatchSession) PrefillEachNoLogits(prompts [][]int) {
	if len(prompts) != len(bs.Seqs) {
		panic("model: PrefillEachNoLogits prompt count != batch size")
	}
	if P, ok := rectangularNoLogitsPrefillLen(prompts); ok && batchRectFastPathOK(bs.M.Cfg, bs.Quant) {
		if bs.Quant {
			bs.prefillEachRectQ(prompts, P, false)
			return
		}
		bs.prefillEachRectF32(prompts, P, false)
		return
	}
	for b, p := range prompts {
		bs.Seqs[b].PrefillNoLogits(p)
	}
}

func rectangularNoLogitsPrefillLen(prompts [][]int) (int, bool) {
	return rectangularPrefillLenMin(prompts, 1)
}

func rectangularPrefillLen(prompts [][]int) (int, bool) {
	return rectangularPrefillLenMin(prompts, 2)
}

func rectangularPrefillLenMin(prompts [][]int, minPrompts int) (int, bool) {
	if len(prompts) < minPrompts {
		return 0, false
	}
	P := len(prompts[0])
	if P == 0 || P > batchRectPrefillMaxTokens {
		return 0, false
	}
	for _, p := range prompts[1:] {
		if len(p) != P {
			return 0, false
		}
	}
	return P, true
}

func (bs *BatchSession) prefillEachRectF32(prompts [][]int, P int, wantLogits bool) [][]float32 {
	return bs.prefillEachPackedF32(prompts, packedUniformOffsets(len(prompts), P), P, wantLogits)
}

func (bs *BatchSession) prefillEachPackedF32(prompts [][]int, offsets []int, P int, wantLogits bool) [][]float32 {
	dispatchWorkers := currentWorkerCount()
	m, cfg := bs.M, bs.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	w := nKV * hd
	scale := cfg.attnScale()
	B, N := len(prompts), offsets[len(prompts)]

	baseB, caches, cosN, sinN := bs.packedPrefillGeometry(prompts, offsets)
	X := make([]float32, N*H)
	m.embedPackedRowsInto(X, prompts, offsets, P, H, cfg, dispatchWorkers)

	warmFire := bs.prefillExpertWarmFire()

	for l := 0; l < cfg.NumLayers; l++ {
		if warmFire != nil {
			warmFire(l)
		}
		lp := func(s string) string { return layerName(l, s) }

		Xn := make([]float32, N*H)
		wIn := m.tensor(lp("input_layernorm.weight"))
		bIn := m.tensorOptional(lp("input_layernorm.bias"))
		parFor(N, dispatchWorkers, func(lo, hi int) {
			for row := lo; row < hi; row++ {
				copy(Xn[row*H:(row+1)*H], normCfg(X[row*H:(row+1)*H], wIn, bIn, eps, cfg))
			}
		})

		Q := matMulBatch(m.tensor(lp("self_attn.q_proj.weight")), Xn, nH*hd, H, N)
		K := matMulBatch(m.tensor(lp("self_attn.k_proj.weight")), Xn, w, H, N)
		V := matMulBatch(m.tensor(lp("self_attn.v_proj.weight")), Xn, w, H, N)
		for row := 0; row < N; row++ {
			m.applyProjBias(l, Q[row*nH*hd:(row+1)*nH*hd], K[row*w:(row+1)*w], V[row*w:(row+1)*w])
			m.applyLayerQKNorm(l, Q[row*nH*hd:(row+1)*nH*hd], K[row*w:(row+1)*w])
		}

		for b, c := range caches {
			for t := range prompts[b] {
				row := offsets[b] + t
				c.Kraw[l] = append(c.Kraw[l], K[row*w:(row+1)*w]...)
			}
		}
		parFor(N, dispatchWorkers, func(lo, hi int) {
			for row := lo; row < hi; row++ {
				ropeRowQKInto(Q[row*nH*hd:(row+1)*nH*hd], K[row*w:(row+1)*w], cosN[row], sinN[row], hd, nH, nKV)
			}
		})
		for b, c := range caches {
			c.appendBatchedKV(l, K[offsets[b]*w:offsets[b+1]*w], V[offsets[b]*w:offsets[b+1]*w], len(prompts[b]), w)
		}

		attnOut := make([]float32, N*nH*hd)
		attnPrefillPackedF32Into(attnOut, Q, caches, baseB, offsets, l, P, nH, hd, w, grp, cfg.windowForLayer(l), scale)

		O := matMulBatch(m.tensor(lp("self_attn.o_proj.weight")), attnOut, H, nH*hd, N)
		for row := 0; row < N; row++ {
			m.addBiasIfPresent(O[row*H:(row+1)*H], lp("self_attn.o_proj.bias"))
		}
		for i := range X {
			X[i] += O[i]
		}

		Xn2 := make([]float32, N*H)
		wPost := m.tensor(lp("post_attention_layernorm.weight"))
		bPost := m.tensorOptional(lp("post_attention_layernorm.bias"))
		parFor(N, dispatchWorkers, func(lo, hi int) {
			for row := lo; row < hi; row++ {
				copy(Xn2[row*H:(row+1)*H], normCfg(X[row*H:(row+1)*H], wPost, bPost, eps, cfg))
			}
		})
		Down := m.batchedGatedMLP(lp, Xn2, N, H, cfg.IntermediateSize, cfg)
		for i := range X {
			X[i] += Down[i]
		}
	}

	bs.finishPackedPrefillPositions(baseB, prompts)
	if !wantLogits {
		return nil
	}
	for b := range baseB {
		baseB[b] = offsets[b+1] - 1
	}
	Xnorm, err := selectLMHeadProjectionRows(make([]float32, B*H), X, H, baseB, lmHeadProjectSampledRows)
	if err != nil {
		panic(err) // internal rectangular geometry is validated before this point
	}
	projectedRows := lmHeadProjectedRows(Xnorm, H)
	for b := 0; b < projectedRows; b++ {
		copy(Xnorm[b*H:(b+1)*H], m.finalNorm(Xnorm[b*H:(b+1)*H]))
	}
	Logits := matMulBatch(m.lmHead(), Xnorm, cfg.VocabSize, H, projectedRows)
	return splitScaledLogits(nil, Logits, projectedRows, cfg.VocabSize, cfg)
}

func (bs *BatchSession) prefillEachRectQ(prompts [][]int, P int, wantLogits bool) [][]float32 {
	return bs.prefillEachPackedQ(prompts, packedUniformOffsets(len(prompts), P), P, wantLogits)
}

func (bs *BatchSession) prefillEachPackedQ(prompts [][]int, offsets []int, P int, wantLogits bool) [][]float32 {
	dispatchWorkers := currentWorkerCount()
	m, cfg := bs.M, bs.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	w := nKV * hd
	scale := cfg.attnScale()
	B, N := len(prompts), offsets[len(prompts)]
	if bs.scratch == nil {
		bs.scratch = &q8Panel{}
	}
	if bs.pbuf == nil {
		bs.pbuf = &batchRectPrefillBuf{}
	}
	pb := bs.pbuf

	baseB := growInts(pb.base, B)
	pb.base = baseB
	caches := growCaches(pb.caches, B)
	pb.caches = caches
	inv := cachedInvFreq(cfg, 0)
	cosN := grow2D(pb.cos, N, len(inv))
	pb.cos = cosN
	sinN := grow2D(pb.sin, N, len(inv))
	pb.sin = sinN
	for b, s := range bs.Seqs {
		baseB[b] = s.Cache.Len()
		caches[b] = s.Cache
		for t := range prompts[b] {
			row := offsets[b] + t
			ropeRowInto(cosN[row], sinN[row], inv, baseB[b]+t)
		}
	}
	X := grow(pb.X, N*H)
	pb.X = X
	m.embedPackedRowsInto(X, prompts, offsets, P, H, cfg, dispatchWorkers)

	warmFire := bs.prefillExpertWarmFire()

	for l := 0; l < cfg.NumLayers; l++ {
		if warmFire != nil {
			warmFire(l)
		}
		lp := func(s string) string { return layerName(l, s) }
		ql := m.q8Layer(l)

		Xn := grow(pb.Xn, N*H)
		pb.Xn = Xn
		wIn := m.tensor(lp("input_layernorm.weight"))
		bIn := m.tensorOptional(lp("input_layernorm.bias"))
		parFor(N, dispatchWorkers, func(lo, hi int) {
			for row := lo; row < hi; row++ {
				if cfg.NormGain1p || cfg.LayerNorm {
					copy(Xn[row*H:(row+1)*H], normCfg(X[row*H:(row+1)*H], wIn, bIn, eps, cfg))
				} else {
					rmsnormInto(Xn[row*H:(row+1)*H], X[row*H:(row+1)*H], wIn, eps)
				}
			}
		})
		quantizeBatchPanelInto(bs.scratch, Xn, N, H)
		Q := grow(pb.Q, N*nH*hd)
		pb.Q = Q
		K := grow(pb.K, N*w)
		pb.K = K
		V := grow(pb.V, N*w)
		pb.V = V
		qGemm8IntoMany(bs.scratch,
			qgemm8Target{qt: ql.qProj, Y: Q},
			qgemm8Target{qt: ql.kProj, Y: K},
			qgemm8Target{qt: ql.vProj, Y: V},
		)
		for row := 0; row < N; row++ {
			m.applyProjBias(l, Q[row*nH*hd:(row+1)*nH*hd], K[row*w:(row+1)*w], V[row*w:(row+1)*w])
			m.applyLayerQKNorm(l, Q[row*nH*hd:(row+1)*nH*hd], K[row*w:(row+1)*w])
		}

		for b, c := range caches {
			for t := range prompts[b] {
				row := offsets[b] + t
				c.Kraw[l] = append(c.Kraw[l], K[row*w:(row+1)*w]...)
			}
		}
		parFor(N, dispatchWorkers, func(lo, hi int) {
			for row := lo; row < hi; row++ {
				ropeRowQKInto(Q[row*nH*hd:(row+1)*nH*hd], K[row*w:(row+1)*w], cosN[row], sinN[row], hd, nH, nKV)
			}
		})
		for b, c := range caches {
			c.appendBatchedKV(l, K[offsets[b]*w:offsets[b+1]*w], V[offsets[b]*w:offsets[b+1]*w], len(prompts[b]), w)
		}

		attnOut := grow(pb.attn, N*nH*hd)
		pb.attn = attnOut
		clear(attnOut)
		pb.scores = attnPrefillPackedQInto(attnOut, Q, K, V, caches, baseB, offsets, l, P, nH, hd, w, grp, cfg.windowForLayer(l), scale, pb.scores)

		quantizeBatchPanelInto(bs.scratch, attnOut, N, nH*hd)
		O := grow(pb.O, N*H)
		pb.O = O
		qGemm8Into(ql.oProj, bs.scratch, O)
		for row := 0; row < N; row++ {
			m.addBiasIfPresent(O[row*H:(row+1)*H], lp("self_attn.o_proj.bias"))
		}
		for i := range X {
			X[i] += O[i]
		}

		Xn2 := grow(pb.Xn2, N*H)
		pb.Xn2 = Xn2
		wPost := m.tensor(lp("post_attention_layernorm.weight"))
		bPost := m.tensorOptional(lp("post_attention_layernorm.bias"))
		parFor(N, dispatchWorkers, func(lo, hi int) {
			for row := lo; row < hi; row++ {
				if cfg.NormGain1p || cfg.LayerNorm {
					copy(Xn2[row*H:(row+1)*H], normCfg(X[row*H:(row+1)*H], wPost, bPost, eps, cfg))
				} else {
					rmsnormInto(Xn2[row*H:(row+1)*H], X[row*H:(row+1)*H], wPost, eps)
				}
			}
		})
		I := cfg.IntermediateSize
		quantizeBatchPanelInto(bs.scratch, Xn2, N, H)
		G := grow(pb.G, N*I)
		pb.G = G
		U := grow(pb.U, N*I)
		pb.U = U
		qGemm8IntoMany(bs.scratch,
			qgemm8Target{qt: ql.gateProj, Y: G},
			qgemm8Target{qt: ql.upProj, Y: U},
		)
		m.fuseGatedMLPPanels(lp, G, U, N, I, cfg)
		quantizeBatchPanelInto(bs.scratch, G, N, I)
		Down := grow(pb.Down, N*H)
		pb.Down = Down
		qGemm8Into(ql.downProj, bs.scratch, Down)
		for row := 0; row < N; row++ {
			m.addBiasIfPresent(Down[row*H:(row+1)*H], lp("mlp.down_proj.bias"))
		}
		for i := range X {
			X[i] += Down[i]
		}
	}

	bs.finishPackedPrefillPositions(baseB, prompts)
	if !wantLogits {
		return nil
	}
	for b := range baseB {
		baseB[b] = offsets[b+1] - 1
	}
	Xnorm, err := selectLMHeadProjectionRows(grow(pb.Xnorm, B*H), X, H, baseB, lmHeadProjectSampledRows)
	if err != nil {
		panic(err) // internal rectangular geometry is validated before this point
	}
	pb.Xnorm = Xnorm
	projectedRows := lmHeadProjectedRows(Xnorm, H)
	normW := m.tensor("model.norm.weight")
	for b := 0; b < projectedRows; b++ {
		if cfg.NormGain1p || cfg.LayerNorm {
			copy(Xnorm[b*H:(b+1)*H], m.finalNorm(Xnorm[b*H:(b+1)*H]))
		} else {
			rmsnormInto(Xnorm[b*H:(b+1)*H], Xnorm[b*H:(b+1)*H], normW, eps)
		}
	}
	quantizeBatchPanelInto(bs.scratch, Xnorm, projectedRows, H)
	Logits := qGemm8(m.q8(m.headName()), bs.scratch)
	return splitScaledLogits(nil, Logits, projectedRows, cfg.VocabSize, cfg)
}

func (bs *BatchSession) packedPrefillGeometry(prompts [][]int, offsets []int) ([]int, []*KVCache, [][]float32, [][]float32) {
	B := len(bs.Seqs)
	baseB := make([]int, B)
	caches := make([]*KVCache, B)
	cosN := make([][]float32, offsets[B])
	sinN := make([][]float32, offsets[B])
	for b, s := range bs.Seqs {
		baseB[b] = s.Cache.Len()
		caches[b] = s.Cache
		for t := range prompts[b] {
			row := offsets[b] + t
			cosN[row], sinN[row] = ropeRow(bs.M.Cfg, baseB[b]+t)
		}
	}
	return baseB, caches, cosN, sinN
}

func (bs *BatchSession) finishPackedPrefillPositions(baseB []int, prompts [][]int) {
	for b, s := range bs.Seqs {
		for t := range prompts[b] {
			s.Cache.appendPosition(baseB[b]+t, prompts[b][t])
		}
	}
}

func splitScaledLogits(rows [][]float32, logits []float32, B, vocab int, cfg Config) [][]float32 {
	if len(rows) < B {
		rows = make([][]float32, B)
	}
	for b := 0; b < B; b++ {
		rows[b] = logits[b*vocab : (b+1)*vocab]
		logitScaleInPlace(rows[b], cfg)
	}
	return rows
}
