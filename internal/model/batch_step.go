package model

import "time"

func (bs *BatchSession) StepBatch(ids []int) [][]float32 {
	bs.lastStepSharedPanels = 0
	if len(ids) != len(bs.Seqs) {
		panic("model: StepBatch id count != batch size")
	}
	bs.Seqs[0].requireGLM5NextSessionUnsupported("BatchSession.StepBatch")
	bs.lastStepMACs = 0
	if bs.qwen35HybridQ4KBatchOK(len(ids)) {
		return bs.stepBatchQwen35HybridQ4K(ids)
	}
	if len(ids) == 1 || !batchDecodeFastPathOK(bs.M.Cfg, bs.Quant) {
		if len(ids) == 1 {
			return bs.stepBatchSerial(ids, "singleton")
		}
		return bs.stepBatchSerial(ids, "unsupported_config")
	}
	if bs.Quant {
		return bs.stepBatchQ(ids)
	}
	return bs.stepBatchF32(ids)
}

func (bs *BatchSession) stepBatchSerial(ids []int, reason string) [][]float32 {
	out := make([][]float32, len(ids))
	observe := bs.ObserveSerialStep
	step := func(b, id int) {
		if b < len(bs.greedy) && bs.greedy[b] {
			bs.greedyNext[b], out[b] = bs.Seqs[b].StepGreedy(id)
			return
		}
		out[b] = bs.Seqs[b].Step(id)
	}
	for b, id := range ids {
		if observe == nil {
			step(b, id)
			continue
		}
		started := time.Now()
		step(b, id)
		observe(reason, time.Since(started))
	}
	return out
}

func (bs *BatchSession) LastStepMACs() int64 { return bs.lastStepMACs }

// LastStepSharedPanels is an execution receipt, not admission evidence.
func (bs *BatchSession) LastStepSharedPanels() int {
	if bs == nil {
		return 0
	}
	return bs.lastStepSharedPanels
}

func (bs *BatchSession) recordStepMACs(B int) {
	cfg := bs.M.Cfg
	H := int64(cfg.HiddenSize)
	perLayer := H * (2*int64(cfg.NumHeads)*int64(cfg.HeadDim) +
		2*int64(cfg.NumKVHeads)*int64(cfg.HeadDim) +
		3*int64(cfg.IntermediateSize))
	head := H * int64(cfg.VocabSize)
	bs.lastStepMACs = int64(B) * (int64(cfg.NumLayers)*perLayer + head)
}

func (bs *BatchSession) StepBatchActive(ids []int, active []bool) [][]float32 {
	C := len(bs.Seqs)
	if len(ids) != C {
		panic("model: StepBatchActive id count != batch size")
	}
	if len(active) != C {
		panic("model: StepBatchActive active-mask length != batch size")
	}
	idx := make([]int, 0, C)
	allActive := true
	for b, a := range active {
		if a {
			idx = append(idx, b)
		} else {
			allActive = false
		}
	}
	if allActive {
		return bs.StepBatch(ids) // byte-identical to today's full batch
	}
	if len(idx) == 0 {
		bs.lastStepMACs = 0 // no active lane decoded a token this step
		bs.lastStepSharedPanels = 0
		return make([][]float32, C)
	}
	sub := &BatchSession{
		M:                 bs.M,
		Seqs:              make([]*Session, len(idx)),
		Quant:             bs.Quant,
		scratch:           bs.scratch,
		dbuf:              bs.dbuf,
		ObserveSerialStep: bs.ObserveSerialStep,
	}
	if bs.greedy != nil {
		sub.greedy, sub.greedyNext = make([]bool, len(idx)), make([]int, len(idx))
	}
	subIDs := make([]int, len(idx))
	for i, b := range idx {
		sub.Seqs[i] = bs.Seqs[b]
		subIDs[i] = ids[b]
		if sub.greedy != nil {
			sub.greedy[i] = bs.greedy[b]
		}
	}
	subLogits := sub.StepBatch(subIDs)
	for i, b := range idx {
		if sub.greedy != nil {
			bs.greedyNext[b] = sub.greedyNext[i]
		}
	}
	bs.scratch = sub.scratch
	bs.dbuf = sub.dbuf
	bs.lastStepMACs = sub.lastStepMACs
	bs.lastStepSharedPanels = sub.lastStepSharedPanels
	out := make([][]float32, C)
	for i, b := range idx {
		out[b] = subLogits[i]
	}
	return out
}

func (bs *BatchSession) StepBatchActiveGreedy(ids []int, active, greedy []bool) (out [][]float32, next []int) {
	if len(greedy) != len(bs.Seqs) {
		panic("model: StepBatchActiveGreedy greedy-mask length != batch size")
	}
	bs.greedy, bs.greedyNext = greedy, make([]int, len(bs.Seqs))
	defer func() { bs.greedy, bs.greedyNext = nil, nil }()
	out = bs.StepBatchActive(ids, active)
	return out, bs.greedyNext
}

func (bs *BatchSession) GenerateBatch(prompts [][]int, n int) [][]int {
	logits := bs.PrefillEach(prompts)
	return bs.generateBatchDecode(logits, n, func(_ int, _ []int, laneLogits []float32) int {
		return argmaxF32(laneLogits)
	})
}

func (bs *BatchSession) generateBatchDecode(logits [][]float32, n int, pick func(lane int, prior []int, laneLogits []float32) int) [][]int {
	B := len(bs.Seqs)
	out := make([][]int, B)
	done := make([]bool, B)
	next := make([]int, B)
	active := make([]bool, B) // the per-step running set: a finished lane drops out of it
	for i := 0; i < n; i++ {
		anyLive := false
		for b := 0; b < B; b++ {
			active[b] = false
			if done[b] {
				continue // finished slot is reclaimed: not decoded, not re-fed its EOS
			}
			t := pick(b, out[b], logits[b])
			out[b] = append(out[b], t)
			next[b] = t
			if bs.M.Cfg.IsEOS(t) {
				done[b] = true // retires this step: active[b] stays false, so it is not stepped
			} else {
				active[b] = true
				anyLive = true
			}
		}
		if !anyLive {
			break
		}
		logits = bs.StepBatchActive(next, active)
	}
	return out
}

func (bs *BatchSession) stepBatchF32(ids []int) [][]float32 {
	bs.lastStepSharedPanels = 1
	m, cfg := bs.M, bs.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	w := nKV * hd
	scale := cfg.attnScale()
	B := len(ids)
	if bs.dbuf == nil {
		bs.dbuf = &batchDecodeBuf{}
	}
	db := bs.dbuf

	posB := growInts(db.pos, B)
	db.pos = posB
	inv := cachedInvFreq(cfg, 0)
	ropeScale := cfg.ropeAttentionFactor()
	cosB := grow2D(db.cos, B, len(inv))
	db.cos = cosB
	sinB := grow2D(db.sin, B, len(inv))
	db.sin = sinB
	for b := 0; b < B; b++ {
		posB[b] = bs.Seqs[b].Cache.Len()
		ropeRowIntoScaled(cosB[b], sinB[b], inv, posB[b], ropeScale)
	}

	// embedding lookup: X is [B, H], one working hidden row per user.
	X := make([]float32, B*H)
	m.embedRowsInto(X, ids, H, cfg)
	caches := growCaches(db.caches, B)
	db.caches = caches
	for b := 0; b < B; b++ {
		caches[b] = bs.Seqs[b].Cache
	}

	for l := 0; l < cfg.NumLayers; l++ {
		lp := func(s string) string { return layerName(l, s) }

		Xn := make([]float32, B*H)
		wIn := m.tensor(lp("input_layernorm.weight"))
		bIn := m.tensorOptional(lp("input_layernorm.bias"))
		normalizeBatchRows(Xn, X, wIn, bIn, B, H, eps, cfg, false)

		// batched q/k/v projections: one weight stream, B rows.
		Q := matMulBatch(m.tensor(lp("self_attn.q_proj.weight")), Xn, nH*hd, H, B)
		K := matMulBatch(m.tensor(lp("self_attn.k_proj.weight")), Xn, w, H, B)
		V := matMulBatch(m.tensor(lp("self_attn.v_proj.weight")), Xn, w, H, B)
		m.applyBatchProjBiasQKNorm(l, B, nH, hd, w, Q, K, V)

		ropeAppendBatchKV(l, B, nH, nKV, hd, w, Q, K, V, caches, cosB, sinB)
		// causal GQA attention, each user over its own cache (parallel, allocation-light).
		attnOut := make([]float32, B*nH*hd)
		db.scores = attnDecodeBatch(attnOut, Q, caches, l, B, nH, hd, w, grp, cfg.windowForLayer(l), scale, dot, nil, db.scores, m.attnObs)

		O := matMulBatch(m.tensor(lp("self_attn.o_proj.weight")), attnOut, H, nH*hd, B)
		for b := 0; b < B; b++ {
			m.addBiasIfPresent(O[b*H:(b+1)*H], lp("self_attn.o_proj.bias"))
		}
		for i := range X {
			X[i] += O[i]
		}

		// batched MLP (SwiGLU) + residual.
		Xn2 := make([]float32, B*H)
		wPost := m.tensor(lp("post_attention_layernorm.weight"))
		bPost := m.tensorOptional(lp("post_attention_layernorm.bias"))
		normalizeBatchRows(Xn2, X, wPost, bPost, B, H, eps, cfg, false)
		Down := m.batchedGatedMLP(lp, Xn2, B, H, cfg.IntermediateSize, cfg)
		for i := range X {
			X[i] += Down[i]
		}
	}

	Xnorm := make([]float32, B*H)
	for b := 0; b < B; b++ {
		copy(Xnorm[b*H:(b+1)*H], m.finalNorm(X[b*H:(b+1)*H]))
		bs.Seqs[b].Cache.appendPosition(posB[b], ids[b])
	}
	Logits := matMulBatch(m.lmHead(), Xnorm, cfg.VocabSize, H, B)
	out := splitScaledLogits(nil, Logits, B, cfg.VocabSize, cfg)
	bs.recordStepMACs(B) // B-proportional projection MAC count for this step (see LastStepMACs)
	return out
}

func (m *Model) applyBatchProjBiasQKNorm(l, B, nH, hd, w int, Q, K, V []float32) {
	for b := 0; b < B; b++ {
		m.applyProjBias(l, Q[b*nH*hd:(b+1)*nH*hd], K[b*w:(b+1)*w], V[b*w:(b+1)*w])
		m.applyLayerQKNorm(l, Q[b*nH*hd:(b+1)*nH*hd], K[b*w:(b+1)*w])
	}
}

func ropeAppendBatchKV(l, B, nH, nKV, hd, w int, Q, K, V []float32, caches []*KVCache, cosB, sinB [][]float32) {
	for b := 0; b < B; b++ {
		qb := Q[b*nH*hd : (b+1)*nH*hd]
		kb := K[b*w : (b+1)*w]
		vb := V[b*w : (b+1)*w]
		c := caches[b]
		c.Kraw[l] = append(c.Kraw[l], kb...) // pre-RoPE, for lossless eviction
		ropeRowQKInto(qb, kb, cosB[b], sinB[b], hd, nH, nKV)
		c.appendKV(l, kb, vb)
	}
}

func (bs *BatchSession) qgemmBatchTensorInto(qt *q8Tensor, X []float32, B, width int, dst []float32) {
	if bs.scratch == nil {
		bs.scratch = &q8Panel{}
	}
	quantizeBatchPanelInto(bs.scratch, X, B, width)
	qGemm8Into(qt, bs.scratch, dst)
}

func (bs *BatchSession) stepBatchQ(ids []int) [][]float32 {
	bs.lastStepSharedPanels = 1
	m, cfg := bs.M, bs.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	w := nKV * hd
	scale := cfg.attnScale()
	B := len(ids)

	if bs.dbuf == nil {
		bs.dbuf = &batchDecodeBuf{}
	}
	db := bs.dbuf

	posB := growInts(db.pos, B)
	db.pos = posB
	inv := cachedInvFreq(cfg, 0)
	cosB := grow2D(db.cos, B, len(inv))
	db.cos = cosB
	sinB := grow2D(db.sin, B, len(inv))
	db.sin = sinB
	for b := 0; b < B; b++ {
		posB[b] = bs.Seqs[b].Cache.Len()
		ropeRowInto(cosB[b], sinB[b], inv, posB[b])
	}

	X := grow(db.X, B*H)
	db.X = X
	m.embedRowsInto(X, ids, H, cfg)
	caches := growCaches(db.caches, B)
	db.caches = caches
	for b := 0; b < B; b++ {
		caches[b] = bs.Seqs[b].Cache
	}

	for l := 0; l < cfg.NumLayers; l++ {
		lp := func(s string) string { return layerName(l, s) }
		ql := m.q8Layer(l)

		Xn := grow(db.Xn, B*H)
		db.Xn = Xn
		wIn := m.tensor(lp("input_layernorm.weight"))
		bIn := m.tensorOptional(lp("input_layernorm.bias"))
		normalizeBatchRows(Xn, X, wIn, bIn, B, H, eps, cfg, true)
		// q/k/v share one quantized panel of Xn (built once, reused across the three GEMMs).
		if bs.scratch == nil {
			bs.scratch = &q8Panel{}
		}
		quantizeBatchPanelInto(bs.scratch, Xn, B, H)
		Q := grow(db.Q, B*nH*hd)
		db.Q = Q
		K := grow(db.K, B*w)
		db.K = K
		V := grow(db.V, B*w)
		db.V = V
		qGemm8IntoMany(bs.scratch,
			qgemm8Target{qt: ql.qProj, Y: Q},
			qgemm8Target{qt: ql.kProj, Y: K},
			qgemm8Target{qt: ql.vProj, Y: V},
		)
		m.applyBatchProjBiasQKNorm(l, B, nH, hd, w, Q, K, V)
		ropeAppendBatchKV(l, B, nH, nKV, hd, w, Q, K, V, caches, cosB, sinB)
		// attention is the same f32 math over the f32 KV cache as the f32 lane.
		attnOut := grow(db.attn, B*nH*hd)
		db.attn = attnOut
		scoreDot3 := fdot3scalar
		if attnFdot3SIMD && B >= attnFdot3SIMDMinBatch {
			scoreDot3 = fdot3SIMD
		}
		db.scores = attnDecodeBatch(attnOut, Q, caches, l, B, nH, hd, w, grp, cfg.windowForLayer(l), scale, fdot, scoreDot3, db.scores, m.attnObs)

		O := grow(db.O, B*H)
		db.O = O
		bs.qgemmBatchTensorInto(ql.oProj, attnOut, B, nH*hd, O)
		for b := 0; b < B; b++ {
			m.addBiasIfPresent(O[b*H:(b+1)*H], lp("self_attn.o_proj.bias"))
		}
		for i := range X {
			X[i] += O[i]
		}

		Xn2 := grow(db.Xn2, B*H)
		db.Xn2 = Xn2
		wPost := m.tensor(lp("post_attention_layernorm.weight"))
		bPost := m.tensorOptional(lp("post_attention_layernorm.bias"))
		normalizeBatchRows(Xn2, X, wPost, bPost, B, H, eps, cfg, true)
		I := cfg.IntermediateSize
		quantizeBatchPanelInto(bs.scratch, Xn2, B, H)
		G := grow(db.G, B*I)
		db.G = G
		U := grow(db.U, B*I)
		db.U = U
		qGemm8IntoMany(bs.scratch,
			qgemm8Target{qt: ql.gateProj, Y: G},
			qgemm8Target{qt: ql.upProj, Y: U},
		)
		m.fuseGatedMLPPanels(lp, G, U, B, I, cfg)
		Down := grow(db.Down, B*H)
		db.Down = Down
		bs.qgemmBatchTensorInto(ql.downProj, G, B, I, Down)
		for b := 0; b < B; b++ {
			m.addBiasIfPresent(Down[b*H:(b+1)*H], lp("mlp.down_proj.bias"))
		}
		for i := range X {
			X[i] += Down[i]
		}
	}

	normW := m.tensor("model.norm.weight")
	Xnorm := grow(db.Xnorm, B*H)
	db.Xnorm = Xnorm
	for b := 0; b < B; b++ {
		if cfg.NormGain1p || cfg.LayerNorm {
			copy(Xnorm[b*H:(b+1)*H], m.finalNorm(X[b*H:(b+1)*H]))
		} else {
			rmsnormInto(Xnorm[b*H:(b+1)*H], X[b*H:(b+1)*H], normW, eps)
		}
		bs.Seqs[b].Cache.appendPosition(posB[b], ids[b])
	}
	Logits := grow(db.Logits, B*cfg.VocabSize)
	db.Logits = Logits
	bs.qgemmBatchTensorInto(m.q8Head(), Xnorm, B, H, Logits)
	out := splitScaledLogits(growLogitRows(db.out, B), Logits, B, cfg.VocabSize, cfg)
	db.out = out
	bs.recordStepMACs(B) // B-proportional projection MAC count for this step (see LastStepMACs)
	return out
}

func normalizeBatchRows(dst, src, weight, bias []float32, rows, width int, eps float32, cfg Config, fastRMS bool) {
	for row := 0; row < rows; row++ {
		dstRow := dst[row*width : (row+1)*width]
		srcRow := src[row*width : (row+1)*width]
		if fastRMS && !cfg.NormGain1p && !cfg.LayerNorm {
			rmsnormInto(dstRow, srcRow, weight, eps)
			continue
		}
		copy(dstRow, normCfg(srcRow, weight, bias, eps, cfg))
	}
}
