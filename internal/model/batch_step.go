package model

import "time"

// StepBatch decodes ONE token for each user (ids[b] is user b's already-chosen token) and
// returns B next-token logit vectors. In the f32 path each user's logits are bit-for-bit
// identical to bs.Seqs[b].Step(ids[b]) run serially; the only difference is that the weight
// stream is shared across all B users instead of re-streamed per user.
func (bs *BatchSession) StepBatch(ids []int) [][]float32 {
	bs.lastStepSharedPanels = 0
	if len(ids) != len(bs.Seqs) {
		panic("model: StepBatch id count != batch size")
	}
	bs.Seqs[0].requireGLM5NextSessionUnsupported("BatchSession.StepBatch")
	// Reset the per-step MAC count: a serial-fallback step (a single lane, or a config the
	// batched fast path does not cover) does no shared-weight batched projection work, so it
	// honestly reports 0 rather than the previous call's stale count. stepBatchF32/Q set it.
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
		// Neither another lane's forward nor observer overhead belongs to this
		// scalar execution. Never replicate the enclosing batch-call duration.
		observe(reason, time.Since(started))
	}
	return out
}

// LastStepMACs returns the exact multiply-accumulate count of the B-proportional projection
// GEMMs (QKV + attention-output + SwiGLU gate/up/down + the LM head) performed by the most
// recent StepBatch / StepBatchActive. This is the weight-streaming decode work the batch
// dimension amortises and the ragged (active-lane-masked) path compacts: it scales EXACTLY
// with the active batch size, so a fleet with K of C lanes idle reports (C−K)/C of the
// full-batch count — the work-elimination the ragged path buys, witnessed as an exact integer
// ratio (TestRaggedBatchIdleLaneSkip). Closed form from the model shape and the active B,
// computed once per step; it does NOT include attention (per-user, cache-length-dependent),
// so the projection count is the precise lever domain and yields the exact ratio #520 names.
func (bs *BatchSession) LastStepMACs() int64 { return bs.lastStepMACs }

// LastStepSharedPanels is an execution receipt, not admission evidence.
func (bs *BatchSession) LastStepSharedPanels() int {
	if bs == nil {
		return 0
	}
	return bs.lastStepSharedPanels
}

// recordStepMACs stamps the B-proportional projection MAC count for a step of B active lanes.
// Per layer the seven projections (q/k/v/o + gate/up/down) cost H·(2·nH·hd + 2·nKV·hd + 3·I)
// MACs, the head costs H·VocabSize, and the panel multiplies both by B.
func (bs *BatchSession) recordStepMACs(B int) {
	cfg := bs.M.Cfg
	H := int64(cfg.HiddenSize)
	perLayer := H * (2*int64(cfg.NumHeads)*int64(cfg.HeadDim) +
		2*int64(cfg.NumKVHeads)*int64(cfg.HeadDim) +
		3*int64(cfg.IntermediateSize))
	head := H * int64(cfg.VocabSize)
	bs.lastStepMACs = int64(B) * (int64(cfg.NumLayers)*perLayer + head)
}

// StepBatchActive is the ragged-batch decode step (#520): it decodes ONLY the lanes whose
// active[b] is true, compacting the batch dimension to the active count so a fleet with K of
// C lanes idle this turn does (C−K)/C of the full batch's decode work. Idle lanes are left
// untouched — no KV append, no position advance, no logits — so a lane blocked on a tool,
// finished (EOS), or simply idle this turn can be reactivated on a later step without paying
// for work it did not need. out[b] is the next-token logits for an active lane b and nil for
// an idle one; a caller consumes the active logits before the next call (same aliasing
// discipline as StepBatch).
//
// Correctness is the all-active invariant lifted to a subset. The compaction gathers the
// active lanes into a contiguous sub-panel and runs the EXACT stepBatchF32/stepBatchQ
// machinery over it (the same weight-stream-sharing GEMMs, the same per-user attention),
// sharing each active lane's own *Session so the KV append and position advance land in the
// right per-lane cache. For every active lane b the returned logits and the appended K/V/pos
// are therefore bit-for-bit identical to a full StepBatch run with all lanes active and the
// idle lanes' results discarded — compaction changes only WHICH rows share the weight stream,
// never a single rounding (the same property that makes StepBatch bit-identical to serial
// Step). When every lane is active this IS StepBatch (byte-identical), which the witness pins.
// Per-agent KV ownership is preserved by construction: each lane's cache is its own object,
// appended only when active, so Evict/Clone behave exactly as in the serial path.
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
	// Compact: a transient BatchSession over ONLY the active lanes, sharing each active lane's
	// *Session (so KV append + position advance land in the right cache) and the reused
	// scratch/dbuf (so compaction is not a buffer-realloc regression). The idle lanes' sessions
	// are absent from sub.Seqs, so they are neither projected over nor attended — zero work on
	// them, which is exactly the (C−K)/C compaction LastStepMACs witnesses.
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
	// Propagate any grown/shared buffers + the active-step MAC count back to the parent session
	// so a following StepBatch / StepBatchActive reuses them and LastStepMACs reflects this step.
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

// StepBatchActiveGreedy is StepBatchActive where greedy[b] marks a lane whose caller takes
// the argmax of its logits. A greedy lane the per-lane serial route decodes goes through
// Session.StepGreedy: next[b] holds its selected token and out[b] is nil when the device
// chose it. Shared batched routes return logits exactly as StepBatchActive.
func (bs *BatchSession) StepBatchActiveGreedy(ids []int, active, greedy []bool) (out [][]float32, next []int) {
	if len(greedy) != len(bs.Seqs) {
		panic("model: StepBatchActiveGreedy greedy-mask length != batch size")
	}
	bs.greedy, bs.greedyNext = greedy, make([]int, len(bs.Seqs))
	defer func() { bs.greedy, bs.greedyNext = nil, nil }()
	out = bs.StepBatchActive(ids, active)
	return out, bs.greedyNext
}

// GenerateBatch greedily decodes up to n tokens for every user in lockstep after their
// prompts, returning each user's generated ids. A user that emits EOS is RECLAIMED: its slot is
// dropped from the active set and is neither decoded nor re-fed its own EOS to keep the batch
// rectangular — so a finished sequence stops consuming weight-stream work the instant it ends,
// instead of padding every remaining step (the #36 "free a finished slot, don't re-feed its
// EOS" reclamation, applied to the static-batch entry point). Correctness is unchanged: the
// per-step decode is the ragged StepBatchActive, which is bit-for-bit identical to the full
// StepBatch for every still-active lane (its documented all-active==StepBatch / active-lane-
// bit-exact guarantee), so each surviving user's output stays identical to serial Generate and
// each finishing user stops at exactly the same EOS it would serially. This is STATIC batching
// (fixed B membership for the run, finished lanes idled — not the per-iteration admit/evict the
// continuous-batching scheduler modelengine.NativeScheduler runs over the same StepBatch
// primitive); it just no longer burns decode compute on slots that are already done.
func (bs *BatchSession) GenerateBatch(prompts [][]int, n int) [][]int {
	logits := bs.PrefillEach(prompts)
	return bs.generateBatchDecode(logits, n, func(_ int, _ []int, laneLogits []float32) int {
		return argmaxF32(laneLogits)
	})
}

// generateBatchDecode is the shared lockstep ragged-batch decode loop behind GenerateBatch
// and GenerateBatchConstrained. After prefill produced logits, it decodes up to n tokens for
// every lane, selecting each lane's next id via pick(lane, prior, laneLogits) — greedy argmax
// or a per-lane native constraint — and RECLAIMS a lane the instant it emits EOS: the slot
// leaves the active set (active[b] stays false) so it is neither decoded nor re-fed its own
// EOS, keeping the batch rectangular. Each surviving lane's output stays identical to serial
// Generate. The two callers differ only in pick.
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

// stepBatchF32 is the f32 multi-user decode step. Structure mirrors tokenHidden exactly,
// hoisted to operate on a [B, *] panel: the projections/MLP/head become matMulBatch GEMMs
// (weight read once, reused across all B), attention stays per-user over each user's cache.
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

	// Each user decodes at its OWN absolute position (its current cache length), so RoPE is
	// per-user. (Captured before any append; pos is recorded at the end, matching tokenHidden.)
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

		// pre-attn norm, per user. A LayerNorm family carries a learned norm BIAS and
		// batchDecodeFastPathOK (batch.go:95) has no LayerNorm term, so it routes here; normCfg
		// must receive that bias or this lane disagrees with the serial Step it is contracted to
		// be bit-identical to (blockStep passes n.preBias, arch.go:635). rmsnormCfg passes nil.
		Xn := make([]float32, B*H)
		wIn := m.tensor(lp("input_layernorm.weight"))
		bIn := m.tensorOptional(lp("input_layernorm.bias"))
		normalizeBatchRows(Xn, X, wIn, bIn, B, H, eps, cfg, false)

		// batched q/k/v projections: one weight stream, B rows.
		Q := matMulBatch(m.tensor(lp("self_attn.q_proj.weight")), Xn, nH*hd, H, B)
		K := matMulBatch(m.tensor(lp("self_attn.k_proj.weight")), Xn, w, H, B)
		V := matMulBatch(m.tensor(lp("self_attn.v_proj.weight")), Xn, w, H, B)
		m.applyBatchProjBiasQKNorm(l, B, nH, hd, w, Q, K, V)

		// per-user RoPE + append k/v to each user's own cache (cheap serial pass; the append
		// mutates each user's distinct cache so it can't be raced). The per-user single-row
		// rotate-and-stash is the same one the decode block funnels through (ropeRowQK).
		ropeAppendBatchKV(l, B, nH, nKV, hd, w, Q, K, V, caches, cosB, sinB)
		// causal GQA attention, each user over its own cache (parallel, allocation-light).
		attnOut := make([]float32, B*nH*hd)
		db.scores = attnDecodeBatch(attnOut, Q, caches, l, B, nH, hd, w, grp, cfg.windowForLayer(l), scale, dot, nil, db.scores, m.attnObs)

		// batched output projection + residual. The optional self_attn.o_proj.bias is added
		// per user before the residual, exactly as the serial Step this lane is contracted
		// to reproduce bit-for-bit does.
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

	// final norm per user; record each user's new absolute position; batched LM head.
	// finalNorm, not a hand-rolled normCfg: it is the ONE place the final-norm weight, its
	// optional bias, and eps are bound together, so this lane cannot drift from the serial
	// Step again the way the hard-coded nil bias here did.
	Xnorm := make([]float32, B*H)
	for b := 0; b < B; b++ {
		copy(Xnorm[b*H:(b+1)*H], m.finalNorm(X[b*H:(b+1)*H]))
		bs.Seqs[b].Cache.appendPosition(posB[b], ids[b])
	}
	// the 113 MB tied-embedding head streamed ONCE for all B users — the single biggest
	// per-token weight, and so the single biggest batching beneficiary at decode.
	Logits := matMulBatch(m.lmHead(), Xnorm, cfg.VocabSize, H, B)
	out := splitScaledLogits(nil, Logits, B, cfg.VocabSize, cfg)
	bs.recordStepMACs(B) // B-proportional projection MAC count for this step (see LastStepMACs)
	return out
}

// applyBatchProjBiasQKNorm applies layer l's optional q/k/v projection bias and its
// optional per-head q/k norm to every user's row of the batch panel, exactly as the
// serial Step does per token. The f32 and Q8 decode lanes differ only in how they
// produced Q/K/V, never in this post-projection pass, so it lives here once.
func (m *Model) applyBatchProjBiasQKNorm(l, B, nH, hd, w int, Q, K, V []float32) {
	for b := 0; b < B; b++ {
		m.applyProjBias(l, Q[b*nH*hd:(b+1)*nH*hd], K[b*w:(b+1)*w], V[b*w:(b+1)*w])
		m.applyLayerQKNorm(l, Q[b*nH*hd:(b+1)*nH*hd], K[b*w:(b+1)*w])
	}
}

// ropeAppendBatchKV rotates each user's q/k row against that user's OWN position table
// and stashes the row in that user's OWN cache. The statement order is load-bearing: the
// pre-RoPE k goes into Kraw first (lossless eviction depends on the unrotated row), then
// the in-place rotate, then the rotated k and the untouched v. Serial on purpose — each
// user touches a distinct cache, so there is nothing to race and nothing to fan out.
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

// stepBatchQ is the Q8_0 multi-user decode step: the structural twin of stepBatchF32 with the
// projections + head run as quantized tile GEMMs over the batch panel. Attention is the same
// f32 math over the f32 KV cache (identical to tokenHiddenQ). Not bit-identical to the serial
// qdot8 decode (the tile reduces in a different order) but clears the same Q8 gate the prefill
// path does — argmax-exact + cosine vs f32 (TestBatchedDecodeQMatchesF32).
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
		// nil for every RMSNorm arch, so this is a no-op there; it matters only on the
		// cfg.LayerNorm disjunct below, which q8FastPreNormOK (quant_forward.go:145) currently
		// keeps out of this quantized lane. Passing it anyway keeps the norm call identical to
		// the f32 twin, so relaxing that gate can never silently drop the bias.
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

		// The optional self_attn.o_proj.bias is a term, not a rounding: this lane is allowed to
		// differ from the serial qdot8 decode only by the tile GEMM's reduction ORDER, and both
		// the per-token Q8 decode (quant_forward.go) and the Q8 rect prefill (batch_prefill.go)
		// add it. Witness: TestBatchedDecodeQProjBias.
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
		// fuseGatedMLPPanels, not a bare act(G)*U loop: it is the ONE place the optional
		// mlp.{gate,up}_proj.bias adds and the config-driven activation are bound together, so
		// this lane cannot drift from its Q8 twin prefillEachRectQ (batch_prefill.go:323) the way
		// the hand-rolled loop here did. It is byte-identical to that loop on a bias-free model.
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

// normalizeBatchRows applies one norm to a row-major batch. The quantized
// decode lane may use rmsnormInto for ordinary RMSNorm; gain-1p/LayerNorm and
// the f32 lane retain normCfg's exact allocation and bias semantics.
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
