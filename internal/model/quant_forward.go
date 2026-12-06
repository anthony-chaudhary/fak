package model

import (
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var qprofOn = os.Getenv("FAK_QPROFILE") != ""

func (s *Session) headQ(xf []float32) []float32 {
	y, t := s.headLogitsBuf()
	xq := s.quantizeVecQ8(xf)
	s.phaseEnd("q8_vector_quantize", t)
	t = s.phaseStart()
	qMatRowsInto(s.M.q8Head(), xq, y)
	logitScaleInPlace(y, s.M.Cfg) // Cohere/Gemma2; no-op for Llama
	s.phaseEnd("lm_head_q8", t)
	return y
}

func (s *Session) quantizeVecQ8(x []float32) q8Vec {
	return quantizeVecQ8Into(&s.qScratch, x)
}

type qDecodeBuf struct {
	X, Xn, Q, K, V, attn, O, Xn2, G, U, Down, Xnorm []float32
	cos, sin                                        []float32
	Logits                                          []float32
	scores                                          [][]float32
	caches                                          []*KVCache
	qsaGatheredK                                    []float32
	qsaGatheredV                                    []float32
	qsaBlockScores                                  []float32
}

func (s *Session) Reserve(extraPositions int) {
	maxPositions := extraPositions
	if s.Cache != nil {
		s.Cache.Reserve(extraPositions)
		maxPositions = s.Cache.Len() + extraPositions
	}
	if extraPositions <= 0 || !s.Quant || s.M == nil {
		return
	}
	s.reserveQDecode(maxPositions)
}

func (s *Session) reserveQDecode(maxPositions int) {
	dispatchWorkers := currentWorkerCount()
	cfg := s.M.Cfg
	if s.qDecode == nil {
		s.qDecode = &qDecodeBuf{}
	}
	db := s.qDecode
	H, hd, nH, nKV := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads, cfg.NumKVHeads
	w := nKV * hd
	I := cfg.IntermediateSize
	db.X = grow(db.X, H)
	db.Xn = grow(db.Xn, H)
	db.Q = grow(db.Q, nH*hd)
	db.K = grow(db.K, w)
	db.V = grow(db.V, w)
	db.attn = grow(db.attn, nH*hd)
	db.O = grow(db.O, H)
	db.Xn2 = grow(db.Xn2, H)
	db.G = grow(db.G, I)
	db.U = grow(db.U, I)
	db.Down = grow(db.Down, H)
	db.Xnorm = grow(db.Xnorm, H)
	db.Logits = grow(db.Logits, cfg.VocabSize)
	db.cos = grow(db.cos, hd/2)
	db.sin = grow(db.sin, hd/2)

	maxWidth := H
	if I > maxWidth {
		maxWidth = I
	}
	nblk := maxWidth / qBlk
	if cap(s.qScratch.q) < maxWidth {
		s.qScratch.q = make([]int8, maxWidth)
	} else {
		s.qScratch.q = s.qScratch.q[:maxWidth]
	}
	if q8PreextendVec() {
		if cap(s.qScratch.q16) < maxWidth {
			s.qScratch.q16 = make([]int16, maxWidth)
		} else {
			s.qScratch.q16 = s.qScratch.q16[:maxWidth]
		}
	} else {
		s.qScratch.q16 = s.qScratch.q16[:0]
	}
	if cap(s.qScratch.d) < nblk {
		s.qScratch.d = make([]float32, nblk)
	} else {
		s.qScratch.d = s.qScratch.d[:nblk]
	}
	s.qScratch.nblk = nblk

	grp := cfg.GroupSize()
	rows := grp
	if dispatchWorkers > 1 {
		nw := dispatchWorkers
		if nw > nKV {
			nw = nKV
		}
		if nw < 1 {
			nw = 1
		}
		rows = nw * grp
	}
	db.scores = grow2D(db.scores, rows, maxPositions)
	db.caches = growCaches(db.caches, 1)
	if cfg.HasQSASparseAttn() {
		maxGather := compute.QSAMaxGatherTokens
		db.qsaGatheredK = grow(db.qsaGatheredK, maxGather*w)
		db.qsaGatheredV = grow(db.qsaGatheredV, maxGather*w)
		maxBlocks := (maxPositions + compute.QSABlockSize - 1) / compute.QSABlockSize
		if maxBlocks < 1 {
			maxBlocks = 1
		}
		db.qsaBlockScores = grow(db.qsaBlockScores, maxBlocks)
	}
}

func q8FastPreNormOK(cfg Config) bool {
	if cfg.BlockTopology != PreNorm ||
		cfg.IsMoE() ||
		cfg.DenseMLP ||
		cfg.Alibi ||
		cfg.IsQwen35Hybrid() ||
		cfg.AttnOutputGate ||
		cfg.AttnSoftcap != 0 ||
		cfg.NormGain1p ||
		cfg.LayerNorm ||
		cfg.ropeAttentionFactor() != 1 ||
		cfg.hasLayerSpecificRopeTheta() {
		return false
	}
	for l := 0; l < cfg.NumLayers; l++ {
		if cfg.windowForLayer(l) >= 0 {
			return false
		}
	}
	return true
}

func q8FastDecodeOK(cfg Config) bool {
	return q8FastPreNormOK(cfg)
}

func HasVectorizedDeltaNet() bool {
	if env := os.Getenv("FAK_VECTORIZED_DELTANET"); env == "0" || strings.EqualFold(env, "false") || strings.EqualFold(env, "no") || strings.EqualFold(env, "off") {
		return false
	}
	return compute.HasVectorizedDeltaNet()
}

func HasVectorizedDeltaNetFor(kHd, vHd int) bool {
	return compute.HasVectorizedDeltaNetFor(kHd, vHd)
}

func HasTiledChannelTranspose() bool {
	return compute.HasTiledChannelTranspose()
}

func HasQSASparseRowGather() bool {
	return compute.HasQSASparseRowGather()
}

func q8FastDecodeSessionOK(s *Session, cfg Config) bool {
	if cfg.IsHybrid() || cfg.IsQwen35Hybrid() {
		_, _, kHd, vHd, _, _, _ := cfg.linearAttnDims()
		if !HasVectorizedDeltaNetFor(kHd, vHd) {
			return false
		}
		// Permit mixed-quantization sessions where base projection weights are Q4_K / Q8 while recurrent state remains FP32.
		return true
	}
	if s != nil && (s.Q4 || s.Q4K) {
		return false
	}
	return q8FastDecodeOK(cfg)
}

var qwen35DecodeCBTrace bool

func SetQwen35DecodeCBTrace(on bool) { qwen35DecodeCBTrace = on }

// qwen35DecodeCBTraceEnabled reports whether the decode command-buffer trace is on.
func qwen35DecodeCBTraceEnabled() bool { return qwen35DecodeCBTrace }

func (s *Session) tokenHiddenQ(id, pos int) (out []float32) {
	s.qwen35Logits = nil
	cbTrace := qwen35DecodeCBTraceEnabled()
	if cbTrace {
		s.ResetMetalCommandBuffers()
	}
	finishGraph := s.beginQwen35DecodeGraph(pos)
	aborted := true
	defer func() {
		finishGraph(aborted)
		if cbTrace {
			fmt.Fprintf(os.Stderr, "w1-decode-cb pos=%d total_cb=%d graph_cb=%d dispatch_cb=%d\n",
				pos, s.MetalCommandBuffers(), s.MetalGraphCommandBuffers(), s.MetalDispatchCommandBuffers())
		}
	}()
	s.requireResidentQuantForwardSupported()
	m, cfg := s.M, s.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	tap := s.activeTap()
	if tap != nil && !tap.wants(pos) {
		tap = nil
	}
	prevTap := s.tapActive
	s.tapActive = tap
	defer func() { s.tapActive = prevTap }()
	if cfg.IsHybrid() || cfg.IsQwen35Hybrid() || !q8FastDecodeSessionOK(s, cfg) {
		if cfg.IsQwen35Hybrid() {
			if hidden, ok, err := s.tryQwen35MetalDecodeWholeToken(id); ok {
				if err != nil {
					panic(err)
				}
				if tap != nil {
					tap.writeMeta(cfg, H, pos)
				}
				out = hidden
				aborted = false
				return out
			}
		}
		mat := s.tokenHiddenQKernel()
		var x []float32
		if m.Q2KEmbedding != nil {
			x = make([]float32, H)
			if err := m.Q2KEmbedding.GatherRow(id, x, cfg.embedScale()); err != nil {
				panic(err)
			}
		} else {
			embed := m.embedRows()
			x = append([]float32(nil), embed[id*H:(id+1)*H]...)
			m.prismInverseEmbeddingRow("model.embed_tokens.weight", x)
			scaleEmbedInPlace(x, cfg) // Gemma; no-op for Llama
		}
		for l := 0; l < cfg.NumLayers; l++ {
			cos, sin := ropeRowForLayer(cfg, l, pos)
			x = s.blockStep(l, pos, x, cos, sin, mat)
		}
		s.Cache.appendPosition(pos, id)
		if tap != nil {
			tap.writeMeta(cfg, H, pos)
		}
		s.rememberTargetHidden(pos, id, x)
		out = m.finalNorm(x)
		aborted = false
		return out
	}
	w := nKV * hd
	scale := cfg.attnScale()
	if s.qDecode == nil {
		s.qDecode = &qDecodeBuf{}
	}
	db := s.qDecode
	inv := cachedInvFreq(cfg, 0)
	cos := grow(db.cos, len(inv))
	sin := grow(db.sin, len(inv))
	db.cos, db.sin = cos, sin
	ropeRowInto(cos, sin, inv, pos)

	var x []float32
	if m.Q2KEmbedding != nil {
		x = grow(db.X, H)[:H]
		db.X = x
		if err := m.Q2KEmbedding.GatherRow(id, x, cfg.embedScale()); err != nil {
			panic(err)
		}
	} else {
		embed := m.embedRows()
		x = grow(db.X, H)
		db.X = x
		copy(x, embed[id*H:(id+1)*H])
		scaleEmbedInPlace(x, cfg) // Gemma; no-op for Llama
	}

	for l := 0; l < cfg.NumLayers; l++ {
		ql := m.q8Layer(l)
		tNorm := s.phaseStart()
		xnF := grow(db.Xn, H)
		db.Xn = xnF
		rmsnormInto(xnF, x, ql.inputNorm, eps)
		xn := s.quantizeVecQ8(xnF)
		s.phaseEnd("q8_norm_quant", tNorm)
		q := grow(db.Q, nH*hd)
		db.Q = q
		kk := grow(db.K, w)
		db.K = kk
		vv := grow(db.V, w)
		db.V = vv
		tQKV := s.phaseStart()
		qMatRowsIntoMany(xn, qMatTarget{ql.qProj, q}, qMatTarget{ql.kProj, kk}, qMatTarget{ql.vProj, vv})
		s.phaseEnd("q8_qkv_proj", tQKV)
		tRoPE := s.phaseStart()
		m.applyProjBias(l, q, kk, vv)
		m.applyLayerQKNorm(l, q, kk)
		s.ropeRowQK(l, q, kk, cos, sin)
		s.Cache.appendKV(l, kk, vv)
		s.phaseEnd("q8_rope_kv", tRoPE)

		tAttn := s.phaseStart()
		attnOut := grow(db.attn, nH*hd)
		db.attn = attnOut
		clear(attnOut)
		scoreDot3 := fdot3scalar
		if attnFdot3SIMD {
			scoreDot3 = fdot3SIMD
		}
		if cfg.ShouldUseQSASparseGather(l, s.Cache.Len(), 1) {
			db.scores = s.attnDecodeQSA(attnOut, q, s.Cache, db, l, nH, hd, w, grp, scale, fdot, scoreDot3)
		} else if currentWorkerCount() <= 1 {
			db.scores = attnDecodeOne(attnOut, q, s.Cache, l, nH, hd, w, grp, scale, fdot, scoreDot3, db.scores)
		} else if q8PackedDecodeExperimental && s.Cache.quantized() && s.q8PackedBoundaryEligible(l, pos) {
			var handled bool
			db.scores, handled = attnDecodeQ8Packed(attnOut, q, s.Cache, l, nH, hd, w, grp, cfg.windowForLayer(l), scale, db.scores, s.M.attnObs)
			if !handled {
				caches := growCaches(db.caches, 1)
				db.caches = caches
				caches[0] = s.Cache
				db.scores = attnDecodeBatch(attnOut, q, caches, l, 1, nH, hd, w, grp, cfg.windowForLayer(l), scale, fdot, scoreDot3, db.scores, s.M.attnObs)
			}
		} else {
			caches := growCaches(db.caches, 1)
			db.caches = caches
			caches[0] = s.Cache
			db.scores = attnDecodeBatch(attnOut, q, caches, l, 1, nH, hd, w, grp, cfg.windowForLayer(l), scale, fdot, scoreDot3, db.scores, s.M.attnObs)
		}
		s.phaseEnd("q8_attn", tAttn)
		tO := s.phaseStart()
		o := grow(db.O, H)
		db.O = o
		qMatRowsInto(ql.oProj, s.quantizeVecQ8(attnOut), o)
		m.addBiasIfPresent(o, layerName(l, "self_attn.o_proj.bias"))
		for i := 0; i < H; i++ {
			x[i] += o[i]
		}
		s.phaseEnd("q8_o_proj", tO)
		// MLP (SwiGLU)
		tMLP := s.phaseStart()
		xn2F := grow(db.Xn2, H)
		db.Xn2 = xn2F
		rmsnormInto(xn2F, x, ql.postNorm, eps)
		xn2 := s.quantizeVecQ8(xn2F)
		I := cfg.IntermediateSize
		g := grow(db.G, I)
		db.G = g
		u := grow(db.U, I)
		db.U = u
		qMatRowsIntoMany(xn2, qMatTarget{ql.gateProj, g}, qMatTarget{ql.upProj, u})
		m.addBiasIfPresent(g, layerName(l, "mlp.gate_proj.bias"))
		m.addBiasIfPresent(u, layerName(l, "mlp.up_proj.bias"))
		for i := 0; i < I; i++ {
			g[i] = act(g[i], cfg) * u[i]
		}
		down := grow(db.Down, H)
		db.Down = down
		qMatRowsInto(ql.downProj, s.quantizeVecQ8(g), down)
		m.addBiasIfPresent(down, layerName(l, "mlp.down_proj.bias"))
		for i := 0; i < H; i++ {
			x[i] += down[i]
		}
		s.phaseEnd("q8_mlp", tMLP)
		if tap != nil {
			tap.applySteer(l, pos, x)
			tap.dumpLayer(l, layerKindLabel(cfg, l), x)
		}
	}
	s.Cache.appendPosition(pos, id)
	if tap != nil {
		tap.writeMeta(cfg, H, pos)
	}
	xnorm := grow(db.Xnorm, H)
	db.Xnorm = xnorm
	rmsnormInto(xnorm, x, m.tensor("model.norm.weight"), eps)
	out = xnorm
	aborted = false
	return out
}

func attnDecodeOne(attnOut, Q []float32, cache *KVCache, layer, nH, hd, w, grp int, scale float32, scoreDot func(a, b []float32) float32, scoreDot3 func(a, b, c, x []float32) (float32, float32, float32), scoreScratch [][]float32) [][]float32 {
	nKV := nH / grp
	Kl, Vl := cache.attentionRows(layer)
	nPos := len(Kl) / w
	scoreScratch = grow2D(scoreScratch, grp, nPos)
	useSaxpy3SIMD := attnSaxpy3SIMDMinBatch <= 1 && nPos >= attnSaxpy3SIMDMinPos

	for kvh := 0; kvh < nKV; kvh++ {
		if attnGQAFuse && grp == 3 && scoreDot3 != nil {
			h0 := kvh * grp
			q0, q1, q2 := packedHead3(Q, 0, len(Q), h0, hd)
			sc0, sc1, sc2 := scoreScratchHead3(scoreScratch, 0, 1, nPos)
			fillSoftmaxAttentionScores3(sc0, sc1, sc2, q0, q1, q2, Kl, 0, nPos, w, kvh, hd, scale, scoreDot3)
		} else {
			for g := 0; g < grp; g++ {
				h := kvh*grp + g
				qh := vectorHead(Q, h, hd)
				sc := scoreScratch[g][:nPos]
				fillSoftmaxAttentionScores(sc, qh, Kl, 0, nPos, w, kvh, hd, scale, scoreDot)
			}
		}
		if grp == 3 {
			h0 := kvh * grp
			sc0, sc1, sc2 := scoreScratchHead3(scoreScratch, 0, 1, nPos)
			accumulatePackedAttentionValues3(attnOut, 0, len(attnOut), h0, hd, Vl, sc0, sc1, sc2, 0, nPos, w, kvh, useSaxpy3SIMD)
			continue
		}
		accumulateAttentionGroup(attnOut, 0, len(attnOut), kvh*grp, grp, hd, Vl, scoreScratch, 0, 0, nPos, w, kvh)
	}
	return scoreScratch
}

func (s *Session) attnDecodeQSA(
	attnOut, Q []float32,
	cache *KVCache,
	db *qDecodeBuf,
	layer, nH, hd, w, grp int,
	scale float32,
	scoreDot func(a, b []float32) float32,
	scoreDot3 func(a, b, c, x []float32) (float32, float32, float32),
) [][]float32 {
	if cache.quantized() {
		return attnDecodeOne(attnOut, Q, cache, layer, nH, hd, w, grp, scale, scoreDot, scoreDot3, db.scores)
	}
	Kl, Vl := cache.attentionRows(layer)
	totalTokens := len(Kl) / w
	blockSize := compute.QSABlockSize

	if totalTokens < compute.QSADynamicGatingThreshold {
		return attnDecodeOne(attnOut, Q, cache, layer, nH, hd, w, grp, scale, scoreDot, scoreDot3, db.scores)
	}

	totalBlocks := (totalTokens + blockSize - 1) / blockSize
	db.qsaBlockScores = grow(db.qsaBlockScores, totalBlocks)
	scores := db.qsaBlockScores[:totalBlocks]

	// Score blocks using representative query head dot product against mid-block key
	q0 := vectorHead(Q, 0, hd)
	for b := 0; b < totalBlocks; b++ {
		midToken := b*blockSize + (blockSize / 2)
		if midToken >= totalTokens {
			midToken = totalTokens - 1
		}
		kMid := packedHead(Kl, midToken, w, 0, hd)
		scores[b] = scoreDot(q0, kMid) * scale
	}

	topKBlocks := compute.QSABaseTopKTokens / blockSize
	tailBlocks := compute.QSALocalTailTokens / blockSize
	selectedBlocks, receipt, err := compute.RadixTopKBlockSelect(scores, totalBlocks, topKBlocks, tailBlocks)
	if err != nil || receipt.DynamicGatingBypassed {
		return attnDecodeOne(attnOut, Q, cache, layer, nH, hd, w, grp, scale, scoreDot, scoreDot3, db.scores)
	}

	neededGatherLen := len(selectedBlocks) * blockSize * w
	db.qsaGatheredK = grow(db.qsaGatheredK, neededGatherLen)
	db.qsaGatheredV = grow(db.qsaGatheredV, neededGatherLen)

	nGatheredElements, err := compute.SparseRowGatherKVInto(
		db.qsaGatheredK[:neededGatherLen],
		db.qsaGatheredV[:neededGatherLen],
		Kl, Vl, selectedBlocks, blockSize, nH/grp, hd, totalTokens,
	)
	if err != nil {
		return attnDecodeOne(attnOut, Q, cache, layer, nH, hd, w, grp, scale, scoreDot, scoreDot3, db.scores)
	}

	gK := db.qsaGatheredK[:nGatheredElements]
	gV := db.qsaGatheredV[:nGatheredElements]
	nGathered := nGatheredElements / w
	db.scores = grow2D(db.scores, grp, nGathered)
	useSaxpy3SIMD := attnSaxpy3SIMDMinBatch <= 1 && nGathered >= attnSaxpy3SIMDMinPos

	nKV := nH / grp
	for kvh := 0; kvh < nKV; kvh++ {
		if attnGQAFuse && grp == 3 && scoreDot3 != nil {
			h0 := kvh * grp
			q0, q1, q2 := packedHead3(Q, 0, len(Q), h0, hd)
			sc0, sc1, sc2 := scoreScratchHead3(db.scores, 0, 1, nGathered)
			fillSoftmaxAttentionScores3(sc0, sc1, sc2, q0, q1, q2, gK, 0, nGathered, w, kvh, hd, scale, scoreDot3)
		} else {
			for g := 0; g < grp; g++ {
				h := kvh*grp + g
				qh := vectorHead(Q, h, hd)
				sc := db.scores[g][:nGathered]
				fillSoftmaxAttentionScores(sc, qh, gK, 0, nGathered, w, kvh, hd, scale, scoreDot)
			}
		}
		if grp == 3 {
			h0 := kvh * grp
			sc0, sc1, sc2 := scoreScratchHead3(db.scores, 0, 1, nGathered)
			accumulatePackedAttentionValues3(attnOut, 0, len(attnOut), h0, hd, gV, sc0, sc1, sc2, 0, nGathered, w, kvh, useSaxpy3SIMD)
			continue
		}
		accumulateAttentionGroup(attnOut, 0, len(attnOut), kvh*grp, grp, hd, gV, db.scores, 0, 0, nGathered, w, kvh)
	}

	return db.scores
}

func (s *Session) tokenHiddenQKernel() matKernel {
	m := s.M
	if s.Q4 && m.q4w != nil {
		return sessionQ4Kernel{s}
	}
	if s.Q4K && (m.q4kw != nil || len(m.kqw) > 0 || len(m.q2w) > 0) {
		return sessionQ4KKernel{s}
	}
	if m.Cfg.IsMoE() {
		return q8Kernel{m}
	}
	return sessionQ8Kernel{s}
}

func (m *Model) q8AttnProj(l int) (q, k, v, o *q8Tensor) {
	if l >= 0 && l < len(m.q8layers) {
		ql := &m.q8layers[l]
		return ql.qProj, ql.kProj, ql.vProj, ql.oProj
	}
	return m.q8(layerName(l, "self_attn.q_proj.weight")), m.q8(layerName(l, "self_attn.k_proj.weight")),
		m.q8(layerName(l, "self_attn.v_proj.weight")), m.q8(layerName(l, "self_attn.o_proj.weight"))
}

var q8PrefillOProjDstObserver func(layer int, dst []float32)

func (s *Session) prefillBatchedQ(ids []int) []float32 {
	dispatchWorkers := currentWorkerCount()
	m, cfg := s.M, s.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	w := nKV * hd
	scale := cfg.attnScale()
	attnCap := float32(cfg.AttnSoftcap)
	P := len(ids)
	base := s.Cache.Len()

	legacy := qgemmMode == qgemmModeLegacy
	scoreDot := fdot
	if legacy {
		scoreDot = dot
	}

	var tQuant, tGemm, tAttn time.Duration
	t0 := time.Now()
	tic := func() time.Time {
		if qprofOn {
			return time.Now()
		}
		return time.Time{}
	}
	toc := func(d *time.Duration, t time.Time) {
		if qprofOn {
			*d += time.Since(t)
		}
	}
	gemmInto := func(qt *q8Tensor, qp *q8Panel, dst []float32) {
		t := tic()
		qGemm8Into(qt, qp, dst)
		toc(&tGemm, t)
	}
	scratch := &q8Panel{}
	qz := func(X []float32, P, width int) *q8Panel {
		t := tic()
		quantizeBatchPanelInto(scratch, X, P, width)
		toc(&tQuant, t)
		return scratch
	}

	X := make([]float32, P*H)
	if m.Q2KEmbedding != nil {
		scale := cfg.embedScale()
		for t, id := range ids {
			if err := m.Q2KEmbedding.GatherRow(id, X[t*H:(t+1)*H], scale); err != nil {
				panic(err)
			}
		}
	} else {
		embed := m.embedRows()
		for t, id := range ids {
			copy(X[t*H:(t+1)*H], embed[id*H:(id+1)*H])
			scaleEmbedInPlace(X[t*H:(t+1)*H], cfg) // Gemma; no-op for Llama
		}
	}

	cosP := make([][]float32, P)
	sinP := make([][]float32, P)
	for t := 0; t < P; t++ {
		cosP[t], sinP[t] = ropeRow(cfg, base+t)
	}

	normPanel := make([]float32, P*H)
	// Attention and projection consumers finish before the next layer reuses this panel.
	attnOut := make([]float32, P*nH*hd)
	moe := cfg.IsMoE()
	I := cfg.IntermediateSize
	var G, U, Down []float32
	if !moe {
		G = make([]float32, P*I)
		U = make([]float32, P*I)
		Down = make([]float32, P*H)
	}
	// Output projection overwrites every cell; residual addition finishes before reuse.
	O := make([]float32, P*H)
	// Cache appends copy K/V; synchronous attention consumes Q before reuse.
	Q := make([]float32, P*nH*hd)
	K := make([]float32, P*w)
	V := make([]float32, P*w)
	for l := 0; l < cfg.NumLayers; l++ {
		lp := func(str string) string { return layerName(l, str) }
		qProj, kProj, vProj, oProj := m.q8AttnProj(l)

		Xn := normPanel
		parFor(P, dispatchWorkers, func(lo, hi int) {
			wIn := m.tensor(lp("input_layernorm.weight"))
			bIn := m.tensorOptional(lp("input_layernorm.bias"))
			for t := lo; t < hi; t++ {
				switch {
				case cfg.NormGain1p || cfg.LayerNorm:
					copy(Xn[t*H:(t+1)*H], normCfg(X[t*H:(t+1)*H], wIn, bIn, eps, cfg))
				case moe:
					prefillNormIntoDisjoint(Xn[t*H:(t+1)*H], X[t*H:(t+1)*H], wIn, bIn, eps, cfg)
				default:
					rmsnormInto(Xn[t*H:(t+1)*H], X[t*H:(t+1)*H], wIn, eps)
				}
			}
		})
		Xnq := qz(Xn, P, H)

		tGroup := tic()
		qGemm8IntoMany(Xnq, qgemm8Target{qt: qProj, Y: Q},
			qgemm8Target{qt: kProj, Y: K}, qgemm8Target{qt: vProj, Y: V})
		toc(&tGemm, tGroup)
		for t := 0; t < P; t++ {
			m.applyProjBias(l, Q[t*nH*hd:(t+1)*nH*hd], K[t*w:(t+1)*w], V[t*w:(t+1)*w])
			m.applyLayerQKNorm(l, Q[t*nH*hd:(t+1)*nH*hd], K[t*w:(t+1)*w])
		}

		s.Cache.Kraw[l] = append(s.Cache.Kraw[l], K...)
		parFor(P, dispatchWorkers, func(lo, hi int) {
			for t := lo; t < hi; t++ {
				ropeRowQKInto(Q[t*nH*hd:(t+1)*nH*hd], K[t*w:(t+1)*w], cosP[t], sinP[t], hd, nH, nKV)
			}
		})

		s.Cache.appendBatchedKV(l, K, V, P, w)
		Kl, Vl := s.Cache.attentionRows(l)

		// Attention accumulates values, so discard the previous layer output.
		clear(attnOut)
		tA := tic()
		attnPrefillInto(attnOut, Q, Kl, Vl, P, base, nH, hd, w, grp, cfg.windowForLayer(l), l, scale, attnCap, scoreDot, s.M.attnObs)
		toc(&tAttn, tA)

		if q8PrefillOProjDstObserver != nil {
			q8PrefillOProjDstObserver(l, O)
		}
		gemmInto(oProj, qz(attnOut, P, nH*hd), O)
		for t := 0; t < P; t++ {
			m.addBiasIfPresent(O[t*H:(t+1)*H], lp("self_attn.o_proj.bias"))
		}
		parFor(len(X), dispatchWorkers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				X[i] += O[i]
			}
		})

		if moe {
			m.prefillRowFFN(l, X, P, H, eps, cfg, q8Kernel{m})
			continue
		}

		prefillBatchedQLayerFFN(m, l, P, H, I, dispatchWorkers, eps, cfg, legacy, X, normPanel, G, U, Down, qz, gemmInto, tic, toc, &tGemm)
	}

	for t := 0; t < P; t++ {
		s.Cache.appendPosition(base+t, ids[t])
	}
	if qprofOn {
		total := time.Since(t0)
		rest := total - tGemm - tAttn - tQuant
		ms := func(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e6 }
		fmt.Fprintf(os.Stderr, "[qprof P=%d] total=%.1f  gemm=%.1f  attn=%.1f  quant=%.1f  rest(norm/rope/resid)=%.1f ms\n",
			P, ms(total), ms(tGemm), ms(tAttn), ms(tQuant), ms(rest))
	}
	last := X[(P-1)*H : P*H]
	return m.finalNorm(last)
}

func prefillBatchedQLayerFFN(
	m *Model,
	l, P, H, I, dispatchWorkers int,
	eps float32,
	cfg Config,
	legacy bool,
	X, normPanel, G, U, Down []float32,
	qz func([]float32, int, int) *q8Panel,
	gemmInto func(*q8Tensor, *q8Panel, []float32),
	tic func() time.Time,
	toc func(*time.Duration, time.Time),
	tGemm *time.Duration,
) {
	lp := func(str string) string { return layerName(l, str) }
	ql := m.q8Layer(l)
	Xn2 := normPanel
	parFor(P, dispatchWorkers, func(lo, hi int) {
		wPost := m.tensor(lp("post_attention_layernorm.weight"))
		bPost := m.tensorOptional(lp("post_attention_layernorm.bias"))
		for t := lo; t < hi; t++ {
			if cfg.NormGain1p || cfg.LayerNorm {
				copy(Xn2[t*H:(t+1)*H], normCfg(X[t*H:(t+1)*H], wPost, bPost, eps, cfg))
			} else {
				rmsnormInto(Xn2[t*H:(t+1)*H], X[t*H:(t+1)*H], wPost, eps)
			}
		}
	})
	Xn2q := qz(Xn2, P, H)
	tGroup := tic()
	qGemm8IntoMany(Xn2q, qgemm8Target{qt: ql.gateProj, Y: G}, qgemm8Target{qt: ql.upProj, Y: U})
	toc(tGemm, tGroup)
	for t := 0; t < P; t++ {
		m.addBiasIfPresent(G[t*I:(t+1)*I], lp("mlp.gate_proj.bias"))
		m.addBiasIfPresent(U[t*I:(t+1)*I], lp("mlp.up_proj.bias"))
	}
	if legacy {
		for i := range G {
			G[i] = act(G[i], cfg) * U[i]
		}
	} else {
		parFor(len(G), dispatchWorkers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				G[i] = act(G[i], cfg) * U[i]
			}
		})
	}
	gemmInto(ql.downProj, qz(G, P, I), Down)
	for t := 0; t < P; t++ {
		m.addBiasIfPresent(Down[t*H:(t+1)*H], lp("mlp.down_proj.bias"))
	}
	parFor(len(X), dispatchWorkers, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			X[i] += Down[i]
		}
	})
}

const (
	DefaultMALLCapacityBlocks = 128

	// DefaultBlockTokens is the standard sequence block token count (64 tokens).
	DefaultBlockTokens = 64
)

// CachePolicyHint specifies the RDNA 3.5 cache allocation directive for a token span, tree mask, or weight tensor.
type CachePolicyHint struct {
	SLC          int    `json:"slc"`           // System Level Cache: 0 = allocate/cached in MALL, 1 = bypass MALL
	GLC          int    `json:"glc"`           // Globally Coherent / L1 cache: 0 = normal cacheable, 1 = bypass
	NT           int    `json:"nt"`            // Non-Temporal flag: 0 = temporal reuse, 1 = non-temporal streaming bypass
	Temporal     bool   `json:"temporal"`      // True if cached/pinned in MALL
	Bypass       bool   `json:"bypass"`        // True if bypassing MALL to prevent cache thrashing
	Prefetch     bool   `json:"prefetch"`      // True if asynchronous prefetch (s_prefetch_data) should be emitted
	PolicyName   string `json:"policy_name"`   // "TEMPORAL_PINNED", "STREAMING_BYPASS", or "PARTITIONED"
	PinnedTokens int    `json:"pinned_tokens"` // Number of tokens in span qualifying for MALL pinning (0..8191)
	BypassTokens int    `json:"bypass_tokens"` // Number of tokens in span bypassing MALL (>8191)
}

var (
	CacheHintTemporal = CachePolicyHint{
		SLC:        0,
		GLC:        0,
		NT:         0,
		Temporal:   true,
		Bypass:     false,
		Prefetch:   true,
		PolicyName: "TEMPORAL_PINNED",
	}

	CacheHintStreamingBypass = CachePolicyHint{
		SLC:        1,
		GLC:        0,
		NT:         1,
		Temporal:   false,
		Bypass:     true,
		Prefetch:   false,
		PolicyName: "STREAMING_BYPASS",
	}
)

func ClassifyKVBlockCacheHint(blockID ...int) CachePolicyHint {
	bID := 0
	tokens := DefaultBlockTokens
	if len(blockID) > 0 {
		bID = blockID[0]
	}
	if len(blockID) > 1 && blockID[1] > 0 {
		tokens = blockID[1]
	}
	if bID < 0 {
		bID = 0
	}
	if bID < DefaultMALLCapacityBlocks {
		hint := CacheHintTemporal
		hint.PinnedTokens = tokens
		hint.BypassTokens = 0
		return hint
	}
	hint := CacheHintStreamingBypass
	hint.PinnedTokens = 0
	hint.BypassTokens = tokens
	return hint
}

func ClassifyTreeMaskCacheHint(numNodes ...int) CachePolicyHint {
	n := 0
	if len(numNodes) > 0 {
		n = numNodes[0]
		if n < 0 {
			n = 0
		}
	}
	hint := CacheHintTemporal
	hint.PinnedTokens = n
	hint.BypassTokens = 0
	return hint
}

func ClassifyWeightTensorCacheHint(tensorName ...string) CachePolicyHint {
	return CacheHintStreamingBypass
}

func (s *Session) AttachWeightCacheHint(tensorName ...string) CachePolicyHint {
	return ClassifyWeightTensorCacheHint(tensorName...)
}

func (s *Session) AttachTreeMaskCacheHint(numNodes ...int) CachePolicyHint {
	return ClassifyTreeMaskCacheHint(numNodes...)
}

func (s *Session) AttachKVCacheHint(blockID ...int) CachePolicyHint {
	return ClassifyKVBlockCacheHint(blockID...)
}

func (s *Session) q8PackedBoundaryEligible(layer, position int) bool {
	if s == nil || s.M == nil || s.Cache == nil || !s.Quant || s.Backend != nil ||
		s.Metal || s.MetalQ4K || s.Q4 || s.Q4K || s.F16 || s.GPTQ ||
		s.PrecisionPolicy != nil || s.GPULayers != 0 || s.DenseGPULayers != 0 ||
		!s.Cache.quantized() || currentWorkerCount() <= 1 {
		return false
	}
	cfg := s.M.Cfg
	if layer < 0 || layer >= cfg.NumLayers || cfg.NumKVHeads <= 1 ||
		!q8FastPreNormOK(cfg) || cfg.ShouldUseQSASparseGather(layer, len(s.Cache.pos)+1, 1) ||
		s.M.hasWeight(layerName(layer, "self_attn.sinks")) || position != len(s.Cache.pos) {
		return false
	}
	if layer >= len(s.Cache.kQ8) || layer >= len(s.Cache.vQ8) ||
		s.Cache.kvLen(layer) != len(s.Cache.pos)+1 {
		return false
	}
	for i, p := range s.Cache.pos {
		if p != i {
			return false
		}
	}
	return true
}
