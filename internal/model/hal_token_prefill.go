package model

import (
	"context"
	"fmt"
	"math"
	"runtime"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type batchBackend interface {
	BeginBatch()
	FlushBatch()
}

type batchCycler interface {
	CycleBatch()
}

type ropeInPlaceBackend interface {
	RoPEInPlace(x compute.Tensor, pos, nHeads, headDim int, theta float64) compute.Tensor
}

type kvRoPEAppender interface {
	AppendKVRoPE(layer int, kRaw, val compute.Tensor, pos, nHeads, headDim int, theta float64)
}

type matMulAddBackend interface {
	MatMulAddInPlace(dst, w, x compute.Tensor)
}

type matMulArgmaxBackend interface {
	MatMulArgmax(w, x compute.Tensor) int
}

type rmsNormMatMulArgmaxBackend interface {
	RMSNormMatMulArgmax(w, x, normWeight compute.Tensor, eps float32) int
}

type rmsNormMatMulBackend interface {
	RMSNormMatMul(w, x, normWeight compute.Tensor, eps float32) compute.Tensor
}

type swigluMatMulAddBackend interface {
	SwiGLUMatMulAddInPlace(dst, w, gate, up compute.Tensor)
}

type matMul2Backend interface {
	MatMul2(w0, w1, x compute.Tensor) (compute.Tensor, compute.Tensor)
}

type matMul3Backend interface {
	MatMul3(wq, wk, wv, x compute.Tensor) (compute.Tensor, compute.Tensor, compute.Tensor)
}

type rmsNormMatMul2Backend interface {
	RMSNormMatMul2(w0, w1, x, normWeight compute.Tensor, eps float32) (compute.Tensor, compute.Tensor)
}

type rmsNormMatMul3Backend interface {
	RMSNormMatMul3(wq, wk, wv, x, normWeight compute.Tensor, eps float32) (compute.Tensor, compute.Tensor, compute.Tensor)
}

type weightBufferCapBackend interface {
	MaxWeightBufferBytes() int64
}

func f32TensorBytes(shape []int) (int64, bool) {
	elements := int64(1)
	for _, dimension := range shape {
		if dimension <= 0 || elements > (1<<63-1)/int64(dimension) {
			return 0, false
		}
		elements *= int64(dimension)
	}
	bytesPerElement := int64(compute.F32.Bytes())
	if elements > (1<<63-1)/bytesPerElement {
		return 0, false
	}
	return elements * bytesPerElement, true
}

func deviceEmbeddingTableFits(be compute.Backend, shape []int) bool {
	bytes, valid := f32TensorBytes(shape)
	if !valid {
		return false
	}
	capper, ok := be.(weightBufferCapBackend)
	if !ok || capper.MaxWeightBufferBytes() <= 0 {
		return true
	}
	return bytes <= capper.MaxWeightBufferBytes()
}

type embeddingRowBackend interface {
	EmbeddingRow(table compute.Tensor, row int) compute.Tensor
}

type halOutputMode uint8

const (
	halNoLogits halOutputMode = iota
	halFullLogits
	halArgmax
	halRetainedArgmax
)

func (s *Session) embedTokenHAL(id int) (x, embedTable compute.Tensor, useDeviceEmbed bool, embedder embeddingRowBackend) {
	be, m, cfg := s.Backend, s.M, s.M.Cfg
	H := cfg.HiddenSize
	embedder, useDeviceEmbed = be.(embeddingRowBackend)
	if meta, ok := m.manifest["model.embed_tokens.weight"]; ok && !deviceEmbeddingTableFits(be, meta.Shape) {
		useDeviceEmbed = false
	}
	if m.Q2KEmbedding != nil {
		useDeviceEmbed = false
	}
	var q2kEmbedRow func(int) compute.Tensor
	if !useDeviceEmbed {
		q2kEmbedRow = s.q2kEmbeddingRowGatherHAL()
	}
	if useDeviceEmbed {
		embedTable = s.weightHAL("model.embed_tokens.weight")
		return x, embedTable, true, embedder
	}
	if q2kEmbedRow != nil {
		return q2kEmbedRow(id), compute.Tensor{}, false, nil
	}
	if be.Caps().DeviceMemory {
		compute.CountHostFallback(hostFallbackEmbedRowUpload)
	}
	if m.Q2KEmbedding != nil {
		buf := make([]float32, H)
		if err := m.Q2KEmbedding.GatherRow(id, buf, 1.0); err != nil {
			panic(err)
		}
		s.admitHostStage(HostStageEmbeddingRowUpload)
		return s.uploadHostF32([]int{H}, buf, compute.MemoryActivation, "hal-token-input"), compute.Tensor{}, false, nil
	}
	s.admitHostStage(HostStageEmbeddingRowUpload)
	return s.uploadHostF32([]int{H}, append([]float32(nil), m.embedRows()[id*H:(id+1)*H]...), compute.MemoryActivation, "hal-token-input"), compute.Tensor{}, false, nil
}

func (s *Session) halLayerAttention(l, pos int, x compute.Tensor, eps, scale float32, grp int) {
	be, cfg := s.Backend, s.M.Cfg
	if cfg.IsQwen35Hybrid() {
		if cfg.isLinearAttnLayer(l) {
			s.qwen35LinearHAL(l, x, eps)
		} else {
			s.qwen35FullAttentionHAL(l, pos, x, eps, scale, grp)
		}
		return
	}
	hd, nH, nKV := cfg.HeadDim, cfg.NumHeads, cfg.NumKVHeads
	p := func(str string) string { return layerName(l, str) }
	var q, kRaw, v compute.Tensor
	inputNorm := s.normWeightHAL(p("input_layernorm.weight"))
	if fused, ok := be.(rmsNormMatMul3Backend); ok && !cfg.AttentionBias {
		q, kRaw, v = fused.RMSNormMatMul3(
			s.matWeightHAL(p("self_attn.q_proj.weight")),
			s.matWeightHAL(p("self_attn.k_proj.weight")),
			s.matWeightHAL(p("self_attn.v_proj.weight")),
			x, inputNorm, eps,
		)
	} else {
		xn := be.RMSNorm(x, inputNorm, eps)
		if fused, ok := be.(matMul3Backend); ok && !cfg.AttentionBias {
			q, kRaw, v = fused.MatMul3(
				s.matWeightHAL(p("self_attn.q_proj.weight")),
				s.matWeightHAL(p("self_attn.k_proj.weight")),
				s.matWeightHAL(p("self_attn.v_proj.weight")),
				xn,
			)
		} else {
			q = be.MatMul(s.matWeightHAL(p("self_attn.q_proj.weight")), xn)
			kRaw = be.MatMul(s.matWeightHAL(p("self_attn.k_proj.weight")), xn)
			v = be.MatMul(s.matWeightHAL(p("self_attn.v_proj.weight")), xn)
		}
	}
	if cfg.AttentionBias {
		be.AddBias(q, s.weightHAL(p("self_attn.q_proj.bias")))
		be.AddBias(kRaw, s.weightHAL(p("self_attn.k_proj.bias")))
		be.AddBias(v, s.weightHAL(p("self_attn.v_proj.bias")))
	}
	if r, ok := be.(ropeInPlaceBackend); ok {
		q = r.RoPEInPlace(q, pos, nH, hd, cfg.RopeTheta)
	} else {
		q = be.RoPE(q, pos, nH, hd, cfg.RopeTheta)
	}
	if appender, ok := s.halKV.(kvRoPEAppender); ok {
		appender.AppendKVRoPE(l, kRaw, v, pos, nKV, hd, cfg.RopeTheta)
	} else {
		k := be.RoPE(kRaw, pos, nKV, hd, cfg.RopeTheta)
		s.halKV.AppendKV(l, kRaw, k, v, pos)
	}
	attnOut := be.Attention(q, s.halKV, l, true, grp, scale)
	s.halAddMatMul(x, s.matWeightHAL(p("self_attn.o_proj.weight")), attnOut)
}

func (s *Session) halAddMatMul(dst, w, x compute.Tensor) {
	if fused, ok := s.Backend.(matMulAddBackend); ok && w.Dtype == compute.F32 {
		fused.MatMulAddInPlace(dst, w, x)
		return
	}
	y := s.Backend.MatMul(w, x)
	s.Backend.AddInPlace(dst, y)
}

func (s *Session) halLayerMLP(l, id int, x compute.Tensor, eps float32) {
	be, cfg := s.Backend, s.M.Cfg
	p := func(str string) string { return layerName(l, str) }
	postAttnNorm := s.normWeightHAL(p("post_attention_layernorm.weight"))
	if cfg.IsDeepSeekV4() {
		if err := s.applyV4ExpertHAL(l, id, x, postAttnNorm, eps); err != nil {
			panic(err)
		}
		return
	}
	var g, u compute.Tensor
	if fused, ok := be.(rmsNormMatMul2Backend); ok {
		g, u = fused.RMSNormMatMul2(
			s.matWeightHAL(p("mlp.gate_proj.weight")),
			s.matWeightHAL(p("mlp.up_proj.weight")),
			x, postAttnNorm, eps,
		)
	} else {
		xn2 := be.RMSNorm(x, postAttnNorm, eps)
		if fused, ok := be.(matMul2Backend); ok {
			g, u = fused.MatMul2(
				s.matWeightHAL(p("mlp.gate_proj.weight")),
				s.matWeightHAL(p("mlp.up_proj.weight")),
				xn2,
			)
		} else {
			g = be.MatMul(s.matWeightHAL(p("mlp.gate_proj.weight")), xn2)
			u = be.MatMul(s.matWeightHAL(p("mlp.up_proj.weight")), xn2)
		}
	}
	if fused, ok := be.(swigluMatMulAddBackend); ok {
		fused.SwiGLUMatMulAddInPlace(x, s.matWeightHAL(p("mlp.down_proj.weight")), g, u)
		return
	}
	ff := be.SwiGLU(g, u)
	s.halAddMatMul(x, s.matWeightHAL(p("mlp.down_proj.weight")), ff)
}

func (s *Session) finishSplitHALOutput(id, pos, gpuLayers int, x compute.Tensor, batch batchBackend, mode halOutputMode) (compute.Tensor, int) {
	be, cfg := s.Backend, s.M.Cfg
	if batch != nil {
		batch.FlushBatch()
	}
	xHost := be.Read(x)
	be.Free(x)
	s.halStep++
	if mode != halNoLogits {
		s.halLogitsWarm = true
	}
	var xf []float32
	if cfg.usesMLAMoELayout() {
		needLast := mode != halNoLogits
		out, err := s.decodeBandGLMDsa(id, xHost, gpuLayers, cfg.NumLayers, pos, false, needLast)
		if err != nil {
			panic(err)
		}
		if !needLast {
			s.Cache.appendPosition(pos, id)
			return compute.Tensor{}, 0
		}
		xf = out
	} else {
		tap := s.activeTap()
		if tap != nil && !tap.wants(pos) {
			tap = nil
		}
		prevTap := s.tapActive
		s.tapActive = tap
		defer func() { s.tapActive = prevTap }()
		for l := gpuLayers; l < cfg.NumLayers; l++ {
			cos, sin := ropeRowForLayer(cfg, l, pos)
			xHost = s.blockStep(l, pos, xHost, cos, sin, s.hostMatKernel())
		}
		s.Cache.appendPosition(pos, id)
		if tap != nil {
			tap.writeMeta(cfg, cfg.HiddenSize, pos)
		}
		s.rememberTargetHidden(pos, id, xHost)
		if mode == halNoLogits {
			return compute.Tensor{}, 0
		}
		xf = s.M.finalNorm(xHost)
	}
	logits := s.headResident(xf)
	if mode == halArgmax {
		return compute.Tensor{}, argmaxF32(logits)
	}
	return s.uploadHostF32([]int{len(logits)}, logits, compute.MemoryActivation, "hal-split-logits"), 0
}

func (s *Session) captureHALTargetHidden(id, pos int, x compute.Tensor) {
	H := s.M.Cfg.HiddenSize
	rawHidden := s.Backend.Read(x)
	if len(rawHidden) != H {
		panic(fmt.Sprintf("model: compute backend %s returned raw target hidden width %d, want %d", s.Backend.Name(), len(rawHidden), H))
	}
	for _, value := range rawHidden {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			panic(fmt.Sprintf("model: compute backend %s returned non-finite raw target hidden", beName(s.Backend)))
		}
	}
	s.rememberTargetHidden(pos, id, rawHidden)
}

func beName(be compute.Backend) string {
	if be == nil {
		return ""
	}
	return be.Name()
}

func (s *Session) tokenHALOutput(id, pos int, mode halOutputMode) (compute.Tensor, int) {
	s.ensureOpenBackendSession()
	finishLineage := s.beginHALTokenLineageWrite([]int{id})
	defer finishLineage()
	be := s.Backend
	m, cfg := s.M, s.M.Cfg
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	scale := cfg.attnScale()

	x, embedTable, useDeviceEmbed, embedder := s.embedTokenHAL(id)
	var batch batchBackend
	if b, ok := be.(batchBackend); ok {
		batch = b
		batch.BeginBatch()
		defer batch.FlushBatch()
	}
	if useDeviceEmbed {
		x = embedder.EmbeddingRow(embedTable, id)
	}
	featureResidualReleased := false
	if s.qwen35TargetFeatureTxn != nil || s.qwen35TargetLayerCapture != nil {
		defer func() {
			if !featureResidualReleased {
				if batch != nil {
					batch.FlushBatch()
				}
				be.Free(x)
			}
		}()
	}
	useQ8Weights := s.useHALQ8Weights()

	gr, canGraph := be.(graphBackend)
	gpuLayers, isSplit := s.validateDenseGPULayers()
	canGraph = canGraph && s.cudaGraphCaptureReady(isSplit)
	once, hasOnce := be.(captureOnceBackend)
	if hasOnce {
		graphReplayWitnessArmed.Store(true)
	}
	onceEligible := hasOnce && canGraph && (mode == halFullLogits || mode == halArgmax) && s.halLogitsWarm &&
		!cfg.IsQwen35Hybrid() && !cfg.IsDeepSeekV4() && !useQ8Weights && m.Q2KEmbedding == nil &&
		!s.captureTargetHidden && s.qwen35TargetFeatureTxn == nil && s.qwen35TargetLayerCapture == nil && s.captureOnceF32Weights()
	if hasOnce && !onceEligible {
		once.GraphOnceInvalidate()
	}
	if onceEligible {
		runtime.LockOSThread()
		logits, used := func() (compute.Tensor, bool) {
			defer runtime.UnlockOSThread()
			return once.GraphOnceReplay(x, s.halKV, pos)
		}()
		if used {
			graphReplayEngagedTokens.Add(1)
			be.Free(x)
			featureResidualReleased = true
			s.halStep++
			s.halLogitsWarm = true
			if mode == halArgmax {
				return compute.Tensor{}, be.Argmax(logits)
			}
			if mode == halRetainedArgmax {
				return logits, be.Argmax(logits)
			}
			return logits, 0
		}
	}
	if hasOnce && mode != halNoLogits && s.halLogitsWarm {
		graphReplayDegradedTokens.Add(1)
	}
	capturing, onceCapturing, onceCaptured := false, false, false
	if onceEligible {
		runtime.LockOSThread()
		started := false
		func() {
			defer func() {
				if !started {
					runtime.UnlockOSThread()
				}
			}()
			started = once.GraphOnceBegin(x, s.halKV, pos)
		}()
		capturing, onceCapturing = started, started
	}
	if !capturing && canGraph && mode != halNoLogits && s.halLogitsWarm {
		runtime.LockOSThread()
		if gr.GraphBegin() {
			capturing = true
		} else {
			runtime.UnlockOSThread()
		}
	}
	defer func() {
		if capturing {
			defer runtime.UnlockOSThread()
			capturing = false
			if onceCapturing {
				once.GraphOnceAbort()
			} else {
				gr.GraphAbort()
			}
		}
	}()
	finishGraph := func() {
		if capturing {
			if onceCapturing {
				once.GraphOnceEnd()
				onceCaptured = true
			} else {
				gr.GraphEndLaunch()
			}
			s.graphCaptured = true
			runtime.UnlockOSThread()
			capturing = false
		}
		featureResidualReleased = true
		be.Free(x)
		s.halStep++
		if mode != halNoLogits {
			s.halLogitsWarm = true
		}
	}

	targetLayers := cfg.NumLayers
	if isSplit {
		targetLayers = gpuLayers
	}

	for l := 0; l < targetLayers; l++ {
		s.halLayerAttention(l, pos, x, eps, scale, grp)
		s.halLayerMLP(l, id, x, eps)
		if s.qwen35TargetLayerCapture != nil {
			s.captureQwen35TargetLayerHAL(id, pos, l, x, batch)
		}
		if useQ8Weights && batch != nil && halQ8BatchLayers > 0 && (l+1)%halQ8BatchLayers == 0 && l+1 < cfg.NumLayers {
			if cycler, ok := batch.(batchCycler); ok {
				cycler.CycleBatch()
			} else {
				batch.FlushBatch()
				batch.BeginBatch()
			}
		}
	}

	if isSplit {
		return s.finishSplitHALOutput(id, pos, gpuLayers, x, batch, mode)
	}
	if s.captureTargetHidden {
		s.captureHALTargetHidden(id, pos, x)
	}

	finalMode := mode
	if onceCapturing && mode == halArgmax {
		finalMode = halRetainedArgmax
	}
	logits, next := s.halFinalLogits(x, finalMode, capturing, useQ8Weights, finishGraph)
	if onceCaptured {
		once.GraphOnceSave(logits)
	}
	if mode == halArgmax {
		return compute.Tensor{}, next
	}
	return logits, next
}

func (s *Session) halFinalLogits(x compute.Tensor, mode halOutputMode, capturing, useQ8Weights bool, finishGraph func()) (compute.Tensor, int) {
	be := s.Backend
	eps := float32(s.M.Cfg.RMSNormEps)
	if mode == halNoLogits {
		finishGraph()
		return compute.Tensor{}, 0
	}
	finalNorm := s.normWeightHAL("model.norm.weight")
	if s.lmHeadFallsBackToHostKQuant() {
		hidden := be.RMSNorm(x, finalNorm, eps)
		finishGraph()
		s.M.setHALLMHeadRoute("")
		logitsHost := s.headResident(be.Read(hidden))
		if mode == halArgmax {
			return compute.Tensor{}, argmaxF32(logitsHost)
		}
		logits := s.uploadHostF32([]int{len(logitsHost)}, logitsHost, compute.MemoryActivation, "hal-kquant-head-fallback-logits")
		if mode == halRetainedArgmax {
			return logits, argmaxF32(logitsHost)
		}
		return logits, 0
	}
	head := s.lmHeadMatHAL()
	if mode == halArgmax {
		if fused, ok := be.(rmsNormMatMulArgmaxBackend); ok && !capturing && !useQ8Weights && head.Dtype != compute.Q2_K {
			next := fused.RMSNormMatMulArgmax(head, x, finalNorm, eps)
			finishGraph()
			return compute.Tensor{}, next
		}
	}
	if mode != halArgmax {
		if fused, ok := be.(rmsNormMatMulBackend); ok && !useQ8Weights {
			logits := fused.RMSNormMatMul(head, x, finalNorm, eps)
			finishGraph()
			if mode == halRetainedArgmax {
				return logits, be.Argmax(logits)
			}
			return logits, 0
		}
	}
	hidden := be.RMSNorm(x, finalNorm, eps)
	if mode == halArgmax {
		if fused, ok := be.(matMulArgmaxBackend); ok && !capturing && (head.Dtype == compute.F32 || head.Dtype == compute.Q2_K) {
			next := fused.MatMulArgmax(head, hidden)
			finishGraph()
			return compute.Tensor{}, next
		}
		logits := be.MatMul(head, hidden)
		finishGraph()
		next := be.Argmax(logits)
		return compute.Tensor{}, next
	}
	logits := be.MatMul(head, hidden)
	finishGraph()
	if mode == halRetainedArgmax {
		return logits, be.Argmax(logits)
	}
	return logits, 0
}

func (s *Session) tokenHAL(id, pos int) []float32 {
	if s.qwen35TargetFeatureTxn != nil || s.qwen35TargetLayerCapture != nil {
		return s.tokenHALTargetFeatures(id, pos)
	}
	be := s.Backend
	logits, _ := s.tokenHALOutput(id, pos, halFullLogits)
	s.admitHostStage(HostStageLogitsReadback)
	out := be.Read(logits)
	if out == nil {
		panic(fmt.Sprintf("model: compute backend %s returned unreadable logits", be.Name()))
	}
	s.recycleHALToken()
	return out
}

func (s *Session) tokenHALNoLogits(id, pos int) {
	s.tokenHALOutput(id, pos, halNoLogits)
	s.recycleHALToken()
}

func (s *Session) tokenHALArgmax(id, pos int) int {
	_, next := s.tokenHALOutput(id, pos, halArgmax)
	s.recycleHALToken()
	return next
}

func (s *Session) recycleHALToken() {
	if r, ok := s.Backend.(interface{ Recycle() }); ok {
		r.Recycle()
	}
}

func (s *Session) prefillHAL(ids []int, wantLogits bool) []float32 {
	return s.prefillHALContext(nil, ids, wantLogits)
}

func (s *Session) prefillHALContext(ctx context.Context, ids []int, wantLogits bool) []float32 {
	s.ensureOpenBackendSession()
	if len(ids) == 0 {
		return nil
	}
	if logits, ok := s.prefillQwen35SplitRoute(ids, wantLogits); ok {
		return logits
	}
	if result, used, err := s.tryQwen35SequencePrefill(ids, wantLogits); used {
		if err != nil {
			s.failBackendForward(-1, "sequence prefill", err)
		}
		var logits []float32
		if wantLogits {
			logits = s.Backend.Read(result.Logits)
			s.halLogitsWarm = true
		}
		s.halStep += len(ids)
		s.retireRequestResources()
		return logits
	}
	panel, reason := s.promptPanelSelect(ids)
	if len(ids) > 1 {
		s.observeQ4KPrefillGEMM(promptPanelRouteLabel(reason))
	}
	if reason == promptPanelSelected {
		return s.prefillHALPanel(panel, ids, wantLogits)
	}
	s.validateDenseGPULayers()
	interruptible := ctx != nil && s.M.epCoord == nil && s.M.epRanks <= 1 && !s.M.epRankSet
	last := len(ids) - 1
	for i, id := range ids {
		if interruptible && ctx.Err() != nil {
			return nil
		}
		if i == last && wantLogits {
			return s.tokenHAL(id, s.halKV.Len())
		}
		s.tokenHALNoLogits(id, s.halKV.Len())
	}
	return nil
}
