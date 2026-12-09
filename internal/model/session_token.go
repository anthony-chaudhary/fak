package model

import (
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func (s *Session) denseGPULayers() int {
	if s == nil {
		return 0
	}
	if s.DenseGPULayers != 0 && s.GPULayers != 0 && s.DenseGPULayers != s.GPULayers {
		panic(fmt.Sprintf("model: DenseGPULayers=%d and GPULayers=%d conflict", s.DenseGPULayers, s.GPULayers))
	}
	if s.DenseGPULayers != 0 {
		return s.DenseGPULayers
	}
	return s.GPULayers
}

func (s *Session) validateDenseGPULayers() (int, bool) {
	if s == nil || s.M == nil {
		return 0, false
	}
	s.validatePackedQ2KEmbeddingGuards()
	n := s.denseGPULayers()
	cfg := s.M.Cfg
	if n < 0 || n > cfg.NumLayers {
		panic(fmt.Sprintf("model: DenseGPULayers=%d out of bounds for NumLayers=%d", n, cfg.NumLayers))
	}
	if n > 0 && s.Backend == nil {
		panic(fmt.Sprintf("model: DenseGPULayers=%d requires a non-nil Backend", n))
	}
	if s.Cache == nil {
		s.Cache = NewKVCache(cfg)
	}
	isSplit := n > 0 && n < cfg.NumLayers
	if isSplit {
		s.refuseHostFallback("partial GPU layer placement")
	}
	return n, isSplit
}

func (s *Session) validatePackedQ2KEmbeddingGuards() {
	if s == nil || s.M == nil || s.M.Q2KEmbedding == nil {
		return
	}
	if s.M.TiedQ6KEmbeddingShared() {
		if !s.Q4K {
			panic("model: tied Q6_K embedding head requires a Q4K session (resident k-quant head)")
		}
		if !s.M.Cfg.IsQwen35Hybrid() && (s.Metal || s.MetalQ4K) {
			panic("model: tied Q6_K embedding on a dense non-hybrid model requires a host Q4K session (no Metal)")
		}
		if s.Backend == nil && !s.Q4 && !s.F16 && !s.GPTQ && s.PrecisionPolicy == nil &&
			s.DenseGPULayers == 0 && s.GPULayers == 0 {
			return
		}
	}
	switch s.M.Q2KEmbedding.Format() {
	case "Q4_K", "Q2_K":
		if s.M.Cfg.IsQwen35Hybrid() && !s.M.Cfg.IsMoE() &&
			s.Backend == nil && s.Q4K && s.Metal && s.MetalQ4K &&
			!s.Q4 && !s.F16 && !s.GPTQ && s.PrecisionPolicy == nil &&
			s.DenseGPULayers == 0 && s.GPULayers == 0 {
			return
		}
	}
	if s.M.Q2KEmbedding.Format() == "Q4_K" && s.M.Cfg.IsQwen35Hybrid() && !s.M.Cfg.IsMoE() &&
		s.Backend != nil && s.Q4K && !s.Metal && !s.MetalQ4K &&
		!s.Q4 && !s.F16 && !s.GPTQ && s.PrecisionPolicy == nil {
		return
	}
	if s.Metal || s.MetalQ4K || s.Q4 || s.F16 || s.GPTQ || s.PrecisionPolicy != nil || s.DenseGPULayers != 0 || s.GPULayers != 0 {
		panic("model: resident Q2_K embedding does not support Metal/MetalQ4K/Q4/F16/GPTQ/PrecisionPolicy or GPU layer offload")
	}
	if s.Backend == nil && !s.Quant && !s.Q4K {
		panic("model: resident Q2_K embedding on CPU without backend requires Quant or Q4K session mode")
	}
}

func (s *Session) hostMatKernel() matKernel {
	s.admitHostStage(HostStageHostMatKernel)
	m, cfg := s.M, s.M.Cfg
	if s.Q4 && m.q4w != nil {
		return sessionQ4Kernel{s: s}
	}
	if s.Q4K && (m.q4kw != nil || len(m.kqw) > 0 || len(m.q2w) > 0) {
		return sessionQ4KKernel{s: s}
	}
	if s.Quant {
		if cfg.IsMoE() {
			return q8Kernel{m: m}
		}
		return sessionQ8Kernel{s: s}
	}
	if m.has("model.layers.0.self_attn.q_proj.weight") {
		return f32Kernel{m: m}
	}
	return residentKernel{m: m}
}

func (s *Session) requirePreNorm(path string) {
	if t := s.M.Cfg.BlockTopology; t != PreNorm {
		panic("model: " + path + " does not yet implement BlockTopology " + t.String() + " (only PreNorm); see MODEL-ARCH-SEAM SEAM-0")
	}
	if s.M.Cfg.hasLayerSpecificRopeTheta() {
		panic("model: " + path + " does not yet implement layer-specific RoPE theta; see MODEL-ARCH-SEAM Gemma3 O3")
	}
}

func (s *Session) requireV41NativeUnsupported(path string) {
	if err := refuseDeepSeekV41Native(s.M.Cfg); err != nil {
		panic(fmt.Errorf("%s: %w", path, err))
	}
}

func (s *Session) requireGLM5NextSessionUnsupported(path string) {
	if s.M != nil && s.M.Cfg.GLM5Next {
		panic(fmt.Errorf("%s: glm5_next native execution runs through the stepwise session (glm5next_forward.go GLM5NextSession); the batched KV/HAL path is not wired for the KDA/DSA/mHC state yet", path))
	}
}

func (s *Session) tappedLogitsAt(pos int, logits []float32) []float32 {
	if tap := s.activeTap(); tap != nil && tap.wants(pos) {
		tap.dumpLogits(pos, logits)
	}
	return logits
}

func (s *Session) tokenGreedy(id, pos int) ([]float32, int) {
	_, isSplit := s.validateDenseGPULayers()
	s.requirePreNorm("HAL decode")
	if !s.retainGreedyLogits {
		return nil, s.tokenHALArgmax(id, pos)
	}
	cloner, ok := s.Backend.(compute.TensorCloner)
	if !ok {
		return s.tappedLogitsAt(pos, s.tokenHAL(id, pos)), 0
	}
	mode := halRetainedArgmax
	if isSplit {
		mode = halFullLogits
	}
	logits, next := s.tokenHALOutput(id, pos, mode)
	if isSplit {
		next = s.Backend.Argmax(logits)
	}
	kept, err := cloner.CloneTensor(logits)
	if err != nil {
		panic(err)
	}
	s.greedyLogits = kept
	s.recycleHALToken()
	return nil, next
}

func (s *Session) SetRetainGreedyLogits(on bool) {
	if !on && s.greedyLogits.Buf() != nil {
		scope := s.beginBackendExecution()
		complete := false
		defer scope.finishCompleted(&complete)
		s.retainGreedyLogits = false
		s.releaseGreedyLogits()
		complete = true
		return
	}
	s.retainGreedyLogits = on
	if !on {
		s.releaseGreedyLogits()
	}
}

func (s *Session) TakeGreedyLogits() []float32 {
	if s == nil || s.greedyLogits.Buf() == nil {
		return nil
	}
	scope := s.beginBackendExecution()
	complete := false
	defer scope.finishCompleted(&complete)
	logits := s.Backend.Read(s.greedyLogits)
	s.releaseGreedyLogits()
	complete = true
	return logits
}

func (s *Session) releaseGreedyLogits() {
	if s.greedyLogits.Buf() != nil {
		s.Backend.Free(s.greedyLogits)
		s.greedyLogits = compute.Tensor{}
	}
}

func (s *Session) token(id, pos int) []float32 {
	s.validateDenseGPULayers()
	if s.Backend != nil {
		s.requirePreNorm("HAL decode")
		return s.tappedLogitsAt(pos, s.tokenHAL(id, pos))
	}
	if s.Q4 {
		return s.tappedLogitsAt(pos, s.headQ4(s.tokenHiddenQ(id, pos)))
	}
	if s.Q4K {
		if logits, ok := s.tryDenseQ4KMetalDecodeGraph(id, pos); ok {
			return s.tappedLogitsAt(pos, logits)
		}
		hidden := s.tokenHiddenQWantLogits(id, pos)
		if logits := s.qwen35Logits; logits != nil {
			s.qwen35Logits = nil
			return s.tappedLogitsAt(pos, logits)
		}
		return s.tappedLogitsAt(pos, s.headResident(hidden))
	}
	if s.GPTQ {
		return s.tappedLogitsAt(pos, s.headResident(s.tokenHiddenGPTQ(id, pos)))
	}
	if s.Quant {
		if logits := s.metalDecodeLogitsQ8(id, pos); logits != nil {
			return s.tappedLogitsAt(pos, logits)
		}
		return s.tappedLogitsAt(pos, s.headQ(s.tokenHiddenQ(id, pos)))
	}
	return s.tappedLogitsAt(pos, s.head(s.tokenHidden(id, pos)))
}

func (s *Session) tokenHiddenQWantLogits(id, pos int) []float32 {
	s.qwen35WantLogits = true
	defer func() { s.qwen35WantLogits = false }()
	return s.tokenHiddenQ(id, pos)
}

func (s *Session) requireGLMDsaSession() {
	if s.Metal || s.PrecisionPolicy != nil {
		panic("model: GLM-MoE-DSA Session: Metal/PrecisionPolicy paths are unwired (CPU resident DSA cache; compute.Backend GEMM offload is allowed)")
	}
	if s.Cache.glm == nil {
		s.Cache.glm = newGLMDsaKVCache(s.M.Cfg)
	}
}

func (s *Session) glmDsaHead(xf []float32) []float32 {
	var out []float32
	if s.Backend != nil {
		be := s.Backend
		xt := uploadHostF32Class(be, []int{s.M.Cfg.HiddenSize}, xf, compute.MemoryActivation, "glm-dsa-lm-head-activation")
		out = be.Read(be.MatMul(s.lmHeadMatHAL(), xt))
		be.Free(xt)
	} else if s.Quant {
		out = s.headQ(xf)
	} else {
		out = s.head(xf)
	}
	glmDsaDumpHead(s, out)
	return out
}

func glmDsaDumpHead(s *Session, logits []float32) {
	if !glmDsaDumpOn || len(logits) == 0 {
		return
	}
	if !s.glmDsaHeadNameLogged {
		s.glmDsaHeadNameLogged = true
		hn := s.M.headName()
		_, tiedInManifest := s.M.q8w["lm_head.weight"]
		_, tiedQ4K := s.M.q4kw["lm_head.weight"]
		fmt.Fprintf(os.Stderr, "GLMDSA_HEAD resolved head=%q hasLMHeadF32=%v hasLMHeadQ8=%v hasLMHeadQ4K=%v tied=%v\n",
			hn, s.M.has("lm_head.weight"), tiedInManifest, tiedQ4K, !s.M.has("lm_head.weight") && !tiedInManifest && !tiedQ4K)
	}
	var i0, i1, i2 int
	for i, v := range logits {
		switch {
		case v > logits[i0]:
			i2, i1, i0 = i1, i0, i
		case v > logits[i1]:
			i2, i1 = i1, i
		case v > logits[i2]:
			i2 = i
		}
	}
	fmt.Fprintf(os.Stderr, "GLMDSA_HEAD top3=[(%d,%.3f) (%d,%.3f) (%d,%.3f)]\n",
		i0, logits[i0], i1, logits[i1], i2, logits[i2])
}

func (s *Session) head(xf []float32) []float32 {
	t := s.phaseStart()
	logits := parMatRows(s.M.lmHead(), xf, s.M.Cfg.VocabSize, s.M.Cfg.HiddenSize)
	logitScaleInPlace(logits, s.M.Cfg)
	s.phaseEnd("lm_head_f32", t)
	return logits
}

func (s *Session) rememberTargetHidden(pos, token int, hidden []float32) {
	if s == nil || !s.captureTargetHidden || pos < 0 {
		return
	}
	s.targetHiddenMu.Lock()
	defer s.targetHiddenMu.Unlock()
	if pos < len(s.targetHidden) {
		s.targetHidden = s.targetHidden[:pos]
		s.targetHiddenTokens = s.targetHiddenTokens[:pos]
	}
	for len(s.targetHidden) < pos {
		s.targetHidden = append(s.targetHidden, nil)
		s.targetHiddenTokens = append(s.targetHiddenTokens, -1)
	}
	s.targetHidden = append(s.targetHidden, append([]float32(nil), hidden...))
	s.targetHiddenTokens = append(s.targetHiddenTokens, token)
}

func (s *Session) TargetHiddenAt(pos int) ([]float32, error) {
	if s == nil || !s.captureTargetHidden {
		return nil, fmt.Errorf("model: target hidden position %d is unavailable", pos)
	}
	if s.Backend != nil && s.halKV != nil {
		if pos < 0 || pos >= s.halKV.Len() {
			return nil, fmt.Errorf("target hidden pos %d out of bounds (len=%d)", pos, s.halKV.Len())
		}
		s.targetHiddenMu.RLock()
		defer s.targetHiddenMu.RUnlock()
		if pos >= len(s.targetHidden) || len(s.targetHidden[pos]) == 0 {
			return nil, fmt.Errorf("model: target hidden position %d is unavailable", pos)
		}
		return append([]float32(nil), s.targetHidden[pos]...), nil
	}
	if s.Cache == nil || pos < 0 || pos >= s.Cache.Len() {
		return nil, fmt.Errorf("model: target hidden position %d is unavailable", pos)
	}
	s.targetHiddenMu.RLock()
	defer s.targetHiddenMu.RUnlock()
	if pos >= len(s.targetHidden) || pos >= len(s.targetHiddenTokens) || len(s.targetHidden[pos]) == 0 ||
		pos >= len(s.Cache.lineage.ids) || s.targetHiddenTokens[pos] < 0 ||
		uint64(s.targetHiddenTokens[pos]) > uint64(^uint32(0)) ||
		uint32(s.targetHiddenTokens[pos]) != s.Cache.lineage.ids[pos] {
		return nil, fmt.Errorf("model: target hidden position %d is unavailable", pos)
	}
	return append([]float32(nil), s.targetHidden[pos]...), nil
}

func (s *Session) TokenEmbedding(token int) ([]float32, error) {
	if s == nil || s.M == nil || token < 0 || token >= s.M.Cfg.VocabSize {
		return nil, fmt.Errorf("model: token embedding id %d is out of range", token)
	}
	h := s.M.Cfg.HiddenSize
	if h <= 0 {
		return nil, fmt.Errorf("model: token embedding id %d is unavailable", token)
	}
	if s.M.Q2KEmbedding != nil {
		out := make([]float32, h)
		if err := s.M.Q2KEmbedding.GatherRow(token, out, 1.0); err != nil {
			return nil, err
		}
		return out, nil
	}
	embed := s.M.embedRows()
	if token >= len(embed)/h {
		return nil, fmt.Errorf("model: token embedding id %d is unavailable", token)
	}
	start := token * h
	return append([]float32(nil), embed[start:start+h]...), nil
}

func (s *Session) attnSublayer(l, qpos int, cos, sin []float32, mat matKernel) sublayer {
	m, cfg := s.M, s.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	w := nKV * hd
	scale := cfg.attnScale()
	attnCap := float32(cfg.AttnSoftcap)
	p := func(str string) string { return layerName(l, str) }
	return func(xn []float32) []float32 {
		t := s.phaseStart()
		xp := mat.prep(xn)
		qWidth := nH * hd
		qn, kn, vn := p("self_attn.q_proj.weight"), p("self_attn.k_proj.weight"), p("self_attn.v_proj.weight")
		var q, gate, kk, vv []float32
		if mixed, handled, err := s.tryMixedQKV(mat, qn, kn, vn, xp, xn, 2*qWidth, w, w); handled {
			if err != nil {
				panic(err)
			}
			q, gate = splitPackedQueryGate(mixed[0], nH, hd)
			kk, vv = mixed[1], mixed[2]
		} else {
			if cfg.AttnOutputGate {
				qf := mat.mul(qn, xp, 2*qWidth, H)
				q, gate = splitPackedQueryGate(qf, nH, hd)
			} else {
				q = mat.mul(qn, xp, qWidth, H)
			}
			kk = mat.mul(kn, xp, w, H)
			vv = mat.mul(vn, xp, w, H)
		}
		s.phaseEnd("full_attn_qkv_proj", t)
		t = s.phaseStart()
		m.applyProjBias(l, q, kk, vv)
		m.applyLayerQKNorm(l, q, kk)
		if cfg.Alibi {
			s.Cache.Kraw[l] = append(s.Cache.Kraw[l], kk...)
		} else {
			s.ropeRowQK(l, q, kk, cos, sin)
		}
		s.Cache.appendKV(l, kk, vv)
		s.phaseEnd("full_attn_qk_norm_rope", t)

		nPos := s.Cache.kvLen(l)
		lo := windowLoStep(s.Cache.pos, nPos, qpos, cfg.windowForLayer(l))
		attnOut := make([]float32, nH*hd)
		t = s.phaseStart()
		var sinks []float32
		if name := layerName(l, "self_attn.sinks"); m.has(name) {
			sinks = m.tensor(name)
		}
		s.decodeScores = attnDecodeStep(attnOut, q, s.decodeScores, newDecodeKVRows(s.Cache, l, w, hd), decodeAttnStepArgs{
			l: l, lo: lo, nPos: nPos, qpos: qpos,
			nH: nH, hd: hd, grp: grp,
			scale: scale, softcap: attnCap,
			cfg: &cfg, sinks: sinks, obs: m.attnObs,
			nw: currentWorkerCount(),
		}, &s.decodeSplitK)
		s.phaseEnd("full_attn_decode", t)
		if cfg.AttnOutputGate {
			t = s.phaseStart()
			for i := 0; i < qWidth; i++ {
				attnOut[i] *= sigmoidf(gate[i])
			}
			s.phaseEnd("full_attn_gate", t)
		}
		t = s.phaseStart()
		ao := mat.prep(attnOut)
		out := mat.mul(p("self_attn.o_proj.weight"), ao, H, nH*hd)
		m.addBiasIfPresent(out, p("self_attn.o_proj.bias"))
		s.phaseEnd("full_attn_o_proj", t)
		return out
	}
}

func (s *Session) blockStep(l, qpos int, x, cos, sin []float32, mat matKernel) []float32 {
	m, cfg := s.M, s.M.Cfg
	eps := float32(cfg.RMSNormEps)

	mlpBody := func(xn []float32) []float32 {
		t := s.phaseStart()
		out := m.ffnForLayer(l).apply(m, l, mat.prep(xn), mat)
		s.phaseEnd("mlp_decode", t)
		return out
	}
	runBlock := func(attnBody sublayer) []float32 {
		attnNorm := m.attentionNorms(l)
		mlpNorm := attnNorm
		if cfg.BlockTopology == ParallelResidual {
			mlpNorm = m.parallelMLPNorms(l, attnNorm)
		} else {
			mlpNorm = m.mlpNorms(l)
		}
		composeBlockAtLayer(l, cfg.BlockTopology, x, attnNorm, mlpNorm, eps, cfg, attnBody, mlpBody)
		return x
	}
	if cfg.isLinearAttnLayer(l) {
		s.recordQwen35LayerGraph(l, true)
		if _, resident := mat.(sessionQ4KKernel); resident {
			if out, _, accepted, err := s.tryQwen35MetalDecodeBlock(l, x); accepted {
				if err != nil {
					panic(err)
				}
				invokeResidualHook(cfg, l, out)
				if tap := s.tapActive; tap != nil {
					tap.applySteer(l, qpos, out)
					tap.dumpLayer(l, layerKindLabel(cfg, l), out)
				}
				return out
			}
		}
		out := runBlock(func(xn []float32) []float32 {
			return s.linearAttnStep(l, xn, mat)
		})
		if tap := s.tapActive; tap != nil {
			tap.applySteer(l, qpos, out)
			tap.dumpLayer(l, layerKindLabel(cfg, l), out)
		}
		return out
	}

	s.recordQwen35LayerGraph(l, false)

	attnBody := s.attnSublayer(l, qpos, cos, sin, mat)
	out := runBlock(attnBody)
	if tap := s.tapActive; tap != nil {
		tap.applySteer(l, qpos, out)
		tap.dumpLayer(l, layerKindLabel(cfg, l), out)
	}
	return out
}

func (s *Session) ropeRowQK(l int, q, k, cos, sin []float32) {
	s.Cache.Kraw[l] = append(s.Cache.Kraw[l], k...)
	ropeRowQKInto(q, k, cos, sin, s.M.Cfg.HeadDim, s.M.Cfg.NumHeads, s.M.Cfg.NumKVHeads)
}

func ropeRowQKInto(q, k, cos, sin []float32, hd, nH, nKV int) {
	for h := 0; h < nH; h++ {
		applyRopeRow(q[h*hd:(h+1)*hd], cos, sin)
	}
	for h := 0; h < nKV; h++ {
		applyRopeRow(k[h*hd:(h+1)*hd], cos, sin)
	}
}
