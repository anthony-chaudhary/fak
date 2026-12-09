package model

import (
	"context"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func (s *Session) PrefillNoLogits(ids []int) {
	s.requireGLM5NextSessionUnsupported("Session.PrefillNoLogits")
	scope := s.beginBackendExecution()
	complete := false
	defer scope.finishCompleted(&complete)
	s.prefillNoLogitsOwned(ids)
	complete = true
}

func (s *Session) PrefillNoLogitsContext(ctx context.Context, ids []int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.requireGLM5NextSessionUnsupported("Session.PrefillNoLogitsContext")
	scope := s.beginBackendExecution()
	complete := false
	defer scope.finishCompleted(&complete)
	if err := ctx.Err(); err != nil {
		return err
	}
	s.prefillNoLogitsOwnedContext(ctx, ids)
	if err := ctx.Err(); err != nil {
		s.failGemma4CachedContinuation(err)
		return err
	}
	complete = true
	return nil
}

func (s *Session) prefillNoLogitsOwned(ids []int) {
	s.prefillNoLogitsOwnedContext(nil, ids)
}

func (s *Session) prefillNoLogitsOwnedContext(ctx context.Context, ids []int) {
	if len(ids) == 0 {
		return
	}
	if err := s.refuseUnimplementedV4FlashAttention(); err != nil {
		panic(err)
	}
	s.validateDeviceOnlyExecution("prefill-no-logits")
	if s.M.Cfg.IsDeepSeekV41() {
		if ctx != nil && ctx.Err() != nil {
			return
		}
		completed := false
		defer s.v41EPGuard(&completed)
		func() {
			if rel := s.epAnnounce(epOpPrefill, ids); rel != nil {
				defer rel()
			}
			s.prefillV41WithLogits(ids, false)
		}()
		completed = true
		return
	}
	s.cacheGeometryMu.RLock()
	defer s.cacheGeometryMu.RUnlock()
	s.validateDenseGPULayers()
	if ctx != nil && ctx.Err() != nil {
		return
	}
	if _, used, err := s.tryQwen35SequencePrefill(ids, false); used {
		if err != nil {
			s.failBackendForward(-1, "sequence prefill", err)
		}
		s.retireRequestResources()
		return
	}
	if s.M.Cfg.IsErgo() {
		s.requireErgoSession()
		s.tokenLoopHiddenContext(ctx, s.tokenHiddenErgo, ids)
		return
	}
	if s.M.Cfg.usesMLAMoELayout() {
		s.requireGLMDsaSession()
		s.tokenLoopHiddenContext(ctx, s.tokenHiddenGLMDsa, ids)
		return
	}
	if s.M.Cfg.isMiniMaxM4() {
		s.requireMiniMaxM4Session()
		s.tokenLoopHiddenContext(ctx, s.tokenHiddenMiniMaxM4, ids)
		return
	}
	if s.M.Cfg.isMiniMaxSparseAttn() {
		s.requireMiniMaxSession()
		s.tokenLoopHiddenContext(ctx, s.tokenHiddenMiniMax, ids)
		return
	}
	if s.M.Cfg.isGemma4() {
		s.prefillNoLogitsGemma4Context(ctx, ids)
		return
	}
	if s.Backend != nil {
		s.requirePreNorm("HAL prefill")
		s.prefillHALContext(ctx, ids, false)
		return
	}
	if s.Q4 {
		s.tokenLoopHiddenContext(ctx, s.tokenHiddenQ, ids)
		return
	}
	if s.Q4K {
		if !s.prefillNeedsTokenLoop() {
			s.prefillBatchedQ4K(ids)
			return
		}
		if _, used := s.tryPrefillQwen35HybridQ4K(ids, false); used {
			return
		}
		s.observeQ4KPrefillGEMM(Q4KPrefillGEMMTokenLoop)
		s.tokenLoopHiddenContext(ctx, s.tokenHiddenQ, ids)
		return
	}
	if s.GPTQ {
		s.tokenLoopHiddenContext(ctx, s.tokenHiddenGPTQ, ids)
		return
	}
	if s.PrecisionPolicy != nil {
		s.prefillOwnedContext(ctx, ids)
		return
	}
	if s.Metal {
		if metalQwen35HybridPrefillOK(s.M.Cfg, len(ids)) && s.Cache.Len() == 0 {
			s.prefillBatchedMetalQwen35Hybrid(ids)
			return
		}
		if s.q8Qwen35HybridPrefillSessionOK(len(ids)) {
			s.prefillQwen35HybridQNoLogits(ids)
			return
		}
		if s.prefillNeedsTokenLoop() {
			s.tokenLoopHiddenContext(ctx, s.tokenHiddenQ, ids)
			return
		}
		s.requirePreNorm("Metal prefill")
		s.prefillBatchedMetal(ids)
		return
	}
	if s.Quant {
		if s.q8Qwen35HybridPrefillSessionOK(len(ids)) {
			s.prefillQwen35HybridQNoLogits(ids)
			return
		}
		if s.prefillNeedsTokenLoop() {
			s.tokenLoopHiddenContext(ctx, s.tokenHiddenQ, ids)
			return
		}
		s.prefillBatchedQ(ids)
		return
	}
	if s.prefillNeedsTokenLoop() {
		s.tokenLoopHiddenContext(ctx, s.tokenHidden, ids)
		return
	}
	s.prefillBatched(ids)
}

func q8PrefillNeedsTokenLoop(cfg Config) bool {
	return cfg.IsMoE() || cfg.DenseMLP || cfg.Alibi || cfg.IsQwen35Hybrid() || cfg.AttnOutputGate || cfg.BlockTopology != PreNorm || cfg.hasLayerSpecificRopeTheta()
}

func prefillNeedsTokenLoop(m *Model) bool {
	return q8PrefillNeedsTokenLoop(m.Cfg) && !prefillBatchedMoEOK(m)
}

func (s *Session) prefillNeedsTokenLoop() bool {
	cfg := s.M.Cfg
	if !q8PrefillNeedsTokenLoop(cfg) {
		return false
	}
	if s.activeTap() != nil || s.captureTargetHidden || (cfg.EnableResidualHook && cfg.residualHook != nil) {
		return true
	}
	return !prefillBatchedMoEOK(s.M)
}

func prefillBatchedMoEOK(m *Model) bool {
	cfg := m.Cfg
	if !cfg.IsMoE() || cfg.DenseMLP || cfg.Alibi || cfg.IsQwen35Hybrid() || cfg.AttnOutputGate ||
		cfg.BlockTopology != PreNorm || cfg.hasLayerSpecificRopeTheta() {
		return false
	}
	if cfg.usesMLAMoELayout() || cfg.isMiniMaxSparseAttn() || cfg.isGemma4() || cfg.isGPTOSS() ||
		cfg.IsDeepSeekV4() || cfg.IsDeepSeekV41() {
		return false
	}
	for l := 0; l < cfg.NumLayers; l++ {
		if cfg.isLinearAttnLayer(l) || m.has(layerName(l, "self_attn.sinks")) {
			return false
		}
	}
	return true
}

func (s *Session) tokenLoopHidden(step func(id, pos int) []float32, ids []int) []float32 {
	return s.tokenLoopHiddenContext(nil, step, ids)
}

func (s *Session) tokenLoopHiddenContext(ctx context.Context, step func(id, pos int) []float32, ids []int) []float32 {
	var last []float32
	for _, id := range ids {
		if ctx != nil && ctx.Err() != nil {
			return last
		}
		last = step(id, s.Cache.Len())
	}
	return last
}

func (s *Session) prefillTokenLoop(ids []int) []float32 {
	return s.head(s.tokenLoopHidden(s.tokenHidden, ids))
}

func (s *Session) Step(id int) []float32 {
	s.requireGLM5NextSessionUnsupported("Session.Step")
	scope := s.beginBackendExecution()
	complete := false
	defer scope.finishCompleted(&complete)
	logits := s.stepOwned(id)
	complete = true
	return logits
}

func (s *Session) StepGreedy(id int) (next int, logits []float32) {
	s.requireGLM5NextSessionUnsupported("Session.StepGreedy")
	scope := s.beginBackendExecution()
	complete := false
	defer scope.finishCompleted(&complete)
	logits, next = s.stepOwnedMode(id, true)
	if logits != nil && s.Backend != nil && s.Backend.Caps().DeviceMemory {
		compute.CountHostFallback(hostFallbackGreedyArgmax)
	}
	complete = true
	return next, logits
}

func (s *Session) stepOwned(id int) []float32 {
	logits, _ := s.stepOwnedMode(id, false)
	return logits
}

func (s *Session) stepOwnedMode(id int, greedy bool) ([]float32, int) {
	return s.stepOwnedOutput(id, greedy, nil)
}

func (s *Session) stepOwnedOutput(id int, greedy bool, output func(int, int) ([]float32, int)) ([]float32, int) {
	s.releaseGreedyLogits()
	if err := s.refuseUnimplementedV4FlashAttention(); err != nil {
		panic(err)
	}
	defer s.BeginGPUKeepAlive()()
	s.validateDeviceOnlyExecution("decode")
	if s.M.Cfg.IsDeepSeekV41() {
		completed := false
		defer s.v41EPGuard(&completed)
		logits := func() []float32 {
			if rel := s.epAnnounce(epOpStep, []int{id}); rel != nil {
				defer rel()
			}
			return s.stepV41(id)
		}()
		if logits != nil && s.Backend != nil && s.Backend.Caps().DeviceMemory {
			compute.CountHostFallback(hostFallbackV41HeadReadback)
		}
		completed = true
		return logits, 0
	}
	s.cacheGeometryMu.RLock()
	defer s.cacheGeometryMu.RUnlock()
	s.validateDenseGPULayers()
	if rel := s.epAnnounce(epOpStep, []int{id}); rel != nil {
		defer rel()
	}
	if s.M.Cfg.IsErgo() {
		s.requireErgoSession()
		return s.ergoHead(s.tokenHiddenErgo(id, s.Cache.Len())), 0
	}
	if s.M.Cfg.usesMLAMoELayout() {
		s.requireGLMDsaSession()
		return s.glmDsaHead(s.tokenHiddenGLMDsa(id, s.Cache.Len())), 0
	}
	if s.M.Cfg.isMiniMaxM4() {
		s.requireMiniMaxM4Session()
		return s.head(s.tokenHiddenMiniMaxM4(id, s.Cache.Len())), 0
	}
	if s.M.Cfg.isMiniMaxSparseAttn() {
		s.requireMiniMaxSession()
		return s.head(s.tokenHiddenMiniMax(id, s.Cache.Len())), 0
	}
	if s.M.Cfg.isGemma4() {
		return s.stepGemma4(id), 0
	}
	if s.Backend != nil {
		s.ensureOpenBackendSession()
		if output != nil {
			return output(id, s.halKV.Len())
		}
		if greedy && s.activeTap() == nil {
			return s.tokenGreedy(id, s.halKV.Len())
		}
		return s.token(id, s.halKV.Len()), 0
	}
	if s.PrecisionPolicy != nil {
		return s.stepDynamic(id), 0
	}
	return s.token(id, s.Cache.Len()), 0
}

func (s *Session) Generate(prompt []int, n int) []int {
	if len(prompt) == 0 {
		return nil
	}
	defer s.BeginGPUKeepAlive()()
	logits := s.Prefill(prompt)
	out := make([]int, 0, n)
	for i := 0; i < n; i++ {
		next := argmaxF32(logits)
		out = append(out, next)
		if s.M.Cfg.IsEOS(next) {
			break
		}
		logits = s.Step(next)
	}
	return out
}

func (s *Session) RollbackSpeculative(nTokens int) {
	if s == nil || s.Cache == nil || nTokens <= 0 {
		return
	}
	currLen := s.Cache.Len()
	if currLen == 0 {
		return
	}
	targetLen := currLen - nTokens
	if targetLen < 0 {
		targetLen = 0
	}
	s.Cache.Truncate(targetLen)
}

func (s *Session) LastLogits() []float32 {
	if s == nil {
		return nil
	}
	return s.lastLogits
}

func (s *Session) SetLastLogits(l []float32) {
	if s != nil {
		s.lastLogits = l
	}
}

func argmaxF32(v []float32) int {
	bi, bv := 0, v[0]
	for i, x := range v {
		if x > bv {
			bv, bi = x, i
		}
	}
	return bi
}
