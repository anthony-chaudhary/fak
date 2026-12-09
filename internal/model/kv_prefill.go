package model

import "context"

func (s *Session) Prefill(ids []int) []float32 {
	s.requireGLM5NextSessionUnsupported("Session.Prefill")
	scope := s.beginBackendExecution()
	complete := false
	defer scope.finishCompleted(&complete)
	logits := s.prefillOwned(ids)
	complete = true
	return logits
}

func (s *Session) PrefillContext(ctx context.Context, ids []int) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.requireGLM5NextSessionUnsupported("Session.PrefillContext")
	scope := s.beginBackendExecution()
	complete := false
	defer scope.finishCompleted(&complete)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	logits := s.prefillOwnedContext(ctx, ids)
	if err := ctx.Err(); err != nil {
		s.failGemma4CachedContinuation(err)
		return nil, err
	}
	complete = true
	return logits, nil
}

func (s *Session) prefillOwned(ids []int) []float32 {
	return s.prefillOwnedContext(nil, ids)
}

func (s *Session) prefillOwnedContext(ctx context.Context, ids []int) []float32 {
	if len(ids) == 0 {
		return nil
	}
	if err := s.refuseUnimplementedV4FlashAttention(); err != nil {
		panic(err)
	}
	s.validateDeviceOnlyExecution("prefill")
	if s.M.Cfg.IsDeepSeekV41() {
		completed := false
		defer s.v41EPGuard(&completed)
		logits := func() []float32 {
			if rel := s.epAnnounce(epOpPrefill, ids); rel != nil {
				defer rel()
			}
			return s.prefillV41(ids)
		}()
		completed = true
		return logits
	}
	s.cacheGeometryMu.RLock()
	defer s.cacheGeometryMu.RUnlock()
	s.validateDenseGPULayers()
	if result, used, err := s.tryQwen35SequencePrefill(ids, true); used {
		if err != nil {
			s.failBackendForward(-1, "sequence prefill", err)
		}
		logits := s.Backend.Read(result.Logits)
		s.retireRequestResources()
		return logits
	}
	if rel := s.epAnnounce(epOpPrefill, ids); rel != nil {
		defer rel()
	}
	if s.M.Cfg.IsErgo() {
		s.requireErgoSession()
		if out, ok := s.tryPrefillErgoWave(ids); ok {
			return out
		}
		return s.ergoHead(s.tokenLoopHidden(s.tokenHiddenErgo, ids))
	}
	if s.M.Cfg.usesMLAMoELayout() {
		s.requireGLMDsaSession()
		return s.glmDsaHead(s.tokenLoopHidden(s.tokenHiddenGLMDsa, ids))
	}
	if s.M.Cfg.isMiniMaxM4() {
		s.requireMiniMaxM4Session()
		return s.head(s.tokenLoopHidden(s.tokenHiddenMiniMaxM4, ids))
	}
	if s.M.Cfg.isMiniMaxSparseAttn() {
		s.requireMiniMaxSession()
		return s.head(s.tokenLoopHidden(s.tokenHiddenMiniMax, ids))
	}
	if s.M.Cfg.isGemma4() {
		return s.prefillGemma4Context(ctx, ids)
	}
	if s.Backend != nil {
		s.requirePreNorm("HAL prefill")
		return s.prefillHALContext(ctx, ids, true)
	}
	if s.Q4 {
		return s.headQ4(s.tokenLoopHidden(s.tokenHiddenQ, ids))
	}
	if s.Q4K {
		if !s.prefillNeedsTokenLoop() {
			return s.headResident(s.prefillBatchedQ4K(ids))
		}
		if logits, used := s.tryPrefillQwen35HybridQ4K(ids, true); used {
			return logits
		}
		s.observeQ4KPrefillGEMM(Q4KPrefillGEMMTokenLoop)
		return s.headResident(s.tokenLoopHidden(s.tokenHiddenQ, ids))
	}
	if s.GPTQ {
		return s.headResident(s.tokenLoopHidden(s.tokenHiddenGPTQ, ids))
	}
	if s.Metal {
		if metalQwen35HybridPrefillOK(s.M.Cfg, len(ids)) && s.Cache.Len() == 0 {
			return s.headQ(s.prefillBatchedMetalQwen35Hybrid(ids))
		}
		if s.q8Qwen35HybridPrefillSessionOK(len(ids)) {
			return s.prefillQwen35HybridQ(ids)
		}
		if s.prefillNeedsTokenLoop() {
			return s.headQ(s.tokenLoopHidden(s.tokenHiddenQ, ids))
		}
		s.requirePreNorm("Metal prefill")
		// Prefill projections on the GPU; the head stays the cheap CPU single-token GEMV.
		return s.headQ(s.prefillBatchedMetal(ids))
	}
	if s.PrecisionPolicy != nil {
		return s.prefillDynamic(ids)
	}
	if s.Quant {
		if s.q8Qwen35HybridPrefillSessionOK(len(ids)) {
			return s.prefillQwen35HybridQ(ids)
		}
		if s.prefillNeedsTokenLoop() {
			return s.headQ(s.tokenLoopHidden(s.tokenHiddenQ, ids))
		}
		return s.headQ(s.prefillBatchedQ(ids))
	}
	if s.prefillNeedsTokenLoop() {
		return s.prefillTokenLoop(ids)
	}
	return s.head(s.prefillBatched(ids))
}
