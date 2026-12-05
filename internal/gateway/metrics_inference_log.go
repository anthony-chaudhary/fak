package gateway

import (
	"context"
	"encoding/json"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/vcacheobserve"
)

type promptPreparationKey struct{}

func bindPromptPreparation(ctx context.Context, elapsed time.Duration) context.Context {
	if o := perfSourceFrom(ctx).observation; o != nil {
		ns := elapsed.Nanoseconds()
		o.mu.Lock()
		o.promptPreparationNS = &ns
		o.mu.Unlock()
	}
	return context.WithValue(ctx, promptPreparationKey{}, elapsed)
}

func observedPromptPreparation(ctx context.Context, outputTokens int) *vcacheobserve.PromptPreparation {
	elapsed, ok := ctx.Value(promptPreparationKey{}).(time.Duration)
	if !ok || elapsed < 0 || outputTokens < 0 {
		return nil
	}
	return &vcacheobserve.PromptPreparation{WallNS: int64(elapsed), OutputTokens: outputTokens}
}

func (s *Server) logInferenceTurn(traceID, wire string, stream bool, usage agent.Usage, finishReason string, dur time.Duration, compacted bool) {
	s.logInferenceTurnWithContextEvent(traceID, wire, stream, usage, finishReason, dur, compacted, compacted || s.consumeDecodedCtxViewEvent(traceID))
}

func (s *Server) logInferenceTurnAs(traceID, wire string, stream bool, usage agent.Usage, finishReason string, dur time.Duration, compacted, contextEvent bool, principal string, requestContext ...context.Context) {
	if s == nil {
		return
	}
	s.logInferenceTurnForModelAs(traceID, wire, s.model, stream, usage, finishReason, dur, compacted, contextEvent, principal, requestContext...)
}

func (s *Server) logInferenceTurnWithContextEvent(traceID, wire string, stream bool, usage agent.Usage, finishReason string, dur time.Duration, compacted, contextEvent bool) {
	if s == nil {
		return
	}
	s.logInferenceTurnForModel(traceID, wire, s.model, stream, usage, finishReason, dur, compacted, contextEvent)
}

func (s *Server) logInferenceTurnForModel(traceID, wire, model string, stream bool, usage agent.Usage, finishReason string, dur time.Duration, compacted, contextEvent bool) {
	s.logInferenceTurnForModelAs(traceID, wire, model, stream, usage, finishReason, dur, compacted, contextEvent, "")
}

func (s *Server) logInferenceTurnForModelAs(traceID, wire, model string, stream bool, usage agent.Usage, finishReason string, dur time.Duration, compacted, contextEvent bool, principal string, requestContext ...context.Context) {
	if s == nil {
		return
	}
	s.metrics.recordCacheCreationTierSplit(usage.CacheCreationInputTokens, s.ttl1hActiveFor(traceID), s.ttl1hMessagePrefixFor(traceID))
	cacheRead := usage.CachedPromptTokens()
	uncachedPrompt := usage.UncachedPromptTokens()
	nowMillis := time.Now().UnixMilli()
	var preparation *vcacheobserve.PromptPreparation
	if len(requestContext) == 1 {
		preparation = observedPromptPreparation(requestContext[0], usage.CompletionTokens)
	}
	s.metrics.observeVCacheTurnWithPreparation(traceID, nowMillis, uncachedPrompt, cacheRead, usage.CacheCreationInputTokens, preparation)
	usageRec, usageRecOK := s.metrics.recordUsageTurn(traceID, wire, stream, usage, nowMillis)
	s.appendUsageLedgerRow(traceID, wire, model, usage, nowMillis, finishReason, principal)
	s.observeCtxValue(traceID, uncachedPrompt, cacheRead, usage.CacheCreationInputTokens,
		usage.CompletionTokens, contextEvent)
	if s.debugStatsf != nil {
		s.renderTurnDebugStats(traceID, wire, stream, finishReason,
			uncachedPrompt, usage.CompletionTokens, cacheRead, usage.CacheCreationInputTokens, compacted)
	}
	if s.logf == nil {
		return
	}
	ev := map[string]any{
		"event":                       "gateway_inference_turn",
		"wire":                        wire,
		"stream":                      stream,
		"model":                       model,
		"finish_reason":               finishReason,
		"duration_ms":                 float64(dur.Microseconds()) / 1000.0,
		"prompt_tokens":               usage.PromptTokens,
		"completion_tokens":           usage.CompletionTokens,
		"cached_prompt_tokens":        usage.CachedPromptTokens(),
		"cache_read_input_tokens":     usage.CacheReadInputTokens,
		"cache_creation_input_tokens": usage.CacheCreationInputTokens,
		"cache_creation_span":         cacheCreationSpanLabel(usage.CacheCreationInputTokens, s.ttl1hActiveFor(traceID), s.ttl1hMessagePrefixFor(traceID)),
		"total_tokens":                usage.TotalTokens,
		"compaction_fired":            compacted,
		"context_event":               contextEvent,
	}
	if trace := strings.TrimSpace(traceID); trace != "" {
		ev["trace_id"] = trace
		if owner, ok := s.traceOwnerOf(trace); ok && owner != "" {
			ev["principal"] = owner
		}
	}
	b, err := json.Marshal(ev)
	if err != nil {
		return
	}
	s.logf("%s", b)
	if usageRecOK {
		s.emitUsageRecordEvent(traceID, usageRec)
	}
}
