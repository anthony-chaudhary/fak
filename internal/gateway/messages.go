package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/sessionctl"
	"github.com/anthony-chaudhary/fak/pkg/anthropicbridge"
)

type anthropicMessageResponse struct {
	ID           string                    `json:"id"`
	Type         string                    `json:"type"` // always "message"
	Role         string                    `json:"role"` // always "assistant"
	Model        string                    `json:"model"`
	Content      []agent.AnthropicBlockOut `json:"content"`
	StopReason   string                    `json:"stop_reason"`
	StopSequence *string                   `json:"stop_sequence"`
	Usage        anthropicUsage            `json:"usage"`
	Fak          *FakExt                   `json:"fak,omitempty"`
}

type anthropicUsage = anthropicbridge.MessagesUsage

type anthropicTurn struct {
	ID               string
	Model            string
	Blocks           []agent.AnthropicBlockOut
	Stop             string
	Usage            anthropicUsage
	Adjs             []ToolAdjudication
	ResultAdmissions []ResultAdmission
	Compaction       *CompactionContract
}

func (t *anthropicTurn) fakExt() *FakExt {
	ext := fakExtFrom(t.Adjs, t.ResultAdmissions)
	if t.Compaction == nil {
		return ext
	}
	if ext == nil {
		ext = &FakExt{}
	}
	ext.Compaction = t.Compaction
	return ext
}

var anthropicStreamPingInterval = 15 * time.Second

func anthropicInboundKey(r *http.Request) string {
	if tok, ok := gatewayCredential(r); ok {
		return tok
	}
	return ""
}

func (s *Server) anthropicUpstreamCredential(r *http.Request) string {
	if s.pinUpstreamCredential {
		return ""
	}
	return anthropicInboundKey(r)
}

func (s *Server) handleAnthropicMessages(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	if s.checkWarmupPending(w) {
		return
	}
	if dl := s.ScalarConfig().CompletionDeadlineMs; dl > 0 {
		ctx, cancel := context.WithTimeout(r.Context(), time.Duration(dl)*time.Millisecond)
		defer cancel()
		r = r.WithContext(ctx)
	}
	releaseEPFanout, waitEPFanout, ok := s.prepareChatEPFanout(w, r, epRouteMessages)
	if !ok {
		return
	}
	defer waitEPFanout()
	req, ok := s.readAnthropicMessagesRequest(w, r)
	if !ok {
		return
	}
	if rejectStopLimits(w, req.StopSequences) {
		return
	}
	if !s.normalizeAnthropicRequestModel(w, req) {
		return
	}
	s.bindUnkeyedWireConversation(w, r, "anthropic", req.Model, req.Raw)
	r, ok = s.prepareChatRoute(w, r, req.Model)
	if !ok {
		return
	}
	if s.refuseNativeModelMismatch(w, r, req.Model, "") {
		return
	}
	// Request-invariant system+tools head so parent and subagent requests share a prefix-KV hit.
	s.normalizeAnthropicHarnessPrefix(r, req)
	ctx := r.Context()
	reqTrace := s.traceFor(r.Header.Get("X-Trace-Id"))
	appendSessionLedger(reqTrace, "user_message", turnLedgerSummary(req))
	s.bindTraceOwner(reqTrace, principalFor(r, ""))
	s.bindTracePrincipal(reqTrace, classifyPrincipal(r.Header.Get(inboundPrincipalHeader)))
	if s.native && req.Stream {
		s.serveNativeMessagesStream(w, r, req, reqTrace)
		return
	}
	if s.native {
		s.serveNativeMessages(w, r, req, reqTrace)
		return
	}
	if !releaseEPFanout(r) {
		return
	}
	outcomeOwner := principalFromContext(r.Context())
	ctx, reqTrace, messages, sessionTurn, admitted := s.admitServedRequest(w, r, req.Messages)
	defer sessionTurn.complete()
	if !admitted {
		return
	}
	finishOutcome := s.beginRequestOutcome(ctx, outcomeOwner, reqTrace, w.Header())
	defer finishOutcome(nil, nil)
	ctx = withRequestOutcomeFinisher(ctx, finishOutcome)
	r = r.WithContext(ctx)
	req.Messages = messages
	applySessionPaceToAnthropicRequest(req, sessionTurn)
	s.injectGuardRecoveryPrompt(req, reqTrace)
	preparationStart := time.Now()
	prep := s.prepareServedAnthropicRequest(ctx, r, req, reqTrace, sessionTurn)
	ctx = bindPromptPreparation(ctx, time.Since(preparationStart))
	r = r.WithContext(ctx)
	compacted := prep.compacted
	contextEvent := prep.contextEvent
	hcoh := prep.hcoh
	upstreamKey := prep.upstreamKey
	upstreamBeta := prep.upstreamBeta

	if steer := repetitionLoopSteer(req.Messages, "", s.modelOr(req.Model)); steer != nil {
		s.writeAnthropicTurn(w, req.Stream, steer)
		return
	}

	if req.Stream {
		if chatRouteFromContext(r.Context()) == nil && s.anthropicPassthroughFor(req.Model) && s.streamAnthropicPassthroughLive(w, r, req, reqTrace, sessionTurn, upstreamKey, upstreamBeta, compacted, contextEvent, hcoh) {
			return
		}
		if s.streamAnthropicPlannerLive(w, r, req, reqTrace, sessionTurn) {
			return
		}
		s.streamAnthropicPending(w, r, req, reqTrace, sessionTurn, upstreamKey, upstreamBeta, compacted, contextEvent, hcoh)
		return
	}

	began := time.Now()
	turn, err := s.completeAnthropicTurn(ctx, req, reqTrace, sessionTurn, "", "", upstreamKey, upstreamBeta)
	if err != nil {
		s.renderTurnDebugError(reqTrace, "anthropic_messages", err, time.Since(began))
		status, code, _ := upstreamErrorStatus(err)
		s.logf("gateway: messages turn error (%s, HTTP %d): %v", code, status, err)
		s.writeUpstreamErr(w, err)
		return
	}

	if compacted {
		s.metrics.recordCompactionCacheRead(turn.Usage.CacheReadInputTokens)
		s.observeResetHealth(reqTrace, turn.Usage.InputTokens, turn.Usage.CacheReadInputTokens, turn.Usage.CacheCreationInputTokens)
	}
	s.observeHarnessCoherenceAndArm(reqTrace, time.Now(), hcoh.inboundPrefixDigest, compacted, hcoh.fakBail,
		false /*fakWorldBreak*/, false /*sealed*/, int64(turn.Usage.CacheReadInputTokens), int64(turn.Usage.CacheCreationInputTokens), int64(turn.Usage.InputTokens))
	s.logInferenceTurnAs(reqTrace, "anthropic_messages", false, agent.Usage{
		PromptTokens:             turn.Usage.InputTokens,
		CompletionTokens:         turn.Usage.OutputTokens,
		CacheReadInputTokens:     turn.Usage.CacheReadInputTokens,
		CacheCreationInputTokens: turn.Usage.CacheCreationInputTokens,
	}, turn.Stop, time.Since(began), compacted, contextEvent, principalFromContext(r.Context()), r.Context())

	s.observeLiveIntegrityMessages(w, reqTrace, turn.Stop, turn.Blocks)
	writeJSON(w, http.StatusOK, anthropicMessageResponse{
		ID: turn.ID, Type: "message", Role: "assistant", Model: turn.Model,
		Content: turn.Blocks, StopReason: turn.Stop, StopSequence: nil, Usage: turn.Usage,
		Fak: turn.fakExt(),
	})
}

func (s *Server) modelOr(reqModel string) string {
	if reqModel != "" {
		return reqModel
	}
	return s.model
}

func (s *Server) takeGuardRecoveryPrompt() string {
	if s == nil {
		return ""
	}
	s.guardRecoveryMu.Lock()
	defer s.guardRecoveryMu.Unlock()
	out := strings.TrimSpace(s.guardRecoveryPrompt)
	s.guardRecoveryPrompt = ""
	return out
}

func (s *Server) injectGuardRecoveryPrompt(req *agent.AnthropicMessagesRequest, trace string) bool {
	if req == nil {
		return false
	}
	prompt := s.takeGuardRecoveryPrompt()
	if prompt == "" {
		return false
	}
	if !mergeGuardRecoveryPrompt(req, prompt) {
		req.Messages = append(req.Messages, agent.Message{Role: agent.RoleUser, Content: prompt})
	}
	if len(req.Raw) != 0 {
		if raw, ok := injectAnthropicUserTextRaw(req.Raw, prompt); ok {
			req.Raw = raw
		}
	}
	sessionctl.RecordGuardRecoveryNext(trace, prompt)
	return true
}

func mergeGuardRecoveryPrompt(req *agent.AnthropicMessagesRequest, text string) bool {
	if req == nil {
		return false
	}
	text = strings.TrimSpace(text)
	if text == "" {
		return false
	}
	for i := len(req.Messages) - 1; i >= 0; i-- {
		msg := &req.Messages[i]
		if msg.Role != agent.RoleUser || strings.TrimSpace(msg.Content) == "" {
			continue
		}
		msg.Content = msg.Content + "\n\n" + text
		return true
	}
	return false
}

func (s *Server) maybeCompactAnthropicRaw(req *agent.AnthropicMessagesRequest) (fired bool) {
	fired, _ = s.compactAnthropicRawWithReason(req, 0, "")
	return fired
}

func (s *Server) headSessionPrior(turnsLeft int, trace string) (totalTurns, currentTurn int) {
	if turnsLeft > 0 {
		return 1 + turnsLeft, 1
	}
	if s.assumeSessionTurns <= 0 {
		return 0, 0
	}
	served := int(s.metrics.servedTurnCount(trace))
	heldPeak := s.metrics.heldResidentPeakTokens(trace)
	return volumeAwareHorizon(s.assumeSessionTurns, served, heldPeak), served + 1
}

func volumeAwareHorizon(base, served int, heldPeak int64) int {
	if heldPeak < headHorizonHeavyResidentFloor {
		return base
	}
	if floor := served + headHorizonHeavyHeadroom; floor > base {
		return floor
	}
	return base
}

func earlyFiringBudget(configured, step int) int {
	if configured <= 0 || step <= 0 || step >= earlyFireRampTurns {
		return configured
	}
	frac := earlyFireBudgetFloorFrac + (1-earlyFireBudgetFloorFrac)*float64(step)/float64(earlyFireRampTurns)
	eff := int(float64(configured) * frac)
	if eff < 1 {
		eff = 1
	}
	if eff > configured {
		eff = configured
	}
	return eff
}

func (s *Server) compactAnthropicRawWithReason(req *agent.AnthropicMessagesRequest, turnsLeft int, trace string) (fired bool, reason string) {
	_ = s.headSessionPrior // silence unused in the (impossible) build shape where the head path is compiled out
	if req == nil || len(req.Raw) == 0 || !s.anthropicPassthroughFor(req.Model) {
		return false, ""
	}
	scalarCfg := s.ScalarConfig()
	compactBudget := scalarCfg.CompactHistoryBudget
	if compactBudget <= 0 {
		s.metrics.observeCompaction(agent.CompactOutcome{}, true) // configured OFF
		return false, ""
	}
	placed, placement := agent.PlaceAnthropicCacheBreakpointWithOutcome(req.Raw)
	req.Raw = placed
	s.metrics.observePlacement(placement)
	if placement.Reason == agent.BreakpointReasonNone {
		s.recordPlacement(trace)
	}
	opts := agent.CompactOptions{
		Budget:          compactBudget,
		Anchor:          agent.CompactAnchorFirstBP,
		PositiveResidue: s.positiveResidualSubstitution,
	}
	if scalarCfg.CompactAnchorHead != 0 {
		opts.Anchor = agent.CompactAnchorHead
		opts.TotalTurns, opts.CurrentTurn = s.headSessionPrior(turnsLeft, trace)
		if turnsLeft <= 0 && opts.TotalTurns > 0 {
			step := int(s.metrics.servedTurnCount(trace)) + 1
			opts.Budget = earlyFiringBudget(compactBudget, step)
		}
		opts.ColdCache = s.metrics.coldMessageSpanCache(trace, time.Now(), s.cacheTTL1H.Load())
		opts.ResidentTokens = int(s.metrics.heldResidentPeakTokens(trace))
		opts.SolvencyFloorTokens = s.compactSolvencyFloorTokens
	}
	before := req.Raw
	out, outcome := s.compactWithSurvivalClasses(before, opts, trace)
	req.Raw = out
	if outcome.Reason == agent.CompactReasonNone {
		s.recordAnthropicRewriteProof(FeatureCompactHistory, before, out, opts.Anchor, len(before)-len(out))
	}
	s.metrics.observeCompaction(outcome, false)
	if outcome.Reason == agent.CompactReasonNone && outcome.RestoreID != "" {
		s.stashRestore(trace, outcome.RestoreID, outcome.RestoreExcerpt, outcome.RestoreBytes)
	}
	if outcome.Reason == agent.CompactReasonNone && outcome.ResidueRestoreID != "" {
		s.stashRestore(trace, outcome.ResidueRestoreID, outcome.PositiveResidue, outcome.ResidueRestoreBytes)
	}
	return outcome.Reason == agent.CompactReasonNone, outcome.Reason
}

func (s *Server) maybeAnchorAnthropicRaw(req *agent.AnthropicMessagesRequest, trace string) (fired bool) {
	if req == nil || len(req.Raw) == 0 || !s.anthropicPassthroughFor(req.Model) {
		return false
	}
	if !s.vcacheAnchor {
		return false // configured OFF (--vcache-anchor=false)
	}
	if !s.vcacheCalibration.admitsAnchor(req.Model, agent.EstimateAnthropicTokens(req)) {
		return false
	}
	placed, placement := agent.PlaceAnthropicCacheBreakpointWithOutcome(req.Raw)
	req.Raw = placed
	s.metrics.observePlacement(placement)
	if placement.Reason != agent.BreakpointReasonNone {
		return false // refused (already_set / volatile_head / no_stable_head / …): identity, witnessed
	}
	// fak placed a breakpoint the caller did NOT send — this turn's provider cache_read is
	// fak-unlocked. Credit it so the per-turn debug render attributes it as fak-authored (keyed by
	// the same trace; the empty-trace path is a safe no-op).
	s.recordPlacement(trace)
	return true
}

func (s *Server) maybeUpgradeAnthropicCacheTTL1H(req *agent.AnthropicMessagesRequest) bool {
	upgraded, _ := s.maybeUpgradeAnthropicCacheTTL1HScoped(req)
	return upgraded
}

func (s *Server) maybeUpgradeAnthropicCacheTTL1HScoped(req *agent.AnthropicMessagesRequest) (bool, bool) {
	if req == nil || len(req.Raw) == 0 || !s.anthropicPassthroughFor(req.Model) || !s.cacheTTL1H.Load() || !s.vcacheCalibration.wantsExplicitOneHourTTL(req.Model) {
		return false, false
	}
	upgrade := agent.UpgradeAnthropicStableCacheTTL1hWithMessagePrefixes
	if envEnabled("FAK_ABLATE_TTL_1H_HEAD_ONLY") {
		upgrade = agent.UpgradeAnthropicStableCacheTTL1hHeadOnly
	}
	out, outcome := upgrade(req.Raw)
	if outcome.Reason == agent.TTLUpgradeReasonNoStableBreakpoint {
		placed, placement := agent.PlaceAnthropicCacheBreakpointWithOutcome(req.Raw)
		s.metrics.observePlacement(placement)
		if placement.Reason == agent.BreakpointReasonNone {
			if upgraded, upgradeOutcome := upgrade(placed); upgradeOutcome.Reason == agent.TTLUpgradeReasonNone {
				req.Raw = upgraded
				s.metrics.observeCacheTTLUpgrade(cacheTTLUpgradePlacedAndUpgraded)
				return true, upgradeOutcome.UpgradedMessageBreakpoints > 0
			}
		}
	}
	s.metrics.observeCacheTTLUpgrade(outcome.Reason)
	if outcome.Reason != agent.TTLUpgradeReasonNone {
		return false, false
	}
	req.Raw = out
	return true, outcome.UpgradedMessageBreakpoints > 0
}

func (s *Server) maybeElideAnthropicRaw(req *agent.AnthropicMessagesRequest, trace ...string) (fired bool) {
	if req == nil || len(req.Raw) == 0 || !s.anthropicPassthroughFor(req.Model) {
		return false
	}
	if s.elideResultBytes <= 0 {
		return false // configured OFF
	}
	before := req.Raw
	restoreTrace := ""
	if len(trace) > 0 {
		restoreTrace = trace[0]
	} else {
		restoreTrace = s.traceFor("")
	}
	out, outcome := agent.ElideAnthropicResultsWithOutcome(before, s.elideResultBytes, restoreTrace)
	req.Raw = out
	for _, r := range outcome.Restores {
		s.stashRestore(restoreTrace, r.ID, r.Excerpt, r.Bytes)
	}
	if outcome.Reason == agent.ElideReasonNone {
		s.recordAnthropicRewriteProof(FeatureElideResults, before, out, agent.CompactAnchorFirstBP, outcome.ShedBytes)
	}
	s.metrics.observeUncachedTrim(outcome)
	return outcome.Reason == agent.ElideReasonNone
}

func (s *Server) maybeElideStaleReads(req *agent.AnthropicMessagesRequest, trace string) (fired bool) {
	if req == nil || len(req.Raw) == 0 || !s.anthropicPassthroughFor(req.Model) {
		return false
	}
	if !s.elideStaleReads {
		return false // configured OFF
	}
	out, outcome := agent.ElideStaleReadsWithOutcome(req.Raw)
	req.Raw = out
	s.metrics.observeStaleElide(outcome.Reason, outcome.Elided, outcome.ShedBytes, outcome.ShedTokens)
	for _, r := range outcome.Restores {
		s.stashRestore(trace, r.ID, r.Excerpt, r.Bytes)
	}
	return outcome.Reason == agent.StaleReasonNone
}

func (s *Server) sanitizeAnthropicToolReferences(req *agent.AnthropicMessagesRequest) (fired bool) {
	if req == nil || len(req.Raw) == 0 {
		return false
	}
	out, outcome := agent.SanitizeAnthropicToolReferences(req.Raw)
	req.Raw = out
	s.metrics.observeToolRefSanitize(outcome)
	repaired, repairOutcome := agent.RepairEmptyToolResultContent(req.Raw)
	req.Raw = repaired
	s.metrics.observeEmptyContentRepair(repairOutcome)
	return outcome.Reason == agent.ToolRefReasonNone || repairOutcome.Reason == agent.EmptyContentReasonNone
}

func (s *Server) maybePlanAnthropicRaw(ctx context.Context, trace string, req *agent.AnthropicMessagesRequest) (bool, agent.CompactOutcome) {
	if req == nil || len(req.Raw) == 0 || !s.anthropicPassthroughFor(req.Model) {
		return false, agent.CompactOutcome{}
	}
	if s.ctxView == nil || !s.ctxView.Enabled {
		return false, agent.CompactOutcome{}
	}
	planned := s.maybePlanMessages(ctx, trace, req.Messages)
	if len(planned) >= len(req.Messages) {
		return false, agent.CompactOutcome{} // the planner did not elide anything — nothing to materialize
	}
	out, outcome := agent.CompactAnthropicHistoryToView(req.Raw, planned)
	if outcome.Reason != agent.CompactReasonNone {
		return false, outcome // bailed — identity (fail-safe)
	}
	req.Raw = out
	s.metrics.observeCtxViewRewrite(outcome)
	return true, outcome
}

func (s *Server) writeAnthropicTurn(w http.ResponseWriter, stream bool, turn *anthropicTurn) {
	if !stream {
		writeJSON(w, http.StatusOK, anthropicMessageResponse{
			ID: turn.ID, Type: "message", Role: "assistant", Model: turn.Model,
			Content: turn.Blocks, StopReason: turn.Stop, StopSequence: nil, Usage: turn.Usage,
			Fak: turn.fakExt(),
		})
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		// No flush support: fall back to the buffered shape rather than failing.
		writeJSON(w, http.StatusOK, anthropicMessageResponse{
			ID: turn.ID, Type: "message", Role: "assistant", Model: turn.Model,
			Content: turn.Blocks, StopReason: turn.Stop, StopSequence: nil, Usage: turn.Usage,
		})
		return
	}
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	send := anthropicSSESender(w, flusher)
	send("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": turn.ID, "type": "message", "role": "assistant", "model": turn.Model,
			"content": []any{}, "stop_reason": nil, "stop_sequence": nil,
			"usage": map[string]int{"input_tokens": turn.Usage.InputTokens, "output_tokens": 0},
		},
	})
	streamAnthropicBlocks(send, turn.Blocks, turn.Stop, turn.Usage)
}

func (s *Server) completeAnthropicTurn(ctx context.Context, req *agent.AnthropicMessagesRequest, reqTrace string, sessionTurn servedSessionTurn, id, model, upstreamKey, upstreamBeta string) (*anthropicTurn, error) {
	resultAdmissions, err := s.admitInboundResults(ctx, req.Messages, req.Tools, reqTrace)
	if err != nil {
		return nil, err
	}

	var temp *float64
	if req.Temperature != 0 {
		temp = &req.Temperature
	}
	opts := []agent.SampleOpt{
		agent.WithMaxTokens(sessionTurn.maxTokensFor(req.MaxTokens)),
		agent.WithClientTemperature(temp),
		agent.WithTopP(req.TopP),
		agent.WithStop(req.StopSequences),
	}
	if s.forwardsRequestModel() {
		opts = append(opts, agent.WithModel(req.Model))
	}
	if chatRouteFromContext(ctx) == nil && s.anthropicPassthroughFor(req.Model) {
		opts = append(opts, agent.WithRawRequestBody(req.Raw), agent.WithUpstreamAPIKey(upstreamKey), agent.WithUpstreamBeta(upstreamBeta))
		ctx = withDecodedCtxViewSuppressed(ctx)
	}
	comp, err := s.completeServed(ctx, sessionTurn, req.Messages, req.Tools, opts...)
	finishRequestOutcomeFromContext(ctx, comp, err)
	if err != nil {
		return nil, err
	}

	asst := comp.Message
	asst.Role = agent.RoleAssistant
	kept, adjs, dropped, servedText, servedHits, bodyRefused := s.adjudicateProposedTurn(ctx, asst, reqTrace)
	asst.ToolCalls = kept
	if bodyRefused {
		asst.Content = ""
	}
	if servedText != "" {
		if asst.Content != "" {
			asst.Content += "\n" + servedText
		} else {
			asst.Content = servedText
		}
	}
	if servedHits > 0 {
		s.metrics.recordServedInline(servedHits)
	}
	s.recordTurnSafety(reqTrace, adjs, resultAdmissions)
	signal := adjudicationOutcomeForTurn(adjs, len(kept), servedHits)
	denyFP := ""
	if signal == adjudicationOutcomeDenyAll {
		denyFP = denyAllFingerprint(adjs)
	}
	s.recordAdjudicationOutcome(signal, denyFP)

	wireCalls, reminted := frontDoorToolCalls(asst.ToolCalls, req.Messages)
	s.metrics.recordToolCallRemints("anthropic", reminted)
	blocks := agent.AnthropicResponseBlocks(agent.Message{Role: agent.RoleAssistant, Content: asst.Content, ToolCalls: wireCalls})
	stop := agent.AnthropicStopReason(comp.FinishReason, len(kept) > 0)

	if dropped > 0 || anyRepaired(adjs) || anyLivelock(adjs) {
		if note := adjudicationNote(adjs); note != "" {
			blocks = prependTextBlock(blocks, note)
		}
	}
	if note := resultAdmissionNote(freshAdmissionNotes(resultAdmissions)); note != "" {
		blocks = prependTextBlock(blocks, note)
	}
	if note := s.toolFailureNoteOnce(reqTrace, req.Messages); note != "" {
		blocks = prependTextBlock(blocks, note)
	}
	if note := s.ctxExpenseNoteOnce(reqTrace); note != "" {
		blocks = prependTextBlock(blocks, note)
	}
	if note := s.ctxAdviceNoteOnce(reqTrace); note != "" {
		blocks = prependTextBlock(blocks, note)
	}
	compaction := s.takeCompactionContract(reqTrace)
	if note := compactionContractNote(compaction); note != "" {
		blocks = prependTextBlock(blocks, note)
	}
	if model == "" {
		model = req.Model
	}
	if model == "" {
		model = s.model
	}
	if id == "" {
		id = "msg_fak_" + itoa(uint64(time.Now().UnixNano()))
	}
	return &anthropicTurn{
		ID: id, Model: model, Blocks: blocks, Stop: stop,
		Usage: anthropicUsage{
			InputTokens:              comp.Usage.UncachedPromptTokens(),
			OutputTokens:             comp.Usage.CompletionTokens,
			CacheReadInputTokens:     comp.Usage.CachedPromptTokens(),
			CacheCreationInputTokens: comp.Usage.CacheCreationInputTokens,
		},
		Adjs:             adjs,
		ResultAdmissions: resultAdmissions,
		Compaction:       compaction,
	}, nil
}

func (s *Server) anthropicPassthrough() bool {
	hp := unwrapHTTPPlanner(s.planner)
	return hp != nil && hp.Provider == agent.ProviderAnthropic
}

func (s *Server) anthropicPassthroughFor(reqModel string) bool {
	if d, ok := s.planner.(*DualPlanner); ok && d.RoutesLocal(reqModel) {
		return false
	}
	return s.anthropicPassthrough()
}

func unwrapHTTPPlanner(p agent.Planner) *agent.HTTPPlanner {
	if d, ok := p.(*DualPlanner); ok {
		p = d.Proxy()
	}
	hp, _ := p.(*agent.HTTPPlanner)
	return hp
}

const (
	reasonSecretExfil      = "SECRET_EXFIL"
	reasonSecretDiscovered = "RESULT_SECRET_DISCOVERED"
	reasonSecretRedacted   = "SECRET_REDACTED"
)

func secretRedactedWarn(n int) string {
	return redactedSpanWarn(n, "credential-shaped", reasonSecretRedacted,
		"the credential itself", "fail_closed secret posture")
}

func (s *Server) anthropicTurnIdentity(reqModel string) (model, id string) {
	model = reqModel
	if model == "" {
		model = s.model
	}
	return model, "msg_fak_" + itoa(uint64(time.Now().UnixNano()))
}

func (s *Server) streamAnthropicPending(w http.ResponseWriter, r *http.Request, req *agent.AnthropicMessagesRequest, reqTrace string, sessionTurn servedSessionTurn, upstreamKey, upstreamBeta string, compacted, contextEvent bool, hcoh harnessCoherenceInputs) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		began := time.Now()
		turn, err := s.completeAnthropicTurn(r.Context(), req, reqTrace, sessionTurn, "", "", upstreamKey, upstreamBeta)
		if err != nil {
			s.renderTurnDebugError(reqTrace, "anthropic_messages", err, time.Since(began))
			s.logf("gateway: upstream model error (messages): %v", err)
			s.writeUpstreamErr(w, err)
			return
		}
		if compacted {
			s.metrics.recordCompactionCacheRead(turn.Usage.CacheReadInputTokens)
			s.observeResetHealth(reqTrace, turn.Usage.InputTokens, turn.Usage.CacheReadInputTokens, turn.Usage.CacheCreationInputTokens)
		}
		s.observeHarnessCoherenceAndArm(reqTrace, time.Now(), hcoh.inboundPrefixDigest, compacted, hcoh.fakBail,
			false /*fakWorldBreak*/, false /*sealed*/, int64(turn.Usage.CacheReadInputTokens), int64(turn.Usage.CacheCreationInputTokens), int64(turn.Usage.InputTokens))
		s.logInferenceTurnAs(reqTrace, "anthropic_messages", true, agent.Usage{
			PromptTokens:             turn.Usage.InputTokens,
			CompletionTokens:         turn.Usage.OutputTokens,
			CacheReadInputTokens:     turn.Usage.CacheReadInputTokens,
			CacheCreationInputTokens: turn.Usage.CacheCreationInputTokens,
		}, turn.Stop, time.Since(began), compacted, contextEvent, principalFromContext(r.Context()), r.Context())
		writeJSON(w, http.StatusOK, anthropicMessageResponse{
			ID: turn.ID, Type: "message", Role: "assistant", Model: turn.Model,
			Content: turn.Blocks, StopReason: turn.Stop, StopSequence: nil, Usage: turn.Usage,
			Fak: turn.fakExt(),
		})
		return
	}
	model, id := s.anthropicTurnIdentity(req.Model)
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	if s.liveIntegrity != nil && s.liveIntegrity.Mode() != LiveIntegrityOff {
		SetLiveIntegrityHeaders(w, s.liveIntegrity.Flags(reqTrace))
	}
	w.WriteHeader(http.StatusOK)
	checkedSend := anthropicSSECheckedSender(w, flusher)
	send := func(event string, data any) {
		_ = checkedSend(event, data)
	}
	if err := checkedSend("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": id, "type": "message", "role": "assistant", "model": model,
			"content": []any{}, "stop_reason": nil, "stop_sequence": nil,
			"usage": map[string]int{"input_tokens": agent.EstimateAnthropicTokens(req), "output_tokens": 0},
		},
	}); err != nil {
		markFeatureActivationIncomplete(r.Context())
		return
	}

	turnCtx, cancelTurn := context.WithCancel(r.Context())
	defer cancelTurn()

	type turnResult struct {
		turn *anthropicTurn
		err  error
	}
	done := make(chan turnResult, 1)
	began := time.Now()
	go func() {
		turn, err := s.completeAnthropicTurn(turnCtx, req, reqTrace, sessionTurn, id, model, upstreamKey, upstreamBeta)
		done <- turnResult{turn: turn, err: err}
	}()

	ticker := time.NewTicker(anthropicStreamPingInterval)
	defer ticker.Stop()
	for {
		select {
		case res := <-done:
			if res.err != nil {
				if errors.Is(res.err, context.Canceled) || r.Context().Err() != nil {
					markFeatureActivationIncomplete(r.Context())
					return
				}
				_, _, msg := s.plannerErrorStatus(res.err)
				s.logf("gateway: messages stream turn error: %v", res.err)
				send("error", map[string]any{
					"type":  "error",
					"error": map[string]any{"type": "api_error", "message": msg},
				})
				return
			}
			if compacted {
				s.metrics.recordCompactionCacheRead(res.turn.Usage.CacheReadInputTokens)
				s.observeResetHealth(reqTrace, res.turn.Usage.InputTokens, res.turn.Usage.CacheReadInputTokens, res.turn.Usage.CacheCreationInputTokens)
			}
			s.observeHarnessCoherenceAndArm(reqTrace, time.Now(), hcoh.inboundPrefixDigest, compacted, hcoh.fakBail,
				false /*fakWorldBreak*/, false /*sealed*/, int64(res.turn.Usage.CacheReadInputTokens), int64(res.turn.Usage.CacheCreationInputTokens), int64(res.turn.Usage.InputTokens))
			s.logInferenceTurnAs(reqTrace, "anthropic_messages", true, agent.Usage{
				PromptTokens:             res.turn.Usage.InputTokens,
				CompletionTokens:         res.turn.Usage.OutputTokens,
				CacheReadInputTokens:     res.turn.Usage.CacheReadInputTokens,
				CacheCreationInputTokens: res.turn.Usage.CacheCreationInputTokens,
			}, res.turn.Stop, time.Since(began), compacted, contextEvent, principalFromContext(r.Context()), r.Context())
			streamAnthropicBlocks(send, res.turn.Blocks, res.turn.Stop, res.turn.Usage)
			s.observeLiveIntegrityMessages(nil, reqTrace, res.turn.Stop, res.turn.Blocks)
			return
		case <-ticker.C:
			if err := checkedSend("ping", map[string]any{"type": "ping"}); err != nil {
				cancelTurn()
				<-done
				markFeatureActivationIncomplete(r.Context())
				return
			}
		case <-r.Context().Done():
			cancelTurn()
			<-done
			markFeatureActivationIncomplete(r.Context())
			return
		}
	}
}

func anthropicSSECheckedSender(w http.ResponseWriter, flusher http.Flusher) func(string, any) error {
	return func(event string, data any) error {
		buf := sseDataBufPool.Get().(*bytes.Buffer)
		buf.Reset()
		defer func() {
			if buf.Cap() <= 64*1024 {
				sseDataBufPool.Put(buf)
			}
		}()
		buf.WriteString("event: ")
		buf.WriteString(event)
		buf.WriteString("\ndata: ")
		if err := json.NewEncoder(buf).Encode(data); err != nil {
			return err
		}
		// json.NewEncoder.Encode appends a single '\n'; SSE frames end with "\n\n".
		buf.WriteByte('\n')
		n, err := w.Write(buf.Bytes())
		if err != nil {
			return err
		}
		if n != buf.Len() {
			return io.ErrShortWrite
		}
		if flusher != nil {
			flusher.Flush()
		}
		return nil
	}
}

func anthropicSSESender(w http.ResponseWriter, flusher http.Flusher) func(event string, data any) {
	return func(event string, data any) {
		buf := sseDataBufPool.Get().(*bytes.Buffer)
		buf.Reset()
		defer func() {
			if buf.Cap() <= 64*1024 {
				sseDataBufPool.Put(buf)
			}
		}()
		buf.WriteString("event: ")
		buf.WriteString(event)
		buf.WriteString("\ndata: ")
		if err := json.NewEncoder(buf).Encode(data); err != nil {
			return
		}
		// json.NewEncoder.Encode appends a single '\n'; SSE frames end with "\n\n".
		buf.WriteByte('\n')
		_, _ = w.Write(buf.Bytes())
		if flusher != nil {
			flusher.Flush()
		}
	}
}

func streamAnthropicBlocks(send func(string, any), blocks []agent.AnthropicBlockOut, stop string, usage anthropicUsage) {
	anthropicbridge.StreamBlocks(send, blocks, stop, usage)
}

func (s *Server) handleAnthropicCountTokens(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var raw json.RawMessage
	if !decodeRequestBody(w, r, &raw) {
		return
	}
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]int{"input_tokens": agent.EstimateAnthropicTokens(req)})
}
