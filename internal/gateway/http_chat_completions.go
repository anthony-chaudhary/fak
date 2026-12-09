package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/pkg/turncost"
)

// ---------------------------------------------------------------------------
// OpenAI-compatible surface.
// ---------------------------------------------------------------------------

// handleChatCompletions is the adjudication PROXY. It forwards the chat to the
// configured model (upstream HTTPPlanner or the offline mock), then runs each
// PROPOSED tool_call through k.Decide BEFORE the caller sees it: denied calls are
// dropped, grammar-repaired calls have their arguments rewritten to the canonical
// form, and a fak-aware client gets the full per-call adjudication in the `fak`
// extension. It NEVER executes the client's tools — the client does.
func (s *Server) prepareChatIngress(w http.ResponseWriter, r *http.Request, turnCostBegan time.Time) (*http.Request, ChatRequest, *InputTriggerRouteReceipt, *LoopDepthReceipt, func(), bool) {
	var req ChatRequest
	if !decodeRequestBody(w, r, &req) {
		return r, req, nil, nil, nil, false
	}
	normalizeChatMaxTokens(&req)
	applyDefaultReasoningEffort(&req.ReasoningEffort, s.defaultReasoningEffort)
	req.AffinityKey = extractAffinityKey(r, req.AffinityKey)
	req.Tools = normalizeServingToolDefs(req.Tools)
	if !validateChatRequestIngress(w, req) {
		return r, req, nil, nil, nil, false
	}
	loopDepth, ok := resolveChatLoopDepth(w, req, s.loopDepthRule.Load())
	if !ok {
		return r, req, nil, nil, nil, false
	}
	req.AffinityKey = depthAffinityKey(req.AffinityKey, loopDepth)
	s.bindUnkeyedChatConversation(w, r, req.Model, req.Tools, req.Messages)

	r, cancelDeadline := bindClientDeadline(r, turnCostBegan)
	r = withDeadlineCacheObservation(r, req.Model, req.Tools, req.Messages)

	inputTriggerRoute, routedModel, err := s.admitAndRouteChatInputTriggerWithContext(r.Context(), req)
	if err != nil {
		cancelDeadline()
		if errors.Is(err, errInvalidExplicitInputTrigger) {
			writeErr(w, http.StatusBadRequest, "invalid input_trigger")
			return r, req, nil, nil, nil, false
		}
		s.logf("gateway: input-trigger request route failed: %v", err)
		writeErr(w, http.StatusInternalServerError, "input-trigger request routing failed")
		return r, req, nil, nil, nil, false
	}
	if routedModel != "" {
		req.Model = routedModel
	}
	req.Messages, req.Tools = normalizeHarnessPrefix(req.Messages, req.Tools)
	r, ok = s.prepareChatRoute(w, r, req.Model)
	if !ok || s.refuseNativeModelMismatch(w, r, req.Model, routedModel) {
		cancelDeadline()
		return r, req, nil, nil, nil, false
	}
	r, releaseDeadline, ok := s.admitRoutedClientDeadlineModel(w, r, turnCostBegan, req.Model, req.Messages, req.MaxTokens)
	if !ok {
		cancelDeadline()
		return r, req, nil, nil, nil, false
	}
	cleanup := func() {
		releaseDeadline()
		cancelDeadline()
	}
	return r, req, inputTriggerRoute, loopDepth, cleanup, true
}

func (s *Server) prepareChatContextAndTools(w http.ResponseWriter, r *http.Request, ctx context.Context, req *ChatRequest, reqTrace string) ([]ResultAdmission, context.Context, bool) {
	paging := s.resolveChatCtxPaging(r, req.Tools)
	w.Header().Set(HeaderCtxPaging, paging.header)
	ctx = ctxmmu.WithOversizePagingSuppressed(ctx, paging.suppressReason)
	resultAdmissions, err := s.admitInboundResults(ctx, req.Messages, req.Tools, reqTrace)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "upstream cache invalidation failed")
		return nil, ctx, false
	}
	restoreToolName, restoreToolPresent, autoAdvertise := determineChatRestoreTool(req.Tools)
	if !s.chatToolResultElideOff {
		req.Messages = s.maybeElideResponsesToolResults(reqTrace, req.Messages, restoreToolName)
	}
	if len(req.Tools) > 0 && !restoreToolPresent &&
		((autoAdvertise && s.restoreAffordanceArmed(paging)) || hasElidedToolResult(req.Messages)) {
		req.Tools = append(req.Tools, agent.ToolDef{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:        restoreToolName,
				Description: "Restore dropped context by content-addressed sha256 id. Returns verbatim stashed bytes plus orientation; optional trace_id defaults to the current guarded session. Read-only and trust-gated.",
				Parameters:  json.RawMessage(`{"type":"object","properties":{"id":{"type":"string","description":"the content-address handle (sha256 hex) a compaction tombstone embedded as id=<hex>, or a recall page digest"},"trace_id":{"type":"string","description":"session trace id; omitted uses the gateway default trace"}},"required":["id"]}`),
			},
		})
	}
	return resultAdmissions, withClientToolSchemas(ctx, req.Tools), true
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	turnCostBegan := time.Now()
	if s.checkWarmupPending(w) {
		return
	}
	if dl := s.ScalarConfig().CompletionDeadlineMs; dl > 0 {
		ctx, cancel := context.WithTimeout(r.Context(), time.Duration(dl)*time.Millisecond)
		defer cancel()
		r = r.WithContext(ctx)
	}
	releaseEPFanout, waitEPFanout, ok := s.prepareChatEPFanout(w, r, epRouteChatCompletions)
	if !ok {
		return
	}
	defer waitEPFanout()

	r, req, inputTriggerRoute, loopDepth, cleanupIngress, ok := s.prepareChatIngress(w, r, turnCostBegan)
	if !ok {
		return
	}
	defer cleanupIngress()
	deadlineCtx := r.Context()

	if chatBeamParams(req) != nil && !s.chatBeamSearchSupported(req.Model) {
		writeErrCode(w, http.StatusBadRequest, "native_beam_search_unsupported", "beam search requires the native dense CPU route")
		return
	}
	if !releaseEPFanout(r) {
		return
	}
	receiptRequested := req.Fak != nil && req.Fak.NativeInferenceReceipt
	decodeTraceRequested := req.FakDecodeTrace
	decodeTokenIDsRequested := req.Fak != nil && req.Fak.NativeDecodeTokenIDs
	reqModel := req.Model
	if reqModel == "" {
		reqModel = s.model
	}
	applyChatCompletionSpeculativeHeaders(w, s, reqModel)
	if req.Stream && s.isVulkanMTPEnabled(reqModel) && chatRequestVulkanMTPEligible(req) {
		w.Header().Add("Trailer", HeaderSpeculative)
		w.Header().Add("Trailer", HeaderSpeculativeDowngrade)
	}
	if decodeTraceRequested && !s.chatDecodeTraceSupported(req.Model) {
		writeErr(w, http.StatusBadRequest, "fak_decode_trace requires a fak-native model route")
		return
	}

	outcomeOwner := principalFromContext(r.Context())
	ctx, reqTrace, messages, sessionTurn, admitted := s.admitServedRequest(w, r, req.Messages)
	var finishOutcome func(*agent.Completion, error)
	if admitted {
		finishOutcome = s.beginRequestOutcome(ctx, outcomeOwner, reqTrace, w.Header())
	}
	defer func() {
		if finishOutcome != nil {
			finishOutcome(nil, nil)
		}
		sessionTurn.complete()
		if admitted {
			s.finishTurnCost(sessionTurn, reqTrace, reqModel, turnCostBegan)
		}
	}()
	if !admitted {
		return
	}
	ctx = s.withToolCallParseObserver(ctx)
	sessionTurn.turnCost = newTurnCostRecord(req.Stream)
	req.Messages = messages

	resultAdmissions, ctx, ok := s.prepareChatContextAndTools(w, r, ctx, &req, reqTrace)
	if !ok {
		return
	}

	if req.Stream {
		if s.streamChatLive(ctx, w, req, reqModel, reqTrace, sessionTurn, resultAdmissions, inputTriggerRoute, loopDepth) {
			return
		}
	}

	var stream *chatStreamWriter
	if req.Stream && req.Seed == nil {
		if s.liveIntegrity != nil && s.liveIntegrity.Mode() != LiveIntegrityOff {
			SetLiveIntegrityHeaders(w, s.liveIntegrity.Flags(reqTrace))
		}
		stream = newChatStreamWriter(w, reqModel, req.DeclaredStreamUsage())
		if err := stream.open(); err != nil {
			s.logf("gateway: client vanished before the streamed preamble landed: %v", err)
			return
		}
	}

	began := time.Now()
	serviceTier, _ := parseClientServiceTier(req.ServiceTier)
	chatOpts := append(chatWireSampleOpts(req, sessionTurn, loopDepth),
		agent.WithNativeBeamSearch(chatBeamParams(req)),
		agent.WithNativeInferenceReceipt(receiptRequested),
		agent.WithDecodeTrace(decodeTraceRequested),
		agent.WithNativeDecodeTokenIDs(decodeTokenIDsRequested),
	)
	comp, err := s.completeServed(ctx, sessionTurn, req.Messages, req.Tools, serviceTier.appendSampleOpt(chatOpts)...)
	if finishOutcome != nil {
		finishOutcome(comp, err)
	}
	if err != nil {
		if comp != nil {
			applyVulkanMTPExecutionHeaders(w, comp.VulkanMTP)
		}
		s.renderTurnDebugError(reqTrace, "openai_chat_completions", err, time.Since(began))
		s.logf("gateway: upstream model error: %v", err)
		if stream != nil {
			status, code, msg := s.plannerErrorStatus(err)
			stream.failFields(status, code, msg, s.upstreamErrorFields(err, code))
			return
		}
		s.writeUpstreamErr(w, err)
		return
	}
	applyVulkanMTPExecutionHeaders(w, comp.VulkanMTP)
	if receiptRequested {
		applyNativeBatchReceiptHeaders(w, comp.InKernelBatch)
	}
	if req.Stream && stream == nil {
		if s.liveIntegrity != nil && s.liveIntegrity.Mode() != LiveIntegrityOff {
			SetLiveIntegrityHeaders(w, s.liveIntegrity.Flags(reqTrace))
		}
		stream = newChatStreamWriter(w, reqModel, req.DeclaredStreamUsage())
		if err := stream.open(); err != nil {
			s.logf("gateway: client vanished before the streamed response landed: %v", err)
			return
		}
	}

	asst := comp.Message
	if chatBeamParams(req) != nil && comp.NativeBeamSearch == nil {
		writeChatBadGateway(w, stream, "native planner did not produce the requested beam-search result")
		s.logInferenceTurnAs(reqTrace, "openai_chat_completions", req.Stream, comp.Usage, toolCallLogFinishReason(comp.FinishReason), time.Since(began), false, s.consumeDecodedCtxViewEvent(reqTrace), principalFromContext(ctx))
		return
	}
	asst.Role = agent.RoleAssistant

	if !s.validateChatCompletionConformance(w, stream, comp, asst, receiptRequested, decodeTraceRequested, decodeTokenIDsRequested, inputTriggerRoute) {
		s.logInferenceTurnAs(reqTrace, "openai_chat_completions", req.Stream, comp.Usage, toolCallLogFinishReason(comp.FinishReason), time.Since(began), false, s.consumeDecodedCtxViewEvent(reqTrace), principalFromContext(ctx))
		return
	}

	finish, adjs := s.AdjudicateAssistantTurn(ctx, &asst, nil, comp.FinishReason, reqTrace)
	respModel := s.responseModel(comp.Model, reqModel, chatStreamModel(stream), "#5399")
	s.logInferenceTurnAs(reqTrace, "openai_chat_completions", req.Stream, comp.Usage, finish, time.Since(began), false, s.consumeDecodedCtxViewEvent(reqTrace), principalFromContext(ctx))
	s.recordDeadlineWarmPrefix(deadlineCtx, comp.Usage)
	stampTurnCost(sessionTurn.turnCost, reqTrace, respModel, turnCostBegan)
	resp := s.buildChatResponse(comp, asst, finish, respModel, adjs, resultAdmissions, inputTriggerRoute, decodeTraceRequested, decodeTokenIDsRequested, sessionTurn.turnCost)
	stampLoopDepthReceipt(&resp, loopDepth)
	resp.ServiceTier = serviceTier.echo(comp.ServiceTier)
	if stream != nil {
		stream.liveIntegrity = s.liveIntegrity
		stream.sessionID = reqTrace
		timePhase(sessionTurn.turnCost, turncost.PhaseStream, func() {
			writeChatCompletionStream(stream, resp)
		})
		return
	}
	s.liveIntegrity.ObserveChatTurnHeaders(w, reqTrace, "openai_chat_completions", finish, asst.Content, asst.ToolCalls)
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) validateChatCompletionConformance(w http.ResponseWriter, stream *chatStreamWriter, comp *agent.Completion, asst agent.Message, receiptRequested, decodeTraceRequested, decodeTokenIDsRequested bool, inputTriggerRoute *InputTriggerRouteReceipt) bool {
	if comp.ToolCallsDropped && len(asst.ToolCalls) == 0 {
		s.metrics.observeToolCallParse(toolCallParseOutcomeFailClosed, "", toolCallDropReasonName(comp))
		s.logf("gateway: upstream announced tool_calls but none parsed (conformance fail-closed); model=%s reason=%s finish_reason=%s completion_tokens=%d", s.model, toolCallDropReasonName(comp), toolCallLogFinishReason(comp.FinishReason), comp.Usage.CompletionTokens)
		if msg, code, typed := toolCallDropRefusal(comp); typed {
			if stream != nil {
				stream.fail(http.StatusBadGateway, code, msg)
				return false
			}
			writeErrCode(w, http.StatusBadGateway, code, msg)
			return false
		}
		const conformanceMsg = "upstream tool-call format not recognized; refusing to skip adjudication"
		if stream != nil {
			stream.fail(http.StatusBadGateway, "", conformanceMsg)
			return false
		}
		writeErr(w, http.StatusBadGateway, conformanceMsg)
		return false
	} else if len(asst.ToolCalls) > 0 {
		s.metrics.observeToolCallParse(toolCallParseOutcomeStructured, "", "")
	}
	if receiptRequested && comp.NativeInference == nil {
		writeChatBadGateway(w, stream, "configured planner cannot produce a native inference receipt")
		return false
	}
	if inputTriggerRoute != nil && comp.NativeInference != nil &&
		(comp.NativeInference.Engine != TurnIngressEngine ||
			comp.NativeInference.Model != TurnIngressModel ||
			comp.NativeInference.FallbackActive) {
		s.logf("gateway: input-trigger route execution identity mismatch")
		writeChatBadGateway(w, stream, "fak-native route execution identity mismatch")
		return false
	}
	if decodeTraceRequested && comp.DecodeTrace == nil {
		writeChatBadGateway(w, stream, "fak-native planner did not produce a decode trace")
		return false
	}
	if decodeTokenIDsRequested && comp.NativeDecodeTokenIDs == nil {
		writeChatBadGateway(w, stream, "fak-native planner did not produce native decode token IDs")
		return false
	}
	return true
}

func writeChatBadGateway(w http.ResponseWriter, stream *chatStreamWriter, msg string) {
	if stream != nil {
		stream.fail(http.StatusBadGateway, "bad_gateway", msg)
		return
	}
	writeErr(w, http.StatusBadGateway, msg)
}

// applyNativeBatchReceiptHeaders emits the additive native-cohort headers from
// the coordinator's own batch receipt (#13317). The set is atomic: it is
// written only when the cohort id is non-empty and header-safe, the cohort
// size is positive, and the shared-panel count is non-negative. An absent or
// malformed receipt writes NO header, so a downstream benchmark always sees
// either the complete evidence triple or "unknown" — never a partial set that
// requested concurrency could be mistaken for. SharedPanels is written even
// when zero: a present 0 is authoritative serial/no-shared-panel evidence,
// distinct from an absent header. CohortSize is coordinator membership; this
// function never labels it a GPU batch width.
func applyNativeBatchReceiptHeaders(w http.ResponseWriter, receipt *agent.InKernelBatchReceipt) {
	if w == nil || receipt == nil {
		return
	}
	cohortID := strconv.FormatUint(receipt.CohortID, 10)
	if receipt.CohortID == 0 || !headerSafeValue(cohortID) {
		return
	}
	if receipt.CohortSize <= 0 || receipt.SharedPanels < 0 {
		return
	}
	h := w.Header()
	h.Set(HeaderNativeCohortID, cohortID)
	h.Set(HeaderNativeCohortSize, strconv.Itoa(receipt.CohortSize))
	h.Set(HeaderNativeSharedPanels, strconv.Itoa(receipt.SharedPanels))
}

// headerSafeValue reports whether a value is safe to place in a response
// header: non-empty, ASCII printable, and free of control characters. The
// coordinator's cohort id is numeric today, so this is a fail-closed guard
// against a future non-numeric or injected value reaching the wire.
func headerSafeValue(v string) bool {
	if v == "" {
		return false
	}
	for i := 0; i < len(v); i++ {
		if c := v[i]; c < 0x20 || c > 0x7e {
			return false
		}
	}
	return true
}

func extractAffinityKey(r *http.Request, explicit string) string {
	if s := strings.TrimSpace(explicit); s != "" {
		return s
	}
	if r != nil {
		if s := strings.TrimSpace(r.Header.Get("X-Session-ID")); s != "" {
			return s
		}
		if s := deriveAgentSession(r.Header).Final; s != "" {
			return s
		}
	}
	return ""
}

func (s *Server) buildChatResponse(comp *agent.Completion, asst agent.Message, finish, respModel string, adjs []ToolAdjudication, resultAdmissions []ResultAdmission, inputTriggerRoute *InputTriggerRouteReceipt, decodeTraceRequested, decodeTokenIDsRequested bool, turnCost *turncost.TurnCostRecord) ChatResponse {
	resp := ChatResponse{
		ID:      "chatcmpl-fak-" + itoa(uint64(time.Now().UnixNano())),
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   respModel,
		Choices: []ChatChoice{{Index: 0, Message: asst, FinishReason: finish}},
		Usage:   comp.Usage,
		Timings: comp.Timings,
	}
	redactions := wireRedactionsFrom(comp.PreSendRedactionRecords)
	if len(adjs) > 0 || len(resultAdmissions) > 0 || len(redactions) > 0 || inputTriggerRoute != nil {
		resp.Fak = &FakExt{Adjudications: adjs, ResultAdmissions: resultAdmissions, Redactions: redactions}
	}
	if inputTriggerRoute != nil {
		resp.Fak.InputTriggerRoute = inputTriggerRoute
	}
	if comp.NativeInference != nil {
		if s.nativeReceiptMetrics != nil {
			s.nativeReceiptMetrics.Observe(comp.NativeInference, time.Now())
		}
		if resp.Fak == nil {
			resp.Fak = &FakExt{}
		}
		resp.Fak.NativeInferenceReceipt = comp.NativeInference
		// The per-turn cost record rides the native receipt (#924): opt-in, so an
		// ordinary turn's response bytes are unchanged whether the surface is on or off.
		if turncost.Enabled() && turnCost != nil {
			resp.Fak.TurnCost = turnCost
		}
	}
	if decodeTraceRequested {
		if resp.Fak == nil {
			resp.Fak = &FakExt{}
		}
		resp.Fak.DecodeTrace = comp.DecodeTrace
	}
	if decodeTokenIDsRequested {
		if resp.Fak == nil {
			resp.Fak = &FakExt{}
		}
		resp.Fak.NativeDecodeTokenIDs = comp.NativeDecodeTokenIDs
	}
	if receipt := nativeBeamWireReceipt(comp.NativeBeamSearch); receipt != nil {
		if resp.Fak == nil {
			resp.Fak = &FakExt{}
		}
		resp.Fak.BeamSearch = receipt
	}
	return resp
}

func (s *Server) chatDecodeTraceSupported(reqModel string) bool {
	p := s.planner
	if dual, ok := p.(*DualPlanner); ok {
		if !dual.RoutesLocal(reqModel) {
			return false
		}
		p = dual.Local()
	}
	capable, ok := p.(agent.NativeDecodeTracePlanner)
	return ok && capable.NativeDecodeTraceSupported()
}

func (s *Server) responseModel(served, requested, streamModel, issue string) string {
	if served == "" {
		served = requested
	}
	if streamModel != "" && served != streamModel {
		s.logf("gateway: streamed turn announced model %q in its preamble; upstream served %q (constant-model SSE, %s)", streamModel, served, issue)
		return streamModel
	}
	return served
}

func chatStreamModel(stream *chatStreamWriter) string {
	if stream == nil {
		return ""
	}
	return stream.model
}

// applyAdjudicatedTurn folds one adjudicated proposal set into the assistant
// message the OpenAI wire will carry — refused-body blanking, vDSO served-inline
// text, the livelock advisory note — and returns the finish_reason the choice
// reports: "tool_calls" while calls survive, "stop" when every proposal was
// refused or served inline (with the deny summary in-band when the content is
// otherwise empty), else the upstream's own finish.
func (s *Server) applyAdjudicatedTurn(asst *agent.Message, adjs []ToolAdjudication, kept []agent.ToolCall, dropped, servedHits int, servedText string, bodyRefused bool, upstreamFinish string) string {
	if len(kept) == 0 {
		if asst.ToolCalls != nil && len(asst.ToolCalls) == 0 {
			kept = []agent.ToolCall{}
		} else {
			kept = nil
		}
	}
	asst.ToolCalls = kept
	// #3567 output-side shadow: classify the MODEL's own outbound prose (sampled,
	// observe-only) before fak blanks/appends anything, folding the negative-framing
	// finding count into fak_negframe_output_negatives_total. Pure telemetry.
	outputNegframeAudit.observe(asst.Content)
	if bodyRefused {
		asst.Content = ""
	}
	// vDSO served-inline (vDSO live in the hot path): a re-proposed read-only call the
	// vDSO already holds fresh is answered LOCALLY and folded into the assistant content
	// (the OpenAI assistant message carries tool_calls, never results), the call dropped
	// from kept so the client never re-runs it — the engine round-trip is saved. The fold
	// keys on servedText, not servedHits: the wire-affordance gate's (#2498) declined
	// restore rides the served slice as prose with servedHits flat, and its correction
	// must still reach the model.
	if servedText != "" {
		if asst.Content != "" {
			asst.Content += "\n" + servedText
		} else {
			asst.Content = servedText
		}
	}
	// Strictly the served-inline hit count: a declined restore's correction is prose,
	// not a served tool result, and must not inflate cache_attribution.fak_inline_served_calls.
	if servedHits > 0 {
		s.metrics.recordServedInline(servedHits)
	}
	// A refused OpenAI call can coexist with model prose. Preserve that prose,
	// but make the refusal visible to clients that ignore the fak extension;
	// otherwise a no-tool stop looks like completed work to their harness.
	if anyLivelock(adjs) || (dropped > 0 && len(kept) == 0 && asst.Content != "") {
		asst.Content = prependAdjudicationContentNote(asst.Content, adjs)
	}
	finish := upstreamFinish
	if len(kept) > 0 {
		finish = "tool_calls"
	} else if dropped > 0 || servedHits > 0 || servedText != "" {
		// Every proposed call was refused OR served inline. A pure-served turn has
		// dropped==0, so broaden the guard: the turn ends (no surviving tool_calls
		// array for the client to act on). servedText is in the guard for the same
		// reason: a declined restore (#2498) is a zero-hit, zero-drop turn whose only
		// content is the correction, and it must still collapse to stop rather than
		// report the upstream's tool_calls finish over an empty tool_calls array.
		// On a deny, surface the reason in-band.
		finish = "stop"
		if asst.Content == "" {
			asst.Content = denySummary(adjs)
		}
	}
	return finish
}

// validateSampling enforces the OpenAI sampling-param contract on an inbound chat
// request, returning a client-facing 400 message for the first invalid field (or ""
// when every present field is in range). It catches the unambiguous wire-contract
// violations the proxy otherwise forwarded verbatim — a negative max_tokens, a
// temperature outside [0, 2], a top_p outside [0, 1] — so bad client input surfaces
// as a 400 instead of the model silently answering it (#326).
//
// max_tokens == 0 is deliberately NOT rejected. The wire field is an omitempty int,
// so an explicit "max_tokens":0 and an omitted field both decode to Go 0 and are
// indistinguishable here; 0 therefore falls through to the planner default (the
// documented semantics). Only values that cannot be a zero-value default — negatives
// and out-of-band floats — are caught, which keeps the check free of false positives
// on a client that simply omitted a field.
func validateSampling(req ChatRequest) string {
	if req.MaxTokens < 0 {
		return "max_tokens: must be a positive integer"
	}
	if req.SpeculativeNMax != nil && *req.SpeculativeNMax < 0 {
		return "speculative.n_max: must be a non-negative integer"
	}
	return validateSamplingRanges(req.Temperature, req.TopP)
}

// validateSamplingRanges enforces the temperature/top_p range contract shared by
// every inbound wire (chat, completions, responses): a present temperature must be
// in [0, 2] and a present top_p in [0, 1]. A nil pointer (the field was omitted) is
// always valid. Returns the first client-facing 400 message, or "" when both are in
// range. Each wire keeps its own max-tokens check inline because the field name
// differs (max_tokens vs max_output_tokens).
func validateSamplingRanges(temperature, topP *float64) string {
	if temperature != nil && (*temperature < 0 || *temperature > 2) {
		return "temperature: must be in [0, 2]"
	}
	if topP != nil && (*topP < 0 || *topP > 1) {
		return "top_p: must be in [0, 1]"
	}
	return ""
}

// maxAbsSamplingPenalty is the OpenAI and vLLM bound on frequency_penalty and
// presence_penalty.
const maxAbsSamplingPenalty = 2.0

const codeSamplingParamOutOfRange = "sampling_param_out_of_range"

// validateSamplingPenalties returns the 400 message for a present
// frequency_penalty or presence_penalty outside [-2, 2], or "" when both are in
// range. An unbounded penalty pushes a logit to +-Inf in the native sampler,
// which would surface a client error as a model fault.
func validateSamplingPenalties(frequency, presence *float64) string {
	if !samplingPenaltyInRange(frequency) {
		return "frequency_penalty: must be in [-2, 2]"
	}
	if !samplingPenaltyInRange(presence) {
		return "presence_penalty: must be in [-2, 2]"
	}
	return ""
}

func samplingPenaltyInRange(p *float64) bool {
	return p == nil || (*p >= -maxAbsSamplingPenalty && *p <= maxAbsSamplingPenalty)
}

// segmentContent splits assistant content into incremental streaming fragments at
// word boundaries (each fragment keeps its trailing space), so concatenating the
// fragments in order reproduces the content byte-for-byte. Empty content yields no
// fragments: a pure tool-call turn streams no content delta, matching OpenAI, which
// emits a content delta only when there is content to deliver.
func segmentContent(content string) []string {
	if content == "" {
		return nil
	}
	segs := strings.SplitAfter(content, " ")
	out := segs[:0]
	for _, s := range segs {
		if s != "" {
			out = append(out, s)
		}
	}
	return out
}

func streamToolCalls(calls []agent.ToolCall) []ChatDeltaToolCall {
	if len(calls) == 0 {
		return nil
	}
	out := make([]ChatDeltaToolCall, 0, len(calls))
	for i, tc := range calls {
		out = append(out, ChatDeltaToolCall{
			Index:    i,
			ID:       tc.ID,
			Type:     tc.Type,
			Function: tc.Function,
		})
	}
	return out
}

var sseDataBufPool = sync.Pool{
	New: func() any {
		return new(bytes.Buffer)
	},
}

func writeSSEData(w http.ResponseWriter, v any) error {
	buf := sseDataBufPool.Get().(*bytes.Buffer)
	buf.Reset()
	defer func() {
		if buf.Cap() <= 64*1024 {
			sseDataBufPool.Put(buf)
		}
	}()
	buf.WriteString("data: ")
	if err := json.NewEncoder(buf).Encode(v); err != nil {
		return err
	}
	// json.NewEncoder.Encode appends a single '\n'; SSE frames end with "\n\n".
	buf.WriteByte('\n')
	if _, err := w.Write(buf.Bytes()); err != nil {
		return err
	}
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
	return nil
}
