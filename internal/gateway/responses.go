package gateway

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// ResponsesElisionsHeader is the response header reporting the count of elided tool outputs.
const ResponsesElisionsHeader = "X-Fak-Context-Elisions"

// responses.go is the inbound OpenAI **Responses API** wire (`POST /v1/responses`)
// — the third client-facing chat surface, alongside /v1/chat/completions and the
// Anthropic /v1/messages. It exists so a Responses-API-native agent (the OpenAI
// Codex CLI, the Terminal-Bench `terminus` agent) can repoint its OpenAI base URL at
// fak and have EVERY proposed tool call cross the kernel's capability floor — the
// same default-deny adjudication the chat wire already runs. Without it a Responses
// client 404s on the gateway and fak cannot sit in its tool loop at all (#925).
//
// This file is SHAPE TRANSLATION only. It maps the Responses request onto the
// gateway's internal agent.Message/agent.ToolDef vocabulary, runs the IDENTICAL
// served-turn core every other wire uses (beginServedSessionTurn -> admitInboundResults
// -> completeServed -> adjudicateProposed), then renders the kept assistant turn back
// into the Responses output-item shape. The verdict pass is reused verbatim; no new
// trust decision lives here. The authoritative field layout is the OUTBOUND Responses
// adapter in internal/agent/adapters.go (openAIResponsesItem/Tool/Response); these
// gateway-local DTOs are its inbound mirror, exactly as ChatRequest mirrors the chat
// adapter.
//
// Streaming is SYNTHESIZED from the buffered turn: the gateway adjudicates the
// complete proposed-tool-call set, then re-serializes a well-formed SSE stream
// (response.created → response.output_item.added → response.output_item.done →
// response.completed). This matches the non-tool-path behavior of the chat wire, where
// the kernel's adjudication invariant forces buffering before any byte hits the wire.

// ResponsesRequest is the inbound POST /v1/responses body (the minimal faithful
// subset of the OpenAI Responses API). Input is raw because the Responses wire
// allows EITHER a bare string OR an array of typed input items; decodeResponsesInput
// folds both into the gateway's []agent.Message — the same union trick normalizeStop
// uses for the chat `stop` field. Text carries the structured-output control
// (`text.format`), which responsesTextResponseFormat maps onto the chat wire's
// `response_format`. Other unknown top-level fields (reasoning, metadata) are accepted
// and ignored for drop-in compatibility; there is, by construction, no Ref field to
// smuggle.
type ResponsesRequest struct {
	Model           string          `json:"model"`
	Input           json.RawMessage `json:"input"`
	Instructions    string          `json:"instructions,omitempty"`
	Tools           []responsesTool `json:"tools,omitempty"`
	MaxOutputTokens int             `json:"max_output_tokens,omitempty"`
	Temperature     *float64        `json:"temperature,omitempty"`
	TopP            *float64        `json:"top_p,omitempty"`
	Stream          bool            `json:"stream,omitempty"`
	Text            json.RawMessage `json:"text,omitempty"`
	// Store controls whether this completed response may be addressed by a later
	// previous_response_id. Omitted follows the Responses API default and stores it;
	// explicit false leaves no continuation state behind.
	Store              *bool  `json:"store,omitempty"`
	PreviousResponseID string `json:"previous_response_id,omitempty"`
	// ToolChoice is forwarded to the upstream planner after refusing any forced
	// hosted tool the upstream cannot run.
	ToolChoice json.RawMessage `json:"tool_choice,omitempty"`
	// Reasoning carries Responses API reasoning controls (e.g. effort).
	Reasoning *responsesReasoning `json:"reasoning,omitempty"`
	// ServiceTier is the optional OpenAI service tier; see parseClientServiceTier.
	ServiceTier string `json:"service_tier,omitempty"`
}

type responsesReasoning struct {
	Effort string `json:"effort,omitempty"`
}

// responsesTool is the inbound Responses function-tool declaration. Unlike the chat
// wire's nested {type:"function", function:{name,...}}, the Responses wire FLATTENS
// the function fields to the top level: {type:"function", name, description,
// parameters}. responsesToolsToToolDefs maps it onto agent.ToolDef.
type responsesTool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	raw         json.RawMessage
}

func (t *responsesTool) UnmarshalJSON(data []byte) error {
	type wireTool responsesTool
	if err := json.Unmarshal(data, (*wireTool)(t)); err != nil {
		return err
	}
	t.raw = append(t.raw[:0], data...)
	return nil
}

// responsesInputItem is one element of an `input` array. The Responses wire is a
// tagged union over `type`: a `message` carries a role + content parts; a
// `function_call` is an assistant tool call the client is echoing back; a
// `function_call_output` is a tool RESULT the client executed (the bytes the
// result-side floor must screen). Fields not relevant to a given type are absent.
type responsesInputItem struct {
	Type    string          `json:"type"`
	Role    string          `json:"role,omitempty"`
	Content json.RawMessage `json:"content,omitempty"`
	// function_call fields:
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Namespace string `json:"namespace,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	ID        string `json:"id,omitempty"`
	// function_call_output field:
	Output json.RawMessage `json:"output,omitempty"`
}

// responsesResponse is the outbound POST /v1/responses body. The `fak` extension
// carries the per-tool-call adjudications for a fak-aware client, exactly as the
// chat/messages wires expose it; a fak-unaware Responses client simply never sees a
// denied call (it is absent from `output`). OutputText is the convenience flattened
// assistant text the Responses SDK surfaces as response.output_text.
type responsesResponse struct {
	ID                string                `json:"id"`
	Object            string                `json:"object"`
	CreatedAt         int64                 `json:"created_at"`
	Model             string                `json:"model"`
	Status            string                `json:"status"`
	FinishReason      string                `json:"finish_reason,omitempty"`
	IncompleteDetails *responsesIncomplete  `json:"incomplete_details,omitempty"`
	Output            []responsesOutputItem `json:"output"`
	OutputText        string                `json:"output_text,omitempty"`
	Usage             responsesUsage        `json:"usage"`
	// ServiceTier echoes the realized tier only when the request sent one.
	ServiceTier string  `json:"service_tier,omitempty"`
	Fak         *FakExt `json:"fak,omitempty"`
}

type responsesIncomplete struct {
	Reason string `json:"reason"`
}

// responsesOutputItem is one element of the `output` array: a `message` item
// (assistant prose, content = output_text parts) or a `function_call` item (one
// KEPT tool call, carrying call_id so the client matches its next
// function_call_output). The two shapes share a struct; only the fields for the
// active type are populated (the rest are omitempty).
type responsesOutputItem struct {
	Type   string `json:"type"`
	ID     string `json:"id,omitempty"`
	Status string `json:"status,omitempty"`
	// message fields:
	Role    string                 `json:"role,omitempty"`
	Content []responsesContentPart `json:"content,omitempty"`
	// function_call fields:
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Namespace string `json:"namespace,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

type responsesContentPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// handleResponses serves POST /v1/responses. Its spine is handleChatCompletions
// step-for-step over the same served-turn core; only the request decode and the
// response render differ (the Responses shape vs the chat shape).
type responsesTurnSetup struct {
	req                 ResponsesRequest
	reqModel            string
	currentMessages     []agent.Message
	priorMessages       []agent.Message
	messages            []agent.Message
	tools               []agent.ToolDef
	serviceTier         clientServiceTier
	responseFormat      json.RawMessage
	restoreContinuation *responsesRestoreContinuation
	restoreToolName     string
	storeResponse       bool
	owner               string
	persistResponse     func(resp responsesResponse, asst agent.Message)
}

func (s *Server) prepareResponsesTurn(w http.ResponseWriter, r *http.Request, releaseEPFanout func(*http.Request) bool) (*http.Request, *responsesTurnSetup, bool) {
	var req ResponsesRequest
	if !decodeRequestBody(w, r, &req) {
		return r, nil, false
	}
	currentMessages, err := decodeResponsesInput(req.Input, "")
	if err != nil {
		writeErr(w, http.StatusBadRequest, "input: "+err.Error())
		return r, nil, false
	}
	if len(currentMessages) == 0 && strings.TrimSpace(req.Instructions) == "" {
		writeErr(w, http.StatusBadRequest, "input: field required")
		return r, nil, false
	}
	owner := strings.TrimSpace(principalFromContext(r.Context()))
	messages := currentMessages
	var priorMessages []agent.Message
	if strings.TrimSpace(req.PreviousResponseID) != "" {
		prior, ok := s.responsesContinuationState().Get(strings.TrimSpace(req.PreviousResponseID), owner, time.Now())
		if !ok {
			writeErr(w, http.StatusBadRequest, "previous response not found")
			return r, nil, false
		}
		priorMessages = prior
		messages = append(priorMessages, currentMessages...)
	}
	if rejectInvalidSampling(w, validateResponsesSampling(req)) || rejectInvalidServiceTier(w, req.ServiceTier) {
		return r, nil, false
	}
	serviceTier, _ := parseClientServiceTier(req.ServiceTier)
	responseFormat, ok := responsesTextResponseFormat(req.Text)
	if !ok {
		writeErrCode(w, http.StatusBadRequest, "invalid_text_format", "text.format must be an object with a non-empty string type")
		return r, nil, false
	}
	if rejectInvalidResponseFormatCarrier(w, responseFormat) {
		return r, nil, false
	}
	restoreContinuation := newResponsesRestoreContinuation(req.Tools)
	restoreToolName, restoreToolPresent := determineResponsesRestoreTool(req.Tools)
	if !restoreToolPresent && (len(responseFormat) == 0 || len(req.Tools) > 0) &&
		(!s.chatToolResultElideOff || hasElidedToolResult(messages)) {
		req.Tools = append(req.Tools, responsesTool{
			Type:        "function",
			Name:        restoreToolName,
			Description: "Restore dropped context by content-addressed sha256 id. Returns verbatim stashed bytes plus orientation; optional trace_id defaults to the current guarded session. Read-only and trust-gated.",
			Parameters:  responsesRestoreSchema(),
		})
	}
	cleanInstructions, sortedTools, stabilizedMessages, prefixReuse := CanonicalizeResponsesPrefix(req.Instructions, req.Tools, messages)
	req.Instructions = cleanInstructions
	req.Tools = sortedTools
	messages = stabilizedMessages
	if prefixReuse > 0 {
		s.logf("fak_gateway_compaction_prefix_reuse_ratio: %.4f", prefixReuse)
	}
	tools := responsesToolsToToolDefs(req.Tools)

	reqModel := strings.TrimSpace(req.Model)
	r, ok = s.prepareChatRoute(w, r, reqModel)
	if !ok || s.refuseNativeModelMismatch(w, r, reqModel, "") || s.refuseForcedHostedTool(w, r, req.ToolChoice) || !releaseEPFanout(r) {
		return r, nil, false
	}
	if reqModel == "" {
		reqModel = s.model
	} else if chatRouteFromContext(r.Context()) == nil && s.isForceResponsesStream() && isUnsupportedChatGPTModel(reqModel) {
		s.logf("gateway: model %q is not supported by Codex ChatGPT subscription upstream; adapting to configured default %q", reqModel, s.model)
		reqModel = s.model
	}
	return r, &responsesTurnSetup{
		req:                 req,
		reqModel:            reqModel,
		currentMessages:     currentMessages,
		priorMessages:       priorMessages,
		messages:            messages,
		tools:               tools,
		serviceTier:         serviceTier,
		responseFormat:      responseFormat,
		restoreContinuation: restoreContinuation,
		restoreToolName:     restoreToolName,
		storeResponse:       req.Store == nil || *req.Store,
		owner:               owner,
	}, true
}

func (s *Server) finishResponsesTurn(w http.ResponseWriter, r *http.Request, ctx context.Context, setup *responsesTurnSetup, reqTrace string, sessionTurn servedSessionTurn, comp *agent.Completion, messages []agent.Message, sampleOpts []agent.SampleOpt, resultAdmissions []ResultAdmission, began time.Time) {
	comp, messages = setup.restoreContinuation.continueRestores(ctx, s, sessionTurn, comp, messages, setup.tools, sampleOpts...)
	asst := comp.Message
	asst.Role = agent.RoleAssistant

	if comp.ToolCallsDropped && len(asst.ToolCalls) == 0 {
		s.metrics.observeToolCallParse(toolCallParseOutcomeFailClosed, "", toolCallDropReasonName(comp))
		s.logf("gateway: upstream announced tool_calls but none parsed (conformance fail-closed); model=%s reason=%s finish_reason=%s completion_tokens=%d", s.model, toolCallDropReasonName(comp), toolCallLogFinishReason(comp.FinishReason), comp.Usage.CompletionTokens)
		if msg, code, typed := toolCallDropRefusal(comp); typed {
			writeErrCode(w, http.StatusBadGateway, code, msg)
			return
		}
		writeErr(w, http.StatusBadGateway, "upstream tool-call format not recognized; refusing to skip adjudication")
		return
	} else if len(asst.ToolCalls) > 0 {
		s.metrics.observeToolCallParse(toolCallParseOutcomeStructured, "", "")
	}

	kept, adjs, dropped, servedText, servedHits, bodyRefused := s.adjudicateProposedTurn(ctx, asst, reqTrace)
	var refusedFirst []ToolAdjudication
	if turnIsDenialOnly(kept, dropped, asst.Content, bodyRefused, servedText) {
		if rc, ok := s.recoverDeniedResponsesTurn(ctx, sessionTurn, messages, comp.Message, adjs, setup.tools, sampleOpts...); ok {
			refusedFirst = adjs
			firstUsage := comp.Usage
			messages = deniedRecoveryMessages(messages, comp.Message, adjs)
			copyRecovered := *rc
			comp = &copyRecovered
			comp.Usage = foldRecoveryUsage(firstUsage, rc.Usage)
			comp, messages = setup.restoreContinuation.continueRestores(ctx, s, sessionTurn, comp, messages, setup.tools, sampleOpts...)
			asst = comp.Message
			asst.Role = agent.RoleAssistant
			kept, adjs, dropped, servedText, servedHits, bodyRefused = s.adjudicateProposedTurn(ctx, asst, reqTrace)
		}
	}
	blocked := len(refusedFirst) > 0 && turnIsDenialOnly(kept, dropped, asst.Content, bodyRefused, servedText)
	turnAdjs := turnAdjudications(setup.restoreContinuation.adjudications, turnAdjudications(refusedFirst, adjs))

	signal := adjudicationOutcomeForTurn(adjs, len(kept), servedHits)
	if blocked {
		if turnIsRetryable(turnAdjs) {
			signal = adjudicationOutcomeToolFeedback
		} else {
			signal = adjudicationOutcomeDenyAll
		}
	}
	denyFP := ""
	if signal == adjudicationOutcomeDenyAll {
		denyFP = denyAllFingerprint(turnAdjs)
	}
	s.recordAdjudicationOutcome(signal, denyFP)

	asst.ToolCalls = kept
	outputNegframeAudit.observe(asst.Content)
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
	if anyLivelock(adjs) {
		asst.Content = prependAdjudicationContentNote(asst.Content, adjs)
	}

	finish := comp.FinishReason
	if len(kept) > 0 {
		finish = "tool_calls"
	} else if dropped > 0 || servedHits > 0 {
		finish = "stop"
		if asst.Content == "" {
			asst.Content = denySummary(turnAdjs)
		}
	}
	if blocked {
		asst.Content = blockedByGuardNote(turnAdjs) + "\n" + asst.Content
	}

	respModel := comp.Model
	if respModel == "" {
		respModel = setup.reqModel
	}
	s.logInferenceTurnAs(reqTrace, "openai_responses", false, comp.Usage, finish, time.Since(began), false, s.consumeDecodedCtxViewEvent(reqTrace), principalFromContext(r.Context()))

	resp := responsesResponse{
		ID:          newResponsesID(),
		Object:      "response",
		CreatedAt:   time.Now().Unix(),
		Model:       respModel,
		Status:      responsesStatusFor(comp.FinishReason),
		Output:      responsesOutputFromAssistant(asst),
		OutputText:  asst.Content,
		Usage:       responsesUsageFrom(comp.Usage),
		ServiceTier: setup.serviceTier.echo(comp.ServiceTier),
	}
	if comp.FinishReason == "length" {
		resp.IncompleteDetails = &responsesIncomplete{Reason: "max_output_tokens"}
	} else if blocked {
		resp.Status = "incomplete"
		resp.IncompleteDetails = &responsesIncomplete{Reason: deniedGuardIncompleteReason}
	} else if comp.FinishReason == "content_filter" {
		resp.IncompleteDetails = &responsesIncomplete{Reason: "content_filter"}
	}
	if setup.restoreContinuation.blocked {
		resp.Status = "incomplete"
		resp.IncompleteDetails = &responsesIncomplete{Reason: responsesRestoreIncompleteReason}
	}
	for i := range turnAdjs {
		AttachOperatorRemedyMetadata(&turnAdjs[i])
	}
	SetOperatorRemedyHeaders(w, turnAdjs)
	if len(turnAdjs) > 0 || len(resultAdmissions) > 0 {
		resp.Fak = &FakExt{Adjudications: turnAdjs, ResultAdmissions: resultAdmissions}
	}
	setup.persistResponse(resp, asst)
	if setup.req.Stream {
		s.writeResponsesStream(w, resp)
	} else {
		writeJSON(w, http.StatusOK, resp)
	}
}

func (s *Server) handleResponses(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) || s.checkWarmupPending(w) {
		return
	}
	// One EP release covers the whole HTTP turn including denial recovery (#5528).
	releaseEPFanout, waitEPFanout, ok := s.prepareChatEPFanout(w, r, epRouteResponses)
	if !ok {
		return
	}
	defer waitEPFanout()

	r, setup, ok := s.prepareResponsesTurn(w, r, releaseEPFanout)
	if !ok {
		return
	}
	var continuationBase []agent.Message
	setup.persistResponse = func(resp responsesResponse, asst agent.Message) {
		if !setup.storeResponse || r.Context().Err() != nil {
			return
		}
		snapshot, _ := json.Marshal(resp)
		stored := append(continuationBase, asst)
		_ = s.responsesContinuationState().PutResponse(resp.ID, setup.owner, stored, snapshot, time.Now())
	}

	ctx, reqTrace, messages, sessionTurn, admitted := s.admitServedRequest(w, r, setup.messages)
	defer sessionTurn.complete()
	if !admitted {
		return
	}
	ctx = s.withToolCallParseObserver(ctx)
	ctx = context.WithValue(ctx, responsesRestoreContextKey{}, setup.restoreContinuation)
	admissionMessages, admissionCurrentOffset := responsesContinuationAdmissionProjection(setup.priorMessages, setup.currentMessages)
	resultAdmissions, err := s.admitInboundResults(ctx, admissionMessages, setup.tools, reqTrace)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "upstream cache invalidation failed")
		return
	}
	setup.currentMessages = cloneResponsesMessages(admissionMessages[admissionCurrentOffset:])
	settleResponsesContinuationResults(messages, setup.currentMessages)
	if setup.storeResponse {
		continuationBase = append(cloneResponsesMessages(setup.priorMessages), setup.currentMessages...)
	}
	if len(messages) > 0 {
		messages = CanonicalizePromptOrder(messages)
	}
	if len(setup.tools) > 1 {
		setup.tools = CanonicalizeToolDefs(setup.tools)
	}
	if note := lowInfoReceiptFuseNote(resultAdmissions); note != "" {
		asst := agent.Message{Role: agent.RoleAssistant, Content: note}
		resp := responsesResponse{
			ID:          newResponsesID(),
			Object:      "response",
			CreatedAt:   time.Now().Unix(),
			Model:       setup.reqModel,
			Status:      "completed",
			Output:      responsesOutputFromAssistant(asst),
			OutputText:  note,
			Usage:       responsesUsage{},
			ServiceTier: setup.serviceTier.echo(""),
			Fak:         fakExtFrom(nil, resultAdmissions),
		}
		setup.persistResponse(resp, asst)
		if setup.req.Stream {
			s.writeResponsesStream(w, resp)
		} else {
			writeJSON(w, http.StatusOK, resp)
		}
		return
	}

	if !s.chatToolResultElideOff {
		messages = s.maybeElideResponsesToolResults(reqTrace, messages, setup.restoreToolName)
	}
	elisionsCount := 0
	for _, m := range messages {
		if strings.Contains(m.Content, "...[fak: tool output elided") {
			elisionsCount++
		}
	}
	if elisionsCount > 0 {
		w.Header().Set(ResponsesElisionsHeader, strconv.Itoa(elisionsCount))
	}
	if s.compactHistoryBudget > 0 {
		casPut := func(body []byte) string {
			sum := sha256.Sum256(body)
			digest := hex.EncodeToString(sum[:])
			excerpt := strings.TrimSpace(string(body))
			if len(excerpt) > 160 {
				excerpt = excerpt[:160]
			}
			s.stashRestore(reqTrace, digest, excerpt, body)
			s.stashRestore(reqTrace, "sha256:"+digest, excerpt, body)
			if len(body) >= responsesCASThreshold {
				s.persistRestoreCAS(digest, body)
			}
			return digest
		}
		if compacted, outcome, err := agent.CompactResponsesMessages(messages, s.compactHistoryBudget, casPut); err == nil && outcome.ShedTurns > 0 {
			messages = compacted
		}
	}

	var subturnRawInput json.RawMessage
	if len(messages) == 0 {
		subturnRawInput = setup.req.Input
	}
	if shouldYield, estTokens, toolCalls := shouldYieldResponsesSubturn(messages, setup.tools, subturnRawInput); shouldYield {
		if s.logf != nil {
			s.logf("gateway: responses sub-turn yield valve activated: est_tokens=%d tool_calls=%d trace_id=%s", estTokens, toolCalls, reqTrace)
		}
		w.Header().Set(SubturnYieldHeader, "true")
		resp := makeSubturnYieldResponse(setup.reqModel, resultAdmissions)
		resp.ID = newResponsesID()
		resp.ServiceTier = setup.serviceTier.echo("")
		setup.persistResponse(resp, responsesAssistantMessage(resp))
		if setup.req.Stream {
			s.writeResponsesStream(w, resp)
		} else {
			writeJSON(w, http.StatusOK, resp)
		}
		return
	}

	for i := 0; i < len(messages); i++ {
		if messages[i].Role == agent.RoleAssistant {
			messages[i].ReasoningContent = ""
		}
	}

	var reasoningEffort string
	if setup.req.Reasoning != nil {
		reasoningEffort = strings.ToLower(strings.TrimSpace(setup.req.Reasoning.Effort))
	}
	sampleOpts := setup.serviceTier.appendSampleOpt([]agent.SampleOpt{
		agent.WithModel(setup.reqModel),
		agent.WithMaxTokens(sessionTurn.maxTokensFor(setup.req.MaxOutputTokens)),
		agent.WithClientTemperature(setup.req.Temperature),
		agent.WithTopP(setup.req.TopP),
		agent.WithResponseFormat(setup.responseFormat),
		agent.WithToolChoice(setup.req.ToolChoice),
		agent.WithReasoningEffort(reasoningEffort),
	})

	began := time.Now()
	if setup.req.Stream {
		if s.streamResponsesLive(ctx, w, setup.reqModel, reqTrace, sessionTurn, resultAdmissions, responsesLiveTurn{
			messages:    messages,
			tools:       setup.tools,
			sampleOpts:  sampleOpts,
			serviceTier: setup.serviceTier,
		}, setup.restoreContinuation, setup.persistResponse) {
			return
		}
	}
	comp, err := s.completeServed(ctx, sessionTurn, messages, setup.tools, sampleOpts...)
	if err != nil {
		s.renderTurnDebugError(reqTrace, "openai_responses", err, time.Since(began))
		s.logf("gateway: upstream model error: %v", err)
		s.emitResponsesTerminalReceipt(r, reqTrace, err)
		s.writeUpstreamErr(w, err)
		return
	}
	s.finishResponsesTurn(w, r, ctx, setup, reqTrace, sessionTurn, comp, messages, sampleOpts, resultAdmissions, began)
}

func newResponsesID() string {
	var entropy [16]byte
	if _, err := rand.Read(entropy[:]); err == nil {
		return "resp_fak_" + hex.EncodeToString(entropy[:])
	}
	// crypto/rand failure is exceptional; the monotonic process timestamp remains
	// reject-on-duplicate at insertion, so it cannot overwrite an existing response.
	return "resp_fak_" + itoa(uint64(time.Now().UnixNano()))
}

func responsesAssistantMessage(resp responsesResponse) agent.Message {
	out := agent.Message{Role: agent.RoleAssistant, Content: resp.OutputText}
	for _, item := range resp.Output {
		if item.Type != "function_call" {
			continue
		}
		out.ToolCalls = append(out.ToolCalls, agent.ToolCall{
			ID:   item.CallID,
			Type: "function",
			Function: agent.Func{
				Name: item.Name, Namespace: item.Namespace, Arguments: item.Arguments,
			},
		})
	}
	return out
}

// responsesContinuationAdmissionProjection supplies historical assistant calls for
// call-ID origin lookup and the current input for admission. Historical tool results
// are deliberately absent, so their admission effects cannot run twice.
func responsesContinuationAdmissionProjection(prior, current []agent.Message) ([]agent.Message, int) {
	needed := make(map[string]struct{})
	for _, message := range current {
		if message.Role == agent.RoleTool && message.ToolCallID != "" {
			needed[message.ToolCallID] = struct{}{}
		}
	}
	history := make([]agent.Message, 0, len(needed))
	// Walk newest-first so a reused call ID binds to its nearest historical origin.
	for i := len(prior) - 1; i >= 0 && len(needed) > 0; i-- {
		message := prior[i]
		if message.Role != agent.RoleAssistant {
			continue
		}
		var calls []agent.ToolCall
		for _, call := range message.ToolCalls {
			if _, ok := needed[call.ID]; !ok {
				continue
			}
			calls = append(calls, call)
			delete(needed, call.ID)
		}
		if len(calls) > 0 {
			message.ToolCalls = calls
			history = append(history, cloneResponsesMessages([]agent.Message{message})[0])
		}
	}
	projection := make([]agent.Message, len(history), len(history)+len(current))
	for i := range history {
		projection[len(history)-1-i] = history[i]
	}
	offset := len(history)
	projection = append(projection, cloneResponsesMessages(current)...)
	return projection, offset
}

// settleResponsesContinuationResults carries admission rewrites into the authoritative
// model input while preserving any budget/coherence seed inserted during request admit.
func settleResponsesContinuationResults(messages, current []agent.Message) {
	used := make([]bool, len(messages))
	for currentIndex := len(current) - 1; currentIndex >= 0; currentIndex-- {
		settled := current[currentIndex]
		if settled.Role != agent.RoleTool {
			continue
		}
		for i := len(messages) - 1; i >= 0; i-- {
			if used[i] || messages[i].Role != agent.RoleTool || messages[i].ToolCallID != settled.ToolCallID {
				continue
			}
			messages[i] = cloneResponsesMessages([]agent.Message{settled})[0]
			used[i] = true
			break
		}
	}
}

// decodeResponsesInput folds the Responses `input` (a bare string OR an array of
// typed input items) plus the top-level `instructions` into the gateway's
// []agent.Message. A bare string is one user message. An array is walked item by
// item: a `message` becomes a role-tagged message with its content parts flattened;
// a `function_call` is folded into an assistant message's ToolCalls; a
// `function_call_output` becomes a RoleTool message keyed by call_id (so
// admitInboundResults screens it like any other inbound tool result); an unknown
// type is skipped (drop-in tolerance). `instructions`, when present, is prepended as
// a leading RoleSystem message — the Responses analogue of the chat system turn.
func decodeResponsesInput(raw json.RawMessage, instructions string) ([]agent.Message, error) {
	var msgs []agent.Message
	if instructions != "" {
		msgs = append(msgs, agent.Message{Role: agent.RoleSystem, Content: instructions})
	}

	b := trimLeadingWS(raw)
	if len(b) == 0 {
		return msgs, nil
	}
	switch b[0] {
	case '"':
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return nil, err
		}
		if s != "" {
			msgs = append(msgs, agent.Message{Role: agent.RoleUser, Content: s})
		}
		return msgs, nil
	case '[':
		var items []responsesInputItem
		if err := json.Unmarshal(raw, &items); err != nil {
			return nil, err
		}
		for _, it := range items {
			switch it.Type {
			case "message", "": // a bare item with a role+content is a message
				if it.Role == "" || len(it.Content) == 0 {
					continue
				}
				msgs = append(msgs, agent.Message{
					Role:    responsesRole(it.Role),
					Content: responsesContentText(it.Content, it.Role),
				})
			case "reasoning", "thought":
				// Ephemeral chain-of-thought tokens: explicitly drop from conversation history.
				continue
			case "function_call":
				// An assistant tool call the client is echoing back into context.
				id := it.CallID
				if id == "" {
					id = it.ID
				}
				msgs = append(msgs, agent.Message{
					Role: agent.RoleAssistant,
					ToolCalls: []agent.ToolCall{{
						ID:       id,
						Type:     "function",
						Function: agent.Func{Name: it.Name, Namespace: it.Namespace, Arguments: it.Arguments},
					}},
				})
			case "function_call_output":
				// A tool RESULT the client executed — normalize the Responses wire's
				// documented string|input_text union, then send the canonical bytes through
				// the same result-side floor. Representation skew may degrade safely; policy
				// and malformed content still fail closed.
				output, err := decodeResponsesFunctionCallOutput(it.Output)
				if err != nil {
					return nil, err
				}
				msgs = append(msgs, agent.Message{
					Role:       agent.RoleTool,
					ToolCallID: it.CallID,
					Content:    output,
				})
			default:
				// Unknown item type (reasoning, image, etc.) — skip rather than 400, so a
				// richer client degrades to a text+tools turn instead of being rejected.
			}
		}
		return msgs, nil
	default:
		return nil, errInvalidInput
	}
}

// errInvalidInput is the 400 cause when `input` is neither a string nor an array.
var errInvalidInput = errInput("input must be a string or an array of input items")

type errInput string

func (e errInput) Error() string { return string(e) }

const (
	// Codex currently emits a short list of textual MCP result parts. Keep that
	// compatibility path finite even when a hostile client sends tiny fragments.
	maxResponsesFunctionOutputParts = 256
	// The route-level transcript limit is the compatibility ceiling for a single
	// decoded tool result too; no valid HTTP request can exceed it.
	maxResponsesFunctionOutputBytes = maxTranscriptBody
)

type responsesFunctionOutputPart struct {
	Type string  `json:"type"`
	Text *string `json:"text,omitempty"`
}

// decodeResponsesFunctionCallOutput normalizes the Responses output union without
// weakening result admission. Legacy strings retain their exact decoded value.
// Structured output accepts only textual input-content parts; image, file, unknown,
// and malformed parts are refused instead of silently disappearing before the
// result-side policy sees them.
func decodeResponsesFunctionCallOutput(raw json.RawMessage) (string, error) {
	b := trimLeadingWS(raw)
	if len(b) == 0 {
		return "", errInput("function_call_output.output is required")
	}
	switch b[0] {
	case '"':
		var output string
		if err := json.Unmarshal(raw, &output); err != nil {
			return "", errInput("function_call_output.output string is malformed: " + err.Error())
		}
		if len(output) > maxResponsesFunctionOutputBytes {
			return "", errInput(fmt.Sprintf("function_call_output.output exceeds the %d-byte limit", maxResponsesFunctionOutputBytes))
		}
		return output, nil
	case '[':
		var parts []responsesFunctionOutputPart
		if err := json.Unmarshal(raw, &parts); err != nil {
			return "", errInput("function_call_output.output content array is malformed: " + err.Error())
		}
		if len(parts) == 0 {
			return "", errInput("function_call_output.output content array must not be empty")
		}
		if len(parts) > maxResponsesFunctionOutputParts {
			return "", errInput(fmt.Sprintf("function_call_output.output has too many content parts (maximum %d)", maxResponsesFunctionOutputParts))
		}
		var output strings.Builder
		for i, part := range parts {
			if part.Type == "" {
				return "", errInput(fmt.Sprintf("function_call_output.output[%d] content type is required", i))
			}
			if part.Type != "input_text" {
				return "", errInput(fmt.Sprintf("function_call_output.output[%d] has unsupported content type %q", i, part.Type))
			}
			if part.Text == nil {
				return "", errInput(fmt.Sprintf("function_call_output.output[%d].input_text.text is required", i))
			}
			separatorBytes := 0
			if i > 0 {
				separatorBytes = 1
			}
			if len(*part.Text) > maxResponsesFunctionOutputBytes-output.Len()-separatorBytes {
				return "", errInput(fmt.Sprintf("function_call_output.output exceeds the %d-byte limit", maxResponsesFunctionOutputBytes))
			}
			if separatorBytes != 0 {
				output.WriteByte('\n')
			}
			output.WriteString(*part.Text)
		}
		return output.String(), nil
	default:
		return "", errInput("function_call_output.output must be a string or an array of content parts")
	}
}

// responsesContentText flattens a Responses message item's `content` (a bare string
// OR an array of typed parts: input_text / output_text / text) to a single string.
// The chat wire's agent.contentPartText does NOT recognize the Responses-specific
// `input_text`/`output_text` part types, so this wire needs its own part flattener
// or user/assistant content silently drops.
func responsesContentText(raw json.RawMessage, role ...string) string {
	b := trimLeadingWS(raw)
	if len(b) == 0 {
		return ""
	}
	var text string
	if b[0] == '"' {
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			text = s
		}
	} else if b[0] == '[' {
		var parts []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		if err := json.Unmarshal(raw, &parts); err == nil {
			out := make([]byte, 0, 64)
			for _, p := range parts {
				// input_text / output_text / text all carry the human-readable text in `text`.
				if p.Text == "" {
					continue
				}
				if len(out) > 0 {
					out = append(out, '\n')
				}
				out = append(out, p.Text...)
			}
			text = string(out)
		}
	}
	if len(role) > 0 && responsesRole(role[0]) == agent.RoleAssistant {
		text = stripReasoningTags(text)
	}
	return text
}

func stripReasoningTags(s string) string {
	s = agent.StripReasoning(s)
	s = stripTagBlock(s, "<thought>", "</thought>")
	return strings.TrimSpace(s)
}

func stripTagBlock(s, openTag, closeTag string) string {
	lower := strings.ToLower(s)
	openLen := len(openTag)
	closeLen := len(closeTag)
	if !strings.Contains(lower, openTag) {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	for {
		open := strings.Index(lower, openTag)
		if open < 0 {
			b.WriteString(s)
			break
		}
		b.WriteString(s[:open])
		rest := lower[open+openLen:]
		closeIdx := strings.Index(rest, closeTag)
		if closeIdx < 0 {
			// unclosed tag: drop to end of string
			break
		}
		consumed := open + openLen + closeIdx + closeLen
		s = s[consumed:]
		lower = lower[consumed:]
	}
	res := b.String()
	for strings.Contains(res, "\n\n\n") {
		res = strings.ReplaceAll(res, "\n\n\n", "\n\n")
	}
	return strings.TrimSpace(res)
}

// responsesRole maps a Responses message role to the gateway's internal role. The
// Responses wire uses developer/system/user/assistant; `developer` is the Responses
// rename of the system instruction channel, so it folds to RoleSystem.
func responsesRole(role string) string {
	switch role {
	case "system", "developer":
		return agent.RoleSystem
	case "assistant":
		return agent.RoleAssistant
	case "tool":
		return agent.RoleTool
	default:
		return agent.RoleUser
	}
}

const (
	mcpLegacyPrefix = "mcp__fak__"
	mcpCanonPrefix  = "mcp__fak" + "_guard__"
)

// determineResponsesRestoreTool inspects req.Tools to determine the restore tool name
// and whether a context restore tool is already present in the tool list.
func determineResponsesRestoreTool(tools []responsesTool) (restoreToolName string, present bool) {
	for _, t := range tools {
		if t.Name == "mcp__fak_guard__fak_context_restore" {
			return "mcp__fak_guard__fak_context_restore", true
		}
	}
	for _, t := range tools {
		if t.Name == "mcp__fak__fak_context_restore" {
			return "mcp__fak__fak_context_restore", true
		}
	}
	for _, t := range tools {
		if t.Name == "fak_context_restore" {
			return "fak_context_restore", true
		}
	}
	for _, t := range tools {
		if strings.HasPrefix(t.Name, "mcp__fak_guard__") {
			return "mcp__fak_guard__fak_context_restore", false
		}
	}
	return "mcp__fak__fak_context_restore", false
}

// normalizeServingToolDefs folds one dialect's decoded tool declarations into the
// gateway's single serving-input contract, so every mounted HTTP dialect hands the
// served core the same folded catalog instead of each route keeping its own ad-hoc
// cleanup pass. Closed contract (pinned by TestDialectToolNormalizationParity):
//   - non-function carriers (Responses custom/freeform/web_search) pass through
//     untouched — they carry no function name for adjudication to gate;
//   - function entries with an empty name drop (a declaration that names no tool
//     carries nothing for the capability floor to check);
//   - an MCP legacy mcp__fak__X entry drops when its canonical mcp__fak_guard__X
//     counterpart is present anywhere in the same catalog, regardless of order —
//     the canonical guard namespace wins;
//   - exact duplicate function names keep the FIRST occurrence only, so the
//     served core never sees two capabilities under one name.
//
// Dialect-specific CAPABILITY checks stay distinct: this fold normalizes the
// serving input; it does not adjudicate any tool.
func normalizeServingToolDefs(defs []agent.ToolDef) []agent.ToolDef {
	if len(defs) == 0 {
		return nil
	}
	hasCanon := make(map[string]bool)
	for _, d := range defs {
		if d.Type == "function" && strings.HasPrefix(d.Function.Name, mcpCanonPrefix) {
			hasCanon[strings.TrimPrefix(d.Function.Name, mcpCanonPrefix)] = true
		}
	}
	out := make([]agent.ToolDef, 0, len(defs))
	seen := make(map[string]bool)
	for _, d := range defs {
		if d.Type != "function" {
			out = append(out, d)
			continue
		}
		if d.Function.Name == "" {
			continue
		}
		if strings.HasPrefix(d.Function.Name, mcpLegacyPrefix) {
			toolName := strings.TrimPrefix(d.Function.Name, mcpLegacyPrefix)
			if hasCanon[toolName] {
				// Suppress legacy tool when canonical definition is present.
				continue
			}
		}
		if seen[d.Function.Name] {
			continue
		}
		seen[d.Function.Name] = true
		out = append(out, d)
	}
	return out
}

// responsesToolsToToolDefs maps the Responses wire tool shape onto agent.ToolDef
// (the nested chat shape) so the planner sees one canonical catalog. A non-function
// tool (web_search, file_search, custom, ...) is carried as an opaque ResponsesWire
// entry rather than 400'd: fak adjudicates FUNCTION tool calls, and only a Responses
// upstream can execute the rest. The mapping is pure wire-shape translation; the
// serving-input fold (empty-name drop, dedupe, MCP legacy/canonical collapse) runs
// once in normalizeServingToolDefs, shared with the other mounted dialects.
func responsesToolsToToolDefs(tools []responsesTool) []agent.ToolDef {
	if len(tools) == 0 {
		return nil
	}
	mapped := make([]agent.ToolDef, 0, len(tools))
	for _, t := range tools {
		if t.Type != "function" {
			mapped = append(mapped, agent.ToolDef{Type: t.Type, ResponsesWire: append(json.RawMessage(nil), t.raw...)})
			continue
		}
		mapped = append(mapped, agent.ToolDef{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.Parameters,
			},
		})
	}
	return normalizeServingToolDefs(mapped)
}

const reservedGuardBanner = "[fak] BLOCKED_BY_GUARD"

// demoteReservedGuardBanner keeps kernel terminal receipts distinguishable from model
// prose. BLOCKED_BY_GUARD is emitted only by blockedResponsesCompletion after the
// kernel has indexed real denied call IDs. If an upstream model writes the same reserved
// prefix in ordinary assistant content, mark it untrusted before it reaches the client;
// otherwise invented call IDs can masquerade as a kernel receipt and falsely stop the
// managed harness (#6810).
func demoteReservedGuardBanner(text string) string {
	if !strings.Contains(text, reservedGuardBanner) {
		return text
	}
	return strings.ReplaceAll(text, reservedGuardBanner, "[model text; not a fak receipt] BLOCKED_BY_GUARD")
}

// responsesOutputFromAssistant renders the adjudicated assistant turn into Responses
// output items: a `message` item carrying the assistant prose as an output_text part
// (emitted when there is any content), followed by one `function_call` item per KEPT
// tool call. A TRANSFORM-repaired call's Arguments already carry the kernel's
// canonical bytes (adjudicateProposed rewrote them in place), so the client runs the
// repaired form. call_id is the tool call's id so the client can match its next
// function_call_output to it.
func responsesOutputFromAssistant(asst agent.Message) []responsesOutputItem {
	out := make([]responsesOutputItem, 0, 1+len(asst.ToolCalls))
	if asst.Content != "" {
		asst.Content = demoteReservedGuardBanner(asst.Content)
		out = append(out, responsesOutputItem{
			Type:   "message",
			Role:   agent.RoleAssistant,
			Status: "completed",
			Content: []responsesContentPart{{
				Type: "output_text",
				Text: asst.Content,
			}},
		})
	}
	for _, tc := range asst.ToolCalls {
		args := tc.Function.Arguments
		if args == "" {
			args = "{}"
		}
		out = append(out, responsesOutputItem{
			Type:      "function_call",
			ID:        tc.ID,
			CallID:    tc.ID,
			Name:      tc.Function.Name,
			Namespace: tc.Function.Namespace,
			Arguments: args,
			Status:    "completed",
		})
	}
	return out
}

func lowInfoReceiptFuseNote(adms []ResultAdmission) string {
	for _, adm := range adms {
		if adm.Livelock == nil || adm.Livelock.Reason != lowInfoReceiptReason {
			continue
		}
		return "[fak] stopped repeated low-information tool-result loop: " +
			adm.Livelock.Event + " repeat=" + itoa(uint64(adm.Livelock.RepeatCount)) +
			" repeated_result=" + resultToolLabel(adm) + "@" + adm.ResultDigest +
			". Stop calling " + resultToolLabel(adm) + " until effect-capable work changes state; continue from the existing state or ask for operator input."
	}
	return ""
}

// responsesStatusFor maps the planner finish reason to a Responses status. A turn
// truncated by the output-token ceiling or provider content filter is `incomplete`;
// other finish reasons retain their existing `completed` mapping.
func responsesStatusFor(finishReason string) string {
	if finishReason == "length" || finishReason == "content_filter" {
		return "incomplete"
	}
	return "completed"
}

// validateResponsesSampling enforces the Responses sampling-param contract on
// ingress, mirroring validateSampling on the chat wire but naming the Responses
// field (`max_output_tokens`). It returns the first invalid field's 400 message, or
// "" when every present field is in range. As on the chat wire, 0 is NOT rejected
// (an omitted omitempty int and an explicit 0 are indistinguishable and both fall
// through to the planner default); only impossible values (negatives, out-of-band
// floats) are caught.
func validateResponsesSampling(req ResponsesRequest) string {
	if req.MaxOutputTokens < 0 {
		return "max_output_tokens: must be a positive integer"
	}
	return validateSamplingRanges(req.Temperature, req.TopP)
}

// responsesTextResponseFormat inverts agent.responsesText: json_schema members move
// back under a `json_schema` wrapper with their raw bytes intact, so the shared schema
// caps measure what the client sent; other non-text types pass through verbatim. nil
// with ok is the ordinary route; !ok is a malformed envelope.
func responsesTextResponseFormat(raw json.RawMessage) (json.RawMessage, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, true
	}
	if trimmed[0] != '{' {
		return nil, false
	}
	var text struct {
		Format json.RawMessage `json:"format"`
	}
	if json.Unmarshal(trimmed, &text) != nil {
		return nil, false
	}
	format := bytes.TrimSpace(text.Format)
	if len(format) == 0 || bytes.Equal(format, []byte("null")) {
		return nil, true
	}
	var members map[string]json.RawMessage
	if format[0] != '{' || json.Unmarshal(format, &members) != nil {
		return nil, false
	}
	var typ string
	if json.Unmarshal(members["type"], &typ) != nil || strings.TrimSpace(typ) == "" {
		return nil, false
	}
	if typ == "text" {
		return nil, true
	}
	if typ != "json_schema" {
		return append(json.RawMessage(nil), format...), true
	}
	keys := make([]string, 0, len(members))
	for key := range members {
		if key != "type" {
			keys = append(keys, key)
		}
	}
	sort.Strings(keys)
	var out bytes.Buffer
	out.WriteString(`{"type":"json_schema","json_schema":{`)
	for i, key := range keys {
		if i > 0 {
			out.WriteByte(',')
		}
		name, _ := json.Marshal(key)
		out.Write(name)
		out.WriteByte(':')
		out.Write(members[key])
	}
	out.WriteString(`}}`)
	return out.Bytes(), true
}

// trimLeadingWS returns raw with leading JSON whitespace stripped, so a caller can
// branch on the first significant byte (the string|array union discriminator). It
// mirrors the inline whitespace skip in rawArgs/normalizeStop.
func trimLeadingWS(raw json.RawMessage) []byte {
	b := []byte(raw)
	i := 0
	for i < len(b) && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r') {
		i++
	}
	return b[i:]
}

func (s *Server) isForceResponsesStream() bool {
	if s == nil || s.planner == nil {
		return false
	}
	if hp, ok := s.planner.(*agent.HTTPPlanner); ok {
		return hp.ForceResponsesStream
	}
	if frs, ok := s.planner.(interface{ IsForceResponsesStream() bool }); ok {
		return frs.IsForceResponsesStream()
	}
	return false
}

// isUnsupportedChatGPTModel reports whether model cannot be served by OpenAI's ChatGPT
// backend (such as non-OpenAI model families or unsupported slugs like gpt-5.3-codex).
func isUnsupportedChatGPTModel(model string) bool {
	m := strings.ToLower(strings.TrimSpace(model))
	if m == "" {
		return false
	}
	if strings.HasPrefix(m, "openai/") {
		m = strings.TrimPrefix(m, "openai/")
	}
	for _, prefix := range []string{"gemini", "claude", "qwen", "glm", "llama", "deepseek", "mistral", "gemma"} {
		if strings.HasPrefix(m, prefix) {
			return true
		}
	}
	if m == "gpt-5.3-codex" || m == "gpt-5.3" {
		return true
	}
	return false
}

// SetPlanner sets the active chat planner for the gateway server.
func (s *Server) SetPlanner(p agent.Planner) {
	if s != nil {
		s.planner = p
	}
}

// Planner returns the active chat planner.
func (s *Server) Planner() agent.Planner {
	if s == nil {
		return nil
	}
	return s.planner
}

// emitResponsesTerminalReceipt emits ONE terminal UpstreamFailureReceipt when a served
// Responses turn fails at the GATEWAY boundary with a failure the transport observer could
// NOT have witnessed (#11567). The transport observer (upstream_observe.go) records
// transport round-trip errors, provider HTTP >= 400 statuses, and mid-body read errors —
// every failure that has a transport-layer counterpart. But an upstream that answers
// HTTP 200 and then yields an unusable completion (empty choices, undecodable body) fails
// ABOVE the transport, so it left counters incremented by writeUpstreamErr with NO receipt
// at all: a live guard showed 97 upstream errors classified "other" and a journal carrying
// no terminal receipt for them. This closes that gap, without double-emitting: it fires
// ONLY for an UNCLASSIFIED (upstreamErrorKind == "other") failure, i.e. exactly the class
// with no transport witness, so a provider status / unreachable / stalled / in-kernel
// failure keeps its single existing observation. Sanitized and bounded like every receipt.
func (s *Server) emitResponsesTerminalReceipt(r *http.Request, reqTrace string, err error) {
	if s == nil || s.upstreamFailureObserver == nil || err == nil {
		return
	}
	if upstreamErrorKind(err) != "other" {
		return
	}
	rec := UpstreamFailureReceipt{
		EmittingLayer: "gateway",
		Method:        http.MethodPost,
		PathClass:     "/v1/responses",
		Outcome:       "terminal",
		Confidence:    "high",
		Evidence:      "gateway terminal failure above the transport (2xx response, unusable completion)",
		Cause:         boundedCause(err.Error()),
		TraceID:       reqTrace,
	}
	if r != nil {
		rec.Method, rec.PathClass = r.Method, "/v1/responses"
		rec.SessionID, rec.CallID = boundedHeader(r.Header, "X-Fak-Session-Id"), boundedHeader(r.Header, "X-Fak-Call-Id")
		if rec.TraceID == "" {
			rec.TraceID = boundedHeader(r.Header, "Traceparent")
		}
	}
	s.upstreamFailureObserver(rec)
}

// refuseForcedHostedTool writes a 400 when tool_choice forces a provider-hosted tool
// and the selected upstream is not the Responses wire, which is the only wire that
// can execute it. An optional hosted tool is left alone: the model may simply not
// call it.
func (s *Server) refuseForcedHostedTool(w http.ResponseWriter, r *http.Request, toolChoice json.RawMessage) bool {
	typ := forcedHostedToolType(toolChoice)
	if typ == "" {
		return false
	}
	if provider, ok := plannerWireProvider(s.chatPlanner(r.Context())); ok && provider == agent.ProviderOpenAIResponses {
		return false
	}
	writeErrCode(w, http.StatusBadRequest, "hosted_tool_unsupported",
		"tool_choice forces hosted tool type \""+typ+"\", which the selected upstream cannot execute")
	return true
}

// forcedHostedToolType returns the hosted tool type a tool_choice object forces, or
// "" when tool_choice is absent, a mode string, or names a function tool.
func forcedHostedToolType(toolChoice json.RawMessage) string {
	var choice struct {
		Type string `json:"type"`
	}
	if len(toolChoice) == 0 || json.Unmarshal(toolChoice, &choice) != nil {
		return ""
	}
	if !agent.IsHostedToolType(choice.Type) {
		return ""
	}
	return choice.Type
}
