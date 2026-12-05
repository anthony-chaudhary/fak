package gateway

import (
	"context"
	"errors"
	"net/http"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type responsesLiveGate interface {
	ResponsesWireStreamsLive(provider agent.Provider, streamGate bool) bool
}

func plannerWireProvider(p agent.Planner) (agent.Provider, bool) {
	if hp, isHTTP := p.(*agent.HTTPPlanner); isHTTP {
		return hp.Provider, true
	}
	type providerHolder interface{ Provider() agent.Provider }
	if ph, hasMethod := p.(providerHolder); hasMethod {
		return ph.Provider(), true
	}
	return "", false
}

func plannerForcesResponsesStream(planner agent.Planner) bool {
	if hp, ok := planner.(*agent.HTTPPlanner); ok {
		return hp.ForceResponsesStream
	}
	if frs, ok := planner.(interface{ IsForceResponsesStream() bool }); ok {
		return frs.IsForceResponsesStream()
	}
	return false
}

type responsesLiveTurn struct {
	messages   []agent.Message
	tools      []agent.ToolDef
	sampleOpts []agent.SampleOpt
	// serviceTier only shapes the echo; sampleOpts already carries the forward.
	serviceTier clientServiceTier
}

type responsesLiveEvent struct {
	Type           string            `json:"type"`
	SequenceNumber int               `json:"sequence_number"`
	Response       responsesResponse `json:"response"`
}

type responsesLiveItemEvent struct {
	Type           string              `json:"type"`
	SequenceNumber int                 `json:"sequence_number"`
	OutputIndex    int                 `json:"output_index"`
	Item           responsesOutputItem `json:"item"`
}

type responsesLiveTextDeltaEvent struct {
	Type           string `json:"type"`
	SequenceNumber int    `json:"sequence_number"`
	OutputIndex    int    `json:"output_index"`
	ContentIndex   int    `json:"content_index"`
	Delta          string `json:"delta"`
}

type responsesLiveTextDoneEvent struct {
	Type           string `json:"type"`
	SequenceNumber int    `json:"sequence_number"`
	OutputIndex    int    `json:"output_index"`
	ContentIndex   int    `json:"content_index"`
	Text           string `json:"text"`
}

type responsesLiveCallArgsDeltaEvent struct {
	Type           string `json:"type"`
	SequenceNumber int    `json:"sequence_number"`
	OutputIndex    int    `json:"output_index"`
	CallID         string `json:"call_id"`
	Delta          string `json:"delta"`
}

type responsesLiveCallArgsDoneEvent struct {
	Type           string `json:"type"`
	SequenceNumber int    `json:"sequence_number"`
	OutputIndex    int    `json:"output_index"`
	CallID         string `json:"call_id"`
	Arguments      string `json:"arguments"`
}

type responsesLiveWriter struct {
	w            http.ResponseWriter
	cancelLive   context.CancelFunc
	writeCtrl    *liveChatWriteControl
	createdID    string
	createdAt    int64
	reqModel     string
	started      bool
	nextSeq      int
	writeFailure error
	itemOpened   bool
	messageItem  responsesOutputItem
}

func newResponsesLiveWriter(w http.ResponseWriter, cancelLive context.CancelFunc, writeCtrl *liveChatWriteControl, reqModel string) *responsesLiveWriter {
	return &responsesLiveWriter{
		w:          w,
		cancelLive: cancelLive,
		writeCtrl:  writeCtrl,
		createdID:  newResponsesID(),
		createdAt:  time.Now().Unix(),
		reqModel:   reqModel,
		messageItem: responsesOutputItem{
			Type:   "message",
			ID:     "msg_fak_live_0",
			Status: "in_progress",
			Role:   agent.RoleAssistant,
			Content: []responsesContentPart{
				{Type: "output_text", Text: ""},
			},
		},
	}
}

func (rw *responsesLiveWriter) send(event string, data any) {
	if rw.writeFailure != nil {
		return
	}
	if rw.writeCtrl != nil {
		if err := rw.writeCtrl.arm(); err != nil {
			rw.writeFailure = err
			rw.cancelLive()
			return
		}
	}
	rw.writeFailure = writeSSEEvent(rw.w, event, data)
	if rw.writeCtrl != nil {
		if cerr := rw.writeCtrl.clear(); cerr != nil && rw.writeFailure == nil {
			rw.writeFailure = cerr
		}
	}
	if rw.writeFailure != nil {
		rw.cancelLive()
	}
}

func (rw *responsesLiveWriter) start() {
	if rw.started {
		return
	}
	rw.started = true
	h := rw.w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("X-Accel-Buffering", "no")
	rw.w.WriteHeader(http.StatusOK)
	rw.send("response.created", responsesLiveEvent{
		Type:           "response.created",
		SequenceNumber: rw.nextSeq,
		Response: responsesResponse{
			ID:        rw.createdID,
			Object:    "response",
			CreatedAt: rw.createdAt,
			Model:     rw.reqModel,
			Status:    "in_progress",
			Output:    []responsesOutputItem{},
			Usage:     responsesUsage{},
		},
	})
	rw.nextSeq++
}

func (rw *responsesLiveWriter) emitResponseFailed() {
	rw.send("response.failed", responsesLiveEvent{
		Type:           "response.failed",
		SequenceNumber: rw.nextSeq,
		Response: responsesResponse{
			ID:        rw.createdID,
			Object:    "response",
			CreatedAt: rw.createdAt,
			Model:     rw.reqModel,
			Status:    "failed",
			Output:    []responsesOutputItem{},
			Usage:     responsesUsage{},
		},
	})
	rw.nextSeq++
}

func (rw *responsesLiveWriter) emitContent(delta string) error {
	if delta == "" {
		return nil
	}
	rw.start()
	if rw.writeFailure != nil {
		return rw.writeFailure
	}
	if !rw.itemOpened {
		rw.itemOpened = true
		rw.send("response.output_item.added", responsesLiveItemEvent{
			Type:           "response.output_item.added",
			SequenceNumber: rw.nextSeq,
			OutputIndex:    0,
			Item:           rw.messageItem,
		})
		rw.nextSeq++
	}
	if rw.writeFailure != nil {
		return rw.writeFailure
	}
	rw.send("response.output_text.delta", responsesLiveTextDeltaEvent{
		Type:           "response.output_text.delta",
		SequenceNumber: rw.nextSeq,
		OutputIndex:    0,
		ContentIndex:   0,
		Delta:          delta,
	})
	rw.nextSeq++
	return rw.writeFailure
}

func (rw *responsesLiveWriter) closeMessageItem(fullText string) bool {
	if !rw.itemOpened {
		return true
	}
	rw.start()
	if rw.writeFailure != nil {
		return false
	}
	rw.messageItem.Status = "completed"
	rw.messageItem.Content = []responsesContentPart{{Type: "output_text", Text: fullText}}
	rw.send("response.output_text.done", responsesLiveTextDoneEvent{
		Type:           "response.output_text.done",
		SequenceNumber: rw.nextSeq,
		OutputIndex:    0,
		ContentIndex:   0,
		Text:           fullText,
	})
	if rw.writeFailure != nil {
		return false
	}
	rw.nextSeq++
	rw.send("response.output_item.done", responsesLiveItemEvent{
		Type:           "response.output_item.done",
		SequenceNumber: rw.nextSeq,
		OutputIndex:    0,
		Item:           rw.messageItem,
	})
	if rw.writeFailure != nil {
		return false
	}
	rw.nextSeq++
	return true
}

func (rw *responsesLiveWriter) emitFunctionCallItem(idx int, tc agent.ToolCall) (responsesOutputItem, bool) {
	rw.start()
	if rw.writeFailure != nil {
		return responsesOutputItem{}, false
	}
	args := tc.Function.Arguments
	if args == "" {
		args = "{}"
	}
	callItem := responsesOutputItem{
		Type:      "function_call",
		ID:        tc.ID,
		Status:    "completed",
		CallID:    tc.ID,
		Name:      tc.Function.Name,
		Namespace: tc.Function.Namespace,
		Arguments: args,
	}
	rw.send("response.output_item.added", responsesLiveItemEvent{
		Type:           "response.output_item.added",
		SequenceNumber: rw.nextSeq,
		OutputIndex:    idx,
		Item:           callItem,
	})
	if rw.writeFailure != nil {
		return callItem, false
	}
	rw.nextSeq++
	rw.send("response.function_call_arguments.delta", responsesLiveCallArgsDeltaEvent{
		Type:           "response.function_call_arguments.delta",
		SequenceNumber: rw.nextSeq,
		OutputIndex:    idx,
		CallID:         tc.ID,
		Delta:          args,
	})
	if rw.writeFailure != nil {
		return callItem, false
	}
	rw.nextSeq++
	rw.send("response.function_call_arguments.done", responsesLiveCallArgsDoneEvent{
		Type:           "response.function_call_arguments.done",
		SequenceNumber: rw.nextSeq,
		OutputIndex:    idx,
		CallID:         tc.ID,
		Arguments:      args,
	})
	if rw.writeFailure != nil {
		return callItem, false
	}
	rw.nextSeq++
	rw.send("response.output_item.done", responsesLiveItemEvent{
		Type:           "response.output_item.done",
		SequenceNumber: rw.nextSeq,
		OutputIndex:    idx,
		Item:           callItem,
	})
	if rw.writeFailure != nil {
		return callItem, false
	}
	rw.nextSeq++
	return callItem, true
}

func (s *Server) finishResponsesLiveStream(
	ctx context.Context,
	rw *responsesLiveWriter,
	guard *liftGuard,
	comp *agent.Completion,
	reqTrace string,
	began time.Time,
	resultAdmissions []ResultAdmission,
	turn responsesLiveTurn,
	restoreContinuation *responsesRestoreContinuation,
	persistResponse func(resp responsesResponse, asst agent.Message),
) {
	kept, adjs, dropped, servedText, servedHits := s.adjudicateProposedServed(ctx, comp.Message.ToolCalls, reqTrace)
	if servedHits > 0 {
		s.metrics.recordServedInline(servedHits)
	}
	outputNegframeAudit.observe(comp.Message.Content)

	streamed := guard.streamed()
	remaining := liftRemainder(streamed, comp.Message.Content)
	fullText := streamed
	if remaining != "" {
		if err := rw.emitContent(remaining); err != nil {
			return
		}
		fullText = streamed + remaining
	}
	if servedText != "" {
		if err := rw.emitContent("\n" + servedText); err != nil {
			return
		}
		fullText += "\n" + servedText
	}
	emittedAdjudicationNote := false
	if anyLivelock(adjs) {
		if note := adjudicationNote(adjs); note != "" {
			if err := rw.emitContent(note); err != nil {
				return
			}
			fullText += note
			emittedAdjudicationNote = true
		}
	}
	if !emittedAdjudicationNote && len(kept) == 0 && dropped > 0 && streamed == "" && remaining == "" && servedText == "" {
		if note := denySummary(adjs); note != "" {
			if err := rw.emitContent(note); err != nil {
				return
			}
			fullText += note
		}
	}

	if !rw.closeMessageItem(fullText) {
		return
	}
	fnBase := 0
	if rw.itemOpened {
		fnBase = 1
	}
	var callItems []responsesOutputItem
	for i, tc := range kept {
		item, ok := rw.emitFunctionCallItem(fnBase+i, tc)
		if !ok {
			return
		}
		callItems = append(callItems, item)
	}

	finish := comp.FinishReason
	if len(kept) > 0 {
		finish = "tool_calls"
	} else if dropped > 0 || servedHits > 0 {
		finish = "stop"
	}

	respModel := s.responseModel(comp.Model, rw.reqModel, rw.reqModel, "#5399")
	rw.start()
	if rw.writeFailure != nil {
		return
	}
	s.logInferenceTurnAs(reqTrace, "openai_responses", true, comp.Usage, finish, time.Since(began), false, s.consumeDecodedCtxViewEvent(reqTrace), principalFromContext(ctx))

	resp := responsesResponse{
		ID:          rw.createdID,
		Object:      "response",
		CreatedAt:   rw.createdAt,
		Model:       respModel,
		Status:      responsesStatusFor(comp.FinishReason),
		Output:      []responsesOutputItem{},
		Usage:       responsesUsageFrom(comp.Usage),
		ServiceTier: turn.serviceTier.echo(comp.ServiceTier),
		OutputText:  fullText,
	}
	if comp.FinishReason == "length" {
		resp.IncompleteDetails = &responsesIncomplete{Reason: "max_output_tokens"}
	} else if comp.FinishReason == "content_filter" {
		resp.IncompleteDetails = &responsesIncomplete{Reason: "content_filter"}
	}
	if rw.itemOpened {
		resp.Output = append(resp.Output, rw.messageItem)
	}
	resp.Output = append(resp.Output, callItems...)

	var priorAdjs []ToolAdjudication
	if restoreContinuation != nil {
		priorAdjs = restoreContinuation.adjudications
	}
	turnAdjs := turnAdjudications(priorAdjs, adjs)
	for i := range turnAdjs {
		AttachOperatorRemedyMetadata(&turnAdjs[i])
	}
	SetOperatorRemedyHeaders(rw.w, turnAdjs)
	if len(turnAdjs) > 0 || len(resultAdmissions) > 0 {
		resp.Fak = &FakExt{Adjudications: turnAdjs, ResultAdmissions: resultAdmissions}
	}
	persistResponse(resp, agent.Message{Role: agent.RoleAssistant, Content: fullText, ToolCalls: kept})
	terminalEvent := "response.completed"
	if resp.Status == "incomplete" {
		terminalEvent = "response.incomplete"
	}
	rw.send(terminalEvent, responsesLiveEvent{
		Type:           terminalEvent,
		SequenceNumber: rw.nextSeq,
		Response:       resp,
	})
	if rw.writeFailure != nil {
		return
	}
	rw.nextSeq++
}

func (s *Server) streamResponsesLive(ctx context.Context, w http.ResponseWriter, reqModel, reqTrace string, sessionTurn servedSessionTurn, resultAdmissions []ResultAdmission, turn responsesLiveTurn, restoreContinuation *responsesRestoreContinuation, persistResponse func(resp responsesResponse, asst agent.Message)) bool {
	planner := s.chatPlanner(ctx)
	sp, ok := planner.(agent.StreamingPlanner)
	if !ok || !sp.StreamingSupported() {
		return false
	}
	if gate, hasGate := planner.(responsesLiveGate); hasGate {
		provider, provOK := plannerWireProvider(planner)
		if !provOK || !gate.ResponsesWireStreamsLive(provider, plannerForcesResponsesStream(planner)) {
			return false
		}
	}
	if _, isFlusher := w.(http.Flusher); !isFlusher {
		return false
	}

	lease, ok := s.admitStreamedTurn(ctx, w, "responses stream", sessionTurn, turn.messages, turn.tools, sampleMaxTokens(turn.sampleOpts))
	if !ok {
		return true
	}
	defer lease.Release()
	began := time.Now()

	liveCtx, cancelLive := context.WithCancel(ctx)
	defer cancelLive()
	writeCtrl := newLiveChatWriteControl(liveCtx, w)
	defer func() {
		if writeCtrl != nil {
			writeCtrl.close()
		}
	}()
	rw := newResponsesLiveWriter(w, cancelLive, writeCtrl, reqModel)

	guard := newLiftGuard(rw.emitContent)
	fragments := newUTF8FragmentBuffer(guard.write)

	turnCtx := plannerTurnContext(liveCtx, nil, turn.messages, s.contextEpoch)
	var firstDelta firstDeltaClock
	turnCtx = withTextToolOffer(turnCtx, turn.tools)
	liveOpts := append([]agent.SampleOpt(nil), turn.sampleOpts...)
	liveOpts = append(liveOpts, agent.WithPerTokenStream(true))
	comp, err := sp.CompleteStream(turnCtx, firstDelta.wrap(fragments.write), turn.messages, turn.tools, chatRouteOpts(ctx, liveOpts)...)
	if err == nil && rw.writeFailure != nil {
		err = rw.writeFailure
	}
	if err == nil {
		s.observePrefixReuseTurn(turnCtx, turn.messages, comp)
		if comp != nil {
			var reminted int
			comp.Message.ToolCalls, reminted = agent.UniqueToolCallIDs(comp.Message.ToolCalls, turn.messages, "")
			s.metrics.recordToolCallRemints("responses_stream", reminted)
		}
	}
	if err != nil {
		s.renderTurnDebugError(reqTrace, "openai_responses", err, time.Since(began))
		s.recordFailedTurn(ctx, s.chatServingLocality(ctx, reqModel), err, began, 0, rw.started, comp)
		if rw.writeFailure != nil || errors.Is(err, context.Canceled) || ctx.Err() != nil {
			return true
		}
		if !rw.started {
			s.logf("gateway: upstream model error (responses stream): %v", err)
			s.writeUpstreamErr(w, err)
			return true
		}
		s.logf("gateway: upstream model error mid-stream (responses): %v", err)
		s.metrics.observeUpstreamError(err)
		rw.emitResponseFailed()
		return true
	}

	lease.SettleUsage(comp.Usage)
	s.accountStreamedTurn(ctx, sessionTurn, comp, turn.messages, began, reqModel, firstDelta.ttft(began))

	if comp.ToolCallsDropped && len(comp.Message.ToolCalls) == 0 {
		s.metrics.observeToolCallParse(toolCallParseOutcomeFailClosed, "", toolCallDropReasonName(comp))
		if rw.started {
			s.logf("gateway: upstream announced tool_calls but none parsed mid-stream (responses stream); model=%s reason=%s finish_reason=%s completion_tokens=%d", s.model, toolCallDropReasonName(comp), toolCallLogFinishReason(comp.FinishReason), comp.Usage.CompletionTokens)
			_ = fragments.flush()
			_ = flushDroppedRemainder(guard, rw.emitContent, comp.Message.Content)
			rw.emitResponseFailed()
			return true
		}
		s.logf("gateway: upstream announced tool_calls but none parsed (responses stream); model=%s reason=%s finish_reason=%s completion_tokens=%d", s.model, toolCallDropReasonName(comp), toolCallLogFinishReason(comp.FinishReason), comp.Usage.CompletionTokens)
		if msg, code, typed := toolCallDropRefusal(comp); typed {
			writeErrCode(w, http.StatusBadGateway, code, msg)
			return true
		}
		writeErr(w, http.StatusBadGateway, "upstream tool-call format not recognized; refusing to skip adjudication")
		return true
	} else if len(comp.Message.ToolCalls) > 0 {
		s.metrics.observeToolCallParse(toolCallParseOutcomeStructured, "", "")
	}

	if err := fragments.flush(); err != nil {
		return true
	}
	s.finishResponsesLiveStream(ctx, rw, guard, comp, reqTrace, began, resultAdmissions, turn, restoreContinuation, persistResponse)
	return true
}
