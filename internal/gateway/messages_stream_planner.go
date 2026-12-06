package gateway

import (
	"context"
	"errors"
	"net/http"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/pkg/anthropicbridge"
)

type anthropicPlannerSSEState struct {
	w            http.ResponseWriter
	flusher      http.Flusher
	model        string
	id           string
	inputTokens  int
	cancelWrites context.CancelCauseFunc
	send         func(string, any) error
	sendMu       sync.Mutex
	writeFailure error
	started      bool
	outIdx       int
	stopBuf      *StopHoldbackBuffer
	textOpen     bool
	textIdx      int
}

func (st *anthropicPlannerSSEState) writeError() error {
	st.sendMu.Lock()
	defer st.sendMu.Unlock()
	return st.writeFailure
}

func (st *anthropicPlannerSSEState) sendChecked(event string, data any) error {
	st.sendMu.Lock()
	if st.writeFailure == nil {
		st.writeFailure = st.send(event, data)
	}
	err := st.writeFailure
	st.sendMu.Unlock()
	if err != nil {
		st.cancelWrites(err)
	}
	return err
}

func (st *anthropicPlannerSSEState) sendLocked(event string, data any) {
	_ = st.sendChecked(event, data)
}

func (st *anthropicPlannerSSEState) start() {
	if st.started {
		return
	}
	st.started = true
	h := st.w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	st.w.WriteHeader(http.StatusOK)
	st.send = anthropicSSECheckedSender(st.w, st.flusher)
	st.sendLocked("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": st.id, "type": "message", "role": "assistant", "model": st.model,
			"content": []any{}, "stop_reason": nil, "stop_sequence": nil,
			"usage": map[string]int{"input_tokens": st.inputTokens, "output_tokens": 0},
		},
	})
}

func (st *anthropicPlannerSSEState) closeText() {
	if tail := st.stopBuf.Flush(); tail != "" {
		st.start()
		if !st.textOpen {
			st.textIdx = st.outIdx
			st.outIdx++
			st.textOpen = true
			st.sendLocked("content_block_start", map[string]any{
				"type": "content_block_start", "index": st.textIdx,
				"content_block": map[string]any{"type": "text", "text": ""},
			})
		}
		st.sendLocked("content_block_delta", map[string]any{
			"type": "content_block_delta", "index": st.textIdx,
			"delta": map[string]any{"type": "text_delta", "text": tail},
		})
	}
	if st.textOpen {
		st.sendLocked("content_block_stop", map[string]any{"type": "content_block_stop", "index": st.textIdx})
		st.textOpen = false
		st.textIdx = -1
	}
}

func (st *anthropicPlannerSSEState) emitText(text string) error {
	if err := st.writeError(); err != nil {
		return err
	}
	safe := st.stopBuf.Append(text)
	if safe == "" {
		return st.writeError()
	}
	st.start()
	if !st.textOpen {
		st.textIdx = st.outIdx
		st.outIdx++
		st.textOpen = true
		st.sendLocked("content_block_start", map[string]any{
			"type": "content_block_start", "index": st.textIdx,
			"content_block": map[string]any{"type": "text", "text": ""},
		})
	}
	st.sendLocked("content_block_delta", map[string]any{
		"type": "content_block_delta", "index": st.textIdx,
		"delta": map[string]any{"type": "text_delta", "text": safe},
	})
	return st.writeError()
}

func (s *Server) finishAnthropicPlannerStream(r *http.Request, st *anthropicPlannerSSEState, guard *liftGuard, comp *agent.Completion, req *agent.AnthropicMessagesRequest, reqTrace string) {
	kept, adjs, dropped, servedText, servedHits := s.adjudicateProposedServed(r.Context(), comp.Message.ToolCalls, reqTrace)
	if remaining := liftRemainder(guard.streamed(), comp.Message.Content); remaining != "" {
		if st.emitText(remaining) != nil {
			return
		}
	}
	st.start()
	if st.writeError() != nil {
		return
	}
	st.closeText()
	if st.writeError() != nil {
		return
	}
	s.metrics.recordToolCallRemints("anthropic_stream", emitAnthropicToolUseBlocks(st.sendLocked, &st.outIdx, kept, req.Messages))
	if st.writeError() != nil {
		return
	}
	if dropped > 0 || anyRepaired(adjs) || anyLivelock(adjs) {
		if note := adjudicationNote(adjs); note != "" {
			emitAnthropicTextBlock(st.sendLocked, &st.outIdx, note)
			if st.writeError() != nil {
				return
			}
		}
	}
	if servedText != "" {
		emitAnthropicTextBlock(st.sendLocked, &st.outIdx, servedText)
		if st.writeError() != nil {
			return
		}
	}
	if servedHits > 0 {
		s.metrics.recordServedInline(servedHits)
	}
	usage := anthropicUsage{
		InputTokens:              comp.Usage.UncachedPromptTokens(),
		OutputTokens:             comp.Usage.CompletionTokens,
		CacheReadInputTokens:     comp.Usage.CachedPromptTokens(),
		CacheCreationInputTokens: comp.Usage.CacheCreationInputTokens,
	}
	stop := agent.AnthropicStopReason(comp.FinishReason, len(kept) > 0)
	sendAnthropicTerminal(st.sendLocked, stop, usage)
}

func (s *Server) streamAnthropicPlannerLive(w http.ResponseWriter, r *http.Request, req *agent.AnthropicMessagesRequest, reqTrace string, sessionTurn servedSessionTurn) bool {
	sp, ok := s.chatPlanner(r.Context()).(agent.StreamingPlanner)
	if !ok || !sp.StreamingSupported() {
		return false
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		return false
	}

	floorBegan := time.Now()
	resultAdmissions, err := s.admitInboundResults(r.Context(), req.Messages, req.Tools, reqTrace)
	if err != nil {
		s.logf("gateway: result-floor error (messages stream): %v", err)
		writeErr(w, http.StatusBadGateway, "upstream model error")
		s.metrics.observeUpstreamError(err)
		s.renderTurnDebugError(reqTrace, "anthropic_messages", err, time.Since(floorBegan))
		return true
	}

	model, id := s.anthropicTurnIdentity(req.Model)
	writeCtx, cancelWrites := context.WithCancelCause(r.Context())
	defer cancelWrites(nil)
	st := &anthropicPlannerSSEState{
		w:            w,
		flusher:      flusher,
		model:        model,
		id:           id,
		inputTokens:  agent.EstimateAnthropicTokens(req),
		cancelWrites: cancelWrites,
		stopBuf:      NewStopHoldbackBuffer(req.StopSequences),
		textIdx:      -1,
	}

	opts := chatRouteOpts(r.Context(), s.plannerSampleOpts(req, sessionTurn))
	lease, ok := s.admitStreamedTurn(r.Context(), w, "messages stream", sessionTurn, req.Messages, req.Tools, sampleMaxTokens(opts))
	if !ok {
		return true
	}
	defer lease.Release()

	messages := s.maybePlanMessages(r.Context(), reqTrace, req.Messages)
	messages = s.maybeElideMessagesWithContext(r.Context(), messages, reqTrace)
	failWrite := func() bool {
		if err := st.writeError(); err != nil {
			s.recordFailedTurn(r.Context(), s.chatServingLocality(r.Context(), req.Model), err, floorBegan, 0, st.started)
			s.streamPlannerUpstreamError(w, err, st.started, reqTrace, floorBegan, st.sendLocked, st.closeText)
			return true
		}
		return false
	}
	st.start()
	if failWrite() {
		return true
	}
	if note := s.toolFailureNoteOnce(reqTrace, req.Messages); note != "" {
		emitAnthropicTextBlock(st.sendLocked, &st.outIdx, note)
		if failWrite() {
			return true
		}
	}
	if note := resultAdmissionNote(freshAdmissionNotes(resultAdmissions)); note != "" {
		emitAnthropicTextBlock(st.sendLocked, &st.outIdx, note)
		if failWrite() {
			return true
		}
	}

	guard := newLiftGuard(st.emitText)
	began := time.Now()
	stopPing := make(chan struct{})
	pingDone := make(chan struct{})
	pingStopped := false
	stopPings := func() {
		if !pingStopped {
			close(stopPing)
			<-pingDone
			pingStopped = true
		}
	}
	defer stopPings()
	go func() {
		defer close(pingDone)
		ticker := time.NewTicker(anthropicStreamPingInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				if st.sendChecked("ping", map[string]any{"type": "ping"}) != nil {
					return
				}
			case <-stopPing:
				return
			case <-writeCtx.Done():
				return
			}
		}
	}()
	turnCtx := plannerTurnContext(writeCtx, r, messages, s.contextEpoch)
	var firstDelta firstDeltaClock
	turnCtx = withTextToolOffer(turnCtx, req.Tools)
	liveOpts := append([]agent.SampleOpt(nil), opts...)
	liveOpts = append(liveOpts, agent.WithPerTokenStream(true))
	comp, err := sp.CompleteStream(turnCtx, firstDelta.wrap(guard.write), messages, req.Tools, liveOpts...)
	stopPings()
	if cause := st.writeError(); cause != nil {
		if err == nil || (errors.Is(err, context.Canceled) && r.Context().Err() == nil && writeCtx.Err() == context.Canceled) {
			err = cause
		}
	}
	if err != nil {
		s.recordFailedTurn(r.Context(), s.chatServingLocality(r.Context(), req.Model), err, began, 0, st.started, comp)
		return s.streamPlannerUpstreamError(w, err, st.started, reqTrace, began, st.sendLocked, st.closeText)
	}
	s.observePrefixReuseTurn(turnCtx, messages, comp)
	lease.SettleUsage(comp.Usage)
	s.accountStreamedTurn(r.Context(), sessionTurn, comp, req.Messages, began, req.Model, firstDelta.ttft(began))

	if s.failClosedOnUnparsedToolCalls(w, comp, st.started, "messages stream conformance fail-closed", "messages", func() {
		_ = flushDroppedRemainder(guard, st.emitText, comp.Message.Content)
		st.closeText()
		st.sendLocked("error", map[string]any{
			"type":  "error",
			"error": map[string]any{"type": "api_error", "message": "upstream tool-call format not recognized"},
		})
	}) {
		return true
	}

	s.finishAnthropicPlannerStream(r, st, guard, comp, req, reqTrace)
	return true
}

func (s *Server) plannerSampleOpts(req *agent.AnthropicMessagesRequest, sessionTurn servedSessionTurn) []agent.SampleOpt {
	var temp *float64
	if req.Temperature != 0 {
		temp = &req.Temperature
	}
	opts := []agent.SampleOpt{
		agent.WithMaxTokens(sessionTurn.maxTokensFor(req.MaxTokens)),
		agent.WithClientTemperature(temp),
		agent.WithTopP(req.TopP),
		agent.WithTopK(req.TopK),
		agent.WithStop(req.StopSequences),
	}
	if s.forwardsRequestModel() {
		opts = append(opts, agent.WithModel(req.Model))
	}
	return opts
}

func (s *Server) forwardsRequestModel() bool {
	if _, dual := s.planner.(*DualPlanner); dual {
		return true
	}
	if len(s.anthropicModelTiers) > 0 {
		return true
	}
	return s.modelPassthrough
}

func emitAnthropicToolUseBlocks(send func(string, any), outIdx *int, kept []agent.ToolCall, transcript []agent.Message) (reminted int) {
	calls, reminted := frontDoorToolCalls(kept, transcript)
	anthropicbridge.StreamToolUseBlocks(send, outIdx, calls)
	return reminted
}

func (s *Server) streamPlannerUpstreamError(w http.ResponseWriter, err error, started bool, reqTrace string, began time.Time, sendLocked func(string, any), closeText func()) bool {
	if _, _, _, ok := inKernelOOMObservation(err); ok {
		s.observePlannerRequestMemory()
	}
	s.metrics.observeUpstreamError(err)
	s.renderTurnDebugError(reqTrace, "anthropic_messages", err, time.Since(began))
	if !started {
		s.surfaceUpstreamStatus(w, err, "upstream model error (messages stream)")
		return true
	}
	s.logf("gateway: upstream model error mid-stream (messages): %v", err)
	closeText()
	errType := "api_error"
	if errors.As(err, new(*agent.UpstreamStalledError)) {
		errType = "upstream_stalled"
	}
	sendLocked("error", map[string]any{
		"type":  "error",
		"error": map[string]any{"type": errType, "message": "upstream model error"},
	})
	return true
}

func sendAnthropicTerminal(send func(string, any), stop string, usage anthropicUsage) {
	anthropicbridge.StreamTerminal(send, stop, usage)
}
