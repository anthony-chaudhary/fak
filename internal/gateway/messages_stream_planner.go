package gateway

// messages_stream_planner.go bridges the generic agent.StreamingPlanner seam to
// the Anthropic Messages SSE wire. It is used when the downstream client speaks
// /v1/messages but fak is backed by an OpenAI-compatible/vLLM/SGLang upstream
// whose planner can stream content callbacks. The real Anthropic passthrough has
// its own byte-preserving relay in messages_stream_passthrough.go.

import (
	"context"
	"errors"
	"net/http"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/pkg/anthropicbridge"
)

// streamAnthropicPlannerLive translates a generic planner content stream into
// Anthropic text_delta events. Natural-language content is emitted as the planner
// produces it; tool calls are held in the final Completion, adjudicated as one
// whole-turn batch, and only surviving tool_use blocks are emitted afterward.
//
// It returns false only when this request cannot use the streaming seam and the
// caller should fall back to streamAnthropicPending without anything having been
// written. Once it admits inbound results or writes a response, it owns the request.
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
		// The client now has its terminal 502, but "the client was told" and "the operator
		// was told" are different questions and only the first used to be satisfied here:
		// the s.logf above reaches the --log stream, OFF by default, so a turn refused by
		// the result floor on THIS route was invisible on /metrics and printed no FAILED
		// line. That is the under-count nobody notices, because the number is too SMALL.
		// #5525 closed the identical hole on the streaming passthrough's terminal switch;
		// this is the same cure on the planner-live arm, reusing the same two observers.
		// Unlike over there, no sentinel stands between the failure and the observation:
		// this IS the producer, so `err` is already the REAL cause and lands in its own
		// kind rather than the coarse `other` bucket. Nothing else on this path observes,
		// so the failure is counted exactly once. The response is not touched again.
		s.metrics.observeUpstreamError(err)
		s.renderTurnDebugError(reqTrace, "anthropic_messages", err, time.Since(floorBegan))
		return true
	}

	model, id := s.anthropicTurnIdentity(req.Model)
	// Ping and token delivery share the writer and its first-error latch. Cancel
	// after releasing sendMu so cancellation never runs under the writer lock.
	writeCtx, cancelWrites := context.WithCancelCause(r.Context())
	defer cancelWrites(nil)
	var send func(string, any) error
	var sendMu sync.Mutex
	var writeFailure error
	writeError := func() error {
		sendMu.Lock()
		defer sendMu.Unlock()
		return writeFailure
	}
	sendChecked := func(event string, data any) error {
		sendMu.Lock()
		if writeFailure == nil {
			writeFailure = send(event, data)
		}
		err := writeFailure
		sendMu.Unlock()
		if err != nil {
			cancelWrites(err)
		}
		return err
	}
	// Existing block helpers have a void callback; the latch suppresses their
	// remaining writes and is checked before proceeding to the next operation.
	sendLocked := func(event string, data any) { _ = sendChecked(event, data) }
	started := false
	start := func() {
		if started {
			return
		}
		started = true
		h := w.Header()
		h.Set("Content-Type", "text/event-stream")
		h.Set("Cache-Control", "no-cache")
		h.Set("Connection", "keep-alive")
		h.Set("X-Accel-Buffering", "no")
		w.WriteHeader(http.StatusOK)
		send = anthropicSSECheckedSender(w, flusher)
		sendLocked("message_start", map[string]any{
			"type": "message_start",
			"message": map[string]any{
				"id": id, "type": "message", "role": "assistant", "model": model,
				"content": []any{}, "stop_reason": nil, "stop_sequence": nil,
				"usage": map[string]int{"input_tokens": agent.EstimateAnthropicTokens(req), "output_tokens": 0},
			},
		})
	}

	outIdx := 0
	stopBuf := NewStopHoldbackBuffer(req.StopSequences)
	textOpen := false
	textIdx := -1
	closeText := func() {
		if tail := stopBuf.Flush(); tail != "" {
			start()
			if !textOpen {
				textIdx = outIdx
				outIdx++
				textOpen = true
				sendLocked("content_block_start", map[string]any{
					"type": "content_block_start", "index": textIdx,
					"content_block": map[string]any{"type": "text", "text": ""},
				})
			}
			sendLocked("content_block_delta", map[string]any{
				"type": "content_block_delta", "index": textIdx,
				"delta": map[string]any{"type": "text_delta", "text": tail},
			})
		}
		if textOpen {
			sendLocked("content_block_stop", map[string]any{"type": "content_block_stop", "index": textIdx})
			textOpen = false
			textIdx = -1
		}
	}
	emitText := func(text string) error {
		if err := writeError(); err != nil {
			return err
		}
		safe := stopBuf.Append(text)
		if safe == "" {
			return writeError()
		}
		start()
		if !textOpen {
			textIdx = outIdx
			outIdx++
			textOpen = true
			sendLocked("content_block_start", map[string]any{
				"type": "content_block_start", "index": textIdx,
				"content_block": map[string]any{"type": "text", "text": ""},
			})
		}
		sendLocked("content_block_delta", map[string]any{
			"type": "content_block_delta", "index": textIdx,
			"delta": map[string]any{"type": "text_delta", "text": safe},
		})
		return writeError()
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
		if err := writeError(); err != nil {
			s.recordFailedTurn(r.Context(), s.chatServingLocality(r.Context(), req.Model), err, floorBegan, 0, started)
			s.streamPlannerUpstreamError(w, err, started, reqTrace, floorBegan, sendLocked, closeText)
			return true
		}
		return false
	}
	start()
	if failWrite() {
		return true
	}
	if note := s.toolFailureNoteOnce(reqTrace, req.Messages); note != "" {
		emitAnthropicTextBlock(sendLocked, &outIdx, note)
		if failWrite() {
			return true
		}
	}
	if note := resultAdmissionNote(freshAdmissionNotes(resultAdmissions)); note != "" {
		emitAnthropicTextBlock(sendLocked, &outIdx, note)
		if failWrite() {
			return true
		}
	}

	guard := newLiftGuard(emitText)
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
				if sendChecked("ping", map[string]any{"type": "ping"}) != nil {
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
	// The selected live Messages route opts into native token callbacks. Keep
	// the shared sampling options untouched for buffered/recovery consumers.
	liveOpts := append([]agent.SampleOpt(nil), opts...)
	liveOpts = append(liveOpts, agent.WithPerTokenStream(true))
	comp, err := sp.CompleteStream(turnCtx, firstDelta.wrap(guard.write), messages, req.Tools, liveOpts...)
	stopPings()
	if cause := writeError(); cause != nil {
		// Preserve independent upstream failures and parent deadline/cancellation.
		// Only our own writer-triggered cancellation is replaced by its cause.
		if err == nil || (errors.Is(err, context.Canceled) && r.Context().Err() == nil && writeCtx.Err() == context.Canceled) {
			err = cause
		}
	}
	if err != nil {
		s.recordFailedTurn(r.Context(), s.chatServingLocality(r.Context(), req.Model), err, began, 0, started, comp)
		return s.streamPlannerUpstreamError(w, err, started, reqTrace, began, sendLocked, closeText)
	}
	s.observePrefixReuseTurn(turnCtx, messages, comp)
	lease.SettleUsage(comp.Usage) // settle the token-rate window with real usage (#2019)
	s.accountStreamedTurn(r.Context(), sessionTurn, comp, req.Messages, began, req.Model, firstDelta.ttft(began))

	// Tool-call conformance fail-closed (the rule itself lives in
	// failClosedOnUnparsedToolCalls). Mid-stream this surface ends the turn in the
	// Anthropic dialect: close any open text block first, then an error event.
	if s.failClosedOnUnparsedToolCalls(w, comp, started, "messages stream conformance fail-closed", "messages", func() {
		// The stripped prose the guard still owes ships before the text block closes.
		_ = flushDroppedRemainder(guard, emitText, comp.Message.Content)
		closeText()
		sendLocked("error", map[string]any{
			"type":  "error",
			"error": map[string]any{"type": "api_error", "message": "upstream tool-call format not recognized"},
		})
	}) {
		return true
	}

	kept, adjs, dropped, servedText, servedHits := s.adjudicateProposedServed(r.Context(), comp.Message.ToolCalls, reqTrace)
	if remaining := liftRemainder(guard.streamed(), comp.Message.Content); remaining != "" {
		if emitText(remaining) != nil {
			return true
		}
	}
	start()
	if writeError() != nil {
		return true
	}
	closeText()
	if writeError() != nil {
		return true
	}

	s.metrics.recordToolCallRemints("anthropic_stream", emitAnthropicToolUseBlocks(sendLocked, &outIdx, kept, req.Messages))
	if writeError() != nil {
		return true
	}
	if dropped > 0 || anyRepaired(adjs) || anyLivelock(adjs) {
		if note := adjudicationNote(adjs); note != "" {
			emitAnthropicTextBlock(sendLocked, &outIdx, note)
			if writeError() != nil {
				return true
			}
		}
	}
	// vDSO served-inline (vDSO live in the hot path): a fresh cache hit is folded into a
	// synthetic assistant text block; the call was already dropped from kept so no
	// tool_use is emitted for it and the client never re-runs it.
	if servedText != "" {
		emitAnthropicTextBlock(sendLocked, &outIdx, servedText)
		if writeError() != nil {
			return true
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
	sendAnthropicTerminal(sendLocked, stop, usage)
	return true
}

// plannerSampleOpts assembles the agent.SampleOpt set for a planner stream from the
// inbound request and the served turn's token ceiling. The requested model is forwarded
// only where the upstream routes on it (see forwardsRequestModel).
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

// forwardsRequestModel reports whether the Anthropic /v1/messages wire forwards the
// client's requested model upstream. The dual planner (local model alongside the API
// upstream) routes on it. A single proxy forwards it only when Config.ModelPassthrough
// is armed: by default this wire never forwarded the client model, and changing that
// would change every proxy's upstream bytes. An empty model is a WithModel no-op, so
// an omitted client model still sends the configured --model.
func (s *Server) forwardsRequestModel() bool {
	if _, dual := s.planner.(*DualPlanner); dual {
		return true
	}
	return s.modelPassthrough
}

// emitAnthropicToolUseBlocks streams the surviving tool_use blocks as
// content_block_start/input_json_delta/content_block_stop triples, advancing outIdx for
// each block so the client-facing index numbering stays contiguous. The rendering
// lives in the public translator (pkg/anthropicbridge.StreamToolUseBlocks) — the
// exact code the routed /v1/messages arm runs — so both wires stay byte-identical.
func emitAnthropicToolUseBlocks(send func(string, any), outIdx *int, kept []agent.ToolCall, transcript []agent.Message) (reminted int) {
	calls, reminted := frontDoorToolCalls(kept, transcript)
	anthropicbridge.StreamToolUseBlocks(send, outIdx, calls)
	return reminted
}

// streamPlannerUpstreamError renders the right failure for a CompleteStream error and
// returns true (the turn is fully handled). Before any byte is sent (`started` false) it
// maps the error to its distinct status/code + Retry-After so the client sees WHAT failed
// (a 429 → upstream_rate_limited, a stall → 504) rather than a generic 502; mid-stream it
// closes any open text block and emits a terminal SSE error event. The metric is observed
// here so a stalled or errored streamed turn is a counted failure, not a silent freeze.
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

// sendAnthropicTerminal emits the terminal message_delta (stop_reason + the REAL
// turn usage — the message_start figure was a pre-completion estimate; cache
// counters included only when nonzero) and message_stop. The rendering lives in
// the public translator (pkg/anthropicbridge.StreamTerminal) — the exact code the
// routed /v1/messages arm runs — so both wires stay byte-identical by construction.
func sendAnthropicTerminal(send func(string, any), stop string, usage anthropicUsage) {
	anthropicbridge.StreamTerminal(send, stop, usage)
}
