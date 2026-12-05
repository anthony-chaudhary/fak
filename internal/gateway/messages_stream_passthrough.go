package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

var errPassthroughResponded = errors.New("gateway: anthropic passthrough response already written")

var errUpstreamInBandRefusal = errors.New("gateway: upstream refused the stream in-band before message_start")

var errUpstreamStreamRefusal = errors.New("gateway: upstream refused the started stream in-band")

type sseToolAccum struct {
	id, name string
	args     strings.Builder
}

type anthropicPassthrough struct {
	s        *Server
	w        http.ResponseWriter
	r        *http.Request
	req      *agent.AnthropicMessagesRequest
	reqTrace string
	turn     servedSessionTurn
	flusher  http.Flusher

	send         func(string, any)
	writeCtx     context.Context
	cancelWrites context.CancelFunc
	writeCtrl    *liveChatWriteControl
	writeErr     error
	started      bool
	wroteError   bool
	// relayedError prevents a second synthetic error after the provider frame.
	relayedError  bool
	wroteErrCause error

	outIdx    int         // next contiguous client-facing content-block index
	passIdx   map[int]int // upstream index -> client index (relayed blocks)
	toolBuf   map[int]*sseToolAccum
	toolOrder []int // upstream indices of held tool_use blocks, in arrival order

	admitted     bool
	resultAdms   []ResultAdmission
	flushedTools bool
	keptTools    int
	servedTools  int // vDSO served-inline hits this turn (a SUCCESS, excluded from deny-all)
	adjs         []ToolAdjudication

	promptTok, complTok, cacheRead, cacheCreate int
	finishReason                                string

	servedModel   string
	usageObserved bool

	firstTokenAt time.Time

	asstText        strings.Builder
	continuing      bool
	sawThinking     bool
	openClientBlock int

	hb *heartbeatConfig
	// hbTicker and hbDone manage the heartbeat goroutine lifecycle.
	hbTicker   *time.Ticker
	hbDone     chan struct{}
	hbStopped  chan struct{}
	hbStopOnce sync.Once
	// checkpointDir is the directory for durable partial-output checkpoints.
	checkpointDir string
	// incidentDir is the directory for incident packets.
	incidentDir string
	// traceID is the trace ID for this turn (for checkpoint/incident correlation).
	traceID string
	// model is the model ID for this turn (for checkpoint).
	model string
	// began is the turn start time (for elapsed_ms in checkpoint/incident).
	began time.Time
}

func (p *anthropicPassthrough) reqModel() string {
	if p == nil || p.req == nil {
		return ""
	}
	return p.req.Model
}

func (p *anthropicPassthrough) markFirstToken(now time.Time) {
	if p.firstTokenAt.IsZero() {
		p.firstTokenAt = now
	}
}

func (p *anthropicPassthrough) stopHeartbeat() {
	p.hbStopOnce.Do(func() {
		if p.hbDone != nil {
			close(p.hbDone)
			if p.hbTicker != nil {
				p.hbTicker.Stop()
			}
			<-p.hbStopped
		}
	})
}

func (p *anthropicPassthrough) start() {
	if p.started {
		return
	}
	p.started = true
	p.hb = newHeartbeatConfig()
	p.hb.attachProgress(p.s.metrics, inflightIDFromCtx(p.r.Context()))
	if p.hb.enabled {
		p.hbTicker = time.NewTicker(p.hb.interval)
		p.hbDone = make(chan struct{})
		p.hbStopped = make(chan struct{})
		go func() {
			defer close(p.hbStopped)
			for {
				select {
				case <-p.hbTicker.C:
					p.hb.emitHeartbeat(p.w)
				case <-p.hbDone:
					return
				case <-p.r.Context().Done():
					return
				}
			}
		}()
	}
	h := p.w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	p.w.WriteHeader(http.StatusOK)
	p.writeCtrl = newLiveChatWriteControl(p.writeCtx, p.w)
	checkedSend := anthropicSSECheckedSender(p.w, p.flusher)
	p.send = func(event string, data any) {
		if p.writeErr != nil {
			return
		}
		if p.writeCtrl != nil {
			if err := p.writeCtrl.arm(); err != nil {
				p.writeErr = err
				if p.cancelWrites != nil {
					p.cancelWrites()
				}
				return
			}
		}
		err := checkedSend(event, data)
		if p.writeCtrl != nil {
			if cerr := p.writeCtrl.clear(); cerr != nil && err == nil {
				err = cerr
			}
		}
		if err != nil {
			p.writeErr = err
			if p.cancelWrites != nil {
				p.cancelWrites()
			}
		}
	}
	p.hb.markStreamStart()
}

func (p *anthropicPassthrough) flushHeldTools() {
	if len(p.toolOrder) == 0 {
		return
	}
	calls := make([]agent.ToolCall, 0, len(p.toolOrder))
	for _, ui := range p.toolOrder {
		ta := p.toolBuf[ui]
		args := strings.TrimSpace(ta.args.String())
		if args == "" {
			args = "{}"
		}
		calls = append(calls, agent.ToolCall{
			ID: ta.id, Type: "function",
			Function: agent.Func{Name: ta.name, Arguments: args},
		})
	}
	kept, adjs, dropped, servedText, servedHits := p.s.adjudicateProposedServed(p.r.Context(), calls, p.reqTrace)
	p.keptTools = len(kept)
	p.servedTools = servedHits
	p.adjs = adjs
	p.s.recordTurnSafety(p.reqTrace, adjs, p.resultAdms)
	wireCalls, reminted := frontDoorToolCalls(kept, p.req.Messages)
	p.s.metrics.recordToolCallRemints("anthropic_stream_passthrough", reminted)
	for _, blk := range agent.AnthropicResponseBlocks(agent.Message{Role: agent.RoleAssistant, ToolCalls: wireCalls}) {
		oi := p.outIdx
		p.outIdx++
		p.send("content_block_start", map[string]any{
			"type": "content_block_start", "index": oi,
			"content_block": map[string]any{"type": "tool_use", "id": blk.ID, "name": blk.Name, "input": map[string]any{}},
		})
		p.send("content_block_delta", map[string]any{
			"type": "content_block_delta", "index": oi,
			"delta": map[string]any{"type": "input_json_delta", "partial_json": string(blk.Input)},
		})
		p.send("content_block_stop", map[string]any{"type": "content_block_stop", "index": oi})
	}
	if dropped > 0 || anyRepaired(adjs) || anyLivelock(adjs) {
		if note := adjudicationNote(adjs); note != "" {
			emitAnthropicTextBlock(p.send, &p.outIdx, note)
		}
	}
	if servedText != "" {
		emitAnthropicTextBlock(p.send, &p.outIdx, servedText)
	}
	if servedHits > 0 {
		p.s.metrics.recordServedInline(servedHits)
	}
}

func (p *anthropicPassthrough) relayBlockEvent(event string, data json.RawMessage, upstreamIdx int) (clientIdx int, ok bool) {
	oi, ok := p.passIdx[upstreamIdx]
	if !ok {
		return 0, false
	}
	relayWithIndex(p.send, event, data, oi)
	return oi, true
}

func (p *anthropicPassthrough) onEvent(ev agent.AnthropicSSEEvent) error {
	switch ev.Event {
	case "message_start":
		if p.continuing {
			p.start() // idempotent no-op; the client stream is already open
			return nil
		}
		if !p.admitted {
			p.admitted = true
			adms, aerr := p.s.admitInboundResults(p.r.Context(), p.req.Messages, p.req.Tools, p.reqTrace)
			if aerr != nil {
				p.s.logf("gateway: result-floor error (messages stream): %v", aerr)
				writeErr(p.w, http.StatusBadGateway, "upstream model error")
				p.wroteError, p.wroteErrCause = true, aerr
				return errPassthroughResponded
			}
			p.resultAdms = adms
		}
		p.start()
		p.promptTok, p.cacheRead, p.cacheCreate = anthropicStartUsage(ev.Data)
		if m := anthropicStartModel(ev.Data); m != "" {
			p.servedModel = m
		}
		if p.promptTok > 0 || p.cacheRead > 0 || p.cacheCreate > 0 {
			p.usageObserved = true
		}
		p.send("message_start", ev.Data)
		if note := p.s.toolFailureNoteOnce(p.reqTrace, p.req.Messages); note != "" {
			emitAnthropicTextBlock(p.send, &p.outIdx, note)
		}
		if note := resultAdmissionNote(freshAdmissionNotes(p.resultAdms)); note != "" {
			emitAnthropicTextBlock(p.send, &p.outIdx, note)
		}
		// Unusually-expensive-session advisory (once/session, gate-armed only).
		if note := p.s.ctxExpenseNoteOnce(p.reqTrace); note != "" {
			emitAnthropicTextBlock(p.send, &p.outIdx, note)
		}

	case "content_block_start":
		var d struct {
			Index        int `json:"index"`
			ContentBlock struct {
				Type string `json:"type"`
				ID   string `json:"id"`
				Name string `json:"name"`
			} `json:"content_block"`
		}
		if json.Unmarshal(ev.Data, &d) != nil {
			return nil
		}
		if d.ContentBlock.Type == "tool_use" {
			p.toolBuf[d.Index] = &sseToolAccum{id: d.ContentBlock.ID, name: d.ContentBlock.Name}
			p.toolOrder = append(p.toolOrder, d.Index)
			return nil // HELD until adjudicated
		}
		if d.ContentBlock.Type == "thinking" || d.ContentBlock.Type == "redacted_thinking" {
			p.sawThinking = true
		}
		oi := p.outIdx
		p.outIdx++
		p.passIdx[d.Index] = oi
		p.openClientBlock = oi // a warm-continue closes this if it is still open on death
		relayWithIndex(p.send, "content_block_start", ev.Data, oi)

	case "content_block_delta":
		var d struct {
			Index int `json:"index"`
			Delta struct {
				Type        string `json:"type"`
				Text        string `json:"text"`
				PartialJSON string `json:"partial_json"`
			} `json:"delta"`
		}
		if json.Unmarshal(ev.Data, &d) != nil {
			return nil
		}
		p.markFirstToken(time.Now())
		if ta, held := p.toolBuf[d.Index]; held {
			ta.args.WriteString(d.Delta.PartialJSON) // accumulate off-wire
			return nil
		}
		if _, ok := p.relayBlockEvent("content_block_delta", ev.Data, d.Index); ok {
			if d.Delta.Type == "text_delta" {
				p.asstText.WriteString(d.Delta.Text)
				// Record heartbeat event for typed progress heartbeats (#10672).
				if p.hb != nil {
					p.hb.recordEvent(len(d.Delta.Text))
				}
			}
		}

	case "content_block_stop":
		var d struct {
			Index int `json:"index"`
		}
		if json.Unmarshal(ev.Data, &d) != nil {
			return nil
		}
		if _, held := p.toolBuf[d.Index]; held {
			return nil // emitted (or dropped) as a batch at message_delta
		}
		if oi, ok := p.relayBlockEvent("content_block_stop", ev.Data, d.Index); ok {
			if p.openClientBlock == oi {
				p.openClientBlock = -1 // block closed cleanly; nothing dangling to close on death
			}
		}

	case "message_delta":
		if !p.flushedTools {
			p.flushedTools = true
			p.flushHeldTools()
		}
		signal := adjudicationOutcomeForTurn(p.adjs, p.keptTools, p.servedTools)
		denyFP := ""
		if signal == adjudicationOutcomeDenyAll {
			denyFP = denyAllFingerprint(p.adjs)
		}
		p.s.recordAdjudicationOutcome(signal, denyFP)
		p.complTok, p.finishReason = relayMessageDelta(p.send, ev.Data, p.complTok, len(p.toolOrder) > 0, p.keptTools)
		if p.complTok > 0 {
			p.usageObserved = true
		}

	case "message_stop":
		if p.started {
			p.send("message_stop", ev.Data)
		}

	case "ping":
		if p.started {
			p.send("ping", ev.Data)
		}

	case "error":
		if p.started {
			p.send("error", ev.Data)
			p.relayedError = true
			return errUpstreamStreamRefusal
		}
		p.s.logf("gateway: unclassified upstream error frame before stream start (messages)")
		return errUpstreamInBandRefusal
	}
	return nil
}

func (s *Server) handleAnthropicPassthroughError(w http.ResponseWriter, r *http.Request, p *anthropicPassthrough, reqTrace string, began time.Time, err error) bool {
	switch {
	case p.writeErr != nil || errors.Is(err, context.Canceled) || r.Context().Err() != nil:
		s.renderTurnDebugError(reqTrace, "anthropic_messages", err, time.Since(began))
		s.recordFailedTurn(r.Context(), s.servedLocality(p.reqModel()), err, began, 0, p.started)
		return true
	case p.started:
		s.metrics.observeUpstreamError(err)
		s.renderTurnDebugError(reqTrace, "anthropic_messages", err, time.Since(began))
		var failTTFT time.Duration
		if !p.firstTokenAt.IsZero() {
			failTTFT = p.firstTokenAt.Sub(began)
		}
		s.recordFailedTurn(r.Context(), s.servedLocality(p.reqModel()), err, began, failTTFT, true)
		s.logf("gateway: upstream model error mid-stream (messages): %v", err)
		errType := "api_error"
		statusClass := "error"
		boundPolicy := "max-duration=off"
		var ue *agent.UpstreamStalledError
		if errors.As(err, &ue) {
			errType = "upstream_stalled"
			statusClass = "stall"
			if ue.Kind == "max-duration" {
				statusClass = "bound:max-stream-duration"
				boundPolicy = "max-duration=5s"
			}
		}
		if !p.relayedError {
			p.send("error", map[string]any{
				"type":  "error",
				"error": map[string]any{"type": errType, "message": "upstream model error"},
			})
		}
		cc := newCheckpointConfig()
		elapsedMS := time.Since(began).Milliseconds()
		var ttftMS int64
		if !p.firstTokenAt.IsZero() {
			ttftMS = p.firstTokenAt.Sub(began).Milliseconds()
		}
		cc.writeCheckpoint("anthropic_messages", reqTrace, p.reqModel(), "mid_stream", elapsedMS, p.asstText.String(), estimateTokens(p.asstText.String()), boundPolicy, "stream-death")
		ic := newIncidentConfig()
		ic.writeIncident("anthropic_messages", "mid_stream", statusClass, boundPolicy, errType, ttftMS, elapsedMS, int64(len(p.asstText.String())), 1, elapsedMS-ttftMS)
		return true
	case p.wroteError:
		if p.wroteErrCause != nil {
			s.metrics.observeUpstreamError(p.wroteErrCause)
			s.renderTurnDebugError(reqTrace, "anthropic_messages", p.wroteErrCause, time.Since(began))
			s.recordFailedTurn(r.Context(), s.servedLocality(p.reqModel()), p.wroteErrCause, began, 0, false)
		}
		return true
	default:
		s.metrics.observeUpstreamError(err)
		s.renderTurnDebugError(reqTrace, "anthropic_messages", err, time.Since(began))
		var statusErr *agent.UpstreamStatusError
		if errors.As(err, &statusErr) {
			s.recordFailedTurn(r.Context(), s.servedLocality(p.reqModel()), err, began, 0, false)
			s.surfaceUpstreamStatus(w, err, "upstream model error (messages passthrough; surfaced, not re-tried via buffered)")
			return true
		}
		s.logf("gateway: anthropic passthrough stream did not open (%v); falling back to buffered", err)
		return false
	}
}

func (s *Server) recordAnthropicPassthroughSuccess(r *http.Request, p *anthropicPassthrough, reqTrace string, began time.Time, compacted, contextEvent bool, hcoh harnessCoherenceInputs) {
	dur := time.Since(began)
	var ttft time.Duration
	if !p.firstTokenAt.IsZero() {
		ttft = p.firstTokenAt.Sub(began)
	}
	detail := perfDetail{model: p.reqModel(), usageUnreported: p.usageUnreported()}
	if p.servedModel != "" {
		detail.model = p.servedModel
	}
	s.metrics.observeInferenceServedStreamDetail(perfSourceFrom(r.Context()), s.servedLocality(p.reqModel()), detail, p.promptTok, p.complTok, p.cacheRead, p.cacheCreate, p.finishReason, dur, ttft)
	if compacted {
		s.metrics.recordCompactionCacheRead(p.cacheRead)
		s.observeResetHealth(reqTrace, p.promptTok, p.cacheRead, p.cacheCreate)
	}
	s.observeHarnessCoherenceAndArm(reqTrace, time.Now(), hcoh.inboundPrefixDigest, compacted, hcoh.fakBail,
		false, false, int64(p.cacheRead), int64(p.cacheCreate), int64(p.promptTok))
	usage := agent.Usage{
		PromptTokens:             p.promptTok,
		CompletionTokens:         p.complTok,
		CacheReadInputTokens:     p.cacheRead,
		CacheCreationInputTokens: p.cacheCreate,
	}
	s.logInferenceTurnAs(reqTrace, "anthropic_messages", true, usage, p.finishReason, dur, compacted, contextEvent, principalFromContext(r.Context()), r.Context())
	s.debitServedSessionTurn(r.Context(), p.turn, usage, dur, p.req.Messages)
	if s.liveIntegrity != nil && s.liveIntegrity.Mode() != LiveIntegrityOff {
		s.observeLiveIntegrityPassthrough(reqTrace, p)
	}
}

func (s *Server) streamAnthropicPassthroughLive(w http.ResponseWriter, r *http.Request, req *agent.AnthropicMessagesRequest, reqTrace string, sessionTurn servedSessionTurn, upstreamKey, upstreamBeta string, compacted, contextEvent bool, hcoh harnessCoherenceInputs) bool {
	hp := unwrapHTTPPlanner(s.planner)
	if hp == nil {
		return false
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		return false
	}
	sw := newSyncResponseWriter(w)
	w = sw
	flusher = sw

	writeCtx, cancelWrites := context.WithCancel(r.Context())
	defer cancelWrites()

	p := &anthropicPassthrough{
		s:               s,
		w:               w,
		r:               r,
		req:             req,
		reqTrace:        reqTrace,
		turn:            sessionTurn,
		flusher:         flusher,
		writeCtx:        writeCtx,
		cancelWrites:    cancelWrites,
		passIdx:         map[int]int{},
		toolBuf:         map[int]*sseToolAccum{},
		openClientBlock: -1,
		traceID:         reqTrace,
		model:           req.Model,
		began:           time.Now(),
	}
	defer func() {
		if p.writeCtrl != nil {
			p.writeCtrl.close()
		}
	}()
	defer p.stopHeartbeat()
	began := time.Now()

	err := hp.StreamAnthropicRaw(writeCtx, req.Raw, upstreamKey, upstreamBeta, p.onEvent)
	p.stopHeartbeat()
	if err != nil && p.started && p.writeErr == nil && r.Context().Err() == nil && p.canWarmContinue(err) {
		s.logf("gateway: warm-continue after mid-stream death (messages): %v", err)
		err = p.warmContinue(hp, upstreamKey, upstreamBeta)
	}
	if err != nil {
		return s.handleAnthropicPassthroughError(w, r, p, reqTrace, began, err)
	}
	if p.started {
		s.recordAnthropicPassthroughSuccess(r, p, reqTrace, began, compacted, contextEvent, hcoh)
		return true
	}
	return false
}

func emitAnthropicTextBlock(send func(string, any), outIdx *int, text string) {
	oi := *outIdx
	*outIdx++
	send("content_block_start", map[string]any{
		"type": "content_block_start", "index": oi,
		"content_block": map[string]any{"type": "text", "text": ""},
	})
	send("content_block_delta", map[string]any{
		"type": "content_block_delta", "index": oi,
		"delta": map[string]any{"type": "text_delta", "text": text},
	})
	send("content_block_stop", map[string]any{"type": "content_block_stop", "index": oi})
}

func relayWithIndex(send func(string, any), event string, data json.RawMessage, idx int) {
	var m map[string]json.RawMessage
	if json.Unmarshal(data, &m) != nil {
		send(event, data) // not an object — relay verbatim
		return
	}
	if b, err := json.Marshal(idx); err == nil {
		m["index"] = b
	}
	send(event, m)
}

func relayMessageDelta(send func(string, any), data json.RawMessage, complTok int, hadTools bool, keptTools int) (int, string) {
	var m map[string]json.RawMessage
	if json.Unmarshal(data, &m) != nil {
		send("message_delta", data)
		return complTok, ""
	}
	if u, ok := m["usage"]; ok {
		var usage struct {
			OutputTokens int `json:"output_tokens"`
		}
		if json.Unmarshal(u, &usage) == nil && usage.OutputTokens > 0 {
			complTok = usage.OutputTokens
		}
	}
	finish := ""
	if dm, ok := m["delta"]; ok {
		var dd map[string]json.RawMessage
		if json.Unmarshal(dm, &dd) == nil {
			if sr, ok := dd["stop_reason"]; ok {
				var s string
				_ = json.Unmarshal(sr, &s)
				finish = s
				if hadTools && keptTools == 0 && s == "tool_use" {
					dd["stop_reason"] = json.RawMessage(`"end_turn"`)
					finish = "end_turn"
					if nb, err := json.Marshal(dd); err == nil {
						m["delta"] = nb
					}
				}
			}
		}
	}
	send("message_delta", m)
	return complTok, finish
}

func (p *anthropicPassthrough) usageUnreported() bool {
	return !p.usageObserved && (p.asstText.Len() > 0 || p.keptTools > 0)
}

func anthropicStartModel(data json.RawMessage) string {
	var ms struct {
		Message struct {
			Model string `json:"model"`
		} `json:"message"`
	}
	if json.Unmarshal(data, &ms) != nil {
		return ""
	}
	return strings.TrimSpace(ms.Message.Model)
}

func anthropicStartUsage(data json.RawMessage) (input, cacheRead, cacheCreate int) {
	var ms struct {
		Message struct {
			Usage struct {
				InputTokens              int `json:"input_tokens"`
				CacheReadInputTokens     int `json:"cache_read_input_tokens"`
				CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
			} `json:"usage"`
		} `json:"message"`
	}
	if json.Unmarshal(data, &ms) != nil {
		return 0, 0, 0
	}
	return ms.Message.Usage.InputTokens, ms.Message.Usage.CacheReadInputTokens, ms.Message.Usage.CacheCreationInputTokens
}
