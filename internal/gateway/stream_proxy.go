package gateway

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/pkg/boundedlog"
	"github.com/anthony-chaudhary/fak/pkg/turncost"
)

var gatewayLogMaxBytes int64 = 8 << 20

// incidentConfig holds the configuration for mid-stream incident packets.
type incidentConfig struct {
	enabled bool
	dir     string
}

func newIncidentConfig() *incidentConfig {
	if dir := os.Getenv("FAK_STREAM_INCIDENT_DIR"); dir != "" {
		return &incidentConfig{enabled: true, dir: dir}
	}
	return &incidentConfig{}
}

// checkpointConfig holds the configuration for partial-output checkpoints.
type checkpointConfig struct {
	enabled bool
	dir     string
}

func newCheckpointConfig() *checkpointConfig {
	if dir := os.Getenv("FAK_STREAM_CHECKPOINT_DIR"); dir != "" {
		return &checkpointConfig{enabled: true, dir: dir}
	}
	return &checkpointConfig{}
}

func (ic *incidentConfig) writeIncident(wire, phase, statusClass, boundPolicy, cause string, ttft, elapsed, bytesEmitted, eventsEmitted, lastEventAge int64) {
	if !ic.enabled {
		return
	}
	_ = os.MkdirAll(ic.dir, 0o750)
	path := filepath.Join(ic.dir, "incidents.jsonl")
	_, _ = boundedlog.RotateIfOver(path, gatewayLogMaxBytes)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o640)
	if err != nil {
		return
	}
	defer f.Close()
	pkt := map[string]any{
		"wire":                  wire,
		"phase":                 phase,
		"first_token_ms":        ttft,
		"elapsed_ms":            elapsed,
		"bytes_emitted":         bytesEmitted,
		"events_emitted":        eventsEmitted,
		"last_event_age_ms":     lastEventAge,
		"upstream_status_class": statusClass,
		"bound_policy":          boundPolicy,
		"cause":                 cause,
	}
	data, _ := json.Marshal(pkt)
	f.WriteString(string(data) + "\n")
}

func (s *Server) writeSoftProgressStall(stall agent.SoftProgressStall) {
	ic := newIncidentConfig()
	if !ic.enabled {
		return
	}
	_ = os.MkdirAll(ic.dir, 0o750)
	path := filepath.Join(ic.dir, "soft-stalls.jsonl")
	_, _ = boundedlog.RotateIfOver(path, gatewayLogMaxBytes)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o640)
	if err != nil {
		return
	}
	defer f.Close()
	pkt := map[string]any{
		"schema":                    "fak-soft-progress-stall/1",
		"class":                     "no_progress",
		"phase":                     "soft_no_progress",
		"elapsed_since_progress_ms": stall.ElapsedSinceProgress.Milliseconds(),
		"window_ms":                 stall.Window.Milliseconds(),
		"retry_attempt":             stall.RetryAttempt,
		"disposition":               "turn_continues",
	}
	data, err := json.Marshal(pkt)
	if err != nil {
		return
	}
	f.WriteString(string(data) + "\n")
}

func checkpointTraceFilenameKey(traceID string) string {
	sum := sha256.Sum256([]byte(traceID))
	return hex.EncodeToString(sum[:])
}

// writeCheckpoint writes a durable partial-output checkpoint for mid-stream death.
func (c *checkpointConfig) writeCheckpoint(wire, traceID, model, phase string, elapsedMS int64, text string, estimatedTokens int, boundPolicy, reason string) {
	if !c.enabled {
		return
	}
	if err := os.MkdirAll(c.dir, 0o700); err != nil {
		return
	}
	ck := map[string]any{
		"schema":           "fak-stream-checkpoint/1",
		"wire":             wire,
		"trace_id":         traceID,
		"model":            model,
		"phase":            phase,
		"elapsed_ms":       elapsedMS,
		"text":             text,
		"estimated_tokens": estimatedTokens,
		"bound_policy":     boundPolicy,
		"reason":           reason,
	}
	data, err := json.Marshal(ck)
	if err != nil {
		return
	}
	filename := fmt.Sprintf("checkpoint-%s-%d.json", checkpointTraceFilenameKey(traceID), time.Now().UnixNano())
	path := filepath.Join(c.dir, filename)
	_ = os.WriteFile(path, data, 0o600)
}

// estimateTokens provides a rough token estimate for the checkpoint (chars/4 proxy).
func estimateTokens(text string) int {
	if text == "" {
		return 0
	}
	return (len(text) + 3) / 4
}

type heartbeatConfig struct {
	enabled              bool
	interval             time.Duration
	started              bool
	mu                   sync.Mutex
	streamStart          time.Time
	lastEvent            time.Time
	bytesEmitted         int64
	eventsEmitted        int64
	inflightID           uint64
	note                 func(id uint64, prefillTicks, decodeTicks uint64)
	prefillChunks        uint64
	decodeChunks         uint64
	lastPrefillTickNanos int64
	lastDecodeTickNanos  int64
}

// attachProgress binds this stream's ticks to its live-registry row.
func (h *heartbeatConfig) attachProgress(metrics *gatewayMetrics, id uint64) {
	if h == nil || metrics == nil || id == 0 {
		return
	}
	h.mu.Lock()
	h.inflightID = id
	h.note = metrics.SetInflightProgress
	h.mu.Unlock()
	metrics.RegisterProgress(id, h)
	metrics.TouchInflightProgress(id)
}

func newHeartbeatConfig() *heartbeatConfig {
	hb := &heartbeatConfig{}
	if v := os.Getenv("FAK_STREAM_HEARTBEAT_S"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 1 && n <= 60 {
			hb.enabled = true
			hb.interval = time.Duration(n) * time.Second
		}
	}
	return hb
}

func (h *heartbeatConfig) markStreamStart() {
	h.mu.Lock()
	if !h.started {
		h.started = true
		h.streamStart = time.Now()
		h.lastEvent = h.streamStart
		h.mu.Unlock()
		h.TickPrefillChunk()
		return
	}
	h.mu.Unlock()
}

func (h *heartbeatConfig) recordEvent(byteCount int) {
	h.mu.Lock()
	if !h.started {
		h.mu.Unlock()
		return
	}
	h.bytesEmitted += int64(byteCount)
	h.eventsEmitted++
	h.lastEvent = time.Now()
	h.mu.Unlock()
	h.TickDecode()
}

func (h *heartbeatConfig) recordStreamEvent(byteCount int) {
	h.mu.Lock()
	first := !h.started
	now := time.Now()
	if first {
		h.started = true
		h.streamStart = now
	}
	h.bytesEmitted += int64(byteCount)
	h.eventsEmitted++
	h.lastEvent = now
	h.mu.Unlock()
	if first {
		h.TickPrefillChunk()
	}
	h.TickDecode()
}

func (h *heartbeatConfig) Tick() {
	if h == nil {
		return
	}
	now := time.Now().UnixNano()
	atomic.StoreInt64(&h.lastPrefillTickNanos, now)
	atomic.StoreInt64(&h.lastDecodeTickNanos, now)
	h.foldProgress()
}

func (h *heartbeatConfig) TickPrefillChunk() {
	if h == nil {
		return
	}
	atomic.AddUint64(&h.prefillChunks, 1)
	atomic.StoreInt64(&h.lastPrefillTickNanos, time.Now().UnixNano())
	h.foldProgress()
}

func (h *heartbeatConfig) TickDecode() {
	if h == nil {
		return
	}
	atomic.AddUint64(&h.decodeChunks, 1)
	atomic.StoreInt64(&h.lastDecodeTickNanos, time.Now().UnixNano())
	h.foldProgress()
}

func (h *heartbeatConfig) foldProgress() {
	if h == nil {
		return
	}
	h.mu.Lock()
	note, id := h.note, h.inflightID
	h.mu.Unlock()
	if note == nil || id == 0 {
		return
	}
	note(id, atomic.LoadUint64(&h.prefillChunks), atomic.LoadUint64(&h.decodeChunks))
}

func (h *heartbeatConfig) progressSnapshot() (prefill, decode uint64, prefillNanos, decodeNanos int64) {
	if h == nil {
		return 0, 0, 0, 0
	}
	return atomic.LoadUint64(&h.prefillChunks), atomic.LoadUint64(&h.decodeChunks),
		atomic.LoadInt64(&h.lastPrefillTickNanos), atomic.LoadInt64(&h.lastDecodeTickNanos)
}

// emitHeartbeat writes a heartbeat comment frame if heartbeats are enabled and stream has started.
func (h *heartbeatConfig) emitHeartbeat(w http.ResponseWriter) bool {
	h.mu.Lock()
	if !h.enabled || !h.started {
		h.mu.Unlock()
		return false
	}
	now := time.Now()
	elapsed := now.Sub(h.streamStart)
	lastEventAge := now.Sub(h.lastEvent)
	bytesEmitted := h.bytesEmitted
	eventsEmitted := h.eventsEmitted
	h.mu.Unlock()

	hb := map[string]any{
		"elapsed_ms":        elapsed.Milliseconds(),
		"phase":             "mid_stream",
		"bytes_emitted":     bytesEmitted,
		"events_emitted":    eventsEmitted,
		"last_event_age_ms": lastEventAge.Milliseconds(),
	}
	data, _ := json.Marshal(hb)
	_, _ = fmt.Fprintf(w, ": fak-heartbeat %s\n\n", data)
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
	return true
}

const heldKeepaliveEvery = time.Second

var prefillCommitAfter = 250 * time.Millisecond

var prefillKeepaliveEvery = 5 * time.Second

func startPrefillKeepalive(ctx context.Context, w io.Writer, flusher http.Flusher, every time.Duration, commit func()) (stop func()) {
	if every <= 0 {
		return func() {}
	}
	quit := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		send := func() bool {
			if _, err := io.WriteString(w, ": keepalive\n\n"); err != nil {
				return false
			}
			flusher.Flush()
			return true
		}
		timer := time.NewTimer(prefillCommitAfter)
		defer timer.Stop()
		select {
		case <-timer.C:
		case <-quit:
			return
		case <-ctx.Done():
			return
		}
		commit()
		if !send() {
			return
		}
		ticker := time.NewTicker(every)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				if !send() {
					return
				}
			case <-quit:
				return
			case <-ctx.Done():
				return
			}
		}
	}()
	var once sync.Once
	return func() {
		once.Do(func() {
			close(quit)
			<-done
		})
	}
}

const liveChatWriteIdle = 30 * time.Second

type liveChatWriteControl struct {
	mu       sync.Mutex // never held while waiting for a body Write/Flush
	ctx      context.Context
	target   interface{ SetWriteDeadline(time.Time) error }
	flush    *http.ResponseController
	aborted  bool
	deadline time.Time
	stop     func() bool
	done     chan struct{}
}

func newLiveChatWriteControl(ctx context.Context, raw http.ResponseWriter) *liveChatWriteControl {
	var owners []interface{ ownLiveWriteDeadline() }
	for w, depth := raw, 0; w != nil && depth < 32; depth++ {
		if owner, ok := w.(interface{ ownLiveWriteDeadline() }); ok {
			owners = append(owners, owner)
		}
		if target, ok := w.(interface{ SetWriteDeadline(time.Time) error }); ok {
			if err := target.SetWriteDeadline(time.Time{}); err != nil {
				return nil
			}
			for _, owner := range owners {
				owner.ownLiveWriteDeadline()
			}
			c := &liveChatWriteControl{ctx: ctx, target: target, flush: http.NewResponseController(raw), done: make(chan struct{})}
			c.stop = context.AfterFunc(ctx, func() {
				c.interrupt()
				close(c.done)
			})
			return c
		}
		unwrap, ok := w.(interface{ Unwrap() http.ResponseWriter })
		if !ok {
			break
		}
		w = unwrap.Unwrap()
	}
	return nil
}

func (c *liveChatWriteControl) arm() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ctx.Err(); err != nil {
		return err
	}
	if c.aborted {
		return context.Canceled
	}
	deadline := time.Now().Add(liveChatWriteIdle)
	if err := c.target.SetWriteDeadline(deadline); err != nil {
		return err
	}
	c.deadline = deadline
	return nil
}

func (c *liveChatWriteControl) interrupt() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.aborted = true
	_ = c.target.SetWriteDeadline(time.Now())
}

func (c *liveChatWriteControl) clear() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ctx.Err(); err != nil {
		return err
	}
	if c.aborted {
		return context.Canceled
	}
	if !c.deadline.IsZero() && !time.Now().Before(c.deadline) {
		c.aborted = true
		_ = c.target.SetWriteDeadline(time.Now())
		return context.DeadlineExceeded
	}
	if err := c.target.SetWriteDeadline(time.Time{}); err != nil {
		return err
	}
	c.deadline = time.Time{}
	return nil
}

func (c *liveChatWriteControl) header(write func()) error {
	if err := c.arm(); err != nil {
		return err
	}
	write()
	if err := c.ctx.Err(); err != nil {
		c.interrupt()
		return err
	}
	return c.clear()
}

func (c *liveChatWriteControl) close() {
	if c == nil {
		return
	}
	if !c.stop() {
		<-c.done
	}
	_ = c.clear()
}

type liveChatResponseWriter struct {
	*syncResponseWriter
	firstError error
	cancel     context.CancelFunc
	control    *liveChatWriteControl
}

func (w *liveChatResponseWriter) Write(p []byte) (int, error) {
	failed := false
	n, err := func() (int, error) {
		w.mu.Lock()
		defer w.mu.Unlock() // also release before the consumer catches a writer panic
		if w.firstError != nil {
			return 0, w.firstError
		}
		var n int
		err := w.control.arm()
		if err == nil {
			n, err = w.w.Write(p)
			if err == nil {
				err = w.control.clear()
			}
		}
		if err == nil && n != len(p) {
			err = io.ErrShortWrite
		}
		if err != nil {
			w.firstError, failed = err, true
		}
		return n, err
	}()
	if failed {
		// Cancellation can run callbacks; never invoke it under the writer lock.
		w.cancel()
	}
	return n, err
}

func (w *liveChatResponseWriter) WriteHeader(status int) {
	failed := func() bool {
		w.mu.Lock()
		defer w.mu.Unlock()
		if w.firstError != nil {
			return false
		}
		if w.control == nil {
			w.w.WriteHeader(status)
			return false
		}
		if err := w.control.header(func() { w.w.WriteHeader(status) }); err != nil {
			w.firstError = err
			return true
		}
		return false
	}()
	if failed {
		w.cancel()
	}
}

func (w *liveChatResponseWriter) Flush() {
	failed := func() bool {
		w.mu.Lock()
		defer w.mu.Unlock()
		if w.firstError != nil {
			return false
		}
		var err error
		if w.control != nil {
			err = w.control.arm()
			if err == nil {
				err = w.control.flush.Flush()
				if err == nil {
					err = w.control.clear()
				}
			}
		} else if w.flusher != nil {
			w.flusher.Flush()
		}
		if err != nil {
			w.firstError = err
			return true
		}
		return false
	}()
	if failed {
		w.cancel()
	}
}

func (w *liveChatResponseWriter) err() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.firstError
}

func liveChatCompletionError(parent context.Context, plannerErr, writeErr error) error {
	if writeErr == nil {
		return plannerErr
	}
	if plannerErr != nil && !errors.Is(plannerErr, context.Canceled) {
		return plannerErr
	}
	if err := parent.Err(); err != nil {
		if plannerErr != nil {
			return plannerErr
		}
		return err
	}
	return writeErr
}

func (s *Server) handleChatLiveStreamError(ctx context.Context, w http.ResponseWriter, flusher http.Flusher, reqModel, reqTrace string, began time.Time, hb *heartbeatConfig, started, headersSent bool, writeErr, err error, comp *agent.Completion) bool {
	if _, _, _, ok := inKernelOOMObservation(err); ok {
		s.observePlannerRequestMemory()
	}
	s.renderTurnDebugError(reqTrace, "openai_chat_completions", err, time.Since(began))
	var failTTFT time.Duration
	hb.mu.Lock()
	if !hb.streamStart.IsZero() {
		failTTFT = hb.streamStart.Sub(began)
	}
	hb.mu.Unlock()
	s.recordFailedTurn(ctx, s.chatServingLocality(ctx, reqModel), err, began, failTTFT, started, comp)
	if writeErr != nil {
		s.logf("gateway: live stream failed after downstream write error: %v", err)
		return true
	}
	if !headersSent {
		s.logf("gateway: upstream model error (stream): %v", err)
		s.writeUpstreamErr(w, err)
		return true
	}
	_, _, msg := s.plannerErrorStatus(err)
	s.logf("gateway: upstream model error mid-stream: %v", err)

	ic := newIncidentConfig()
	hb.mu.Lock()
	ttft := int64(0)
	if !hb.streamStart.IsZero() {
		ttft = hb.streamStart.Sub(began).Milliseconds()
	}
	elapsed := time.Since(began).Milliseconds()
	bytesEmitted := hb.bytesEmitted
	eventsEmitted := hb.eventsEmitted
	lastEventAge := time.Since(hb.lastEvent).Milliseconds()
	hb.mu.Unlock()

	statusClass := "error"
	boundPolicy := "max-duration=off"
	if v := os.Getenv("FAK_STREAM_MAX_DURATION_S"); v != "" {
		boundPolicy = "max-duration=" + v + "s"
	}
	cause := "upstream_error"
	var ue *agent.UpstreamStalledError
	if errors.As(err, &ue) {
		statusClass = "stall"
		if ue.Kind == "max-duration" {
			statusClass = "bound:max-stream-duration"
		}
		cause = ue.Kind
	}
	phase := "mid_stream"
	if !started {
		phase = "prefill"
	}
	ic.writeIncident("openai_chat_completions", phase, statusClass, boundPolicy, cause, ttft, elapsed, bytesEmitted, eventsEmitted, lastEventAge)

	errorPayload := map[string]any{
		"error": map[string]any{"message": msg, "type": "server_error"},
	}
	if !started {
		_ = writeSSEEvent(w, "error", errorPayload)
	} else {
		_ = writeSSEData(w, errorPayload)
	}
	writeSSEDone(w, flusher)
	return true
}

func (s *Server) finishChatLiveStream(
	ctx context.Context,
	w http.ResponseWriter,
	flusher http.Flusher,
	id, reqModel, reqTrace string,
	created int64,
	includeUsage bool,
	sessionTurn servedSessionTurn,
	began time.Time,
	comp *agent.Completion,
	guard *liftGuard,
	utf8Fragments, reasoningFragments *utf8FragmentBuffer,
	streamedReasoning *strings.Builder,
	start func() error,
	emitContent func(string) error,
	chunk func(ChatDelta, *string, *agent.Usage) ChatStreamResponse,
	resultAdmissions []ResultAdmission,
	inputTriggerRoute *InputTriggerRouteReceipt,
) bool {
	adjudicated := s.AdjudicateStreamedToolCalls(ctx, comp.Message.ToolCalls, nil, comp.FinishReason, reqTrace)
	kept, adjs, finish := adjudicated.Calls, adjudicated.Adjudications, adjudicated.Finish
	s.logInferenceTurnAs(reqTrace, "openai_chat_completions", true, comp.Usage, finish, time.Since(began), false, s.consumeDecodedCtxViewEvent(reqTrace), principalFromContext(ctx))

	if err := utf8Fragments.flush(); err != nil {
		return true
	}
	if err := start(); err != nil {
		return true
	}
	if err := reasoningFragments.flush(); err != nil {
		return true
	}
	for _, seg := range segmentContent(agent.StreamReasoningRemainder(streamedReasoning.String(), comp.Message.ReasoningContent)) {
		if err := writeSSEData(w, chunk(ChatDelta{ReasoningContent: seg}, nil, nil)); err != nil {
			return true
		}
	}
	remaining := liftRemainder(guard.streamed(), comp.Message.Content)
	if err := emitContent(remaining); err != nil {
		return true
	}
	for _, text := range adjudicated.Trailer(guard.streamed() == "" && remaining == "") {
		if err := emitContent(text); err != nil {
			return true
		}
	}
	if len(kept) > 0 {
		var werr error
		timePhase(sessionTurn.turnCost, turncost.PhaseStream, func() {
			werr = writeSSEData(w, chunk(ChatDelta{ToolCalls: streamToolCalls(kept)}, nil, nil))
		})
		if werr != nil {
			return true
		}
	}
	usage := comp.Usage
	final := chunk(ChatDelta{}, &finish, nil)
	if len(adjs) > 0 || len(resultAdmissions) > 0 || inputTriggerRoute != nil {
		final.Fak = &FakExt{Adjudications: adjs, ResultAdmissions: resultAdmissions, InputTriggerRoute: inputTriggerRoute}
	}
	if !includeUsage {
		final.Timings = comp.Timings
	}
	timePhase(sessionTurn.turnCost, turncost.PhaseStream, func() {
		_ = writeSSEData(w, final)
	})
	if includeUsage {
		timePhase(sessionTurn.turnCost, turncost.PhaseStream, func() {
			usageChunk := usageOnlyChunk(id, reqModel, created, &usage)
			usageChunk.Timings = comp.Timings
			_ = writeSSEData(w, usageChunk)
		})
	}
	writeSSEDone(w, flusher)
	s.liveIntegrity.ObserveChatTurn(reqTrace, "openai_chat_completions", finish, comp.Message.Content, kept)
	return true
}

func (s *Server) streamChatLive(ctx context.Context, w http.ResponseWriter, req ChatRequest, reqModel, reqTrace string, sessionTurn servedSessionTurn, resultAdmissions []ResultAdmission, inputTriggerRoute *InputTriggerRouteReceipt, loopDepth *LoopDepthReceipt) bool {
	sp, ok := s.chatPlanner(ctx).(agent.StreamingPlanner)
	if !ok || !sp.StreamingSupported() {
		return false
	}
	if validator, ok := sp.(interface {
		ValidateSamplingSeed(*int64) error
	}); ok {
		if err := validator.ValidateSamplingSeed(req.Seed); err != nil {
			s.writeUpstreamErr(w, err)
			return true
		}
	}
	if sessionTurn.turnCost != nil {
		sessionTurn.turnCost.Streaming = true
	}
	liveCtx, cancelLive := context.WithCancel(ctx)
	defer cancelLive()
	sw := &liveChatResponseWriter{syncResponseWriter: newSyncResponseWriter(w), cancel: cancelLive}
	sw.control = newLiveChatWriteControl(liveCtx, sw.w)
	defer sw.control.close()
	w = sw
	flusher := sw
	id := "chatcmpl-fak-" + itoa(uint64(time.Now().UnixNano()))
	created := time.Now().Unix()

	includeUsage := req.DeclaredStreamUsage()
	chunk := func(d ChatDelta, finish *string, usage *agent.Usage) ChatStreamResponse {
		return ChatStreamResponse{
			ID: id, Object: "chat.completion.chunk", Created: created, Model: reqModel,
			Choices:      []ChatStreamChoice{{Index: 0, Delta: d, FinishReason: finish}},
			Usage:        usage,
			UsageEmitted: includeUsage && usage == nil,
		}
	}

	hb := newHeartbeatConfig()
	hb.attachProgress(s.metrics, inflightIDFromCtx(ctx))
	stopHB := startStreamHeartbeat(liveCtx, w, hb)
	defer stopHB()

	var started, headersSent bool
	commitHeaders := func() {
		if headersSent {
			return
		}
		headersSent = true
		h := w.Header()
		h.Set("Content-Type", "text/event-stream")
		h.Set("Cache-Control", "no-cache")
		h.Set("X-Accel-Buffering", "no")
		w.WriteHeader(http.StatusOK)
	}
	stopPrefill := func() {}
	start := func() error {
		if started {
			return nil
		}
		stopPrefill()
		started = true
		commitHeaders()
		return writeSSEData(w, chunk(ChatDelta{Role: agent.RoleAssistant}, nil, nil))
	}
	var lastWrite time.Time
	emitContent := func(contentDelta string) error {
		if contentDelta == "" {
			return nil
		}
		if err := start(); err != nil {
			return err
		}
		hb.recordStreamEvent(len(contentDelta))
		var werr error
		timePhase(sessionTurn.turnCost, turncost.PhaseStream, func() {
			werr = writeSSEData(w, chunk(ChatDelta{Content: contentDelta}, nil, nil))
		})
		lastWrite = time.Now()
		return werr
	}
	heldActivity := func() error {
		if !started {
			if err := start(); err != nil {
				return err
			}
			hb.markStreamStart()
			lastWrite = time.Now()
			return nil
		}
		if time.Since(lastWrite) < heldKeepaliveEvery {
			return nil
		}
		lastWrite = time.Now()
		if _, err := fmt.Fprint(w, ": fak-held\n\n"); err != nil {
			return err
		}
		flusher.Flush()
		return nil
	}
	var streamedReasoning strings.Builder
	emitReasoning := func(reasoningDelta string) error {
		if reasoningDelta == "" {
			return nil
		}
		if !started {
			if err := heldActivity(); err != nil {
				return err
			}
		}
		hb.recordStreamEvent(len(reasoningDelta))
		streamedReasoning.WriteString(reasoningDelta)
		var werr error
		timePhase(sessionTurn.turnCost, turncost.PhaseStream, func() {
			werr = writeSSEData(w, chunk(ChatDelta{ReasoningContent: reasoningDelta}, nil, nil))
		})
		lastWrite = time.Now()
		return werr
	}
	reasoningFragments := newUTF8FragmentBuffer(emitReasoning)
	guard := newLiftGuard(emitContent)
	utf8Fragments := newUTF8FragmentBuffer(func(s string) error {
		if !started {
			if err := heldActivity(); err != nil {
				return err
			}
		}
		return guard.write(s)
	})
	opts := append(chatWireSampleOpts(req, sessionTurn, loopDepth), agent.WithPerTokenStream(true))
	if serviceTier, err := parseClientServiceTier(req.ServiceTier); err == nil {
		opts = serviceTier.appendSampleOpt(opts)
	}
	stopQueued := func() {}
	lease, admissionErr := s.beginServedAdmission(liveCtx, sessionTurn, req.Messages, req.Tools, sampleMaxTokens(opts), func() {
		stopQueued = startPrefillKeepalive(liveCtx, w, flusher, durEnv("FAK_STREAM_PREFILL_KEEPALIVE_S", prefillKeepaliveEvery), commitHeaders)
	})
	stopQueued()
	if admissionErr != nil {
		s.writeStreamAdmissionError(w, flusher, headersSent, admissionErr)
		return true
	}
	defer lease.Release()
	stopPrefill = startPrefillKeepalive(liveCtx, w, flusher, durEnv("FAK_STREAM_PREFILL_KEEPALIVE_S", prefillKeepaliveEvery), commitHeaders)
	defer stopPrefill()

	began := time.Now()
	comp, err, ttft := s.executeLiveStreamTurn(ctx, liveCtx, cancelLive, sw, sp, req, sessionTurn, opts, heldActivity, utf8Fragments.write, reasoningFragments.write, began)
	stopHB()
	stopPrefill()
	writeErr := sw.err()
	if err == nil && comp != nil {
		lease.SettleUsage(comp.Usage)
		s.observePrefixReuseTurn(plannerTurnContext(liveCtx, nil, req.Messages, s.contextEpoch), req.Messages, comp)
	}
	err = liveChatCompletionError(ctx, err, writeErr)
	s.recordBufferedTurnCost(sessionTurn, comp, began)
	if comp != nil {
		applyVulkanMTPExecutionHeaders(w, comp.VulkanMTP)
	}
	if err != nil {
		return s.handleChatLiveStreamError(ctx, w, flusher, reqModel, reqTrace, began, hb, started, headersSent, writeErr, err, comp)
	}

	s.accountStreamedTurn(ctx, sessionTurn, comp, req.Messages, began, reqModel, ttft)
	if s.failClosedOnUnparsedToolCalls(w, comp, headersSent, "stream conformance fail-closed", "conformance fail-closed", func() {
		_ = utf8Fragments.flush()
		_ = flushDroppedRemainder(guard, emitContent, comp.Message.Content)
		_ = writeSSEData(w, map[string]any{
			"error": map[string]any{"message": "upstream tool-call format not recognized", "type": "server_error"},
		})
		writeSSEDone(w, flusher)
	}) {
		return true
	}

	return s.finishChatLiveStream(ctx, w, flusher, id, reqModel, reqTrace, created, includeUsage, sessionTurn, began, comp, guard, utf8Fragments, reasoningFragments, &streamedReasoning, start, emitContent, chunk, resultAdmissions, inputTriggerRoute)
}

func startStreamHeartbeat(liveCtx context.Context, w http.ResponseWriter, hb *heartbeatConfig) func() {
	var hbStop chan struct{}
	var hbStopped chan struct{}
	var stopOnce sync.Once
	stopHB := func() {
		stopOnce.Do(func() {
			if hbStop != nil {
				close(hbStop)
				<-hbStopped
			}
		})
	}
	if hb.enabled {
		hbTicker := time.NewTicker(hb.interval)
		hbStop = make(chan struct{})
		hbStopped = make(chan struct{})
		go func() {
			defer close(hbStopped)
			defer hbTicker.Stop()
			for {
				select {
				case <-hbTicker.C:
					hb.emitHeartbeat(w)
				case <-hbStop:
					return
				case <-liveCtx.Done():
					return
				}
			}
		}()
	}
	return stopHB
}

func (s *Server) writeStreamAdmissionError(w http.ResponseWriter, flusher http.Flusher, headersSent bool, admissionErr error) {
	s.logf("gateway: scheduler admission refused (stream): %v", admissionErr)
	if !headersSent {
		s.writeUpstreamErr(w, admissionErr)
		return
	}
	_, _, message := s.plannerErrorStatus(admissionErr)
	if writeSSEData(w, map[string]any{
		"error": map[string]any{"message": message, "type": "server_error"},
	}) == nil {
		writeSSEDone(w, flusher)
	}
}

func (s *Server) executeLiveStreamTurn(
	ctx, liveCtx context.Context,
	cancelLive context.CancelFunc,
	sw *liveChatResponseWriter,
	sp agent.StreamingPlanner,
	req ChatRequest,
	sessionTurn servedSessionTurn,
	opts []agent.SampleOpt,
	heldActivity func() error,
	writeText func(string) error,
	writeReasoning func(string) error,
	began time.Time,
) (*agent.Completion, error, time.Duration) {
	sink := writeText
	held := func() { _ = heldActivity() }
	reasoningSink := writeReasoning
	var sender *CoalescingSender
	senderJoined := false
	if sw.control != nil {
		sender = newCoalescingSender(liveCtx, true, func(chunk DeltaChunk) error {
			if chunk.held {
				return heldActivity()
			}
			if chunk.reasoning {
				return writeReasoning(chunk.Text)
			}
			return writeText(chunk.Text)
		}, cancelLive)
		defer func() {
			if !senderJoined {
				cancelLive()
				_ = sender.Close()
			}
		}()
		sink = func(text string) error { return sender.Send(text, 0) }
		held = func() { _ = sender.activity() }
		reasoningSink = sender.reasoning
	}
	heldCtx := agent.WithStreamReasoningSink(agent.WithStreamHeldActivity(liveCtx, held), reasoningSink)
	turnCtx := withTextToolOffer(plannerTurnContext(heldCtx, nil, req.Messages, s.contextEpoch), req.Tools)
	var firstDelta firstDeltaClock
	comp, err := sp.CompleteStream(turnCtx, firstDelta.wrap(sink), req.Messages, req.Tools, chatRouteOpts(ctx, opts)...)
	if err == nil && comp != nil {
		var reminted int
		comp.Message.ToolCalls, reminted = agent.UniqueToolCallIDs(comp.Message.ToolCalls, req.Messages, "")
		s.metrics.recordToolCallRemints("chat_stream", reminted)
	}
	if sender != nil {
		if deliveryErr := sender.Close(); err == nil {
			err = deliveryErr
		}
		senderJoined = true
	}
	return comp, err, firstDelta.ttft(began)
}

func usageOnlyChunk(id, model string, created int64, usage *agent.Usage) ChatStreamResponse {
	return ChatStreamResponse{
		ID:      id,
		Object:  "chat.completion.chunk",
		Created: created,
		Model:   model,
		Choices: []ChatStreamChoice{},
		Usage:   usage,
	}
}

func writeSSEDone(w http.ResponseWriter, flusher http.Flusher) {
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

type SteeringFrame struct {
	Op        string         `json:"op,omitempty"`         // "steer", "pause", "redirect", etc. (default: "steer")
	StreamID  string         `json:"stream_id,omitempty"`  // Target stream ID
	SessionID string         `json:"session_id,omitempty"` // Target session ID
	Directive string         `json:"directive,omitempty"`  // e.g. "redirect", "pause", "note"
	Text      string         `json:"text,omitempty"`       // Steering guidance note or instruction
	Metadata  map[string]any `json:"metadata,omitempty"`   // Optional arbitrary structured metadata
	Timestamp int64          `json:"timestamp,omitempty"`  // Millisecond epoch timestamp
}

type ActiveStream struct {
	StreamID  string
	SessionID string
	Writer    http.ResponseWriter
	Flusher   http.Flusher
	Channel   chan SteeringFrame
	EmitFunc  func(SteeringFrame) error
	mu        sync.Mutex
	closed    bool
}

func (as *ActiveStream) SynthesizeSteeringEvent(frame SteeringFrame) error {
	as.mu.Lock()
	defer as.mu.Unlock()
	if as.closed {
		return errors.New("active stream is closed")
	}

	if frame.Op == "" {
		frame.Op = "steer"
	}
	if frame.Timestamp == 0 {
		frame.Timestamp = time.Now().UnixMilli()
	}

	// If custom emitter is supplied, invoke it
	if as.EmitFunc != nil {
		if err := as.EmitFunc(frame); err != nil {
			return err
		}
	} else if as.Writer != nil {
		// Synthesize SSE event: steering
		data, err := json.Marshal(frame)
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(as.Writer, "event: steering\ndata: %s\n\n", data); err != nil {
			return err
		}
		if as.Flusher != nil {
			as.Flusher.Flush()
		} else if f, ok := as.Writer.(http.Flusher); ok {
			f.Flush()
		}
	}

	// Forward to channel if registered (e.g. websocket reader or async loop)
	if as.Channel != nil {
		select {
		case as.Channel <- frame:
		default:
			// Non-blocking drop if channel buffer is full
		}
	}

	return nil
}

// StreamRegistration defines registration parameters for an active stream or websocket.
type StreamRegistration struct {
	StreamID  string
	SessionID string
	Writer    http.ResponseWriter
	Channel   chan SteeringFrame
	EmitFunc  func(SteeringFrame) error
}

// StreamRegistry manages active streaming and websocket connections for mid-turn steering.
type StreamRegistry struct {
	mu      sync.RWMutex
	streams map[string]*ActiveStream            // keyed by streamID
	bySess  map[string]map[string]*ActiveStream // sessionID -> map[streamID]*ActiveStream
}

func newStreamRegistry() *StreamRegistry {
	return &StreamRegistry{
		streams: make(map[string]*ActiveStream),
		bySess:  make(map[string]map[string]*ActiveStream),
	}
}

func (r *StreamRegistry) Register(reg StreamRegistration) (*ActiveStream, func()) {
	r.mu.Lock()
	defer r.mu.Unlock()

	id := strings.TrimSpace(reg.StreamID)
	if id == "" {
		id = "stream-" + itoa(uint64(time.Now().UnixNano()))
	}
	sessID := strings.TrimSpace(reg.SessionID)

	as := &ActiveStream{
		StreamID:  id,
		SessionID: sessID,
		Writer:    reg.Writer,
		Channel:   reg.Channel,
		EmitFunc:  reg.EmitFunc,
	}
	if fl, ok := reg.Writer.(http.Flusher); ok {
		as.Flusher = fl
	}

	r.streams[id] = as
	if sessID != "" {
		if r.bySess[sessID] == nil {
			r.bySess[sessID] = make(map[string]*ActiveStream)
		}
		r.bySess[sessID][id] = as
	}

	var once sync.Once
	unreg := func() {
		once.Do(func() {
			r.mu.Lock()
			defer r.mu.Unlock()
			as.mu.Lock()
			as.closed = true
			as.mu.Unlock()

			delete(r.streams, id)
			if sessID != "" && r.bySess[sessID] != nil {
				delete(r.bySess[sessID], id)
				if len(r.bySess[sessID]) == 0 {
					delete(r.bySess, sessID)
				}
			}
		})
	}

	return as, unreg
}

// Inject injects a steering frame into matching active streams by StreamID or SessionID.
func (r *StreamRegistry) Inject(frame SteeringFrame) (int, error) {
	r.mu.RLock()
	var targets []*ActiveStream
	sID := strings.TrimSpace(frame.StreamID)
	sessID := strings.TrimSpace(frame.SessionID)

	if sID != "" {
		if s, ok := r.streams[sID]; ok {
			targets = append(targets, s)
		}
	}
	if len(targets) == 0 && sessID != "" {
		if m, ok := r.bySess[sessID]; ok {
			for _, s := range m {
				targets = append(targets, s)
			}
		}
	}
	// Fallback lookup: if sID matches a session ID
	if len(targets) == 0 && sID != "" {
		if m, ok := r.bySess[sID]; ok {
			for _, s := range m {
				targets = append(targets, s)
			}
		}
	}
	// Fallback lookup: if sessID matches a stream ID
	if len(targets) == 0 && sessID != "" {
		if s, ok := r.streams[sessID]; ok {
			targets = append(targets, s)
		}
	}
	r.mu.RUnlock()

	if len(targets) == 0 {
		return 0, fmt.Errorf("active stream not found: stream_id=%q session_id=%q", frame.StreamID, frame.SessionID)
	}

	injected := 0
	for _, t := range targets {
		if err := t.SynthesizeSteeringEvent(frame); err == nil {
			injected++
		}
	}
	return injected, nil
}

var defaultStreamRegistry = newStreamRegistry()

// StreamRegistry returns the stream registry for this server.
func (s *Server) StreamRegistry() *StreamRegistry {
	if s == nil {
		return defaultStreamRegistry
	}
	return defaultStreamRegistry
}

// RegisterActiveStream registers an active stream with the server's stream registry.
func (s *Server) RegisterActiveStream(reg StreamRegistration) (*ActiveStream, func()) {
	return s.StreamRegistry().Register(reg)
}

func (s *Server) InjectSteering(frame SteeringFrame) (int, error) {
	return s.StreamRegistry().Inject(frame)
}

// InjectSteer injects a steering directive and text for target stream or session ID.
func (s *Server) InjectSteer(targetID, directive, text string, metadata map[string]any) error {
	frame := SteeringFrame{
		Op:        "steer",
		StreamID:  targetID,
		SessionID: targetID,
		Directive: directive,
		Text:      text,
		Metadata:  metadata,
		Timestamp: time.Now().UnixMilli(),
	}
	_, err := s.InjectSteering(frame)
	return err
}

// RegisterActiveStream registers an active stream on the default global registry.
func RegisterActiveStream(reg StreamRegistration) (*ActiveStream, func()) {
	return defaultStreamRegistry.Register(reg)
}

// InjectStreamSteering injects a steering frame on the default global registry.
func InjectStreamSteering(frame SteeringFrame) (int, error) {
	return defaultStreamRegistry.Inject(frame)
}
