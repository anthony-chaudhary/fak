package gateway

import (
	"bufio"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"runtime"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func (m *gatewayMetrics) observeHTTP(route, method string, status int, dur time.Duration) {
	if m == nil {
		return
	}
	key := httpMetricKey{route: route, method: method, status: itoa(uint64(status))}
	m.mu.Lock()
	counter := m.http[key]
	if counter == nil {
		counter = newLatencyCounter()
		m.http[key] = counter
	}
	counter.observe(dur.Seconds())
	m.mu.Unlock()
}

func (m *gatewayMetrics) observeOperation(operation string, v WireVerdict, err error, dur time.Duration) {
	if m == nil {
		return
	}
	key := operationMetricKey{
		operation:      operation,
		verdict:        v.Kind,
		reason:         v.Reason,
		refusalSubtype: v.RefusalSubtype,
	}
	if err != nil || key.verdict == "" {
		key.verdict = "ERROR"
	}
	key.disposition = v.Disposition
	key.by = v.By
	m.mu.Lock()
	counter := m.operations[key]
	if counter == nil {
		counter = newLatencyCounter()
		m.operations[key] = counter
	}
	counter.observe(dur.Seconds())
	m.mu.Unlock()
}

type httpMetricSnapshot struct {
	key httpMetricKey
	val latencySnapshot
}

type operationMetricSnapshot struct {
	key operationMetricKey
	val latencySnapshot
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = w.Write([]byte(s.renderMetrics()))
}

func WriteKVUtilizationHeaders(w http.ResponseWriter, utilization float64, maxTokenCapacity int) {
	if w == nil {
		return
	}
	if utilization < 0 {
		utilization = 0
	} else if utilization > 1 {
		utilization = 1
	}
	w.Header().Set("X-Fak-KV-Utilization", fmt.Sprintf("%.6f", utilization))
	if maxTokenCapacity > 0 {
		w.Header().Set("X-Fak-Max-Token-Capacity", fmt.Sprintf("%d", maxTokenCapacity))
	}
}

type statusRecorder struct {
	http.ResponseWriter
	status                 int
	bytes                  int64
	liveWriteDeadlineOwned bool
}

func (r *statusRecorder) ownLiveWriteDeadline() { r.liveWriteDeadlineOwned = true }

func (r *statusRecorder) WriteHeader(status int) {
	if r.status != 0 {
		return
	}
	if status >= 100 && status < 200 && status != http.StatusSwitchingProtocols {
		r.ResponseWriter.WriteHeader(status)
		return
	}
	r.status = status
	if !r.liveWriteDeadlineOwned {
		clearStreamWriteDeadline(r.ResponseWriter, status)
	}
	r.ResponseWriter.WriteHeader(status)
}

func clearStreamWriteDeadline(w http.ResponseWriter, status int) {
	if status != http.StatusOK || !strings.HasPrefix(w.Header().Get("Content-Type"), "text/event-stream") {
		return
	}
	_ = http.NewResponseController(w).SetWriteDeadline(time.Time{})
}

func (r *statusRecorder) Write(p []byte) (int, error) {
	if r.status == 0 {
		r.WriteHeader(http.StatusOK)
	}
	n, err := r.ResponseWriter.Write(p)
	r.bytes += int64(n)
	return n, err
}

func newStatusRecorder(w http.ResponseWriter) (*statusRecorder, http.ResponseWriter) {
	r := &statusRecorder{ResponseWriter: w}
	if _, ok := w.(http.Flusher); ok {
		return r, &statusRecorderFlusher{statusRecorderFlushError: &statusRecorderFlushError{statusRecorder: r}}
	}
	if _, ok := w.(interface{ FlushError() error }); ok {
		return r, &statusRecorderFlushError{statusRecorder: r}
	}
	return r, r
}

type statusRecorderFlushError struct {
	*statusRecorder
}

func (r *statusRecorderFlushError) FlushError() error {
	if r.status == 0 {
		r.WriteHeader(http.StatusOK)
	}
	if f, ok := r.ResponseWriter.(interface{ FlushError() error }); ok {
		return f.FlushError()
	}
	r.ResponseWriter.(http.Flusher).Flush()
	return nil
}

type statusRecorderFlusher struct {
	*statusRecorderFlushError
}

func (r *statusRecorderFlusher) Flush() {
	_ = r.FlushError()
}

func (r *statusRecorder) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	if hj, ok := r.ResponseWriter.(http.Hijacker); ok {
		if r.status == 0 {
			r.status = http.StatusSwitchingProtocols
		}
		return hj.Hijack()
	}
	return nil, nil, errors.New("underlying ResponseWriter does not implement http.Hijacker")
}

func (r *statusRecorder) Unwrap() http.ResponseWriter {
	return r.ResponseWriter
}

func (s *Server) withMetrics(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		atomic.AddInt64(&s.metrics.inflight, 1)
		defer atomic.AddInt64(&s.metrics.inflight, -1)
		route := routeForMetrics(r.URL.Path)
		if route != "/metrics" && route != "/v1/fak/observation" && route != "/v1/fak/observation/requests" && route != "/v1/fak/observation/engine" && route != "/v1/fak/features/proof" {
			liveID := s.metrics.beginInflight(route, start)
			defer s.metrics.endInflight(liveID)
			src := perfSourceFromRequest(r)
			src.began = start
			src.observation = newRequestObservation(r)
			w.Header().Set("X-Fak-Request-Id", src.observation.requestID)
			r = r.WithContext(withPerfSource(withInflightID(r.Context(), liveID), src))
		}
		traceID := ensureHTTPTrace(s, w, r)
		rec, responseWriter := newStatusRecorder(w)
		defer func() {
			if current := requestTraceID(r); current != "" {
				traceID = current
			}
			if p := recover(); p != nil {
				if p == http.ErrAbortHandler {
					panic(p)
				}
				origin := panicOriginFrame()
				s.noteServedPanic(r.URL.Path, p)
				if rec.status == 0 {
					writeRecoveredPanicErr(rec, p)
				}
				s.logRecoveredPanic(r, route, traceID, origin, p)
			}
			status := rec.status
			if status == 0 {
				status = http.StatusOK
			}
			dur := time.Since(start)
			s.metrics.observeHTTP(route, r.Method, status, dur)
			if ctx, err := parseTraceparent(r.Header.Get(traceparentHeader)); err == nil {
				s.otlp.enqueue(otlpSpan{TraceID: ctx.TraceID, SpanID: ctx.ParentID, Name: r.Method + " " + route, Route: route, Method: r.Method, Status: status, Start: start, End: start.Add(dur)})
			}
			s.logHTTPRequest(r, route, status, dur, rec.bytes, traceID)
		}()
		next.ServeHTTP(responseWriter, r)
	})
}

func (s *Server) logHTTPRequest(r *http.Request, route string, status int, dur time.Duration, bytes int64, traceID string) {
	if s.logf == nil {
		return
	}
	ev := map[string]any{
		"event":       "gateway_http_request",
		"method":      r.Method,
		"route":       route,
		"path":        r.URL.Path,
		"status":      status,
		"duration_ms": float64(dur.Microseconds()) / 1000.0,
		"bytes":       bytes,
	}
	if traceID != "" {
		ev["trace_id"] = traceID
	}
	if tracker := FeatureActivationTrackerFromContext(r.Context()); tracker != nil {
		ev["feature_used"] = tracker.Snapshot().Used
	}
	if ua := r.Header.Get("User-Agent"); ua != "" {
		ev["user_agent"] = ua
	}
	b, err := json.Marshal(ev)
	if err != nil {
		return
	}
	s.logf("%s", b)
}

func (s *Server) logRecoveredPanic(r *http.Request, route, traceID, origin string, p any) {
	if s.logf == nil {
		return
	}
	ev := map[string]any{
		"event":  "gateway_recovered_panic",
		"msg":    "recovered handler panic",
		"method": r.Method,
		"route":  route,
		"path":   r.URL.Path,
		"panic":  fmt.Sprintf("%v", p),
	}
	if origin != "" {
		ev["origin"] = origin
	}
	if traceID != "" {
		ev["trace_id"] = traceID
	}
	b, err := json.Marshal(ev)
	if err != nil {
		return
	}
	s.logf("%s", b)
}

func panicOriginFrame() string {
	var pcs [64]uintptr
	n := runtime.Callers(0, pcs[:])
	if n == 0 {
		return ""
	}
	frames := runtime.CallersFrames(pcs[:n])
	sawPanic := false
	for {
		fr, more := frames.Next()
		if strings.HasPrefix(fr.Function, "runtime.") {
			if fr.Function == "runtime.gopanic" {
				sawPanic = true
			}
			if !more {
				break
			}
			continue
		}
		if sawPanic && fr.Function != "" {
			fn := fr.Function
			if i := strings.LastIndex(fn, "/"); i >= 0 {
				fn = fn[i+1:]
			}
			file := fr.File
			if i := strings.LastIndex(file, "/"); i >= 0 {
				file = file[i+1:]
			}
			return fmt.Sprintf("%s (%s:%d)", fn, file, fr.Line)
		}
		if !more {
			break
		}
	}
	return ""
}

func (s *Server) logGatewayOperation(operation, traceID, tool string, v WireVerdict, opErr error, dur time.Duration) {
	if s == nil {
		return
	}
	if operation == "adjudicate" && s.orgAudit != nil {
		verdict := v.Kind
		if opErr != nil {
			verdict = "ERROR"
		}
		s.orgAudit.Emit(tool, verdict, v.Reason, map[string]int64{})
	}
	if s.logf == nil {
		return
	}
	verdict := v.Kind
	if opErr != nil && verdict == "" {
		verdict = "ERROR"
	}
	// Declaration order matches encoding/json's sorted legacy map keys.
	ev := struct {
		By          string  `json:"by,omitempty"`
		Disposition string  `json:"disposition,omitempty"`
		DurationMS  float64 `json:"duration_ms"`
		Error       *string `json:"error,omitempty"`
		Event       string  `json:"event"`
		Operation   string  `json:"operation"`
		Reason      string  `json:"reason,omitempty"`
		Tool        string  `json:"tool"`
		TraceID     string  `json:"trace_id"`
		Verdict     string  `json:"verdict"`
	}{
		By: v.By, Disposition: v.Disposition,
		DurationMS: float64(dur.Microseconds()) / 1000.0,
		Event:      "gateway_operation", Operation: operation, Reason: v.Reason,
		Tool: tool, TraceID: strings.TrimSpace(traceID), Verdict: verdict,
	}
	if opErr != nil {
		// A nonnil error with an empty message still emits the error key.
		message := opErr.Error()
		ev.Error = &message
	}
	b, err := json.Marshal(ev)
	if err != nil {
		return
	}
	s.logf("%s", b)
}

const traceHeader = "X-Trace-Id"

func ensureHTTPTrace(s *Server, w http.ResponseWriter, r *http.Request) string {
	var ctx traceContext
	var traceID string
	if parsed, err := parseTraceparent(r.Header.Get(traceparentHeader)); err == nil {
		ctx = newTraceContext(parsed.TraceID, parsed.Flags)
		traceID = ctx.TraceID
	} else {
		if strings.TrimSpace(r.Header.Get(traceparentHeader)) != "" && s != nil {
			atomic.AddUint64(&s.traceparentInvalid, 1)
		}
		traceID = requestTraceID(r)
		if traceID == "" && s != nil {
			traceID = s.headerlessTrace(r)
			if s.DefaultTraceID() == UnkeyedPerConnectionTraceID {
				*r = *r.WithContext(context.WithValue(r.Context(), unkeyedTraceGeneratedKey{}, true))
			}
		}
		ctx = newTraceContext(w3cTraceID(traceID), 0)
	}
	if traceID == "" {
		traceID = ctx.TraceID
	}
	r.Header.Set(traceHeader, traceID)
	r.Header.Set(traceparentHeader, ctx.String())
	*r = *r.WithContext(agent.WithTraceContext(r.Context(), ctx.String(), r.Header.Get("tracestate")))
	w.Header().Set(traceHeader, traceID)
	w.Header().Set(traceparentHeader, ctx.String())
	return traceID
}

func w3cTraceID(traceID string) string {
	traceID = strings.TrimSpace(traceID)
	if len(traceID) != 32 || allZeroHex(traceID) {
		return ""
	}
	if _, err := hex.DecodeString(traceID); err != nil {
		return ""
	}
	return strings.ToLower(traceID)
}

func requestTraceID(r *http.Request) string {
	if r == nil {
		return ""
	}
	if id := strings.TrimSpace(r.Header.Get(traceHeader)); id != "" {
		return id
	}
	return strings.TrimSpace(r.Header.Get("X-Request-ID"))
}

func (s *Server) useHTTPTrace(w http.ResponseWriter, r *http.Request, preferred string) string {
	traceID := strings.TrimSpace(preferred)
	if traceID == "" {
		traceID = requestTraceID(r)
	}
	if traceID == "" && s != nil {
		traceID = s.headerlessTrace(r)
	}
	if traceID != "" {
		r.Header.Set(traceHeader, traceID)
		w.Header().Set(traceHeader, traceID)
	}
	return traceID
}

func routeForMetrics(path string) string {
	switch path {
	case "/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens",
		"/v1/fak/syscall", "/v1/fak/adjudicate", "/v1/fak/admit",
		"/v1/fak/changes", "/v1/fak/session/changes", "/v1/fak/revoke", "/v1/fak/policy/reload", "/v1/fak/policy/rollback",
		"/v1/fak/route/reload", "/v1/fak/kv/reload", "/v1/fak/trace/reset", "/v1/models", "/mcp", "/healthz", "/metrics",
		"/props", "/slots",
		"/debug/vars", "/v1/fak/observation", "/v1/fak/observation/requests", "/v1/fak/observation/engine", "/v1/fak/features/proof":
		return path
	default:
		if strings.HasPrefix(path, "/v1/fak/") {
			return "/v1/fak/*"
		}
		if strings.HasPrefix(path, "/v1beta/") {
			return "/v1beta/*"
		}
		if strings.HasPrefix(path, "/v1/responses/") {
			return "/v1/responses/*"
		}
		return "other"
	}
}

type inflightIDCtxKey struct{}

func withInflightID(ctx context.Context, id uint64) context.Context {
	return context.WithValue(ctx, inflightIDCtxKey{}, id)
}

func inflightIDFromCtx(ctx context.Context) uint64 {
	id, _ := ctx.Value(inflightIDCtxKey{}).(uint64)
	return id
}

const observationRequestsSchemaV1 = "fak.observation.requests.v1"

const maxObservationRequests = 256

type observationRequestsWire struct {
	Schema    string            `json:"schema"`
	Count     int               `json:"count"`
	Truncated int               `json:"truncated"`
	Requests  []RequestSnapshot `json:"requests"`
}

func (s *Server) handleFakObservationRequests(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	if values, selected, err := requestOutcomeQuery(r); selected {
		s.handleRequestOutcome(w, r, values, err)
		return
	}
	writeJSON(w, http.StatusOK, s.observationRequestsWithProgress(time.Now(), r.URL.Query().Get("progress") == "1"))
}

// observationRequests is the progress=0 envelope: identity/route/timing only.
func (s *Server) observationRequests(now time.Time) observationRequestsWire {
	return s.observationRequestsWithProgress(now, false)
}

func (s *Server) observationRequestsWithProgress(now time.Time, withProgress bool) observationRequestsWire {
	m := s.metrics
	if m == nil {
		m = newGatewayMetrics(now)
	}
	reqs := m.SnapshotInflight(now)
	truncated := 0
	total := len(reqs)
	if total > maxObservationRequests {
		truncated = total - maxObservationRequests
		reqs = reqs[len(reqs)-maxObservationRequests:]
	}
	out := make([]RequestSnapshot, len(reqs))
	for i, row := range reqs {
		if withProgress {
			out[i] = row
		} else {
			out[i] = RequestSnapshot{
				ID:         row.ID,
				Route:      row.Route,
				State:      row.State,
				StartAgeMs: row.StartAgeMs,
			}
		}
	}
	return observationRequestsWire{
		Schema:    observationRequestsSchemaV1,
		Count:     total,
		Truncated: truncated,
		Requests:  out,
	}
}
