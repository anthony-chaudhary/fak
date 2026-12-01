package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/appversion"
	"github.com/anthony-chaudhary/fak/internal/binstamp"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
	"github.com/anthony-chaudhary/fak/internal/perfledger"
)

// PerfRecordSchema versions one per-request serving-performance row.
const PerfRecordSchema = perfledger.Schema

// PerfRecord is one served turn's TTFT / prefill / decode / e2e / cache row.
type PerfRecord = perfledger.Record

func (loc servingLocality) perfLabel() string {
	switch loc {
	case localitySelfHosted:
		return perfledger.LocalitySelfHosted
	case localityVendor:
		return perfledger.LocalityVendor
	default:
		return perfledger.LocalityUnknown
	}
}

// perfDetail is what a served turn knows beyond its token/latency axes: the model
// that served it and, on a native turn, its own engine decode anatomy.
type perfDetail struct {
	model        string
	engine       *perfledger.Engine
	nativeTiming *perfledger.NativeTiming
	prefillRoute *perfledger.PrefillRoute
	completion   *agent.Completion
	nativeLoop   bool
	// upstreamDraft / upstreamAccepted are a proxied upstream's own speculative
	// counts from its llama.cpp-shaped timings.
	upstreamDraft, upstreamAccepted int
	// kvCacheN is the llama.cpp-shaped timings.cache_n: prompt tokens the
	// serving engine reused from its KV cache. Deadline admission falls back
	// to it when the usage block carries no cached-token counter.
	kvCacheN int
	// usageUnreported marks a content-bearing turn whose upstream reported no token
	// counts at all: the row's zeros mean "unobserved", not "free" (#14110).
	usageUnreported bool
	src             perfSource
}

// perfSource carries the HTTP-edge observation: arrival time, closed client
// class, and whether the sender marked a readiness canary or health probe.
type perfSource struct {
	observation *requestObservation
	client      string
	synthetic   bool
	began       time.Time
}

type perfSourceKey struct{}

// perfSourceFromRequest classifies the request headers once at the HTTP edge.
func perfSourceFromRequest(r *http.Request) perfSource {
	client, synthetic := perfledger.ClassifyClient(r.Header.Get(perfledger.ProbeHeader), r.Header.Get(perfledger.ClientHeader), r.Header.Get("User-Agent"))
	return perfSource{client: client, synthetic: synthetic}
}

func withPerfSource(ctx context.Context, src perfSource) context.Context {
	return context.WithValue(ctx, perfSourceKey{}, src)
}

// perfSourceFrom is the request's source; a context that never crossed the HTTP
// edge yields the zero source, which leaves the row's client unrecorded.
func perfSourceFrom(ctx context.Context) perfSource {
	if ctx == nil {
		return perfSource{}
	}
	src, _ := ctx.Value(perfSourceKey{}).(perfSource)
	return src
}

func (src perfSource) elapsed(fallback time.Duration) time.Duration {
	if src.began.IsZero() {
		return fallback
	}
	return time.Since(src.began)
}

func (src perfSource) apply(rec *perfledger.Record) {
	rec.Client, rec.Synthetic = src.client, src.synthetic
	applyRequestObservation(src.observation, rec)
}

// perfDetailFromCompletion lifts the planner-reported model and native decode
// summary off a Completion. A non-native completion yields no engine anatomy.
func perfDetailFromCompletion(comp *agent.Completion) perfDetail {
	if comp == nil {
		return perfDetail{}
	}
	d := perfDetail{model: comp.Model, completion: comp}
	d.prefillRoute = prefillRouteFromReceipt(comp.NativeInference)
	if t := comp.Timings; t != nil && t.CacheN > 0 {
		d.kvCacheN = t.CacheN
	}
	if nd := comp.NativeDecode; nd != nil {
		e := &perfledger.Engine{Path: nd.Path, CohortSize: nd.CohortSize}
		if sp := nd.Speculative; sp != nil {
			e.SpecRounds, e.SpecDraftTokens, e.SpecAcceptedTokens = sp.Rounds, sp.DraftTokens, sp.AcceptedTokens
		}
		if cost := nd.SpeculativeCost; cost != nil {
			e.SpeculativeCost = &perfledger.SpeculativeDecodeCost{
				Scope: cost.Scope, Attempts: cost.Attempts,
				Completed:         perfledger.SpeculativeAttemptCost(cost.Completed),
				ProposalError:     perfledger.SpeculativeAttemptCost(cost.ProposalError),
				EmptyProposal:     perfledger.SpeculativeAttemptCost(cost.EmptyProposal),
				VerificationError: perfledger.SpeculativeAttemptCost(cost.VerificationError),
				Cancelled:         perfledger.SpeculativeAttemptCost(cost.Cancelled),
				Incomplete:        perfledger.SpeculativeAttemptCost(cost.Incomplete),
			}
		}
		d.engine = e
		if t := comp.Timings; t != nil {
			d.nativeTiming = perfledger.NewNativeTiming(t.PromptN, t.PredictedN, t.PromptMS, t.PredictedMS)
		}
	} else if t := comp.Timings; t != nil && t.DraftN > 0 {
		d.upstreamDraft = t.DraftN
		d.upstreamAccepted = min(max(t.DraftNAccepted, 0), t.DraftN)
	}
	return d
}

// prefillRouteFromReceipt preserves request-level completeness and qualification.
// Status describes only the representative observed call, not every chunk.
// Executed but unobserved calls remain present without invented route strings;
// absent aggregates and aggregates with no executed calls are omitted.
func prefillRouteFromReceipt(receipt *model.NativeInferenceReceipt) *perfledger.PrefillRoute {
	if receipt == nil || receipt.Qwen35SequencePrefillRoute == nil || receipt.Qwen35SequencePrefillRoute.PrefillCalls <= 0 {
		return nil
	}
	aggregate := receipt.Qwen35SequencePrefillRoute
	route := &perfledger.PrefillRoute{
		PrefillCalls:                aggregate.PrefillCalls,
		ObservedCalls:               aggregate.ObservedCalls,
		Complete:                    aggregate.Complete,
		NativePerformanceQualifying: aggregate.NativePerformanceQualifying,
	}
	if status := aggregate.Status; status != nil {
		route.RequestedPath, route.EffectivePath = status.RequestedPath, status.EffectivePath
		route.DeclineReason, route.FallbackActive = status.DeclineReason, status.FallbackActive
	}
	return route
}

func completionBenchEvidence(comp *agent.Completion) *perfledger.BenchEvidence {
	if comp == nil {
		return nil
	}
	complete := false
	switch comp.FinishReason {
	case "stop", "length", "tool_calls", "function_call", "end_turn", "max_tokens", "stop_sequence", "tool_use", "eos":
		complete = true
	}
	raw := bytes.TrimSpace(comp.Raw)
	var usage, runtimeRaw json.RawMessage
	if len(raw) > 4<<20 {
		complete = false
	} else if len(raw) > 0 {
		if raw[0] == '{' {
			var valid bool
			usage, runtimeRaw, valid = completionBenchPayload(raw)
			complete = complete && valid
		} else {
			done, valid := false, true
			scanner := bufio.NewScanner(bytes.NewReader(raw))
			scanner.Buffer(make([]byte, 1024), 1<<20)
			for scanner.Scan() {
				line := bytes.TrimSpace(scanner.Bytes())
				if bytes.HasPrefix(line, []byte("event:")) {
					if bytes.Equal(bytes.TrimSpace(line[len("event:"):]), []byte("error")) {
						valid = false
						break
					}
					continue
				}
				if len(line) == 0 || line[0] == ':' || bytes.HasPrefix(line, []byte("id:")) || bytes.HasPrefix(line, []byte("retry:")) {
					continue
				}
				if !bytes.HasPrefix(line, []byte("data:")) {
					valid = false
					break
				}
				payload := bytes.TrimSpace(line[len("data:"):])
				if bytes.Equal(payload, []byte("[DONE]")) {
					done = true
					continue
				}
				observedUsage, observedRuntime, ok := completionBenchPayload(payload)
				if !ok || done {
					valid = false
					break
				}
				if observedUsage != nil {
					usage = observedUsage
				}
				if observedRuntime != nil {
					runtimeRaw = observedRuntime
				}
			}
			if !valid || scanner.Err() != nil {
				usage, runtimeRaw = nil, nil
			}
			complete = complete && done && valid && scanner.Err() == nil
		}
	}
	var runtime struct {
		TokenSHA    json.RawMessage `json:"token_sha"`
		TokenSHA256 json.RawMessage `json:"token_sha256"`
	}
	tokenSHA, tokenSHA256 := "", ""
	if json.Unmarshal(runtimeRaw, &runtime) == nil {
		if json.Unmarshal(runtime.TokenSHA, &tokenSHA) != nil {
			tokenSHA = ""
		}
		if json.Unmarshal(runtime.TokenSHA256, &tokenSHA256) != nil {
			tokenSHA256 = ""
		}
	}
	return perfledger.NewBenchEvidenceWithTokenSHA256(usage, comp.Message.Content, comp.Message.ReasoningContent, tokenSHA, tokenSHA256, complete)
}

func completionBenchPayload(raw []byte) (json.RawMessage, json.RawMessage, bool) {
	var payload map[string]json.RawMessage
	if json.Unmarshal(raw, &payload) != nil || payload == nil {
		return nil, nil, false
	}
	if errorRaw, ok := payload["error"]; ok && !bytes.Equal(bytes.TrimSpace(errorRaw), []byte("null")) {
		return nil, nil, false
	}
	return payload["usage"], payload["tensorfold"], true
}

// perfIdentity is the server identity stamped on every perf row. Backend is
// resolved only for a direct in-kernel planner; a proxy or dual planner leaves it
// empty rather than naming a backend that may not have served the turn.
func (s *Server) perfIdentity() perfledger.Identity {
	id := perfledger.Identity{Planner: plannerKind(s.planner), Version: perfBuildVersion()}
	if ikp, ok := s.planner.(*agent.InKernelPlanner); ok {
		id.Backend, _ = ikp.ExecutionIdentity()
	}
	if host, err := os.Hostname(); err == nil {
		id.Host = host
	}
	return id
}

// perfBuildVersion is the app version, with the VCS revision appended for an
// unstamped dev build so two dev binaries on one host stay distinguishable.
func perfBuildVersion() string {
	v := appversion.Current()
	if v != "dev" {
		return v
	}
	st := binstamp.Self()
	if len(st.Revision) < 12 {
		return v
	}
	v += "+" + st.Revision[:12]
	if st.Dirty {
		v += "-dirty"
	}
	return v
}

// setPerfIdentity installs the identity every later row carries; defaultModel
// fills a successful row whose turn reported no model of its own.
func (m *gatewayMetrics) setPerfIdentity(defaultModel string, id perfledger.Identity) {
	if m != nil {
		m.perfServedBy.Store(&perfledger.ServedBy{Model: strings.TrimSpace(defaultModel), Identity: id})
	}
}

// recordPerf folds one served turn into the bounded ring and hands it to the
// durable sink. Offer is a non-blocking channel send, so the served turn never
// waits on disk.
func (m *gatewayMetrics) recordPerf(loc servingLocality, promptTok, complTok, cachedTok int, finishReason string, dur, ttft time.Duration, detail perfDetail) {
	if m == nil {
		return
	}
	rec := perfledger.NewRecord(time.Now(), finishReason, loc.perfLabel(), promptTok, complTok, cachedTok, dur, ttft)
	// Keep model phase/rate measurements on the planner clock. End-to-end time
	// and the server's write deadline also include decoding and admission.
	elapsed := max(detail.src.elapsed(dur), 0)
	rec.E2EMS = float64(elapsed.Round(time.Microsecond)) / float64(time.Millisecond)
	if detail.nativeLoop {
		// An owned loop's client TTFT can span model/tool/model turns. Preserve it
		// as client latency, but do not present it as an engine phase estimate.
		rec.PrefillTPS, rec.DecodeTPS = 0, 0
	}
	if ttft <= 0 && m.pastWriteDeadline(elapsed) {
		// A buffered turn writes its body only after the planner returns; past the
		// server's WriteTimeout that write is refused, so the client got nothing.
		rec = perfledger.NewFailureRecord(time.Now(), loc.perfLabel(), perfledger.ErrorClientWriteTimeout, 0, elapsed, 0)
	}
	rec.Model = strings.TrimSpace(detail.model)
	rec.UsageUnreported = detail.usageUnreported
	rec.Engine = detail.engine
	rec.NativeTiming = detail.nativeTiming
	rec.PrefillRoute = detail.prefillRoute
	rec.UpstreamSpecDraftTokens, rec.UpstreamSpecAcceptedTokens = detail.upstreamDraft, detail.upstreamAccepted
	if rec.Error == "" {
		rec.BenchEvidence = completionBenchEvidence(detail.completion)
	}
	decode, decodeOK := m.observeDecodeWindowReceipt(detail.src)
	detail.src.apply(&rec)
	committed := m.commitPerf(rec)
	m.recordRequestPhases(committed, decode, decodeOK, requestPhaseMarksFrom(detail.src))
}

// observeDecodeWindowReceipt claims one request's decode-window kernel/decode
// split, once per request, books it into the native phase counters, and returns
// it for the request's full phase receipt. It also claims the request's v3
// host-overhead decomposition from the same accumulator, once per request, and
// retains it on the observation as a seam for the row's repetition fields.
func (m *gatewayMetrics) observeDecodeWindowReceipt(src perfSource) (nativeperf.PhaseReceipt, bool) {
	o := src.observation
	if o == nil {
		return nativeperf.PhaseReceipt{}, false
	}
	o.mu.Lock()
	ctx := o.phaseContext
	o.mu.Unlock()
	acc := nativeperf.RequestDecodeHostWork(ctx)
	receipt, ok := acc.ClaimPhaseReceipt()
	if ok && m.nativePhases != nil {
		m.nativePhases.ObservePhases(receipt, time.Now())
	}
	var rep nativeperf.Repetition
	if acc.ClaimHostOverhead(&rep) {
		o.mu.Lock()
		o.hostOverhead = &rep
		o.mu.Unlock()
	}
	return receipt, ok
}

// recordPerfFailure emits the perf row for a turn that failed before completing.
// It deliberately leaves the fak_gateway_inference_* counters alone: a turn that
// produced no tokens is not a generation, but its latency is still part of what
// the client saw, so dropping it would hide the slow tail.
func (m *gatewayMetrics) recordPerfFailure(src perfSource, loc servingLocality, errClass string, status int, dur, ttft time.Duration, completions ...*agent.Completion) {
	if m == nil {
		return
	}
	m.observeDecodeWindowReceipt(src)
	rec := perfledger.NewFailureRecord(time.Now(), loc.perfLabel(), errClass, status, src.elapsed(dur), ttft)
	if len(completions) > 0 {
		detail := perfDetailFromCompletion(completions[0])
		rec.Model, rec.Engine = strings.TrimSpace(detail.model), detail.engine
	}
	src.apply(&rec)
	m.commitPerf(rec)
}

// commitPerf stamps identity, appends the row to the ring and durable sink, and
// returns the row as committed.
func (m *gatewayMetrics) commitPerf(rec perfledger.Record) perfledger.Record {
	if sb := m.perfServedBy.Load(); sb != nil {
		rec.Identity = sb.Identity
		if rec.Model == "" && rec.Error == "" {
			rec.Model = sb.Model
		}
	}
	if rec.GPUBusyPercent == nil {
		rec.GPUBusyPercent = sampleGPUBusy()
	}
	m.perfMu.Lock()
	m.appendPerfLocked(rec)
	m.perfMu.Unlock()
	if sink := m.perfSink.Load(); sink != nil {
		sink.Offer(rec)
	}
	return rec
}

// recordFailedTurn records the perf row for a served turn whose planner call
// failed. committed reports that response bytes were already on the wire, so the
// client saw 200 and then an in-stream error.
func (s *Server) recordFailedTurn(ctx context.Context, loc servingLocality, err error, began time.Time, ttft time.Duration, committed bool, completions ...*agent.Completion) {
	if s == nil || s.metrics == nil || err == nil {
		return
	}
	class := perfErrorClass(ctx, err)
	if class == perfledger.ErrorStall && !committed && ttft <= 0 {
		// A streamed upstream that went idle before the client saw any byte is, to
		// the client, the same first-token timeout the buffered watchdog reports.
		class = perfledger.ErrorFirstTokenTimeout
	}
	elapsed := perfSourceFrom(ctx).elapsed(time.Since(began))
	status := http.StatusOK
	switch {
	case !committed && s.metrics.pastWriteDeadline(elapsed):
		// The error response would be written after the server's write deadline: the
		// client saw no status, whatever the upstream failure was.
		class, status = perfledger.ErrorClientWriteTimeout, 0
	case committed:
	case class == perfledger.ErrorClientCanceled:
		status = statusClientClosedRequest
	default:
		status, _, _ = upstreamErrorStatus(err)
	}
	s.metrics.recordPerfFailure(perfSourceFrom(ctx), loc, class, status, elapsed, ttft, completions...)
}

func (m *gatewayMetrics) setHTTPWriteTimeout(d time.Duration) {
	if m != nil && d > 0 {
		m.httpWriteTimeout.Store(int64(d))
	}
}

// pastWriteDeadline reports that a turn outlived the server's WriteTimeout.
// HTTP callers include time since the request entered the handler, immediately
// after its headers were read. Streams lift that deadline once their
// SSE header is committed (clearStreamWriteDeadline); callers only ask for turns
// that wrote nothing yet.
func (m *gatewayMetrics) pastWriteDeadline(dur time.Duration) bool {
	if m == nil {
		return false
	}
	wt := time.Duration(m.httpWriteTimeout.Load())
	return wt > 0 && dur > wt
}

// statusClientClosedRequest is the de-facto (nginx) status for a request the
// client abandoned before a response was written.
const statusClientClosedRequest = 499

func perfErrorClass(ctx context.Context, err error) string {
	var stalled *agent.UpstreamStalledError
	var unreachable *agent.UpstreamUnreachableError
	var idleReset *agent.UpstreamIdleResetError
	var upstreamStatus *agent.UpstreamStatusError
	// Typed upstream failures win over a canceled ctx: the gateway may cancel the
	// turn's context itself while unwinding a stall, which is not a client cancel.
	switch {
	case errors.Is(err, context.Canceled):
		return perfledger.ErrorClientCanceled
	case agent.IsFirstTokenStall(err):
		return perfledger.ErrorFirstTokenTimeout
	case errors.As(err, &stalled):
		return perfledger.ErrorStall
	case errors.Is(err, context.DeadlineExceeded):
		return perfledger.ErrorDeadline
	case errors.As(err, &unreachable):
		return perfledger.ErrorUpstreamUnreachable
	case errors.As(err, &idleReset):
		return perfledger.ErrorUpstreamIdleReset
	case errors.As(err, &upstreamStatus):
		return perfledger.ErrorUpstreamStatus
	case ctx != nil && errors.Is(ctx.Err(), context.Canceled):
		return perfledger.ErrorClientCanceled
	default:
		return perfledger.ErrorUpstream
	}
}

func (m *gatewayMetrics) appendPerfLocked(recs ...perfledger.Record) {
	m.perfRecords = append(m.perfRecords, recs...)
	if len(m.perfRecords) > perfledger.RingCap {
		trimmed := make([]perfledger.Record, perfledger.RingCap)
		copy(trimmed, m.perfRecords[len(m.perfRecords)-perfledger.RingCap:])
		m.perfRecords = trimmed
		m.perfRecordsDropped = true
	}
}

func (m *gatewayMetrics) perfRecordsSnapshot() ([]perfledger.Record, bool, uint64) {
	if m == nil {
		return nil, false, 0
	}
	m.perfMu.Lock()
	out := make([]perfledger.Record, len(m.perfRecords))
	copy(out, m.perfRecords)
	capped := m.perfRecordsDropped
	m.perfMu.Unlock()
	return out, capped, m.perfSink.Load().Dropped()
}

// SetPerfLedger installs the durable perf sink and seeds the in-memory ring
// with prior history (oldest first) so the read survives a restart. seedCapped
// reports that the seed was itself a bounded tail of a longer ledger. A nil sink
// leaves the ring memory-only. With a non-nil sink it also opens the phase
// receipt writer at the sink's sibling path, so the six-bucket breakdown is
// durable alongside the latency axes; replacing the sink closes any previously
// installed phase writer.
func (s *Server) SetPerfLedger(sink *perfledger.Writer, seed []perfledger.Record, seedCapped bool) {
	if s == nil || s.metrics == nil {
		return
	}
	m := s.metrics
	m.perfMu.Lock()
	if len(seed) > 0 {
		prior := m.perfRecords
		m.perfRecords = nil
		m.appendPerfLocked(seed...)
		m.appendPerfLocked(prior...)
	}
	if seedCapped {
		m.perfRecordsDropped = true
	}
	m.perfMu.Unlock()
	m.perfSink.Store(sink)
	var pw *phaseLedgerWriter
	if sink != nil {
		pw = OpenPhaseLedgerWriter(PhaseLedgerSiblingPath(sink.Path()), perfledger.DefaultMaxBytes)
	}
	if prev := m.phaseSink.Swap(pw); prev != nil {
		_ = prev.Close()
	}
}

// ClosePhaseLedger flushes and closes the durable phase-receipt writer
// installed by SetPerfLedger. Safe to call when none is installed or when the
// default ledger was off.
func (s *Server) ClosePhaseLedger() error {
	if s == nil || s.metrics == nil {
		return nil
	}
	pw := s.metrics.phaseSink.Swap(nil)
	if pw == nil {
		return nil
	}
	return pw.Close()
}

// PerfReport folds the last n retained per-request perf rows.
func (s *Server) PerfReport(n int) perfledger.Report {
	if s == nil || s.metrics == nil {
		return perfledger.BuildReport(nil, n, false, 0)
	}
	recs, capped, dropped := s.metrics.perfRecordsSnapshot()
	rep := perfledger.BuildReport(recs, n, capped, dropped)
	rep.Source = "live"
	return rep
}

// handleFakPerfRecent serves GET /v1/fak/perf/recent: the last N served turns'
// TTFT / prefill / decode / e2e / cache rows plus the summary fold.
//
//	?n=<int>        rows to fold (default 50, max perfledger.RingCap)
//	?format=compact one text line instead of JSON
func (s *Server) handleFakPerfRecent(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	q := r.URL.Query()
	n := perfledger.DefaultRecent
	if raw := strings.TrimSpace(q.Get("n")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v <= 0 {
			http.Error(w, "n must be a positive integer", http.StatusBadRequest)
			return
		}
		n = v
	}
	rep := s.PerfReport(n)
	switch q.Get("format") {
	case "", "json":
		writeJSON(w, http.StatusOK, rep)
	case "compact":
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = w.Write([]byte(perfledger.RenderCompact(rep) + "\n"))
	default:
		http.Error(w, "format must be json or compact", http.StatusBadRequest)
	}
}
