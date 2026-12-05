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

type perfDetail struct {
	model                           string
	engine                          *perfledger.Engine
	nativeTiming                    *perfledger.NativeTiming
	prefillRoute                    *perfledger.PrefillRoute
	completion                      *agent.Completion
	nativeLoop                      bool
	upstreamDraft, upstreamAccepted int
	kvCacheN                        int
	usageUnreported                 bool
	src                             perfSource
}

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

func (m *gatewayMetrics) setPerfIdentity(defaultModel string, id perfledger.Identity) {
	if m != nil {
		m.perfServedBy.Store(&perfledger.ServedBy{Model: strings.TrimSpace(defaultModel), Identity: id})
	}
}

func (m *gatewayMetrics) recordPerf(loc servingLocality, promptTok, complTok, cachedTok int, finishReason string, dur, ttft time.Duration, detail perfDetail) {
	if m == nil {
		return
	}
	rec := perfledger.NewRecord(time.Now(), finishReason, loc.perfLabel(), promptTok, complTok, cachedTok, dur, ttft)
	elapsed := max(detail.src.elapsed(dur), 0)
	rec.E2EMS = float64(elapsed.Round(time.Microsecond)) / float64(time.Millisecond)
	if detail.nativeLoop {
		rec.PrefillTPS, rec.DecodeTPS = 0, 0
	}
	if ttft <= 0 && m.pastWriteDeadline(elapsed) {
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

func (s *Server) recordFailedTurn(ctx context.Context, loc servingLocality, err error, began time.Time, ttft time.Duration, committed bool, completions ...*agent.Completion) {
	if s == nil || s.metrics == nil || err == nil {
		return
	}
	class := perfErrorClass(ctx, err)
	if class == perfledger.ErrorStall && !committed && ttft <= 0 {
		class = perfledger.ErrorFirstTokenTimeout
	}
	elapsed := perfSourceFrom(ctx).elapsed(time.Since(began))
	status := http.StatusOK
	switch {
	case !committed && s.metrics.pastWriteDeadline(elapsed):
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

func (m *gatewayMetrics) pastWriteDeadline(dur time.Duration) bool {
	if m == nil {
		return false
	}
	wt := time.Duration(m.httpWriteTimeout.Load())
	return wt > 0 && dur > wt
}

const statusClientClosedRequest = 499

func perfErrorClass(ctx context.Context, err error) string {
	var stalled *agent.UpstreamStalledError
	var unreachable *agent.UpstreamUnreachableError
	var idleReset *agent.UpstreamIdleResetError
	var upstreamStatus *agent.UpstreamStatusError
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
