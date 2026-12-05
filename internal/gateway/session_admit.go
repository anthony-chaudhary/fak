package gateway

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/harnessversion"
	"github.com/anthony-chaudhary/fak/internal/lifecycle"
	"github.com/anthony-chaudhary/fak/internal/macobs"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/sessionctl"
	"github.com/anthony-chaudhary/fak/internal/sessionledger"
	"github.com/anthony-chaudhary/fak/pkg/turncost"
)

const (
	sessionReasonBudgetContext = "BUDGET_CONTEXT_EXHAUSTED"
	sessionReasonBudgetTokens  = "BUDGET_TOKENS_EXHAUSTED"
)

type servedSessionTurn struct {
	traceID     string
	callID      string
	turnIndex   int
	state       SessionState
	maxTokens   int
	minGapMs    int
	srv         *Server
	govAdmitted bool
	govAgentID  string
	turnCost    *turncost.TurnCostRecord
}

func (s *Server) beginServedRequest(w http.ResponseWriter, r *http.Request) (context.Context, string, servedSessionTurn, bool, bool) {
	ctx := r.Context()
	trace := s.useHTTPTrace(w, r, "")
	ctx = agent.WithRequestTraceID(ctx, trace)
	s.admitRequestObservation(r, trace)
	requestID, loadID := requestObservationContext(r)
	ctx = enginestep.WithRequestObservation(ctx, requestID, loadID)
	ctx, _ = nativeperf.WithDecodeHostWork(ctx)
	bindRequestPhaseContext(r, ctx)
	// Carry the harness launch session id for prefix-reuse attribution on every wire.
	ctx = withPrefixReuseSession(ctx, harnessSessionID(r))
	ctx = withSessionDepthFromRequest(ctx, r)
	if principalFromContext(ctx) == "" {
		if _, scoped := agent.PrefixCacheIdentityFromContext(ctx); !scoped && s != nil {
			if spec, configured := s.agentWarm.configuration(); configured {
				ctx = agent.WithPrefixCacheIdentity(ctx, spec.Scope.Tenant, spec.Scope.Agent)
			}
		}
	}
	if r != nil {
		spec := parseAgentSpecFromRequest(r, trace)
		ctx = carrierWithSpec(ctx, spec)
	}
	if s != nil {
		router := s.HarnessRouter()
		if router != nil && r != nil {
			sessionID := strings.TrimSpace(r.Header.Get("X-Fak-Session-Id"))
			if sessionID == "" {
				sessionID = strings.TrimSpace(r.Header.Get("X-Trace-Id"))
			}
			if sessionID == "" {
				sessionID = trace
			}
			var pathParam string
			if r.URL != nil {
				pathParam = r.URL.Path
			}
			selectedVersion, _ := router.Route(sessionID, r.Header.Get(harnessversion.HeaderHarnessVersion), pathParam)
			if selectedVersion != "" && w != nil {
				w.Header().Set(harnessversion.HeaderHarnessVersion, selectedVersion)
			}
		}
	}
	turn, ok, canceled := s.beginServedSessionTurn(ctx, trace)
	if r != nil {
		turn.callID = strings.TrimSpace(r.Header.Get("X-Fak-Call-Id"))
		if tStr := strings.TrimSpace(r.Header.Get("X-Fak-Turn-Index")); tStr != "" {
			if idx, err := strconv.Atoi(tStr); err == nil {
				turn.turnIndex = idx
			}
		}
	}
	if ok && !canceled && r != nil {
		markRequestAdmitted(r)
	}
	return ctx, trace, turn, ok, canceled
}

func (s *Server) admitServedRequest(w http.ResponseWriter, r *http.Request, messages []agent.Message) (context.Context, string, []agent.Message, servedSessionTurn, bool) {
	ctx, trace, turn, ok, canceled := s.beginServedRequest(w, r)
	if canceled {
		return ctx, trace, messages, turn, false
	}
	if !ok {
		newTrace, resetMessages, resetTurn, resetOK, resetCanceled, reset := s.applyBudgetReset(ctx, turn.state, messages)
		if !reset {
			writeSessionRefusal(w, turn.state)
			return ctx, trace, messages, turn, false
		}
		trace, messages, turn, ok, canceled = newTrace, resetMessages, resetTurn, resetOK, resetCanceled
		if canceled || !ok {
			if !canceled {
				writeSessionRefusal(w, turn.state)
			}
			return ctx, trace, messages, turn, false
		}
	}

	trace, messages, turn, ok, canceled = s.resetOnCoherenceIfArmed(ctx, trace, messages, turn)
	if canceled || !ok {
		if !canceled {
			writeSessionRefusal(w, turn.state)
		}
		return ctx, trace, messages, turn, false
	}

	if c := s.ResearchArmCoordinator(); c != nil {
		path := ""
		if r != nil && r.URL != nil {
			path = r.URL.Path
		}
		armLease, err := c.AdmitWithWait(ctx, r, path, trace, s.armAdmitWaitDuration())
		if err != nil {
			s.refuseArmAdmission(w, err)
			return ctx, trace, messages, turn, false
		}
		if armLease != nil {
			ctx = withArmLease(ctx, armLease)
			go func() {
				<-ctx.Done()
				armLease.Done(0, ctx.Err())
			}()
		}
	}

	return ctx, trace, messages, turn, true
}

func (s *Server) beginServedSessionTurn(ctx context.Context, trace string) (servedSessionTurn, bool, bool) {
	turn := servedSessionTurn{traceID: trace, srv: s, turnCost: newTurnCostRecord(false)}
	appendSessionLedger(trace, "turn_begin", nil)
	if trace == "" {
		return turn, true, false
	}
	if ref := s.sessionCeilingRefusal(ctx, trace); ref != nil {
		turn.state = *ref
		return turn, false, false
	}
	if ref := s.compactionThrashRefusal(trace); ref != nil {
		turn.state = *ref
		return turn, false, false
	}
	if brk := s.spendBreach(trace); brk != nil {
		turn.state = SessionState{TraceID: trace, Run: spendBreachRunToken(brk.Action), Reason: brk.Reason}
		return turn, false, false
	}
	spec := carrierSpec(ctx, trace)
	if ref, agentID := s.memoryGovernorRefusal(ctx, spec); ref != nil {
		turn.state = *ref
		return turn, false, false
	} else if agentID != "" {
		turn.govAdmitted = true
		turn.govAgentID = agentID
	}
	var v SessionVerdict
	hasDecide := false
	if s.decideSession != nil {
		v = s.decideSession(ctx, trace)
		hasDecide = true
	} else if s.table != nil {
		v = toGatewaySessionVerdict(s.table.Decide(trace))
		hasDecide = true
	}
	if hasDecide {
		turn.state = v.State
		turn.maxTokens = v.MaxTokens
		turn.minGapMs = v.MinGapMs
		if !v.Proceed {
			if turn.state.TraceID == "" {
				turn.state.TraceID = trace
			}
			if turn.state.Reason == "" {
				turn.state.Reason = v.Reason
			}
			return turn, false, false
		}
		if turn.minGapMs > 0 {
			timer := time.NewTimer(time.Duration(turn.minGapMs) * time.Millisecond)
			defer timer.Stop()
			select {
			case <-ctx.Done():
				return turn, false, true
			case <-timer.C:
			}
		}
		return turn, true, false
	}
	ok, st := s.sessionAdmits(ctx, trace)
	turn.state = st
	return turn, ok, false
}

func isBudgetResetReason(st SessionState) bool {
	return st.ContinuationID != "" ||
		st.Reason == sessionReasonBudgetContext ||
		st.Reason == sessionReasonBudgetTokens
}

func (s *Server) maybeResetOnBudget(ctx context.Context, st SessionState, messages []agent.Message) (newTrace string, seed []agent.Message, ok bool) {
	if s.resetOnBudget == nil || !isBudgetResetReason(st) {
		return "", nil, false
	}
	return s.resetOnBudget(ctx, st.TraceID, messages)
}

func (s *Server) applyBudgetReset(ctx context.Context, st SessionState, messages []agent.Message) (string, []agent.Message, servedSessionTurn, bool, bool, bool) {
	newTrace, seed, reset := s.maybeResetOnBudget(ctx, st, messages)
	if !reset {
		return "", messages, servedSessionTurn{}, false, false, false
	}
	messages = spliceSeed(seed, messages)
	turn, ok, canceled := s.beginServedSessionTurn(ctx, newTrace)
	recordResetSeedNext(newTrace, seed, turn, ok, canceled)
	return newTrace, messages, turn, ok, canceled, true
}

func (s *Server) armCoherenceReset(trace string) {
	if s == nil || trace == "" {
		return
	}
	s.resetHealthMu.Lock()
	if s.coherenceResetArmed == nil {
		s.coherenceResetArmed = make(map[string]bool)
	}
	if len(s.coherenceResetArmed) >= maxResetHealthSessions {
		s.coherenceResetArmed = make(map[string]bool) // generational reset, like resetHealth
	}
	s.coherenceResetArmed[trace] = true
	s.resetHealthMu.Unlock()
}

func (s *Server) consumeCoherenceReset(trace string) bool {
	if s == nil || trace == "" {
		return false
	}
	s.resetHealthMu.Lock()
	armed := s.coherenceResetArmed[trace]
	if armed {
		delete(s.coherenceResetArmed, trace)
	}
	s.resetHealthMu.Unlock()
	return armed
}

func (s *Server) maybeResetOnCoherence(ctx context.Context, trace string, messages []agent.Message) (newTrace string, seed []agent.Message, ok bool) {
	if s.resetOnBudget == nil || !s.consumeCoherenceReset(trace) {
		return "", nil, false
	}
	newTrace, seed, ok = s.resetOnBudget(ctx, trace, messages)
	if ok {
		s.resetHealthReset(newTrace)
		s.metrics.recordCoherenceResetFired()
	}
	return newTrace, seed, ok
}

func (s *Server) resetOnCoherenceIfArmed(ctx context.Context, trace string, messages []agent.Message, sessionTurn servedSessionTurn) (string, []agent.Message, servedSessionTurn, bool, bool) {
	newTrace, seed, reset := s.maybeResetOnCoherence(ctx, trace, messages)
	if !reset {
		return trace, messages, sessionTurn, true, false
	}
	messages = spliceSeed(seed, messages)
	st, ok, canceled := s.beginServedSessionTurn(ctx, newTrace)
	recordResetSeedNext(newTrace, seed, st, ok, canceled)
	return newTrace, messages, st, ok, canceled
}

func recordResetSeedNext(trace string, seed []agent.Message, turn servedSessionTurn, ok, canceled bool) {
	payload := ""
	if len(seed) > 0 {
		payload = seed[0].Content
	}
	result := sessionctl.ApplyResult{Applied: ok && !canceled}
	if canceled {
		result.Refusal = "fresh child admission canceled"
	} else if !ok {
		result.Refusal = "fresh child admission refused: " + turn.state.Reason
	}
	sessionctl.RecordBudgetResetNextResult(trace, payload, result)
}

func spliceSeed(seed, messages []agent.Message) []agent.Message {
	if len(seed) == 0 {
		return messages
	}
	lead := 0
	for lead < len(messages) && messages[lead].Role == agent.RoleSystem {
		lead++
	}
	out := make([]agent.Message, 0, len(messages)+len(seed))
	out = append(out, messages[:lead]...) // leading system framing
	out = append(out, seed...)            // the carryover recap
	out = append(out, messages[lead:]...) // the historical turns
	return out
}

func (t servedSessionTurn) maxTokensFor(requestMax int) int {
	switch {
	case t.maxTokens <= 0:
		return requestMax
	case requestMax <= 0:
		return t.maxTokens
	case t.maxTokens < requestMax:
		return t.maxTokens
	default:
		return requestMax
	}
}

func (s *Server) debitServedSessionTurn(ctx context.Context, turn servedSessionTurn, usage agent.Usage, turnDur time.Duration, messages []agent.Message) {
	su := sessionUsageFromAgent(usage)
	if turnDur > 0 {
		su.DurationNanos = int64(turnDur)
	}
	s.chargeSpend(turn.traceID, usage)
	if s.activity != nil && turn.traceID != "" && (su.CompletionTokens > 0 || su.PromptTokens > 0 || su.ContextTokens > 0 || su.CacheReadInputTokens > 0 || su.CacheCreationInputTokens > 0) {
		tIdx := turn.turnIndex
		if tIdx == 0 && turn.callID == "" {
			tIdx = s.activity.nextTurnIndex(turn.traceID)
		}
		prompt := su.PromptTokens
		if prompt == 0 {
			prompt = su.ContextTokens
		}
		tot := usage.TotalTokens
		if tot == 0 {
			tot = prompt + su.CompletionTokens
		}
		s.activity.observeTokenUsage(session.TokenRecord{
			Source:        session.TokenSourceNetwork,
			SessionID:     turn.traceID,
			TurnIndex:     tIdx,
			CallID:        turn.callID,
			PromptTokens:  prompt,
			OutputTokens:  su.CompletionTokens,
			TotalTokens:   tot,
			CachedTokens:  su.CacheReadInputTokens,
			CreatedTokens: su.CacheCreationInputTokens,
		})
	}
	s.observeSessionViewTokenUsage(turn.traceID, turn.callID, usage, turnDur)
	if armLease := armLeaseFromContext(ctx); armLease != nil {
		armLease.Done(su.CompletionTokens+su.ContextTokens, nil)
	}
	if (s.debitSession == nil && s.table == nil) || turn.traceID == "" || (su.CompletionTokens <= 0 && su.ContextTokens <= 0 && su.DurationNanos <= 0) {
		return
	}
	var st SessionState
	if s.debitSession != nil {
		st = s.debitSession(ctx, turn.traceID, su)
	} else if s.table != nil {
		sessUsage := session.Usage{
			OutputTokens:  su.CompletionTokens,
			ContextTokens: su.ContextTokens,
			DurationNanos: su.DurationNanos,
		}
		st = toGatewaySessionState(s.table.DebitUsage(turn.traceID, sessUsage))
	}
	if s.budgetDrained != nil && isBudgetResetReason(st) {
		s.budgetDrained(ctx, st, append([]agent.Message(nil), messages...))
	}
}

func (s *Server) accountStreamedTurn(ctx context.Context, turn servedSessionTurn, comp *agent.Completion, messages []agent.Message, began time.Time, reqModel string, streamTTFT time.Duration) {
	s.metrics.observeCompletionServedStreamFrom(perfSourceFrom(ctx), s.chatServingLocality(ctx, reqModel), comp, time.Since(began), streamTTFT)
	s.noteDeadlineResidency(ctx, comp)
	s.observePlannerRequestMemory()
	s.debitServedSessionTurn(ctx, turn, comp.Usage, time.Since(began), messages)
}

func sessionUsageFromAgent(u agent.Usage) SessionUsage {
	return SessionUsage{
		PromptTokens:             u.PromptTokens,
		CompletionTokens:         u.CompletionTokens,
		ContextTokens:            u.ContextWindowTokens(),
		CacheReadInputTokens:     u.CacheReadInputTokens,
		CacheCreationInputTokens: u.CacheCreationInputTokens,
	}
}

func (s *Server) sessionAdmits(ctx context.Context, trace string) (bool, SessionState) {
	if s.observeSession == nil || trace == "" {
		return true, SessionState{}
	}
	st := s.observeSession(ctx, trace)
	switch st.Run {
	case lifecycle.TokenPaused, lifecycle.TokenDraining, lifecycle.TokenStopped:
		return false, st
	default:
		return true, st
	}
}

func writeSessionRefusal(w http.ResponseWriter, st SessionState) {
	if w == nil {
		return
	}
	if isSwapRiskReason(st.Reason) {
		w.Header().Set("Retry-After", "2")
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{
			"error": map[string]any{
				"message": fmt.Sprintf("memory governor backpressure: %s", st.Reason),
				"type":    errType(http.StatusServiceUnavailable),
				"code":    "swap_risk",
				"param":   nil,
			},
			"reason": st.Reason,
		})
		return
	}
	if st.Reason == ReasonSessionCeilingSaturated {
		w.Header().Set("Retry-After", "5")
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{
			"error": map[string]any{
				"message": "deployment at its configured concurrent-session ceiling (FAK_MAX_SESSIONS); new session refused — retry when headroom frees. Sessions already in flight are unaffected.",
				"type":    errType(http.StatusServiceUnavailable),
				"code":    "session_ceiling_saturated",
				"param":   nil,
			},
			"reason": st.Reason,
		})
		return
	}
	if st.Reason == ReasonCompactionThrash {
		writeJSON(w, http.StatusConflict, compactionThrashRefusalBody(st))
		return
	}
	msg := "session " + st.TraceID + " is " + st.Run + " (operator control); request refused"
	recovery := SessionLifecycleRecovery{State: st.Run, SessionID: st.TraceID}
	switch st.Run {
	case "paused":
		msg = "session " + st.TraceID + " is held, not killed; session continuity is preserved until an operator resumes it"
		recovery.Terminal = false
		recovery.Retryable = false
		recovery.NextAction = "resume"
	case "draining":
		recovery.Terminal = false
		recovery.Retryable = false
		recovery.NextAction = "wait_for_drain"
	case "stopped":
		recovery.Terminal = true
		recovery.Retryable = false
		recovery.NextAction = "start_new_session"
	default:
		recovery.Terminal = true
		recovery.Retryable = false
	}
	if st.Reason != "" {
		msg += ": " + st.Reason
	}
	body := map[string]any{
		"error":    map[string]any{"message": msg, "type": errType(http.StatusConflict), "code": "session_" + st.Run, "param": nil},
		"recovery": recovery,
	}
	if st.ContinuationID != "" || st.Reason == sessionReasonBudgetContext {
		body["session"] = st
		body["reset"] = SessionResetDirective{
			Action:        "restart_fresh_session",
			FromTraceID:   st.TraceID,
			ToTraceID:     st.ContinuationID,
			Reason:        st.Reason,
			CacheAffinity: st.CacheAffinity,
			Required: []string{
				"dump_session_image",
				"start_fresh_process",
				"rehydrate_planned_view",
				"reuse_provider_cache_when_legal",
			},
			Note: "context budget exhausted; continue under the continuation_id in a fresh model window",
		}
	}
	writeJSON(w, http.StatusConflict, body)
}

type SessionLifecycleRecovery struct {
	State      string `json:"state"`
	Terminal   bool   `json:"terminal"`
	Retryable  bool   `json:"retryable"`
	SessionID  string `json:"session_id"`
	NextAction string `json:"next_action,omitempty"`
}

type SessionResetDirective struct {
	Action        string               `json:"action"`
	FromTraceID   string               `json:"from_trace_id,omitempty"`
	ToTraceID     string               `json:"to_trace_id,omitempty"`
	Reason        string               `json:"reason,omitempty"`
	CacheAffinity SessionCacheAffinity `json:"cache_affinity,omitempty,omitzero"`
	Required      []string             `json:"required_actions,omitempty"`
	Note          string               `json:"note,omitempty"`
}

func appendSessionLedger(trace, kind string, content []byte) {
	if trace == "" {
		return
	}
	l, err := sessionledger.OpenDefault()
	if err != nil {
		return
	}
	if len(content) == 0 {
		content = []byte("{}")
	}
	_, _ = l.Append(trace, kind, content)
}

func turnLedgerSummary(req *agent.AnthropicMessagesRequest) []byte {
	if req == nil {
		return nil
	}
	sum := sha256.Sum256(req.Raw)
	b, err := json.Marshal(struct {
		Model    string `json:"model,omitempty"`
		Messages int    `json:"messages"`
		Tools    int    `json:"tools,omitempty"`
		Stream   bool   `json:"stream,omitempty"`
		RawBytes int    `json:"raw_bytes"`
		RawSHA   string `json:"raw_sha256"`
	}{
		Model:    req.Model,
		Messages: len(req.Messages),
		Tools:    len(req.Tools),
		Stream:   req.Stream,
		RawBytes: len(req.Raw),
		RawSHA:   hex.EncodeToString(sum[:]),
	})
	if err != nil {
		return nil
	}
	return b
}

func (t servedSessionTurn) complete() {
	timePhase(t.turnCost, turncost.PhaseLedger, func() { appendSessionLedger(t.traceID, "turn_complete", nil) })
	if t.govAdmitted && t.srv != nil && t.govAgentID != "" {
		t.srv.memoryGovernorRelease(t.govAgentID)
	}
}

func (s *Server) memoryGovernorRefusal(ctx context.Context, spec macobs.AgentSpec) (*SessionState, string) {
	if s == nil {
		return nil, ""
	}
	gov := s.MemoryGovernor()
	if gov == nil {
		return nil, ""
	}
	if spec.ID == "" {
		spec.ID = fmt.Sprintf("agent-%d", atomic.AddUint64(&s.traceSeq, 1))
	}

	queueTimeout := time.Duration(0)
	if raw := os.Getenv("FAK_MEMORY_GOVERNOR_QUEUE_TIMEOUT"); raw != "" {
		if d, err := time.ParseDuration(raw); err == nil && d > 0 {
			queueTimeout = d
		}
	}

	if queueTimeout > 0 {
		admitted, reason := gov.AdmitWithQueue(ctx, spec, queueTimeout)
		if !admitted {
			return &SessionState{
				TraceID: spec.ID,
				Run:     "throttled",
				Reason:  reason,
			}, ""
		}
		return nil, spec.ID
	}

	canAdmit, reason := gov.CanAdmit(spec)
	if !canAdmit {
		return &SessionState{
			TraceID: spec.ID,
			Run:     "throttled",
			Reason:  reason,
		}, ""
	}

	admitted, admitReason := gov.Admit(spec)
	if !admitted {
		return &SessionState{
			TraceID: spec.ID,
			Run:     "throttled",
			Reason:  admitReason,
		}, ""
	}

	return nil, spec.ID
}

// memoryGovernorRelease frees an admitted session's reservation from the memory governor.
func (s *Server) memoryGovernorRelease(agentID string) {
	if s == nil || agentID == "" {
		return
	}
	gov := s.MemoryGovernor()
	if gov != nil {
		gov.Release(agentID)
	}
}

type specCarrierKey struct{}

func carrierWithSpec(ctx context.Context, spec macobs.AgentSpec) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, specCarrierKey{}, spec)
}

func carrierSpec(ctx context.Context, trace string) macobs.AgentSpec {
	if ctx != nil {
		if spec, ok := ctx.Value(specCarrierKey{}).(macobs.AgentSpec); ok {
			if spec.ID == "" {
				spec.ID = trace
			}
			return spec
		}
	}
	return macobs.AgentSpec{
		ID:             trace,
		SharedPreamble: true,
	}
}

func parseAgentSpecFromRequest(r *http.Request, trace string) macobs.AgentSpec {
	spec := macobs.AgentSpec{
		ID:             trace,
		SharedPreamble: true,
	}
	if r == nil {
		return spec
	}
	if val := r.Header.Get("X-Fak-Shared-Preamble"); val != "" {
		val = strings.ToLower(strings.TrimSpace(val))
		if val == "false" || val == "0" || val == "no" {
			spec.SharedPreamble = false
		}
	} else if val := r.Header.Get("X-Shared-Preamble"); val != "" {
		val = strings.ToLower(strings.TrimSpace(val))
		if val == "false" || val == "0" || val == "no" {
			spec.SharedPreamble = false
		}
	}
	if pt := r.Header.Get("X-Fak-Preamble-Tokens"); pt != "" {
		if n, err := strconv.ParseUint(strings.TrimSpace(pt), 10, 64); err == nil && n > 0 {
			spec.PreambleTokens = n
		}
	}
	if tt := r.Header.Get("X-Fak-Tail-Tokens"); tt != "" {
		if n, err := strconv.ParseUint(strings.TrimSpace(tt), 10, 64); err == nil && n > 0 {
			spec.TailTokens = n
		}
	}
	return spec
}

func isSwapRiskReason(reason string) bool {
	if reason == "" {
		return false
	}
	return strings.Contains(reason, "SWAP_RISK") ||
		strings.Contains(reason, macobs.ReasonNonSharedPreambleSwapRisk) ||
		strings.Contains(reason, macobs.ReasonWiredCeilingExceeded) ||
		strings.Contains(reason, macobs.ReasonSwapDeltaDetected) ||
		strings.Contains(reason, macobs.ReasonPressureCritical) ||
		strings.Contains(reason, macobs.ReasonPressureWarn)
}

func (s *Server) SetSpendGovernor(g *SpendGovernor, scopeOf func(trace string) ScopeKey) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	s.spendGovernor = g
	s.spendScopeOf = scopeOf
	s.admissionMu.Unlock()
}

func (s *Server) SetSpendPricing(p CachePricing) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	s.spendPricing = p
	s.spendPricingSet = true
	s.admissionMu.Unlock()
}

func (s *Server) spendScopeFor(trace string) (*SpendGovernor, ScopeKey) {
	s.admissionMu.RLock()
	g := s.spendGovernor
	resolve := s.spendScopeOf
	s.admissionMu.RUnlock()
	if g == nil || trace == "" {
		return nil, ScopeKey{}
	}
	if resolve != nil {
		return g, resolve(trace)
	}
	return g, ScopeKey{Session: trace}
}

func (s *Server) spendBreach(trace string) *SpendBreach {
	g, key := s.spendScopeFor(trace)
	if g == nil {
		return nil
	}
	return g.Evaluate(key)
}

func (s *Server) chargeSpend(trace string, usage agent.Usage) {
	g, key := s.spendScopeFor(trace)
	if g == nil {
		return
	}
	s.admissionMu.RLock()
	pricing := s.spendPricing
	hasPricing := s.spendPricingSet
	s.admissionMu.RUnlock()
	g.Charge(key, spendCostFromUsage(usage, pricing, hasPricing))
}

func spendCostFromUsage(u agent.Usage, pricing CachePricing, hasPricing bool) SpendCost {
	cost := SpendCost{
		InputTokens:      int64(u.UncachedPromptTokens()),
		OutputTokens:     int64(u.CompletionTokens),
		CacheReadTokens:  int64(u.CachedPromptTokens()),
		CacheWriteTokens: int64(u.CacheCreationInputTokens),
	}
	if hasPricing {
		usd := pricing.CostUSD(CacheUsage{
			InputTokens:         int(cost.InputTokens),
			OutputTokens:        int(cost.OutputTokens),
			CacheReadTokens:     int(cost.CacheReadTokens),
			CacheCreationTokens: int(cost.CacheWriteTokens),
		})
		if usd > 0 {
			cost.USDMicros = int64(math.Ceil(usd * 1_000_000))
		}
	}
	return cost
}

func spendBreachRunToken(a SpendAction) string {
	if a == SpendActionKill {
		return lifecycle.TokenStopped
	}
	return lifecycle.TokenPaused
}

// toGatewaySessionState projects internal/session.State into gateway SessionState.
func toGatewaySessionState(s session.State) SessionState {
	return toGatewaySessionStateAt(s, time.Now())
}

func toGatewaySessionStateAt(s session.State, now time.Time) SessionState {
	return SessionState{
		TraceID:    s.TraceID,
		Run:        s.Run.String(),
		TokensUsed: s.Cost.TotalTokens(),
		TokenUsage: s.Cost.TotalTokens(),
		Budget: SessionBudget{
			TurnsLeft:             s.Budget.TurnsLeft,
			TokensLeft:            s.Budget.TokensLeft,
			ContextTokensLeft:     s.Budget.ContextTokensLeft,
			ContextTokensCap:      s.Budget.ContextTokensCap,
			ResidentContextTokens: s.Cost.LatestContextTokens(),
			SpendMicroCentsLeft:   s.Budget.SpendMicroCentsLeft,
			SpendMicroCentsCap:    s.Budget.SpendMicroCentsCap,
		},
		Priority:       s.Priority,
		Pace:           SessionPace{MaxTokensPerTurn: s.Pace.MaxTokensPerTurn, MinTurnGapMs: s.Pace.MinTurnGapMs},
		Reason:         s.Reason,
		ContinuationID: s.ContinuationID,
		ParentTrace:    s.ParentTrace,
		Generation:     s.Generation,
		CacheAffinity: SessionCacheAffinity{
			Action:      s.CacheAffinity.Action,
			AffinityKey: s.CacheAffinity.AffinityKey,
			FromTraceID: s.CacheAffinity.FromTraceID,
			ToTraceID:   s.CacheAffinity.ToTraceID,
			Reason:      s.CacheAffinity.Reason,
		},
		ResetTransaction: toGatewayResetTransaction(s.ResetTransaction),
		ProviderBoundary: SessionProviderBoundary{
			Schema:            s.ProviderBoundary.Schema,
			Provider:          s.ProviderBoundary.Provider,
			Source:            s.ProviderBoundary.Source,
			PreviousTrace:     s.ProviderBoundary.PreviousTrace,
			ProviderSessionID: s.ProviderBoundary.ProviderSessionID,
		},
		Assumptions: toGatewaySessionAssumptions(s.Assumptions),
		Time:        toGatewaySessionTime(s.Time, now),
		Throughput: SessionThroughput{
			ExpectedTokensPerSec: s.Throughput.ExpectedTokensPerSec,
			MinTokensPerSec:      s.Throughput.MinTokensPerSec,
			ObservedTokensPerSec: s.Throughput.ObservedTokensPerSec(),
		},
		Rev: s.Rev,
	}
}

func toGatewaySessionTime(tb session.TimeBudget, now time.Time) SessionTime {
	q := tb.Query(now)
	elapsed := tb.Elapsed(now)
	if !q.Bounded && elapsed <= 0 {
		return SessionTime{}
	}
	return SessionTime{
		Bounded:          q.Bounded,
		Exceeded:         q.Exceeded,
		ElapsedSeconds:   int64(elapsed / time.Second),
		RemainingSeconds: int64(q.Remaining / time.Second),
		LimitSeconds:     int64(q.Limit / time.Second),
	}
}

func toGatewaySessionAssumptions(in []session.Assumption) []SessionAssumption {
	if len(in) == 0 {
		return nil
	}
	out := make([]SessionAssumption, 0, len(in))
	for _, a := range in {
		out = append(out, SessionAssumption{
			Key:        a.Key,
			Statement:  a.Statement,
			Source:     a.Source,
			Confidence: a.Confidence,
			Expiry:     a.Expiry,
			SourceRef:  a.SourceRef,
		})
	}
	return out
}

func toGatewayResetTransaction(tx session.ResetTransaction) SessionResetTransaction {
	out := SessionResetTransaction{
		Schema:       tx.Schema,
		OldTrace:     tx.OldTrace,
		NewTrace:     tx.NewTrace,
		SeedDigest:   tx.SeedDigest,
		Contributors: append([]string(nil), tx.Contributors...),
		BudgetRearm: SessionResetBudgetRearm{
			TurnsLeft:         tx.BudgetRearm.TurnsLeft,
			TokensLeft:        tx.BudgetRearm.TokensLeft,
			ContextTokensLeft: tx.BudgetRearm.ContextTokensLeft,
			ContextTokensCap:  tx.BudgetRearm.ContextTokensCap,
		},
		WarmPrefixDigest: tx.WarmPrefixDigest,
	}
	if len(tx.OmittedSpans) > 0 {
		out.OmittedSpans = make([]SessionResetOmittedSpan, 0, len(tx.OmittedSpans))
		for _, span := range tx.OmittedSpans {
			out.OmittedSpans = append(out.OmittedSpans, SessionResetOmittedSpan{
				Index:  span.Index,
				Role:   span.Role,
				Digest: span.Digest,
				Reason: span.Reason,
			})
		}
	}
	return out
}

func toGatewaySessionVerdict(v session.Verdict) SessionVerdict {
	return SessionVerdict{
		Proceed:   v.Proceed,
		MaxTokens: v.MaxTokens,
		MinGapMs:  v.MinGapMs,
		State:     toGatewaySessionState(v.State),
		Stop:      v.Stop,
		Reason:    v.Reason,
	}
}
