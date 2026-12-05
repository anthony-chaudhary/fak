package gateway

import (
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type AgentSessionRequest struct {
	Goal     string `json:"goal"`
	MaxTurns int    `json:"max_turns,omitempty"`
}

type AgentSessionEvent struct {
	Event    string            `json:"event"`
	TraceID  string            `json:"trace_id,omitempty"`
	Goal     string            `json:"goal,omitempty"`
	MaxTurns int               `json:"max_turns,omitempty"`
	Call     *agent.CallTrace  `json:"call,omitempty"`
	Metrics  *agent.ArmMetrics `json:"metrics,omitempty"`
	Error    string            `json:"error,omitempty"`
}

func (s *Server) agentSessionMaxTurns(requested int) int {
	cap := nativeMaxTurnsOr(s.nativeMaxTurns)
	if requested > 0 && requested < cap {
		return requested
	}
	return cap
}

func (s *Server) handleFakAgentSessions(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var req AgentSessionRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	if strings.TrimSpace(req.Goal) == "" {
		writeErr(w, http.StatusBadRequest, "goal: field required")
		return
	}
	maxTurns := s.agentSessionMaxTurns(req.MaxTurns)
	reqTrace := s.useHTTPTrace(w, r, "")

	h := w.Header()
	h.Set("Content-Type", "application/x-ndjson")
	h.Set("Cache-Control", "no-cache")
	h.Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	emit := func(ev AgentSessionEvent) {
		raw, err := json.Marshal(ev)
		if err != nil {
			return
		}
		if _, err := w.Write(append(raw, '\n')); err != nil {
			return
		}
		if flusher != nil {
			flusher.Flush()
		}
	}
	emit(AgentSessionEvent{Event: "session.start", TraceID: reqTrace, Goal: req.Goal, MaxTurns: maxTurns})

	began := time.Now()
	ensureGovernedRungs()
	opts, release := s.nativeRunOptions(r.Context(), reqTrace)
	defer release()
	m, calls, err := agent.RunGovernedArm(r.Context(), s.planner, req.Goal, maxTurns, opts...)
	if err != nil {
		s.logf("gateway: agent session loop error (trace %s): %v", reqTrace, err)
		emit(AgentSessionEvent{Event: "error", TraceID: reqTrace, Error: "agent loop error"})
		return
	}
	for i := range calls {
		emit(AgentSessionEvent{Event: "call", TraceID: reqTrace, Call: &calls[i]})
	}
	s.logInferenceTurnAs(reqTrace, "fak_agent_sessions", true, agent.Usage{
		PromptTokens:     m.PromptTokens,
		CompletionTokens: m.CompletionTokens,
	}, nativeFinishReason(m), time.Since(began), false, s.consumeDecodedCtxViewEvent(reqTrace), principalFromContext(r.Context()))
	emit(AgentSessionEvent{Event: "session.end", TraceID: reqTrace, Metrics: &m})
}
