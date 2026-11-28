package gateway

import (
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/sessionview"
)

// sessionViewRegistry manages per-session MaterializedViews with bounded detail retention.
type sessionViewRegistry struct {
	mu       sync.RWMutex
	views    map[string]*sessionview.MaterializedView
	capacity int
}

func newSessionViewRegistry(capacity int) *sessionViewRegistry {
	if capacity <= 0 {
		capacity = 50
	}
	return &sessionViewRegistry{
		views:    make(map[string]*sessionview.MaterializedView),
		capacity: capacity,
	}
}

func (r *sessionViewRegistry) getOrMake(sessionID string) *sessionview.MaterializedView {
	if r == nil || sessionID == "" {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	v, ok := r.views[sessionID]
	if !ok {
		v = sessionview.New(sessionID, r.capacity)
		r.views[sessionID] = v
	}
	return v
}

func (r *sessionViewRegistry) get(sessionID string) *sessionview.MaterializedView {
	if r == nil || sessionID == "" {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.views[sessionID]
}

func (s *Server) viewsRegistry() *sessionViewRegistry {
	if s == nil {
		return nil
	}
	if s.sessionViews == nil {
		s.sessionViews = newSessionViewRegistry(50)
	}
	return s.sessionViews
}

// SessionView returns the MaterializedView for sessionID, creating it if needed.
func (s *Server) SessionView(sessionID string) *sessionview.MaterializedView {
	reg := s.viewsRegistry()
	if reg == nil {
		return nil
	}
	return reg.getOrMake(sessionID)
}

// SessionViewSnapshot returns a point-in-time snapshot of the session's materialized view.
func (s *Server) SessionViewSnapshot(sessionID string) (sessionview.ViewSnapshot, bool) {
	reg := s.viewsRegistry()
	if reg == nil {
		return sessionview.ViewSnapshot{}, false
	}
	v := reg.get(sessionID)
	if v == nil {
		return sessionview.ViewSnapshot{}, false
	}
	return v.Snapshot(), true
}

func (s *Server) observeSessionViewToolCall(sessionID, tool string, dur time.Duration, wv WireVerdict, env *ResultEnvelope, err error) {
	if s == nil || sessionID == "" {
		return
	}
	v := s.SessionView(sessionID)
	if v == nil {
		return
	}
	admitted := wv.Kind == "ALLOW" || wv.Kind == "TRANSFORM"
	errMsg := ""
	if err != nil {
		errMsg = err.Error()
	} else if env != nil && env.Status == "ERROR" {
		errMsg = "tool error"
	}
	// PAYLOAD-FREE by construction: do not persist raw arguments, results, or sensitive payloads
	v.AppendToolCall(sessionview.ToolCallRow{
		ToolCallID: fmt.Sprintf("call_%d", time.Now().UnixNano()),
		SessionID:  sessionID,
		Tool:       tool,
		ToolName:   tool,
		Duration:   dur,
		Admitted:   admitted,
		Error:      errMsg,
		Timestamp:  time.Now(),
	})
}

func (s *Server) observeSessionViewTokenUsage(sessionID, callID string, usage agent.Usage, turnDur time.Duration) {
	if s == nil || sessionID == "" {
		return
	}
	prompt := int64(usage.PromptTokens)
	if prompt == 0 {
		prompt = int64(usage.ContextWindowTokens())
	}
	output := int64(usage.CompletionTokens)
	total := int64(usage.TotalTokens)
	if total == 0 {
		total = prompt + output
	}
	if total <= 0 && usage.CacheReadInputTokens <= 0 {
		return
	}
	v := s.SessionView(sessionID)
	if v == nil {
		return
	}
	v.AppendTokenUsage(sessionview.TokenUsageRow{
		UsageID:      fmt.Sprintf("usage_%d", time.Now().UnixNano()),
		SessionID:    sessionID,
		CallID:       callID,
		PromptTokens: prompt,
		OutputTokens: output,
		CachedTokens: int64(usage.CacheReadInputTokens),
		TotalTokens:  total,
		Timestamp:    time.Now(),
	})
}

// handleSessionViewVerb serves GET /v1/fak/session/{trace_id}/view.
func (s *Server) handleSessionViewVerb(w http.ResponseWriter, r *http.Request, traceID, verb string) bool {
	if verb != "view" {
		return false
	}
	if !requireMethod(w, r, http.MethodGet) {
		return true
	}
	snap, ok := s.SessionViewSnapshot(traceID)
	if !ok {
		writeErr(w, http.StatusNotFound, "session view not found")
		return true
	}
	writeJSON(w, http.StatusOK, snap)
	return true
}
