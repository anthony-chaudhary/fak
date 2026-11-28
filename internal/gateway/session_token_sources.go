package gateway

import (
	"encoding/json"
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/session"
)

// IngestSessionTokenRecord merges a token observation from any source (network,
// stdout, native transcript, fallback) into the session's priority merger.
func (s *Server) IngestSessionTokenRecord(r session.TokenRecord) {
	if s == nil || s.activity == nil || r.SessionID == "" {
		return
	}
	s.activity.observeTokenUsage(r)
}

// SessionTokenTotals returns the merged token consumption totals for sessionID.
func (s *Server) SessionTokenTotals(sessionID string) (prompt, output, total, cached, created int, ok bool) {
	if s == nil || s.activity == nil {
		return 0, 0, 0, 0, 0, false
	}
	return s.activity.tokenTotals(sessionID)
}

// SessionTokenRecords returns deduplicated token records for sessionID in deterministic order.
func (s *Server) SessionTokenRecords(sessionID string) []session.TokenRecord {
	if s == nil || s.activity == nil {
		return nil
	}
	return s.activity.tokenRecords(sessionID)
}

// enrichSessionState folds multi-source merged token totals and action counts
// onto the wire session state.
func (s *Server) enrichSessionState(st SessionState) SessionState {
	if s == nil || s.activity == nil || st.TraceID == "" {
		return st
	}
	if st.Activity.IsZero() {
		st.Activity = s.activity.actionCounts(st.TraceID)
	}
	if p, _, tot, _, _, ok := s.activity.tokenTotals(st.TraceID); ok {
		if tot > 0 || st.TokensUsed == 0 {
			st.TokensUsed = tot
			st.TokenUsage = tot
		}
		if p > 0 && st.Budget.ResidentContextTokens == 0 {
			st.Budget.ResidentContextTokens = p
		}
	}
	return st
}

func parseTokenSource(v any) session.TokenSource {
	switch val := v.(type) {
	case float64:
		return session.TokenSource(int(val))
	case int:
		return session.TokenSource(val)
	case string:
		switch strings.ToLower(strings.TrimSpace(val)) {
		case "network":
			return session.TokenSourceNetwork
		case "stdout":
			return session.TokenSourceStdout
		case "transcript", "native_transcript":
			return session.TokenSourceNativeTranscript
		case "fallback":
			return session.TokenSourceFallback
		}
	}
	return session.TokenSourceFallback
}

// handleSessionTokensVerb handles GET/POST /v1/fak/session/{trace_id}/tokens.
func (s *Server) handleSessionTokensVerb(w http.ResponseWriter, r *http.Request, traceID, verb string) bool {
	if verb != "tokens" && verb != "usage" {
		return false
	}
	switch r.Method {
	case http.MethodGet:
		prompt, output, total, cached, created, ok := s.SessionTokenTotals(traceID)
		records := s.SessionTokenRecords(traceID)
		writeJSON(w, http.StatusOK, map[string]any{
			"session_id":     traceID,
			"prompt_tokens":  prompt,
			"output_tokens":  output,
			"total_tokens":   total,
			"cached_tokens":  cached,
			"created_tokens": created,
			"records":        records,
			"has_records":    ok,
		})
		return true
	case http.MethodPost:
		var raw json.RawMessage
		if !decodeRequestBody(w, r, &raw) {
			return true
		}
		type tokenItem struct {
			Source        any    `json:"source"`
			SessionID     string `json:"session_id"`
			TurnIndex     int    `json:"turn_index"`
			CallID        string `json:"call_id"`
			PromptTokens  int    `json:"prompt_tokens"`
			OutputTokens  int    `json:"output_tokens"`
			TotalTokens   int    `json:"total_tokens"`
			CachedTokens  int    `json:"cached_tokens"`
			CreatedTokens int    `json:"created_tokens"`
		}

		var list []tokenItem
		var wrapper struct {
			Records []tokenItem `json:"records"`
		}
		var single tokenItem

		if err := json.Unmarshal(raw, &list); err == nil && len(list) > 0 {
			for _, item := range list {
				sessID := item.SessionID
				if sessID == "" {
					sessID = traceID
				}
				s.IngestSessionTokenRecord(session.TokenRecord{
					Source:        parseTokenSource(item.Source),
					SessionID:     sessID,
					TurnIndex:     item.TurnIndex,
					CallID:        item.CallID,
					PromptTokens:  item.PromptTokens,
					OutputTokens:  item.OutputTokens,
					TotalTokens:   item.TotalTokens,
					CachedTokens:  item.CachedTokens,
					CreatedTokens: item.CreatedTokens,
				})
			}
		} else if err := json.Unmarshal(raw, &wrapper); err == nil && len(wrapper.Records) > 0 {
			for _, item := range wrapper.Records {
				sessID := item.SessionID
				if sessID == "" {
					sessID = traceID
				}
				s.IngestSessionTokenRecord(session.TokenRecord{
					Source:        parseTokenSource(item.Source),
					SessionID:     sessID,
					TurnIndex:     item.TurnIndex,
					CallID:        item.CallID,
					PromptTokens:  item.PromptTokens,
					OutputTokens:  item.OutputTokens,
					TotalTokens:   item.TotalTokens,
					CachedTokens:  item.CachedTokens,
					CreatedTokens: item.CreatedTokens,
				})
			}
		} else if err := json.Unmarshal(raw, &single); err == nil {
			sessID := single.SessionID
			if sessID == "" {
				sessID = traceID
			}
			s.IngestSessionTokenRecord(session.TokenRecord{
				Source:        parseTokenSource(single.Source),
				SessionID:     sessID,
				TurnIndex:     single.TurnIndex,
				CallID:        single.CallID,
				PromptTokens:  single.PromptTokens,
				OutputTokens:  single.OutputTokens,
				TotalTokens:   single.TotalTokens,
				CachedTokens:  single.CachedTokens,
				CreatedTokens: single.CreatedTokens,
			})
		} else {
			writeErr(w, http.StatusBadRequest, "invalid token record payload")
			return true
		}

		prompt, output, total, cached, created, _ := s.SessionTokenTotals(traceID)
		writeJSON(w, http.StatusOK, map[string]any{
			"status":         "ok",
			"session_id":     traceID,
			"prompt_tokens":  prompt,
			"output_tokens":  output,
			"total_tokens":   total,
			"cached_tokens":  cached,
			"created_tokens": created,
		})
		return true
	default:
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return true
	}
}
