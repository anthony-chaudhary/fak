package gateway

import (
	"context"
	"net/http"
)

type SessionListFunc func(context.Context) []SessionState

type SessionListResponse struct {
	Sessions []SessionState `json:"sessions"`
	Count    int            `json:"count"`
}

func (s *Server) handleFakSessions(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	if s.listSessions == nil {
		if s.table != nil {
			snap := s.table.Snapshot()
			sessions := make([]SessionState, 0, len(snap))
			for _, st := range snap {
				row := s.enrichSessionState(toGatewaySessionState(st))
				sessions = append(sessions, row)
			}
			rows := s.sessionTenantView(r, sessions)
			writeJSON(w, http.StatusOK, SessionListResponse{Sessions: rows, Count: len(rows)})
			return
		}
		if s.activity != nil {
			if traces := s.activity.traces(); len(traces) > 0 {
				sessions := make([]SessionState, 0, len(traces))
				for _, id := range traces {
					st := SessionState{TraceID: id, Run: "running"}
					sessions = append(sessions, s.enrichSessionState(st))
				}
				rows := s.sessionTenantView(r, sessions)
				writeJSON(w, http.StatusOK, SessionListResponse{Sessions: rows, Count: len(rows)})
				return
			}
		}
		writeErr(w, http.StatusNotFound, "session list is not configured")
		return
	}
	sessions := append([]SessionState(nil), s.listSessions(r.Context())...)
	for i := range sessions {
		sessions[i] = s.enrichSessionState(sessions[i])
	}
	rows := s.sessionTenantView(r, sessions)
	writeJSON(w, http.StatusOK, SessionListResponse{Sessions: rows, Count: len(rows)})
}

func (s *Server) sessionTenantView(r *http.Request, sessions []SessionState) []SessionState {
	caller, armed := s.tenantPrincipalOf(r)
	if !armed {
		return sessions
	}
	kept := sessions[:0]
	for _, row := range sessions {
		owner, _ := s.traceOwnerOf(row.TraceID)
		if s.sessionOwnerAdmitted(caller, owner) {
			kept = append(kept, row)
		}
	}
	return kept
}
