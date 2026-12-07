package gateway

import (
	"encoding/json"
	"errors"
	"net/http"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/journal"
)

// fak-native surface — the simplest non-Go integration: one POST, one verdict.

func (s *Server) handleFakSyscall(w http.ResponseWriter, r *http.Request) {
	req, ok := s.decodeSyscall(w, r)
	if !ok {
		return
	}
	ctx := WithPrincipal(r.Context(), principalFor(r, req.Principal))
	wv, env, err := s.syscall(ctx, req.Tool, rawArgs(req.Arguments), req.ReadOnly, req.Witness, req.TraceID)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, SyscallResponse{Verdict: wv, Result: env, TraceID: req.TraceID})
}

func principalFor(r *http.Request, bodyPrincipal string) string {
	if p := strings.TrimSpace(principalFromContext(r.Context())); p != "" {
		return p
	}
	if h := strings.TrimSpace(r.Header.Get("X-Fak-Principal")); h != "" {
		return h
	}
	return strings.TrimSpace(bodyPrincipal)
}

func (s *Server) handleFakAdmit(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var req AdmitRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	req.TraceID = s.useHTTPTrace(w, r, req.TraceID)
	wv, env, err := s.admit(r.Context(), req.Tool, rawArgs(req.Result), req.Witness, req.TraceID)
	if err != nil {
		if errors.Is(err, errEngineCacheReset) {
			s.logf("gateway: native admit engine cache reset failed: %v", err)
			writeErr(w, http.StatusBadGateway, "upstream cache invalidation failed")
			return
		}
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, SyscallResponse{Verdict: wv, Result: env, TraceID: req.TraceID})
}

func (s *Server) handleFakAdjudicate(w http.ResponseWriter, r *http.Request) {
	req, ok := s.decodeSyscall(w, r)
	if !ok {
		return
	}
	wv, repaired, err := s.adjudicate(r.Context(), req.Tool, rawArgs(req.Arguments), req.ReadOnly, req.Witness, req.TraceID)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	resp := SyscallResponse{Verdict: wv, TraceID: req.TraceID}
	if repaired != "" {
		resp.RepairedArguments = json.RawMessage(repaired)
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleFakChanges(w http.ResponseWriter, r *http.Request) {
	var since uint64
	var bodyPrincipal string
	if r.Method == http.MethodPost {
		var req ChangesRequest
		if !decodeRequestBody(w, r, &req) {
			return
		}
		since = req.Since
		bodyPrincipal = req.Principal
	} else if v := r.URL.Query().Get("since"); v != "" {
		var n uint64
		for _, c := range v {
			if c < '0' || c > '9' {
				writeErr(w, http.StatusBadRequest, "since must be a non-negative integer")
				return
			}
			n = n*10 + uint64(c-'0')
		}
		since = n
	}
	events, cursor := s.changes(principalFor(r, bodyPrincipal), since)
	writeJSON(w, http.StatusOK, ChangesResponse{Events: events, Cursor: cursor})
}

var activeJournal = journal.Active

type EventsResponse struct {
	Events     []journal.Row     `json:"events"`
	Cursor     uint64            `json:"cursor"`
	Principals map[string]string `json:"principals,omitempty"`
}

func decodeEventsRequest(w http.ResponseWriter, r *http.Request, req *EventsRequest) bool {
	r.Body = http.MaxBytesReader(w, r.Body, maxTranscriptBody)
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(req); err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return false
	}
	return true
}

type EventsRequest struct {
	Since   uint64 `json:"since,omitempty"`
	Verdict string `json:"verdict,omitempty"`
	Tool    string `json:"tool,omitempty"`
	TraceID string `json:"trace_id,omitempty"`
	Kind    string `json:"kind,omitempty"`
}

var eventsFilterKeys = map[string]bool{
	"since": true, "verdict": true, "tool": true, "trace_id": true, "kind": true,
	"stream": true, "subsystem": true,
}

type eventsFilter struct {
	verdict string
	tool    string
	traceID string
	kind    string
}

func (f eventsFilter) match(row journal.Row) bool {
	if f.verdict != "" && row.Verdict != f.verdict {
		return false
	}
	if f.tool != "" && row.Tool != f.tool {
		return false
	}
	if f.traceID != "" && row.TraceID != f.traceID {
		return false
	}
	if f.kind != "" && row.Kind != f.kind {
		return false
	}
	return true
}

func (s *Server) handleFakEvents(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet {
		q := r.URL.Query()
		streamVal := strings.TrimSpace(q.Get("stream"))
		if streamVal == "1" || strings.EqualFold(streamVal, "true") {
			for key := range q {
				if !eventsFilterKeys[key] {
					writeErr(w, http.StatusBadRequest, "unknown query parameter "+strconv.Quote(key)+
						"; supported: since, verdict, tool, trace_id, kind, stream, subsystem")
					return
				}
			}
			var since uint64
			if v := q.Get("since"); v != "" {
				n, err := strconv.ParseUint(v, 10, 64)
				if err != nil {
					writeErr(w, http.StatusBadRequest, "since must be a non-negative integer")
					return
				}
				since = n
			}
			s.handleFakEventsStream(w, r, since, q.Get("subsystem"))
			return
		}
	}
	j := activeJournal()
	if j == nil {
		writeErr(w, http.StatusNotFound, "audit journal not enabled (set FAK_AUDIT_JOURNAL to a path)")
		return
	}
	var since uint64
	var filter eventsFilter
	if r.Method == http.MethodPost {
		var req EventsRequest
		if !decodeEventsRequest(w, r, &req) {
			return
		}
		since = req.Since
		filter = eventsFilter{verdict: req.Verdict, tool: req.Tool, traceID: req.TraceID, kind: req.Kind}
	} else {
		q := r.URL.Query()
		for key := range q {
			if !eventsFilterKeys[key] {
				writeErr(w, http.StatusBadRequest, "unknown query parameter "+strconv.Quote(key)+
					"; supported: since, verdict, tool, trace_id, kind")
				return
			}
		}
		if v := q.Get("since"); v != "" {
			n, err := strconv.ParseUint(v, 10, 64)
			if err != nil {
				writeErr(w, http.StatusBadRequest, "since must be a non-negative integer")
				return
			}
			since = n
		}
		filter = eventsFilter{
			verdict: q.Get("verdict"), tool: q.Get("tool"),
			traceID: q.Get("trace_id"), kind: q.Get("kind"),
		}
	}
	caller := strings.TrimSpace(principalFromContext(r.Context()))
	rows := j.Recent(0)
	out := make([]journal.Row, 0, len(rows))
	cursor := since
	for _, row := range rows {
		if row.Seq > since && filter.match(row) && eventRowVisible(s, caller, row) {
			out = append(out, row)
		}
		if row.Seq > cursor {
			cursor = row.Seq
		}
	}
	resp := EventsResponse{Events: out, Cursor: cursor}
	if caller == "" {
		principals := make(map[string]string, len(out))
		for _, row := range out {
			if row.TraceID == "" {
				continue
			}
			if _, seen := principals[row.TraceID]; seen {
				continue
			}
			if owner, ok := s.traceOwnerOf(row.TraceID); ok && owner != "" {
				principals[row.TraceID] = owner
			}
		}
		if len(principals) > 0 {
			resp.Principals = principals
		}
	}
	writeJSON(w, http.StatusOK, resp)
}

func eventRowVisible(s *Server, caller string, row journal.Row) bool {
	if caller == "" {
		return true
	}
	if row.TraceID == "" {
		return false
	}
	owner, ok := s.traceOwnerOf(row.TraceID)
	return ok && owner == caller
}

// handleFakRevoke triggers a fleet-wide refutation of an external world-state witness.
func (s *Server) handleFakRevoke(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var req RevokeRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	if req.Witness == "" {
		writeErr(w, http.StatusBadRequest, "revoke requires a non-empty witness")
		return
	}
	evicted, te := s.revoke(req.Witness)
	writeJSON(w, http.StatusOK, RevokeResponse{Witness: req.Witness, Evicted: evicted, TrustEpoch: te})
}

const contextChangeActFenceRefusal = "fak_context_change requires an act-bound lease"

func (s *Server) handleFakContextChange(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var req ContextChangeRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	writeErr(w, http.StatusForbidden, contextChangeActFenceRefusal)
}

func (s *Server) handleFakPolicyReload(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	if s.reloadPolicy == nil {
		writeErr(w, http.StatusNotFound, "policy reload is not configured")
		return
	}
	if s.policyCanaryRolledBack.Swap(false) {
		writeJSON(w, http.StatusOK, PolicyReloadResponse{RolledBack: true})
		return
	}
	resp, err := s.reloadPolicy(r.Context())
	if err != nil {
		s.logf("gateway: policy reload failed: %v", err)
		writeErr(w, http.StatusBadRequest, "policy reload failed: "+err.Error())
		return
	}
	s.policyReloads.Add(1)
	s.armPolicyCanary(resp.Rollback)
	if resp.Source != "" {
		s.logf("gateway: reloaded capability floor from %s", resp.Source)
	} else {
		s.logf("gateway: reloaded capability floor")
	}
	writeJSON(w, http.StatusOK, resp)
}

var ErrNoPriorPolicyReload = errors.New("no prior policy reload to roll back")

func (s *Server) handleFakPolicyRollback(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	if s.rollbackPolicy == nil {
		writeErr(w, http.StatusNotFound, "policy rollback is not configured")
		return
	}
	resp, err := s.rollbackPolicy(r.Context())
	if err != nil {
		s.logf("gateway: policy rollback failed: %v", err)
		status := http.StatusBadRequest
		if errors.Is(err, ErrNoPriorPolicyReload) {
			status = http.StatusConflict
		}
		writeErr(w, status, "policy rollback failed: "+err.Error())
		return
	}
	s.policyCanaryRolledBack.Store(false)
	s.armPolicyCanary(nil)
	if resp.Source != "" {
		s.logf("gateway: rolled back capability floor to %s", resp.Source)
	} else {
		s.logf("gateway: rolled back capability floor")
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleFakPolicyObserve(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	if s.observePolicy == nil {
		writeErr(w, http.StatusNotFound, "policy observe is not configured")
		return
	}
	obs, err := s.observePolicy(r.Context())
	if err != nil {
		s.logf("gateway: policy observe failed: %v", err)
		writeErr(w, http.StatusBadRequest, "policy observe failed: "+err.Error())
		return
	}
	obs.ReloadCount = s.policyReloads.Load()
	writeJSON(w, http.StatusOK, obs)
}

func (s *Server) handleFakRouteReload(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	watcher := s.currentRouteWatcher()
	if watcher == nil {
		writeErr(w, http.StatusNotFound, "route reload is not configured")
		return
	}
	ev := watcher.Reload()
	if ev.Err != nil {
		s.logf("gateway: route reload failed: %v", ev.Err)
		writeErr(w, http.StatusBadRequest, "route reload failed: "+ev.Err.Error())
		return
	}
	if ev.Reloaded {
		s.logf("gateway: hot-reloaded model-routing policy from %s (reload #%d)", ev.Path, ev.Reloads)
	} else {
		s.logf("gateway: route reload: no change (%s)", ev.Path)
	}
	writeJSON(w, http.StatusOK, RouteReloadResponse{
		Reloaded: ev.Reloaded,
		Source:   ev.Path,
		Changed:  ev.Changed,
		Reloads:  ev.Reloads,
		Rejects:  ev.Rejects,
	})
}

func (s *Server) handleFakTraceReset(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	if s.resetTrace == nil {
		writeErr(w, http.StatusNotFound, "trace reset is not configured")
		return
	}
	var req TraceResetRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	traceID := strings.TrimSpace(req.TraceID)
	if traceID == "" {
		writeErr(w, http.StatusBadRequest, "trace_id is required")
		return
	}
	if s.foreignTraceRefused(r, traceID) {
		writeErr(w, http.StatusNotFound, "trace not found")
		return
	}
	if err := s.resetTrace(r.Context(), traceID); err != nil {
		s.logf("gateway: trace reset failed: %v", err)
		writeErr(w, http.StatusBadRequest, "trace reset failed: "+err.Error())
		return
	}
	s.logf("gateway: reset trace %s", traceID)
	writeJSON(w, http.StatusOK, TraceResetResponse{Reset: true, TraceID: traceID})
}

func (s *Server) handleFakTraceObserve(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	if s.observeTrace == nil {
		writeErr(w, http.StatusNotFound, "trace observe is not configured")
		return
	}
	traceID := strings.TrimSpace(strings.TrimPrefix(r.URL.Path, "/v1/fak/trace/"))
	if traceID == "" {
		writeErr(w, http.StatusBadRequest, "trace_id is required")
		return
	}
	if s.foreignTraceRefused(r, traceID) {
		writeErr(w, http.StatusNotFound, "trace not found")
		return
	}
	level, dangerous := s.observeTrace(r.Context(), traceID)
	writeJSON(w, http.StatusOK, TraceObserveResponse{TraceID: traceID, Taint: level, Dangerous: dangerous})
}
