package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"time"
)

const leasePlaneSource = "refs/fak/locks/* on the coordinator clone (observed at observed_unix, not client-claimed)"

const leasePlaneTimeout = 10 * time.Second

type LeasePlaneView struct {
	ObservedUnix int64
	LiveLeases   json.RawMessage
}

type LeasePresenceView struct {
	ObservedUnix     int64
	Sessions         json.RawMessage
	ClassifiedLeases json.RawMessage
}

var (
	leasePlaneLeases   func(ctx context.Context) (LeasePlaneView, error)
	leasePlanePresence func(ctx context.Context) (LeasePresenceView, error)
)

func SetLeasePlaneProviders(
	leases func(ctx context.Context) (LeasePlaneView, error),
	presence func(ctx context.Context) (LeasePresenceView, error),
) {
	leasePlaneLeases = leases
	leasePlanePresence = presence
}

type LeasesResponse struct {
	ObservedUnix int64           `json:"observed_unix"`
	Source       string          `json:"source"`
	LiveLeases   json.RawMessage `json:"live_leases"`
}

type LeaseSessionsResponse struct {
	ObservedUnix     int64           `json:"observed_unix"`
	Source           string          `json:"source"`
	Sessions         json.RawMessage `json:"sessions"`
	ClassifiedLeases json.RawMessage `json:"classified_leases"`
}

// handleLeases serves GET /v1/leases — the read half of the dev-server lease plane.
func (s *Server) handleLeases(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	provider := leasePlaneLeases
	if provider == nil {
		writeErr(w, http.StatusNotFound, "lease read plane is not configured for this deployment")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), leasePlaneTimeout)
	defer cancel()
	v, err := provider(ctx)
	if err != nil {
		s.logf("gateway: lease read plane: %v", err)
		writeErr(w, http.StatusInternalServerError, "lease read plane failed to observe the local ref store")
		return
	}
	writeJSON(w, http.StatusOK, LeasesResponse{
		ObservedUnix: v.ObservedUnix,
		Source:       leasePlaneSource,
		LiveLeases:   orEmptyJSONArray(v.LiveLeases),
	})
}

func (s *Server) handleLeaseSessions(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	provider := leasePlanePresence
	if provider == nil {
		writeErr(w, http.StatusNotFound, "presence read plane is not configured for this deployment")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), leasePlaneTimeout)
	defer cancel()
	v, err := provider(ctx)
	if err != nil {
		s.logf("gateway: presence read plane: %v", err)
		writeErr(w, http.StatusInternalServerError, "presence read plane failed to observe the local ref store")
		return
	}
	writeJSON(w, http.StatusOK, LeaseSessionsResponse{
		ObservedUnix:     v.ObservedUnix,
		Source:           leasePlaneSource,
		Sessions:         orEmptyJSONArray(v.Sessions),
		ClassifiedLeases: orEmptyJSONArray(v.ClassifiedLeases),
	})
}

func orEmptyJSONArray(m json.RawMessage) json.RawMessage {
	if len(m) == 0 {
		return json.RawMessage("[]")
	}
	return m
}
