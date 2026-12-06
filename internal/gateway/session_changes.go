package gateway

import (
	"net/http"
	"sync"
)

type SessionChangeEvent struct {
	Seq          uint64 `json:"seq"` // feed-local monotone sequence (the drain cursor)
	SessionState        // the drive snapshot at this revision (carries trace_id, run, budget, …, rev)
}

type sessionFeed struct {
	mu   sync.Mutex
	ring []SessionChangeEvent // chronological; oldest at front
	cap  int
	seq  uint64 // monotone; assigned to each event at append
	wake chan struct{}
}

func newSessionFeed(capacity int) *sessionFeed {
	if capacity <= 0 {
		capacity = defaultFeedCap
	}
	return &sessionFeed{cap: capacity}
}

func (f *sessionFeed) add(st SessionState) {
	f.mu.Lock()
	f.seq++
	f.ring = appendRingCapped(f.ring, SessionChangeEvent{Seq: f.seq, SessionState: st}, f.cap)
	wake := f.wake
	f.wake = nil
	f.mu.Unlock()
	if wake != nil {
		close(wake)
	}
}

func (f *sessionFeed) drain(sinceSeq uint64) ([]SessionChangeEvent, uint64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]SessionChangeEvent, 0, len(f.ring))
	cursor := sinceSeq
	for _, ev := range f.ring {
		if ev.Seq > sinceSeq {
			out = append(out, ev)
		}
		if ev.Seq > cursor {
			cursor = ev.Seq
		}
	}
	return out, cursor
}

func (s *Server) PublishSessionRevision(st SessionState) {
	if s == nil || s.sessionFeed == nil {
		return
	}
	s.sessionFeed.add(st)
}

func (s *Server) sessionChanges(sinceSeq uint64) ([]SessionChangeEvent, uint64) {
	if s.sessionFeed == nil {
		return nil, sinceSeq
	}
	return s.sessionFeed.drain(sinceSeq)
}

func (s *Server) sessionChangesFor(sessionID string, sinceSeq uint64) ([]SessionChangeEvent, uint64) {
	events, cursor := s.sessionChanges(sinceSeq)
	out := events[:0]
	for _, event := range events {
		if event.TraceID == sessionID {
			out = append(out, event)
		}
	}
	return out, cursor
}

func (s *Server) sessionChangesTenantView(r *http.Request, events []SessionChangeEvent) []SessionChangeEvent {
	caller, armed := s.tenantPrincipalOf(r)
	if !armed {
		return events
	}
	kept := events[:0]
	for _, ev := range events {
		owner, _ := s.traceOwnerOf(ev.TraceID)
		if s.sessionOwnerAdmitted(caller, owner) {
			kept = append(kept, ev)
		}
	}
	return kept
}

type SessionChangesResponse struct {
	Events []SessionChangeEvent `json:"events"`
	Cursor uint64               `json:"cursor"`
}

func (s *Server) handleFakSessionChanges(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "use GET or POST")
		return
	}
	var since uint64
	if r.Method == http.MethodPost {
		var req ChangesRequest
		if !decodeRequestBody(w, r, &req) {
			return
		}
		since = req.Since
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
	events, cursor := s.sessionChanges(since)
	events = s.sessionChangesTenantView(r, events)
	writeJSON(w, http.StatusOK, SessionChangesResponse{Events: events, Cursor: cursor})
}
