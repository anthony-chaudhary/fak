package gateway

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

type SessionSubscribeResponse struct {
	TraceID  string               `json:"trace_id"`
	Events   []SessionChangeEvent `json:"events"`
	Cursor   uint64               `json:"cursor"`
	Complete bool                 `json:"complete"`
}

func (f *sessionFeed) drainTrace(trace string, sinceSeq uint64) (events []SessionChangeEvent, cursor uint64, complete bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.drainTraceLocked(trace, sinceSeq)
}

func (f *sessionFeed) drainTraceLocked(trace string, sinceSeq uint64) (events []SessionChangeEvent, cursor uint64, complete bool) {
	cursor = sinceSeq
	oldestRetained := f.seq + 1
	if len(f.ring) > 0 {
		oldestRetained = f.ring[0].Seq
	}
	complete = sinceSeq+1 >= oldestRetained
	for _, ev := range f.ring {
		if ev.Seq > sinceSeq && ev.TraceID == trace {
			events = append(events, ev)
		}
		if ev.Seq > cursor {
			cursor = ev.Seq
		}
	}
	return events, cursor, complete
}

func (f *sessionFeed) armTrace(trace string, sinceSeq uint64) (events []SessionChangeEvent, cursor uint64, complete bool, wake <-chan struct{}) {
	f.mu.Lock()
	defer f.mu.Unlock()
	events, cursor, complete = f.drainTraceLocked(trace, sinceSeq)
	if len(events) > 0 {
		return events, cursor, complete, nil
	}
	if f.wake == nil {
		f.wake = make(chan struct{})
	}
	return nil, cursor, complete, f.wake
}

const maxSubscribeWait = 55 * time.Second

func (s *Server) handleFakSessionSubscribe(w http.ResponseWriter, r *http.Request, traceID string) {
	if s.sessionFeed == nil {
		writeErr(w, http.StatusNotFound, "session change feed is not configured")
		return
	}
	since, ok := subscribeSince(w, r)
	if !ok {
		return
	}

	isSSE := strings.Contains(r.Header.Get("Accept"), "text/event-stream") ||
		r.URL.Query().Get("format") == "sse" ||
		r.URL.Query().Get("stream") == "sse" ||
		r.URL.Query().Get("stream") == "true"

	isNDJSON := strings.Contains(r.Header.Get("Accept"), "application/x-ndjson") ||
		r.URL.Query().Get("format") == "ndjson" ||
		r.URL.Query().Get("stream") == "ndjson"

	if isSSE || isNDJSON {
		if isSSE {
			w.Header().Set("Content-Type", "text/event-stream")
		} else {
			w.Header().Set("Content-Type", "application/x-ndjson")
		}
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-Accel-Buffering", "no")
		w.WriteHeader(http.StatusOK)

		flusher, _ := w.(http.Flusher)
		if flusher != nil {
			flusher.Flush()
		}

		emit := func(ev SessionChangeEvent) error {
			b, err := json.Marshal(ev)
			if err != nil {
				return err
			}
			if isSSE {
				if _, err := fmt.Fprintf(w, "event: transition\ndata: %s\n\n", b); err != nil {
					return err
				}
			} else {
				if _, err := fmt.Fprintf(w, "%s\n", b); err != nil {
					return err
				}
			}
			if flusher != nil {
				flusher.Flush()
			}
			return nil
		}

		cursor := since
		events, nextCursor, _ := s.sessionFeed.drainTrace(traceID, cursor)
		cursor = nextCursor
		for _, ev := range events {
			if err := emit(ev); err != nil {
				return
			}
		}

		for {
			events, nextCursor, _, wake := s.sessionFeed.armTrace(traceID, cursor)
			cursor = nextCursor
			for _, ev := range events {
				if err := emit(ev); err != nil {
					return
				}
			}
			if wake == nil {
				continue
			}
			select {
			case <-r.Context().Done():
				return
			case <-wake:
				events, nextCursor, _ := s.sessionFeed.drainTrace(traceID, cursor)
				cursor = nextCursor
				for _, ev := range events {
					if err := emit(ev); err != nil {
						return
					}
				}
			}
		}
	}

	wait, ok := subscribeWait(w, r)
	if !ok {
		return
	}
	if wait <= 0 {
		events, cursor, complete := s.sessionFeed.drainTrace(traceID, since)
		writeSessionSubscribe(w, traceID, events, cursor, complete)
		return
	}
	s.holdSessionSubscribe(w, r, traceID, since, wait)
}

func (s *Server) holdSessionSubscribe(w http.ResponseWriter, r *http.Request, traceID string, since uint64, wait time.Duration) {
	budget := time.NewTimer(wait)
	defer budget.Stop()
	for {
		events, cursor, complete, wake := s.sessionFeed.armTrace(traceID, since)
		if wake == nil {
			writeSessionSubscribe(w, traceID, events, cursor, complete)
			return
		}
		select {
		case <-wake:
		case <-budget.C:
			events, cursor, complete = s.sessionFeed.drainTrace(traceID, since)
			writeSessionSubscribe(w, traceID, events, cursor, complete)
			return
		case <-r.Context().Done():
			return
		}
	}
}

func subscribeSince(w http.ResponseWriter, r *http.Request) (uint64, bool) {
	v := r.URL.Query().Get("since")
	if v == "" {
		return 0, true
	}
	var n uint64
	for _, c := range v {
		if c < '0' || c > '9' {
			writeErr(w, http.StatusBadRequest, "since must be a non-negative integer")
			return 0, false
		}
		n = n*10 + uint64(c-'0')
	}
	return n, true
}

func subscribeWait(w http.ResponseWriter, r *http.Request) (time.Duration, bool) {
	v := r.URL.Query().Get("wait")
	if v == "" {
		return 0, true
	}
	d, err := time.ParseDuration(v)
	if err != nil || d < 0 {
		writeErr(w, http.StatusBadRequest, "wait must be a non-negative Go duration, e.g. 30s")
		return 0, false
	}
	if d > maxSubscribeWait {
		d = maxSubscribeWait
	}
	return d, true
}

func writeSessionSubscribe(w http.ResponseWriter, traceID string, events []SessionChangeEvent, cursor uint64, complete bool) {
	writeJSON(w, http.StatusOK, SessionSubscribeResponse{
		TraceID:  traceID,
		Events:   events,
		Cursor:   cursor,
		Complete: complete,
	})
}
