package enginekit

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	EventTypeReload           = "reload"
	EventTypeRollback         = "rollback"
	EventTypePolicyTransition = "policy_transition"
	maxEngineEventBuffer      = 256
)

type EngineEvent struct {
	Seq        int    `json:"seq"`
	Type       string `json:"type"`
	EngineID   string `json:"engine_id"`
	SpecDigest string `json:"spec_digest"`
	Generation int    `json:"generation"`
	Timestamp  string `json:"timestamp"`
	Payload    any    `json:"payload,omitempty"`
}

type EngineEventsSnapshot struct {
	EngineID   string        `json:"engine_id"`
	SpecDigest string        `json:"spec_digest"`
	Generation int           `json:"generation"`
	Events     []EngineEvent `json:"events"`
}

type eventHub struct {
	mu               sync.Mutex
	seq              int
	events           []EngineEvent
	subs             map[chan EngineEvent]struct{}
	seenHistory      int
	seenPolicyDigest string
	seenPolicyDepth  int
	policyInit       bool
}

var (
	eventHubsMu sync.Mutex
	eventHubs   = make(map[*Runner]*eventHub)
)

func runnerEventHub(r *Runner) *eventHub {
	eventHubsMu.Lock()
	defer eventHubsMu.Unlock()
	hub, ok := eventHubs[r]
	if !ok {
		hub = &eventHub{
			subs: make(map[chan EngineEvent]struct{}),
		}
		eventHubs[r] = hub
	}
	return hub
}

func (h *eventHub) publishLocked(ev EngineEvent) EngineEvent {
	h.seq++
	ev.Seq = h.seq
	if ev.Timestamp == "" {
		ev.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	}
	if len(h.events) >= maxEngineEventBuffer {
		copy(h.events, h.events[1:])
		h.events[len(h.events)-1] = ev
	} else {
		h.events = append(h.events, ev)
	}
	for ch := range h.subs {
		select {
		case ch <- ev:
		default:
		}
	}
	return ev
}

func (h *eventHub) syncFromRunner(r *Runner) {
	inv := r.Components()
	policy := r.ActivePolicy()
	policyDepth := r.PolicyHistoryDepth()
	eng := r.Engine()
	specID := eng.Spec().ID

	h.mu.Lock()
	defer h.mu.Unlock()

	if len(inv.History) > h.seenHistory {
		for _, rec := range inv.History[h.seenHistory:] {
			evType := EventTypeReload
			if rec.Status == HotReloadRolledBack && rec.RollbackGeneration > 0 && rec.ComponentID == "" {
				evType = EventTypeRollback
			}
			specDigest := rec.NewSpecDigest
			if specDigest == "" {
				specDigest = inv.SpecDigest
			}
			h.publishLocked(EngineEvent{
				Type:       evType,
				EngineID:   specID,
				SpecDigest: specDigest,
				Generation: rec.Generation,
				Timestamp:  rec.Timestamp,
				Payload:    rec,
			})
		}
		h.seenHistory = len(inv.History)
	}

	if !h.policyInit {
		h.policyInit = true
		h.seenPolicyDigest = policy.PolicyDigest
		h.seenPolicyDepth = policyDepth
		if policy.PolicyDigest != "" || policyDepth > 0 {
			h.publishLocked(EngineEvent{
				Type:       EventTypePolicyTransition,
				EngineID:   specID,
				SpecDigest: inv.SpecDigest,
				Generation: inv.Generation,
				Payload: PolicyTransition{
					Action:       "apply",
					NewDigest:    policy.PolicyDigest,
					HistoryDepth: policyDepth,
					AppliedAt:    time.Now().UTC().Format(time.RFC3339Nano),
					Policy:       policy,
				},
			})
		}
		return
	}

	if policy.PolicyDigest != h.seenPolicyDigest || policyDepth != h.seenPolicyDepth {
		action := "apply"
		if policyDepth < h.seenPolicyDepth {
			action = "revert"
		}
		tr := PolicyTransition{
			Action:       action,
			PrevDigest:   h.seenPolicyDigest,
			NewDigest:    policy.PolicyDigest,
			HistoryDepth: policyDepth,
			AppliedAt:    time.Now().UTC().Format(time.RFC3339Nano),
			Policy:       policy,
		}
		h.seenPolicyDigest = policy.PolicyDigest
		h.seenPolicyDepth = policyDepth
		h.publishLocked(EngineEvent{
			Type:       EventTypePolicyTransition,
			EngineID:   specID,
			SpecDigest: inv.SpecDigest,
			Generation: inv.Generation,
			Timestamp:  tr.AppliedAt,
			Payload:    tr,
		})
	}
}

func (h *eventHub) snapshotSince(since int) []EngineEvent {
	h.mu.Lock()
	defer h.mu.Unlock()
	out := make([]EngineEvent, 0, len(h.events))
	for _, ev := range h.events {
		if ev.Seq > since {
			out = append(out, ev)
		}
	}
	return out
}

func (h *eventHub) subscribe(since int) (chan EngineEvent, []EngineEvent) {
	h.mu.Lock()
	defer h.mu.Unlock()
	ch := make(chan EngineEvent, 64)
	h.subs[ch] = struct{}{}
	backlog := make([]EngineEvent, 0, len(h.events))
	for _, ev := range h.events {
		if ev.Seq > since {
			backlog = append(backlog, ev)
		}
	}
	return ch, backlog
}

func (h *eventHub) unsubscribe(ch chan EngineEvent) {
	h.mu.Lock()
	delete(h.subs, ch)
	h.mu.Unlock()
}

func recordReloadEvent(r *Runner, receipt HotReloadReceipt) {
	if r == nil {
		return
	}
	hub := runnerEventHub(r)
	inv := r.Components()
	eng := r.Engine()
	specDigest := receipt.NewSpecDigest
	if specDigest == "" {
		specDigest = eng.SpecDigest()
	}
	gen := receipt.Generation
	if gen == 0 {
		gen = r.Generation()
	}
	hub.mu.Lock()
	defer hub.mu.Unlock()
	if len(inv.History) > hub.seenHistory {
		hub.seenHistory = len(inv.History)
	}
	hub.publishLocked(EngineEvent{
		Type:       EventTypeReload,
		EngineID:   eng.Spec().ID,
		SpecDigest: specDigest,
		Generation: gen,
		Timestamp:  receipt.Timestamp,
		Payload:    receipt,
	})
}

func recordRollbackEvent(r *Runner, receipt HotReloadReceipt) {
	if r == nil {
		return
	}
	hub := runnerEventHub(r)
	inv := r.Components()
	eng := r.Engine()
	specDigest := receipt.NewSpecDigest
	if specDigest == "" {
		specDigest = eng.SpecDigest()
	}
	hub.mu.Lock()
	defer hub.mu.Unlock()
	if len(inv.History) > hub.seenHistory {
		hub.seenHistory = len(inv.History)
	}
	hub.publishLocked(EngineEvent{
		Type:       EventTypeRollback,
		EngineID:   eng.Spec().ID,
		SpecDigest: specDigest,
		Generation: receipt.Generation,
		Timestamp:  receipt.Timestamp,
		Payload:    receipt,
	})
}

func recordPolicyEvent(r *Runner, tr PolicyTransition) {
	if r == nil {
		return
	}
	hub := runnerEventHub(r)
	eng := r.Engine()
	hub.mu.Lock()
	defer hub.mu.Unlock()
	hub.policyInit = true
	hub.seenPolicyDigest = tr.NewDigest
	hub.seenPolicyDepth = tr.HistoryDepth
	hub.publishLocked(EngineEvent{
		Type:       EventTypePolicyTransition,
		EngineID:   eng.Spec().ID,
		SpecDigest: eng.SpecDigest(),
		Generation: r.Generation(),
		Timestamp:  tr.AppliedAt,
		Payload:    tr,
	})
}

func serveEngineEvents(w http.ResponseWriter, req *http.Request, r *Runner) {
	hub := runnerEventHub(r)
	hub.syncFromRunner(r)

	since := 0
	if rawSince := strings.TrimSpace(req.URL.Query().Get("since")); rawSince != "" {
		if n, err := strconv.Atoi(rawSince); err == nil && n >= 0 {
			since = n
		}
	}

	streamParam := strings.TrimSpace(req.URL.Query().Get("stream"))
	isStream := streamParam == "1" || strings.EqualFold(streamParam, "true")

	eng := r.Engine()
	setEngineHeaders(w, eng.Spec().ID, eng.SpecDigest(), r.Generation())

	if !isStream {
		writeJSON(w, http.StatusOK, EngineEventsSnapshot{
			EngineID:   eng.Spec().ID,
			SpecDigest: eng.SpecDigest(),
			Generation: r.Generation(),
			Events:     hub.snapshotSince(since),
		})
		return
	}

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	if flusher != nil {
		flusher.Flush()
	}

	subCh, backlog := hub.subscribe(since)
	defer hub.unsubscribe(subCh)

	lastSent := since
	writeEvent := func(ev EngineEvent) bool {
		if ev.Seq <= lastSent {
			return true
		}
		raw, err := json.Marshal(ev)
		if err != nil {
			return true
		}
		if _, err := fmt.Fprintf(w, "id: %d\nevent: %s\ndata: %s\n\n", ev.Seq, ev.Type, raw); err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		lastSent = ev.Seq
		return true
	}

	for _, ev := range backlog {
		if !writeEvent(ev) {
			return
		}
	}

	ticker := time.NewTicker(50 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-req.Context().Done():
			return
		case ev := <-subCh:
			if !writeEvent(ev) {
				return
			}
		case <-ticker.C:
			hub.syncFromRunner(r)
		}
	}
}
