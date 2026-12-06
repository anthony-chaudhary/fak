package gateway

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"
)

const defaultWatcherEventRingCap = 256

type WatcherEvent struct {
	Seq               uint64    `json:"seq"`
	Timestamp         time.Time `json:"timestamp"`
	Subsystem         string    `json:"subsystem"`
	Status            string    `json:"status"`
	Path              string    `json:"path,omitempty"`
	Digest            string    `json:"digest,omitempty"`
	Error             string    `json:"error,omitempty"`
	Detail            string    `json:"detail,omitempty"`
	LastGoodPreserved bool      `json:"last_good_preserved"`
	Reloads           int64     `json:"reloads,omitempty"`
	Rejects           int64     `json:"rejects,omitempty"`
}

type watcherEventSub struct {
	subsystem string
	ch        chan WatcherEvent
}

type WatcherEventBus struct {
	mu     sync.Mutex
	cap    int
	next   uint64
	ring   []WatcherEvent
	subs   map[uint64]*watcherEventSub
	nextID uint64
}

func NewWatcherEventBus(capacity int) *WatcherEventBus {
	if capacity <= 0 {
		capacity = defaultWatcherEventRingCap
	}
	return &WatcherEventBus{
		cap:  capacity,
		ring: make([]WatcherEvent, 0, capacity),
		subs: make(map[uint64]*watcherEventSub),
	}
}

func (b *WatcherEventBus) Publish(ev WatcherEvent) WatcherEvent {
	if b == nil {
		return ev
	}
	b.mu.Lock()
	b.next++
	ev.Seq = b.next
	if ev.Timestamp.IsZero() {
		ev.Timestamp = time.Now().UTC()
	}
	if len(b.ring) < b.cap {
		b.ring = append(b.ring, ev)
	} else {
		copy(b.ring, b.ring[1:])
		b.ring[len(b.ring)-1] = ev
	}
	for _, sub := range b.subs {
		if sub.subsystem != "" && sub.subsystem != ev.Subsystem {
			continue
		}
		select {
		case sub.ch <- ev:
		default:
		}
	}
	b.mu.Unlock()
	return ev
}

func (b *WatcherEventBus) Recent(since uint64, subsystem string) ([]WatcherEvent, uint64) {
	if b == nil {
		return nil, since
	}
	sub := strings.TrimSpace(subsystem)
	b.mu.Lock()
	defer b.mu.Unlock()
	cursor := since
	if b.next > cursor {
		cursor = b.next
	}
	out := make([]WatcherEvent, 0, len(b.ring))
	for _, ev := range b.ring {
		if ev.Seq <= since {
			continue
		}
		if sub != "" && ev.Subsystem != sub {
			continue
		}
		out = append(out, ev)
	}
	return out, cursor
}

func (b *WatcherEventBus) Subscribe(since uint64, subsystem string) ([]WatcherEvent, <-chan WatcherEvent, func()) {
	subFilter := strings.TrimSpace(subsystem)
	ch := make(chan WatcherEvent, 32)
	b.mu.Lock()
	b.nextID++
	id := b.nextID
	backlog := make([]WatcherEvent, 0, len(b.ring))
	for _, ev := range b.ring {
		if ev.Seq <= since {
			continue
		}
		if subFilter != "" && ev.Subsystem != subFilter {
			continue
		}
		backlog = append(backlog, ev)
	}
	b.subs[id] = &watcherEventSub{subsystem: subFilter, ch: ch}
	b.mu.Unlock()
	unsub := func() {
		b.mu.Lock()
		delete(b.subs, id)
		b.mu.Unlock()
	}
	return backlog, ch, unsub
}

var (
	watcherBusMu sync.RWMutex
	watcherBuses = map[*Server]*WatcherEventBus{}
)

func (s *Server) watcherEventBus() *WatcherEventBus {
	if s == nil {
		return nil
	}
	watcherBusMu.RLock()
	bus := watcherBuses[s]
	watcherBusMu.RUnlock()
	if bus != nil {
		return bus
	}
	watcherBusMu.Lock()
	defer watcherBusMu.Unlock()
	if bus = watcherBuses[s]; bus == nil {
		bus = NewWatcherEventBus(defaultWatcherEventRingCap)
		watcherBuses[s] = bus
	}
	return bus
}

func (s *Server) PublishWatcherEvent(ev WatcherEvent) WatcherEvent {
	bus := s.watcherEventBus()
	if bus == nil {
		return ev
	}
	return bus.Publish(ev)
}

func (s *Server) WatcherEvents(since uint64, subsystem string) ([]WatcherEvent, uint64) {
	bus := s.watcherEventBus()
	if bus == nil {
		return nil, since
	}
	return bus.Recent(since, subsystem)
}

func (s *Server) closeWatcherEventBus() {
	if s == nil {
		return
	}
	watcherBusMu.Lock()
	delete(watcherBuses, s)
	watcherBusMu.Unlock()
}

func (s *Server) handleFakEventsStream(w http.ResponseWriter, r *http.Request, since uint64, subsystem string) {
	bus := s.watcherEventBus()
	if bus == nil {
		writeErr(w, http.StatusServiceUnavailable, "watcher event bus unavailable")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")

	flusher, _ := w.(http.Flusher)
	backlog, ch, unsub := bus.Subscribe(since, subsystem)
	defer unsub()

	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprint(w, ": connected\n\n")
	writeEvent := func(ev WatcherEvent) bool {
		payload, err := json.Marshal(ev)
		if err != nil {
			return true
		}
		if _, err := fmt.Fprintf(w, "id: %d\nevent: watcher_event\ndata: %s\n\n", ev.Seq, payload); err != nil {
			return false
		}
		return true
	}
	for _, ev := range backlog {
		if !writeEvent(ev) {
			return
		}
	}
	if flusher != nil {
		flusher.Flush()
	}

	ctx := r.Context()
	for {
		select {
		case <-ctx.Done():
			return
		case ev := <-ch:
			if !writeEvent(ev) {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
	}
}
