package gateway

// spool.go — bounded in-memory event spool resumable by Last-Event-ID cursor
// with zero gap and zero duplication (fak#13160).

import (
	"context"
	"errors"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	DefaultSpoolMaxEvents = 1024
	DefaultSpoolMaxBytes  = 4 << 20 // 4 MiB
)

var (
	// ErrSpoolCursorInvalid indicates a malformed or future Last-Event-ID cursor.
	ErrSpoolCursorInvalid = errors.New("gateway spool: invalid Last-Event-ID cursor")
	// ErrSpoolCursorEvicted indicates the supplied Last-Event-ID was already evicted
	// by bounded spool retention, refusing silent gap replay.
	ErrSpoolCursorEvicted = errors.New("gateway spool: Last-Event-ID cursor evicted")
	// ErrSpoolClosed indicates the spool has been closed and accepts no further appends.
	ErrSpoolClosed = errors.New("gateway spool: closed")
)

// SpoolEvent is one immutable sequenced frame retained by EventSpool.
type SpoolEvent struct {
	ID        string
	Seq       uint64
	Event     string
	Data      []byte
	Timestamp time.Time
}

func cloneSpoolEvent(ev SpoolEvent) SpoolEvent {
	if len(ev.Data) > 0 {
		cp := make([]byte, len(ev.Data))
		copy(cp, ev.Data)
		ev.Data = cp
	} else if ev.Data != nil {
		ev.Data = []byte{}
	}
	return ev
}

// SpoolConfig bounds in-process retention for an EventSpool.
type SpoolConfig struct {
	MaxEvents int
	MaxBytes  int64
	IDPrefix  string
	Now       func() time.Time
}

// EventSpool retains a bounded window of sequenced events and supports exact
// resumption from an SSE-compatible Last-Event-ID cursor.
type EventSpool struct {
	mu        sync.Mutex
	notify    chan struct{}
	maxEvents int
	maxBytes  int64
	idPrefix  string
	nowFn     func() time.Time

	events     []SpoolEvent
	totalBytes int64
	nextSeq    uint64
	closed     bool
}

// NewEventSpool creates a bounded in-memory EventSpool.
func NewEventSpool(cfg SpoolConfig) *EventSpool {
	maxEv := cfg.MaxEvents
	if maxEv <= 0 {
		maxEv = DefaultSpoolMaxEvents
	}
	maxB := cfg.MaxBytes
	if maxB <= 0 {
		maxB = DefaultSpoolMaxBytes
	}
	return &EventSpool{
		notify:    make(chan struct{}),
		maxEvents: maxEv,
		maxBytes:  maxB,
		idPrefix:  strings.TrimSpace(cfg.IDPrefix),
		nowFn:     cfg.Now,
		nextSeq:   1,
	}
}

func (s *EventSpool) now() time.Time {
	if s.nowFn != nil {
		return s.nowFn()
	}
	return time.Now()
}

func (s *EventSpool) formatID(seq uint64) string {
	num := strconv.FormatUint(seq, 10)
	if s.idPrefix == "" {
		return num
	}
	return s.idPrefix + ":" + num
}

func (s *EventSpool) parseCursorLocked(lastEventID string) (uint64, error) {
	trimmed := strings.TrimSpace(lastEventID)
	if trimmed == "" {
		return 0, nil
	}
	rawNum := trimmed
	if s.idPrefix != "" {
		prefix := s.idPrefix + ":"
		if !strings.HasPrefix(trimmed, prefix) {
			return 0, ErrSpoolCursorInvalid
		}
		rawNum = trimmed[len(prefix):]
	}
	seq, err := strconv.ParseUint(rawNum, 10, 64)
	if err != nil || seq == 0 {
		return 0, ErrSpoolCursorInvalid
	}
	headSeq := s.nextSeq - 1
	if seq > headSeq {
		return 0, ErrSpoolCursorInvalid
	}
	if len(s.events) == 0 {
		return 0, ErrSpoolCursorEvicted
	}
	oldestSeq := s.events[0].Seq
	// If seq == oldestSeq - 1, all events after seq (starting at oldestSeq) are still
	// retained, so resumption has zero gap! Only seq < oldestSeq - 1 has a gap.
	if seq+1 < oldestSeq {
		return 0, ErrSpoolCursorEvicted
	}
	return seq, nil
}

// Append assigns the next monotonic sequence ID, stores a defensive copy of data,
// enforces retention bounds, and wakes waiting SpoolConsumers.
func (s *EventSpool) Append(eventType string, data []byte) (SpoolEvent, error) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return SpoolEvent{}, ErrSpoolClosed
	}
	seq := s.nextSeq
	s.nextSeq++
	ev := cloneSpoolEvent(SpoolEvent{
		ID:        s.formatID(seq),
		Seq:       seq,
		Event:     eventType,
		Data:      data,
		Timestamp: s.now(),
	})
	evBytes := int64(len(ev.ID) + len(ev.Event) + len(ev.Data))
	s.events = append(s.events, ev)
	s.totalBytes += evBytes

	// Evict oldest frames while exceeding MaxEvents or MaxBytes (always keep at least
	// the newly appended frame if its own size <= maxBytes, or 1 frame minimum).
	for len(s.events) > 1 && (len(s.events) > s.maxEvents || s.totalBytes > s.maxBytes) {
		dropped := s.events[0]
		s.totalBytes -= int64(len(dropped.ID) + len(dropped.Event) + len(dropped.Data))
		s.events[0] = SpoolEvent{}
		s.events = s.events[1:]
	}
	// Compact backing slice periodically when head drift grows.
	if cap(s.events) > 2*s.maxEvents && len(s.events) <= s.maxEvents {
		compact := make([]SpoolEvent, len(s.events))
		copy(compact, s.events)
		s.events = compact
	}
	ch := s.notify
	s.notify = make(chan struct{})
	s.mu.Unlock()
	close(ch)
	return cloneSpoolEvent(ev), nil
}

// Close seals the spool and wakes any blocked consumers so they drain remaining frames and exit.
func (s *EventSpool) Close() {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	ch := s.notify
	s.notify = make(chan struct{})
	s.mu.Unlock()
	close(ch)
}

// Resume returns all retained events strictly after lastEventID in exact sequence order.
// An empty lastEventID replays from the beginning of the spool (or returns ErrSpoolCursorEvicted
// if frame 1 was already evicted).
func (s *EventSpool) Resume(lastEventID string) ([]SpoolEvent, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	cursorSeq, err := s.parseCursorLocked(lastEventID)
	if err != nil {
		return nil, err
	}
	if cursorSeq == 0 {
		if s.nextSeq > 1 && (len(s.events) == 0 || s.events[0].Seq > 1) {
			return nil, ErrSpoolCursorEvicted
		}
		out := make([]SpoolEvent, len(s.events))
		for i, ev := range s.events {
			out[i] = cloneSpoolEvent(ev)
		}
		return out, nil
	}
	headSeq := s.nextSeq - 1
	if cursorSeq == headSeq {
		return nil, nil
	}
	startIdx := int(cursorSeq + 1 - s.events[0].Seq)
	out := make([]SpoolEvent, 0, len(s.events)-startIdx)
	for _, ev := range s.events[startIdx:] {
		out = append(out, cloneSpoolEvent(ev))
	}
	return out, nil
}

// SpoolConsumer reads a gapless, duplicate-free stream from an EventSpool starting after Last-Event-ID.
type SpoolConsumer struct {
	spool   *EventSpool
	nextSeq uint64
}

// Subscribe validates lastEventID and opens a live SpoolConsumer positioned at cursor+1.
func (s *EventSpool) Subscribe(lastEventID string) (*SpoolConsumer, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	cursorSeq, err := s.parseCursorLocked(lastEventID)
	if err != nil {
		return nil, err
	}
	if cursorSeq == 0 && s.nextSeq > 1 && (len(s.events) == 0 || s.events[0].Seq > 1) {
		return nil, ErrSpoolCursorEvicted
	}
	return &SpoolConsumer{
		spool:   s,
		nextSeq: cursorSeq + 1,
	}, nil
}

// Next blocks until the next sequential SpoolEvent is available, the cursor is evicted,
// the spool closes (returning ok=false, err=nil at EOF), or ctx is canceled.
func (c *SpoolConsumer) Next(ctx context.Context) (SpoolEvent, bool, error) {
	for {
		c.spool.mu.Lock()
		if len(c.spool.events) > 0 {
			oldest := c.spool.events[0].Seq
			if c.nextSeq < oldest {
				c.spool.mu.Unlock()
				return SpoolEvent{}, false, ErrSpoolCursorEvicted
			}
			idx := int(c.nextSeq - oldest)
			if idx < len(c.spool.events) {
				ev := cloneSpoolEvent(c.spool.events[idx])
				c.nextSeq = ev.Seq + 1
				c.spool.mu.Unlock()
				return ev, true, nil
			}
		} else if c.spool.nextSeq > c.nextSeq {
			c.spool.mu.Unlock()
			return SpoolEvent{}, false, ErrSpoolCursorEvicted
		}
		if c.spool.closed {
			c.spool.mu.Unlock()
			return SpoolEvent{}, false, nil
		}
		waitCh := c.spool.notify
		c.spool.mu.Unlock()

		select {
		case <-ctx.Done():
			return SpoolEvent{}, false, ctx.Err()
		case <-waitCh:
		}
	}
}
