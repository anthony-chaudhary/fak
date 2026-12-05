package gateway

import (
	"context"
	"errors"
	"sync"
	"time"
)

// StreamLivenessState is the closed state vocabulary emitted by StallHeartbeat.
type StreamLivenessState string

const (
	StreamLive    StreamLivenessState = "LIVE"
	StreamSlow    StreamLivenessState = "SLOW"
	StreamStalled StreamLivenessState = "STALLED"
	StreamClosed  StreamLivenessState = "CLOSED"
)

// Valid reports whether s belongs to the closed StreamLivenessState vocabulary.
func (s StreamLivenessState) Valid() bool {
	switch s {
	case StreamLive, StreamSlow, StreamStalled, StreamClosed:
		return true
	default:
		return false
	}
}

const (
	DefaultStallHeartbeatInterval = 1 * time.Second
	DefaultStallTimeout           = 5 * time.Second
)

// ErrStreamStalled indicates a connected stream ceased forward progress past StallTimeout.
var ErrStreamStalled = errors.New("gateway stream stalled while connected")

// HeartbeatSignal is a content-free liveness observation emitted by StallHeartbeat.
type HeartbeatSignal struct {
	Seq           uint64
	State         StreamLivenessState
	Connected     bool
	Stalled       bool
	ProgressTicks uint64
	ProgressUnits int64
	WireTicks     uint64
	IdleFor       time.Duration
	Elapsed       time.Duration
}

// StallHeartbeatConfig configures liveness emission and stall detection.
type StallHeartbeatConfig struct {
	Interval     time.Duration
	StallTimeout time.Duration
	// Now overrides time.Now for deterministic tests.
	Now func() time.Time
	// OnSignal is optionally invoked synchronously on each Pulse.
	OnSignal func(HeartbeatSignal)
}

type StallHeartbeat struct {
	mu           sync.Mutex
	interval     time.Duration
	stallTimeout time.Duration
	nowFn        func() time.Time
	onSignal     func(HeartbeatSignal)

	startedAt      time.Time
	lastProgressAt time.Time
	lastWireAt     time.Time
	progressTicks  uint64
	progressUnits  int64
	wireTicks      uint64
	seq            uint64
	connected      bool
	closed         bool
}

// NewStallHeartbeat creates a connected StallHeartbeat anchored at the current clock.
func NewStallHeartbeat(cfg StallHeartbeatConfig) *StallHeartbeat {
	interval := cfg.Interval
	if interval <= 0 {
		interval = DefaultStallHeartbeatInterval
	}
	stall := cfg.StallTimeout
	if stall <= 0 {
		stall = DefaultStallTimeout
	}
	if stall <= interval {
		stall = 2 * interval
	}
	nowFn := cfg.Now
	now := time.Now()
	if nowFn != nil {
		now = nowFn()
	}
	return &StallHeartbeat{
		interval:       interval,
		stallTimeout:   stall,
		nowFn:          nowFn,
		onSignal:       cfg.OnSignal,
		startedAt:      now,
		lastProgressAt: now,
		lastWireAt:     now,
		connected:      true,
	}
}

func (h *StallHeartbeat) now() time.Time {
	if h.nowFn != nil {
		return h.nowFn()
	}
	return time.Now()
}

func (h *StallHeartbeat) RecordProgress(units int64) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return
	}
	now := h.now()
	h.progressTicks++
	if units > 0 {
		h.progressUnits += units
	}
	h.lastProgressAt = now
	h.lastWireAt = now
}

func (h *StallHeartbeat) RecordWireKeepalive() {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return
	}
	h.wireTicks++
	h.lastWireAt = h.now()
	h.connected = true
}

// Close marks the stream cleanly terminated; closed streams are never flagged stalled.
func (h *StallHeartbeat) Close() {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.closed = true
	h.connected = false
}

func (h *StallHeartbeat) snapshotLocked(now time.Time, advanceSeq bool) HeartbeatSignal {
	if advanceSeq {
		h.seq++
	}
	idle := now.Sub(h.lastProgressAt)
	if idle < 0 {
		idle = 0
	}
	elapsed := now.Sub(h.startedAt)
	if elapsed < 0 {
		elapsed = 0
	}
	state := StreamLive
	stalled := false
	switch {
	case h.closed || !h.connected:
		state = StreamClosed
	case idle >= h.stallTimeout:
		state = StreamStalled
		stalled = true
	case idle >= h.interval:
		state = StreamSlow
	default:
		state = StreamLive
	}
	return HeartbeatSignal{
		Seq:           h.seq,
		State:         state,
		Connected:     h.connected && !h.closed,
		Stalled:       stalled,
		ProgressTicks: h.progressTicks,
		ProgressUnits: h.progressUnits,
		WireTicks:     h.wireTicks,
		IdleFor:       idle,
		Elapsed:       elapsed,
	}
}

// Evaluate inspects current stream liveness without incrementing the emitted signal counter.
func (h *StallHeartbeat) Evaluate() HeartbeatSignal {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.snapshotLocked(h.now(), false)
}

// Pulse emits one liveness HeartbeatSignal, invoking OnSignal if configured.
func (h *StallHeartbeat) Pulse() HeartbeatSignal {
	h.mu.Lock()
	sig := h.snapshotLocked(h.now(), true)
	cb := h.onSignal
	h.mu.Unlock()
	if cb != nil {
		cb(sig)
	}
	return sig
}

// Err returns ErrStreamStalled when the stream is currently flagged STALLED, else nil.
func (h *StallHeartbeat) Err() error {
	if h.Evaluate().Stalled {
		return ErrStreamStalled
	}
	return nil
}

func (h *StallHeartbeat) Run(ctx context.Context) <-chan HeartbeatSignal {
	out := make(chan HeartbeatSignal, 8)
	go func() {
		defer close(out)
		ticker := time.NewTicker(h.interval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				sig := h.Pulse()
				select {
				case out <- sig:
				case <-ctx.Done():
					return
				}
				if sig.State == StreamClosed || sig.Stalled {
					return
				}
			}
		}
	}()
	return out
}
