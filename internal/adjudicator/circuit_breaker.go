package adjudicator

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// DefaultCircuitBreakerThreshold is the default consecutive identical refusal threshold (K=3)
// before the in-kernel circuit breaker trips (#12523).
const DefaultCircuitBreakerThreshold = 3

// DefaultCircuitBreakerMaxSessions caps the number of per-session refusal entries retained
// by the circuit breaker tracker so long-running processes cannot grow unboundedly.
const DefaultCircuitBreakerMaxSessions = 4096

type sessionRefusalState struct {
	tool    string
	reason  abi.ReasonCode
	argHash string
	count   int
	tripped bool
}

// ModelLoopKind classifies a consecutive model-side non-productive turn.
type ModelLoopKind string

const (
	// ModelLoopRefusal indicates an ungrounded model-side refusal turn.
	ModelLoopRefusal ModelLoopKind = "model_refusal"
	// ModelLoopDeferral indicates a model-side clarification/deferral turn without a completed tool call.
	ModelLoopDeferral ModelLoopKind = "model_deferral"
)

type modelLoopState struct {
	kind    ModelLoopKind
	route   string
	count   int
	tripped bool
}

// ModelLoopSignal is returned by RecordModelTurn when tracking consecutive
// model-side refusal or deferral turns against the circuit breaker threshold.
type ModelLoopSignal struct {
	SessionID     string
	Route         string
	Kind          ModelLoopKind
	Streak        int
	Tripped       bool
	RouteFailover bool
	Reason        string
}

func callArgFingerprint(tool string, c *abi.ToolCall) string {
	var rawArgs map[string]any
	if c != nil {
		rawArgs = decodeArgs(context.Background(), c)
	}
	tokArgs := argsForToken(rawArgs)
	b, _ := json.Marshal(tokArgs)
	h := sha256.Sum256(append([]byte(strings.ToLower(tool)+"\x00"), b...))
	return hex.EncodeToString(h[:8])
}

type circuitBreakerTracker struct {
	mu          sync.Mutex
	sessions    map[string]*sessionRefusalState
	modelLoops  map[string]*modelLoopState
	threshold   int
	maxSessions int
}

func newCircuitBreakerTracker(threshold int) *circuitBreakerTracker {
	if threshold <= 0 {
		threshold = DefaultCircuitBreakerThreshold
	}
	return &circuitBreakerTracker{
		sessions:    make(map[string]*sessionRefusalState),
		modelLoops:  make(map[string]*modelLoopState),
		threshold:   threshold,
		maxSessions: DefaultCircuitBreakerMaxSessions,
	}
}

func (a *Adjudicator) getCircuitBreaker() *circuitBreakerTracker {
	if a == nil {
		return nil
	}
	cb := a.circuitBreaker.Load()
	if cb == nil {
		newCb := newCircuitBreakerTracker(DefaultCircuitBreakerThreshold)
		if a.circuitBreaker.CompareAndSwap(nil, newCb) {
			return newCb
		}
		return a.circuitBreaker.Load()
	}
	return cb
}

// SetCircuitBreakerThreshold sets the threshold for consecutive identical refusals before tripping (#12523).
func (a *Adjudicator) SetCircuitBreakerThreshold(threshold int) {
	cb := a.getCircuitBreaker()
	if cb == nil {
		return
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()
	if threshold <= 0 {
		threshold = DefaultCircuitBreakerThreshold
	}
	cb.threshold = threshold
}

// ResetCircuitBreaker resets the refusal tracking and circuit breaker for a given session (#12523).
func (a *Adjudicator) ResetCircuitBreaker(sessionID string) {
	cb := a.getCircuitBreaker()
	if cb == nil {
		return
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()
	delete(cb.sessions, sessionID)
	delete(cb.modelLoops, sessionID)
}

// CircuitBreakerState returns the current tool, reason, count, and tripped state for a session (#12523).
func (a *Adjudicator) CircuitBreakerState(sessionID string) (tool string, reason abi.ReasonCode, count int, tripped bool) {
	cb := a.getCircuitBreaker()
	if cb == nil {
		return "", 0, 0, false
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()
	if entry, ok := cb.sessions[sessionID]; ok {
		return entry.tool, entry.reason, entry.count, entry.tripped
	}
	return "", 0, 0, false
}

// RecordModelTurn tracks consecutive model-side refusal or deferral turns for a
// session and emits a route-failover signal once the streak reaches the circuit
// breaker threshold (K=3 by default). A completed tool call resets the streak.
func (a *Adjudicator) RecordModelTurn(sessionID, route string, kind ModelLoopKind, completedToolCall bool) ModelLoopSignal {
	sig := ModelLoopSignal{
		SessionID: sessionID,
		Route:     route,
		Kind:      kind,
	}
	cb := a.getCircuitBreaker()
	if cb == nil || sessionID == "" {
		return sig
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()

	if completedToolCall || (kind != ModelLoopRefusal && kind != ModelLoopDeferral) {
		delete(cb.modelLoops, sessionID)
		return sig
	}

	if cb.modelLoops == nil {
		cb.modelLoops = make(map[string]*modelLoopState)
	}
	entry, exists := cb.modelLoops[sessionID]
	if !exists || entry.route != route {
		if !exists {
			maxSessions := cb.maxSessions
			if maxSessions <= 0 {
				maxSessions = DefaultCircuitBreakerMaxSessions
			}
			for len(cb.modelLoops) >= maxSessions {
				for k := range cb.modelLoops {
					delete(cb.modelLoops, k)
					break
				}
			}
		}
		entry = &modelLoopState{kind: kind, route: route}
		cb.modelLoops[sessionID] = entry
	}
	entry.kind = kind
	entry.count++
	sig.Streak = entry.count
	if entry.count >= cb.threshold {
		entry.tripped = true
		sig.Tripped = true
		sig.RouteFailover = true
		sig.Reason = "route_failover: consecutive model-side refusal/deferral loop"
	}
	return sig
}

// ModelLoopState returns the current model-side refusal/deferral streak and tripped state for a session.
func (a *Adjudicator) ModelLoopState(sessionID string) (kind ModelLoopKind, route string, count int, tripped bool) {
	cb := a.getCircuitBreaker()
	if cb == nil {
		return "", "", 0, false
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()
	if entry, ok := cb.modelLoops[sessionID]; ok {
		return entry.kind, entry.route, entry.count, entry.tripped
	}
	return "", "", 0, false
}

// BudgetWallConfig configures sliding-window multi-step budget walls for a session.
// Zero values disable the corresponding wall.
type BudgetWallConfig struct {
	Window               time.Duration
	MaxVolumeBytes       int64
	MaxSensitivity       int
	MaxNovelty           int
	MaxEntriesPerSession int
}

// BudgetCheckResult reports whether a proposed step fits within all active
// sliding-window budget walls and the projected totals if committed.
type BudgetCheckResult struct {
	Allowed      bool
	ViolatedWall string
	VolumeBytes  int64
	Sensitivity  int
	Novelty      int
}

type budgetEvent struct {
	at          time.Time
	volumeBytes int64
	sensitivity int
	noveltyKey  string
}

// SlidingBudgetTracker enforces per-session sliding-window budgets for
// volume_bytes, weighted sensitivity, and target novelty. Spend is committed
// only on allow via Commit so denied calls never consume budget.
type SlidingBudgetTracker struct {
	mu       sync.Mutex
	cfg      BudgetWallConfig
	sessions map[string][]budgetEvent
}

// NewSlidingBudgetTracker constructs a tracker with the given config.
func NewSlidingBudgetTracker(cfg BudgetWallConfig) *SlidingBudgetTracker {
	if cfg.Window <= 0 {
		cfg.Window = 60 * time.Second
	}
	if cfg.MaxEntriesPerSession <= 0 {
		cfg.MaxEntriesPerSession = 1024
	}
	return &SlidingBudgetTracker{
		cfg:      cfg,
		sessions: make(map[string][]budgetEvent),
	}
}

func (t *SlidingBudgetTracker) pruneLocked(sessionID string, now time.Time) []budgetEvent {
	events := t.sessions[sessionID]
	if len(events) == 0 {
		return nil
	}
	cutoff := now.Add(-t.cfg.Window)
	idx := 0
	for idx < len(events) && events[idx].at.Before(cutoff) {
		idx++
	}
	if idx > 0 {
		events = append([]budgetEvent(nil), events[idx:]...)
		if len(events) == 0 {
			delete(t.sessions, sessionID)
		} else {
			t.sessions[sessionID] = events
		}
	}
	return events
}

func (t *SlidingBudgetTracker) summarize(events []budgetEvent, nextNoveltyKey string, nextVolume int64, nextSensitivity int) (int64, int, int) {
	var vol int64 = nextVolume
	sens := nextSensitivity
	seen := make(map[string]struct{}, len(events)+1)
	for _, ev := range events {
		vol += ev.volumeBytes
		sens += ev.sensitivity
		if ev.noveltyKey != "" {
			seen[ev.noveltyKey] = struct{}{}
		}
	}
	if nextNoveltyKey != "" {
		seen[nextNoveltyKey] = struct{}{}
	}
	return vol, sens, len(seen)
}

// Evaluate checks whether adding (volumeBytes, sensitivity, noveltyKey) at now
// would exceed any configured sliding-window wall without mutating state.
func (t *SlidingBudgetTracker) Evaluate(now time.Time, sessionID, noveltyKey string, volumeBytes int64, sensitivity int) BudgetCheckResult {
	if t == nil {
		return BudgetCheckResult{Allowed: true}
	}
	if sessionID == "" {
		sessionID = "_anonymous"
	}
	if volumeBytes < 0 {
		volumeBytes = 0
	}
	if sensitivity < 0 {
		sensitivity = 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	events := t.pruneLocked(sessionID, now)
	vol, sens, nov := t.summarize(events, noveltyKey, volumeBytes, sensitivity)

	res := BudgetCheckResult{
		Allowed:     true,
		VolumeBytes: vol,
		Sensitivity: sens,
		Novelty:     nov,
	}
	if t.cfg.MaxVolumeBytes > 0 && vol > t.cfg.MaxVolumeBytes {
		res.Allowed = false
		res.ViolatedWall = "volume_bytes"
		return res
	}
	if t.cfg.MaxSensitivity > 0 && sens > t.cfg.MaxSensitivity {
		res.Allowed = false
		res.ViolatedWall = "sensitivity"
		return res
	}
	if t.cfg.MaxNovelty > 0 && nov > t.cfg.MaxNovelty {
		res.Allowed = false
		res.ViolatedWall = "novelty"
		return res
	}
	return res
}

// Commit records an allowed call's spend into the session's sliding window.
// Callers must invoke Commit only when the adjudication verdict is Allow.
func (t *SlidingBudgetTracker) Commit(now time.Time, sessionID, noveltyKey string, volumeBytes int64, sensitivity int) {
	if t == nil {
		return
	}
	if sessionID == "" {
		sessionID = "_anonymous"
	}
	if volumeBytes < 0 {
		volumeBytes = 0
	}
	if sensitivity < 0 {
		sensitivity = 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	events := t.pruneLocked(sessionID, now)
	events = append(events, budgetEvent{
		at:          now,
		volumeBytes: volumeBytes,
		sensitivity: sensitivity,
		noveltyKey:  noveltyKey,
	})
	if len(events) > t.cfg.MaxEntriesPerSession {
		events = events[len(events)-t.cfg.MaxEntriesPerSession:]
	}
	t.sessions[sessionID] = events
}
