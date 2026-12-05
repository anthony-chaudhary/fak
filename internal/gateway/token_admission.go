package gateway

import (
	"fmt"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ratelimit"
)

const defaultTokenRateWindow = time.Minute

// TokenRatePolicy configures one provider budget's admission window.
type TokenRatePolicy struct {
	Caps   ratelimit.TokenCaps
	Window time.Duration
}

type TokenRateGate struct {
	mu          sync.Mutex
	policy      TokenRatePolicy
	now         func() time.Time // injectable clock (tests); never nil after New
	windowStart time.Time
	settled     ratelimit.TokenUsage            // provider-confirmed usage this window
	reserved    map[uint64]ratelimit.TokenUsage // in-flight admission estimates
	seq         uint64
	subject     string
}

// NewTokenRateGate builds a gate under the given policy.
func NewTokenRateGate(p TokenRatePolicy) *TokenRateGate {
	if p.Window <= 0 {
		p.Window = defaultTokenRateWindow
	}
	g := &TokenRateGate{policy: p, now: time.Now, reserved: map[uint64]ratelimit.TokenUsage{}}
	g.windowStart = g.now()
	return g
}

type TokenReservation struct {
	gate     *TokenRateGate
	id       uint64
	estimate ratelimit.TokenUsage
	once     sync.Once
	onDone   func()
	linked   *TokenReservation
}

func (r *TokenReservation) Settle(actual ratelimit.TokenUsage) {
	if r == nil || (r.gate == nil && r.onDone == nil) {
		return
	}
	r.once.Do(func() {
		if r.gate != nil {
			r.gate.settle(r.id, actual)
		}
		if r.onDone != nil {
			r.onDone()
		}
		r.linked.Settle(actual)
	})
}

func (r *TokenReservation) Release() {
	if r == nil || (r.gate == nil && r.onDone == nil) {
		return
	}
	r.once.Do(func() {
		if r.gate != nil {
			r.gate.settle(r.id, r.estimate)
		}
		if r.onDone != nil {
			r.onDone()
		}
		r.linked.Release()
	})
}

func (r *TokenReservation) cancel() {
	if r == nil || r.gate == nil {
		return
	}
	r.once.Do(func() { r.gate.settle(r.id, ratelimit.TokenUsage{}) })
}

// Grow requests additional output token capacity for an in-flight reservation during generation (#5268).
func (r *TokenReservation) Grow(additionalOutputTokens int) error {
	if r == nil || additionalOutputTokens <= 0 {
		return nil
	}
	if r.gate == nil {
		if r.linked != nil {
			return r.linked.Grow(additionalOutputTokens)
		}
		return nil
	}
	if err := r.gate.Grow(r.id, additionalOutputTokens); err != nil {
		return err
	}
	r.estimate.OutputTokens += int64(additionalOutputTokens)
	if r.linked != nil {
		if err := r.linked.Grow(additionalOutputTokens); err != nil {
			_ = r.gate.Grow(r.id, -additionalOutputTokens)
			r.estimate.OutputTokens -= int64(additionalOutputTokens)
			return err
		}
	}
	return nil
}

func (g *TokenRateGate) Admit(estimate ratelimit.TokenUsage) (*TokenReservation, error) {
	if g == nil {
		return nil, nil
	}
	estimate = estimate.Normalize()
	g.mu.Lock()
	defer g.mu.Unlock()
	g.rollWindowLocked()
	if d := g.policy.Caps.Decide(g.loadLocked(), estimate); !d.Admit {
		return nil, &AdmissionError{Verdict: VerdictShed, Reason: tokenShedReason(g.subject, d, g.policy.Window)}
	}
	g.seq++
	g.reserved[g.seq] = estimate
	return &TokenReservation{gate: g, id: g.seq, estimate: estimate}, nil
}

// Grow requests additional output token capacity for an active reservation during generation (#5268).
func (g *TokenRateGate) Grow(id uint64, additionalOutputTokens int) error {
	if g == nil || additionalOutputTokens == 0 {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.rollWindowLocked()

	cur, ok := g.reserved[id]
	if !ok {
		return fmt.Errorf("reservation %d not found", id)
	}

	if additionalOutputTokens < 0 {
		sub := int64(-additionalOutputTokens)
		if sub > cur.OutputTokens {
			sub = cur.OutputTokens
		}
		cur.OutputTokens -= sub
		g.reserved[id] = cur
		return nil
	}

	delta := ratelimit.TokenUsage{
		OutputTokens: int64(additionalOutputTokens),
	}
	load := g.loadLocked()
	// The reservation is already in-flight, so decrement concurrency to avoid double-counting.
	if load.Concurrent > 0 {
		load.Concurrent--
	}
	if d := g.policy.Caps.Decide(load, delta); !d.Admit {
		return &AdmissionError{Verdict: VerdictShed, Reason: tokenShedReason(g.subject, d, g.policy.Window)}
	}

	cur.OutputTokens += int64(additionalOutputTokens)
	g.reserved[id] = cur
	return nil
}

type TokenRateSnapshot struct {
	WindowStart time.Time
	InFlight    int                  // live reservations (the concurrency dimension)
	Settled     ratelimit.TokenUsage // provider-confirmed usage this window
	Reserved    ratelimit.TokenUsage // in-flight admission estimates
}

// Snapshot returns the current window's accounting.
func (g *TokenRateGate) Snapshot() TokenRateSnapshot {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.rollWindowLocked()
	var reserved ratelimit.TokenUsage
	for _, r := range g.reserved {
		reserved = reserved.Add(r)
	}
	return TokenRateSnapshot{
		WindowStart: g.windowStart,
		InFlight:    len(g.reserved),
		Settled:     g.settled,
		Reserved:    reserved,
	}
}

func (g *TokenRateGate) settle(id uint64, usage ratelimit.TokenUsage) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.rollWindowLocked()
	delete(g.reserved, id)
	g.settled = g.settled.Add(usage)
}

func (g *TokenRateGate) rollWindowLocked() {
	now := g.now()
	if now.Sub(g.windowStart) >= g.policy.Window {
		g.settled = ratelimit.TokenUsage{}
		g.windowStart = now
	}
}

func (g *TokenRateGate) loadLocked() ratelimit.TokenLoad {
	tokens := g.settled
	for _, r := range g.reserved {
		tokens = tokens.Add(r)
	}
	return ratelimit.TokenLoad{Concurrent: len(g.reserved), Tokens: tokens}
}

func tokenShedReason(subject string, d ratelimit.TokenAdmission, window time.Duration) string {
	if subject == "" {
		subject = "provider"
	}
	return fmt.Sprintf("%s token budget: cap %s used %d + requested %d exceeds limit %d per %s",
		subject, d.Cap, d.Used, d.Requested, d.Limit, window)
}

func (g *TokenRateGate) idle() bool {
	if g == nil {
		return true
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return len(g.reserved) == 0 && g.now().Sub(g.windowStart) >= g.policy.Window
}

func tokenUsageFromAgent(u agent.Usage) ratelimit.TokenUsage {
	cached := int64(u.CachedPromptTokens())
	uncached := int64(u.UncachedPromptTokens())
	return ratelimit.NewTokenUsage(uncached+cached, cached, int64(u.CompletionTokens))
}

func estimateServedTokenUsage(messages []agent.Message, tools []agent.ToolDef, maxTokens int) ratelimit.TokenUsage {
	return estimateServedTokenUsageWithCap(messages, tools, maxTokens, DefaultPreallocCeiling)
}

func estimateServedTokenUsageWithCap(messages []agent.Message, tools []agent.ToolDef, maxTokens int, preallocCeiling int) ratelimit.TokenUsage {
	chars := servedPromptChars(messages, tools)
	input := int64(chars / 4)
	if chars > 0 && input == 0 {
		input = 1
	}
	if preallocCeiling <= 0 {
		preallocCeiling = DefaultPreallocCeiling
	}
	output := int64(maxTokens)
	if output <= 0 {
		output = 1
	} else if output > int64(preallocCeiling) {
		output = int64(preallocCeiling)
	}
	return ratelimit.NewTokenUsage(input, 0, output)
}

func (s *Server) SetTokenRateGate(g *TokenRateGate) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	s.tokenRateGate = g
	s.admissionMu.Unlock()
}
