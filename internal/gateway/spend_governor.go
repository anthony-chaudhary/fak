package gateway

import (
	"fmt"
	"sync"
)

const SpendReasonExceeded = "BUDGET_SPEND_EXCEEDED"

// SpendAction is the closed set of actions a breached budget takes.
type SpendAction string

const (
	// SpendActionPause drains the session and leaves it resumable by an operator.
	SpendActionPause SpendAction = "pause"
	// SpendActionKill is terminal — the session is stopped for good.
	SpendActionKill SpendAction = "kill"
)

// SpendScope is the closed budget-scope ladder, widest (tenant) to narrowest (session).
type SpendScope string

const (
	SpendScopeTenant  SpendScope = "tenant"
	SpendScopeTeam    SpendScope = "team"
	SpendScopeAgent   SpendScope = "agent"
	SpendScopeSession SpendScope = "session"
)

var (
	spendScopesNarrowToWide = []SpendScope{SpendScopeSession, SpendScopeAgent, SpendScopeTeam, SpendScopeTenant}
	spendScopesWideToNarrow = []SpendScope{SpendScopeTenant, SpendScopeTeam, SpendScopeAgent, SpendScopeSession}
)

type ScopeKey struct {
	Tenant  string
	Team    string
	Agent   string
	Session string
}

// idFor returns the identifier this key carries for a given scope ("" ⇒ absent).
func (k ScopeKey) idFor(scope SpendScope) string {
	switch scope {
	case SpendScopeTenant:
		return k.Tenant
	case SpendScopeTeam:
		return k.Team
	case SpendScopeAgent:
		return k.Agent
	case SpendScopeSession:
		return k.Session
	}
	return ""
}

type SpendCost struct {
	InputTokens      int64
	OutputTokens     int64
	CacheReadTokens  int64
	CacheWriteTokens int64
	USDMicros        int64
}

func (c SpendCost) Tokens() int64 {
	var t int64
	for _, v := range [...]int64{c.InputTokens, c.OutputTokens, c.CacheReadTokens, c.CacheWriteTokens} {
		if v > 0 {
			t += v
		}
	}
	return t
}

func (c SpendCost) add(o SpendCost) SpendCost {
	return SpendCost{
		InputTokens:      nonNeg(c.InputTokens) + nonNeg(o.InputTokens),
		OutputTokens:     nonNeg(c.OutputTokens) + nonNeg(o.OutputTokens),
		CacheReadTokens:  nonNeg(c.CacheReadTokens) + nonNeg(o.CacheReadTokens),
		CacheWriteTokens: nonNeg(c.CacheWriteTokens) + nonNeg(o.CacheWriteTokens),
		USDMicros:        nonNeg(c.USDMicros) + nonNeg(o.USDMicros),
	}
}

// empty reports whether the increment would change no accumulator (nothing to charge).
func (c SpendCost) empty() bool { return c.Tokens() == 0 && nonNeg(c.USDMicros) == 0 }

func nonNeg(v int64) int64 {
	if v < 0 {
		return 0
	}
	return v
}

type SpendBudget struct {
	// TokenCap is the cumulative token ceiling (all token axes summed). 0 = unlimited.
	TokenCap int64
	// USDMicros is the cumulative dollar ceiling in micro-USD. 0 = unlimited.
	USDMicros int64
	Action    SpendAction
}

// exceeded reports whether accumulated spend has met or crossed this budget on any axis.
func (b SpendBudget) exceeded(spent SpendCost) bool {
	if b.TokenCap > 0 && spent.Tokens() >= b.TokenCap {
		return true
	}
	if b.USDMicros > 0 && nonNeg(spent.USDMicros) >= b.USDMicros {
		return true
	}
	return false
}

func (b SpendBudget) action() SpendAction {
	if b.Action == "" {
		return SpendActionPause
	}
	return b.Action
}

type SpendBreach struct {
	Scope       SpendScope  `json:"scope"`
	ID          string      `json:"id"`
	Action      SpendAction `json:"action"`
	Reason      string      `json:"reason"`
	SpentTokens int64       `json:"spent_tokens"`
	TokenCap    int64       `json:"token_cap,omitempty"`
	SpentUSD    int64       `json:"spent_usd_micros,omitempty"`
	USDCap      int64       `json:"usd_micros_cap,omitempty"`
}

// String renders the breach arithmetic for a refusal message / log line.
func (b SpendBreach) String() string {
	if b.USDCap > 0 && b.TokenCap <= 0 {
		return fmt.Sprintf("%s spend budget: %s %q used $%d/1e6-USD reached cap $%d/1e6-USD (%s)",
			b.Scope, b.Scope, b.ID, b.SpentUSD, b.USDCap, b.Action)
	}
	return fmt.Sprintf("%s spend budget: %s %q used %d tokens reached cap %d (%s)",
		b.Scope, b.Scope, b.ID, b.SpentTokens, b.TokenCap, b.Action)
}

type spendInstance struct {
	scope SpendScope
	id    string
}

type spendBreachCount struct {
	scope  SpendScope
	action SpendAction
}

// scopeBudgets holds one scope's default budget plus per-id overrides.
type scopeBudgets struct {
	def  *SpendBudget
	byID map[string]SpendBudget
}

type SpendGovernor struct {
	mu       sync.Mutex
	budgets  map[SpendScope]*scopeBudgets
	spent    map[spendInstance]SpendCost
	breaches map[spendBreachCount]uint64
	onBreach func(SpendBreach)
}

// NewSpendGovernor builds an empty governor (no budgets, nothing spent).
func NewSpendGovernor() *SpendGovernor {
	return &SpendGovernor{
		budgets:  map[SpendScope]*scopeBudgets{},
		spent:    map[spendInstance]SpendCost{},
		breaches: map[spendBreachCount]uint64{},
	}
}

func (g *SpendGovernor) SetDefaultBudget(scope SpendScope, b SpendBudget) {
	if g == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	sb := g.budgets[scope]
	if sb == nil {
		sb = &scopeBudgets{byID: map[string]SpendBudget{}}
		g.budgets[scope] = sb
	}
	bb := b
	sb.def = &bb
}

func (g *SpendGovernor) SetBudget(scope SpendScope, id string, b SpendBudget) {
	if g == nil || id == "" {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	sb := g.budgets[scope]
	if sb == nil {
		sb = &scopeBudgets{byID: map[string]SpendBudget{}}
		g.budgets[scope] = sb
	}
	sb.byID[id] = b
}

func (g *SpendGovernor) OnBreach(fn func(SpendBreach)) {
	if g == nil {
		return
	}
	g.mu.Lock()
	g.onBreach = fn
	g.mu.Unlock()
}

func (g *SpendGovernor) budgetForLocked(scope SpendScope, id string) (SpendBudget, bool) {
	sb := g.budgets[scope]
	if sb == nil {
		return SpendBudget{}, false
	}
	if b, ok := sb.byID[id]; ok {
		return b, true
	}
	if sb.def != nil {
		return *sb.def, true
	}
	return SpendBudget{}, false
}

func (g *SpendGovernor) Charge(key ScopeKey, cost SpendCost) {
	if g == nil || cost.empty() {
		return
	}
	var fired []SpendBreach
	g.mu.Lock()
	for _, scope := range spendScopesWideToNarrow {
		id := key.idFor(scope)
		if id == "" {
			continue
		}
		inst := spendInstance{scope: scope, id: id}
		prev := g.spent[inst]
		next := prev.add(cost)
		g.spent[inst] = next
		b, ok := g.budgetForLocked(scope, id)
		if !ok {
			continue
		}
		// A breach event is a fresh crossing: under before, at/over now.
		if !b.exceeded(prev) && b.exceeded(next) {
			br := spendBreachFor(scope, id, b, next)
			g.breaches[spendBreachCount{scope: scope, action: br.Action}]++
			fired = append(fired, br)
		}
	}
	obs := g.onBreach
	g.mu.Unlock()
	if obs != nil {
		for _, br := range fired {
			obs(br)
		}
	}
}

func (g *SpendGovernor) Evaluate(key ScopeKey) *SpendBreach {
	if g == nil {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, scope := range spendScopesNarrowToWide {
		id := key.idFor(scope)
		if id == "" {
			continue
		}
		b, ok := g.budgetForLocked(scope, id)
		if !ok {
			continue
		}
		spent := g.spent[spendInstance{scope: scope, id: id}]
		if b.exceeded(spent) {
			br := spendBreachFor(scope, id, b, spent)
			return &br
		}
	}
	return nil
}

func spendBreachFor(scope SpendScope, id string, b SpendBudget, spent SpendCost) SpendBreach {
	return SpendBreach{
		Scope:       scope,
		ID:          id,
		Action:      b.action(),
		Reason:      SpendReasonExceeded,
		SpentTokens: spent.Tokens(),
		TokenCap:    b.TokenCap,
		SpentUSD:    nonNeg(spent.USDMicros),
		USDCap:      b.USDMicros,
	}
}

type SpendBreachCount struct {
	Scope  SpendScope
	Action SpendAction
	Count  uint64
}

// Snapshot returns the cumulative breach counts, stable-sorted for a deterministic render.
func (g *SpendGovernor) Snapshot() []SpendBreachCount {
	if g == nil {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	out := make([]SpendBreachCount, 0, len(g.breaches))
	for _, scope := range spendScopesWideToNarrow {
		for _, action := range []SpendAction{SpendActionPause, SpendActionKill} {
			if n := g.breaches[spendBreachCount{scope: scope, action: action}]; n > 0 {
				out = append(out, SpendBreachCount{Scope: scope, Action: action, Count: n})
			}
		}
	}
	return out
}
