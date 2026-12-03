// Per-depth budget/tier ladder for the subagent depth cap (issue #13513, extends
// #2603 / epic #2000). The cap answers "may this depth exist?"; the ladder
// answers "as depth grows, what may a child spend and which model tier may it
// use?". It is a monotone non-widening contract: a deeper level may never carry
// a larger turn budget, context share, parallelism, or higher model tier than
// its parent, unless the manifest grants a witnessed escalation at that depth.
//
// Resolution is fail-closed like the cap: an absent ladder resolves to
// DefaultDepthLadder, never to unbounded inheritance, and the ladder can never
// admit a depth the hard cap forbids (LevelFor checks AdmitDepth first).
package policy

import (
	"errors"
	"fmt"
	"strings"
)

// Model tiers, lowest to highest.
const (
	TierSmall    = "small"
	TierMedium   = "medium"
	TierFrontier = "frontier"
)

// Widening axes named in DepthWideningError.Axis.
const (
	AxisTier        = "tier"
	AxisTurns       = "max_turns"
	AxisContext     = "context_share_pct"
	AxisParallelism = "parallelism"
)

// ErrDepthWidening is the typed refusal for a child whose declared budget or
// tier widens its parent's (or exceeds its own ladder level).
var ErrDepthWidening = errors.New("policy: subagent depth ladder widening refused")

func tierRank(t string) int {
	switch t {
	case TierSmall:
		return 1
	case TierMedium:
		return 2
	case TierFrontier:
		return 3
	}
	return 0
}

// DepthLevel is one rung of the ladder: what a subagent at one depth may use.
type DepthLevel struct {
	Tier            string `json:"tier"`
	MaxTurns        int    `json:"max_turns"`
	ContextSharePct int    `json:"context_share_pct"` // 1..100, share of the parent context
	Parallelism     int    `json:"parallelism"`
}

// DepthEscalation is an explicit, witnessed grant allowing the level at Depth
// to widen relative to the level above it. Reason is mandatory (the witness).
type DepthEscalation struct {
	Depth  int    `json:"depth"`
	Reason string `json:"reason"`
}

// DefaultDepthLadder is the documented fallback: depth 1 is the widest rung,
// depth 2 narrower, depth 3 and deeper the narrowest (the last rung extends).
var DefaultDepthLadder = []DepthLevel{
	{Tier: TierFrontier, MaxTurns: 40, ContextSharePct: 50, Parallelism: 4},
	{Tier: TierMedium, MaxTurns: 30, ContextSharePct: 25, Parallelism: 2},
	{Tier: TierSmall, MaxTurns: 20, ContextSharePct: 10, Parallelism: 1},
}

// DepthWideningError is the structured refusal reason.
type DepthWideningError struct {
	Depth    int
	Axis     string
	Declared string
	Limit    string
	Against  string // "parent" or "ladder"
}

func (e *DepthWideningError) Error() string {
	return fmt.Sprintf("%s: depth %d %s=%s exceeds %s limit %s", ErrDepthWidening, e.Depth, e.Axis, e.Declared, e.Against, e.Limit)
}

func (e *DepthWideningError) Unwrap() error { return ErrDepthWidening }

// widens returns the first axis on which child exceeds parent, or "".
func widens(child, parent DepthLevel) (axis, declared, limit string) {
	switch {
	case tierRank(child.Tier) > tierRank(parent.Tier):
		return AxisTier, child.Tier, parent.Tier
	case child.MaxTurns > parent.MaxTurns:
		return AxisTurns, fmt.Sprint(child.MaxTurns), fmt.Sprint(parent.MaxTurns)
	case child.ContextSharePct > parent.ContextSharePct:
		return AxisContext, fmt.Sprint(child.ContextSharePct), fmt.Sprint(parent.ContextSharePct)
	case child.Parallelism > parent.Parallelism:
		return AxisParallelism, fmt.Sprint(child.Parallelism), fmt.Sprint(parent.Parallelism)
	}
	return "", "", ""
}

func (r *SubagentDepthRule) escalated(depth int) bool {
	if r == nil {
		return false
	}
	for _, e := range r.Escalations {
		if e.Depth == depth {
			return true
		}
	}
	return false
}

// compileDepthLadder validates the declared ladder at load: known tiers,
// positive budgets, context share in 1..100, a monotone non-widening shape
// (except at granted escalations), and no escalation without a reason or
// outside 2..len(ladder).
func compileDepthLadder(r *SubagentDepthRule) error {
	for _, e := range r.Escalations {
		if strings.TrimSpace(e.Reason) == "" {
			return fmt.Errorf("subagent_depth: escalation at depth %d needs a non-empty reason (witness)", e.Depth)
		}
		if e.Depth < 2 || e.Depth > len(r.Ladder) {
			return fmt.Errorf("subagent_depth: escalation depth %d outside ladder levels 2..%d", e.Depth, len(r.Ladder))
		}
	}
	for i, l := range r.Ladder {
		d := i + 1
		if tierRank(l.Tier) == 0 {
			return fmt.Errorf("subagent_depth: ladder depth %d has unknown tier %q", d, l.Tier)
		}
		if l.MaxTurns < 1 || l.Parallelism < 1 || l.ContextSharePct < 1 || l.ContextSharePct > 100 {
			return fmt.Errorf("subagent_depth: ladder depth %d needs max_turns>=1, parallelism>=1, context_share_pct in 1..100", d)
		}
		if i > 0 && !r.escalated(d) {
			if axis, got, lim := widens(l, r.Ladder[i-1]); axis != "" {
				return fmt.Errorf("subagent_depth: ladder depth %d widens depth %d on %s (%s > %s) without a granted escalation", d, d-1, axis, got, lim)
			}
		}
	}
	return nil
}

// LadderLevel returns the resolved rung for depth: the declared ladder (or the
// default when absent), extending the last rung to deeper depths. It checks the
// hard cap first, so the ladder never admits a depth the cap forbids.
func (r *SubagentDepthRule) LadderLevel(depth int) (DepthLevel, error) {
	if err := r.AdmitDepth(depth); err != nil {
		return DepthLevel{}, err
	}
	ladder := DefaultDepthLadder
	if r != nil && len(r.Ladder) > 0 {
		ladder = r.Ladder
	}
	if depth > len(ladder) {
		return ladder[len(ladder)-1], nil
	}
	return ladder[depth-1], nil
}

// AdmitChildBudget refuses, before any model call, a child at childDepth whose
// declared budget/tier widens its parent's resolved level or exceeds its own
// ladder level. A granted escalation at childDepth waives the parent
// comparison only; the own-level ceiling always holds.
func (r *SubagentDepthRule) AdmitChildBudget(childDepth int, declared DepthLevel) error {
	own, err := r.LadderLevel(childDepth)
	if err != nil {
		return err
	}
	if axis, got, lim := widens(declared, own); axis != "" {
		return &DepthWideningError{Depth: childDepth, Axis: axis, Declared: got, Limit: lim, Against: "ladder"}
	}
	if childDepth > 1 && !r.escalated(childDepth) {
		parent, err := r.LadderLevel(childDepth - 1)
		if err != nil {
			return err
		}
		if axis, got, lim := widens(declared, parent); axis != "" {
			return &DepthWideningError{Depth: childDepth, Axis: axis, Declared: got, Limit: lim, Against: "parent"}
		}
	}
	return nil
}

// DescribeLadder renders the resolved level for depth for operators.
func (r *SubagentDepthRule) DescribeLadder(depth int) string {
	l, err := r.LadderLevel(depth)
	if err != nil {
		return fmt.Sprintf("depth %d: refused (%v)", depth, err)
	}
	return fmt.Sprintf("depth %d: tier=%s max_turns=%d context_share_pct=%d parallelism=%d", depth, l.Tier, l.MaxTurns, l.ContextSharePct, l.Parallelism)
}
