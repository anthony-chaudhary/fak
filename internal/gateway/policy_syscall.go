package gateway

import (
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/journal"
	"github.com/anthony-chaudhary/fak/internal/maputil"
)

type PolicyOpKind string

const (
	PolicyAddRules    PolicyOpKind = "add_rules"
	PolicyRemoveRules PolicyOpKind = "remove_rules"
	PolicySetRegime   PolicyOpKind = "set_regime"
)

type PolicyScope string

const (
	ScopeSession PolicyScope = "session"
	ScopeDurable PolicyScope = "durable"
)

type PolicyRule struct {
	Tool  string `json:"tool"`
	Allow bool   `json:"allow"`
}

// PolicyOp is one typed, adjudicated policy mutation — the body of a policy syscall.
type PolicyOp struct {
	Kind    PolicyOpKind `json:"kind"`
	Scope   PolicyScope  `json:"scope,omitempty"`   // "" ⇒ session
	Rules   []PolicyRule `json:"rules,omitempty"`   // add_rules / remove_rules
	Regime  string       `json:"regime,omitempty"`  // set_regime
	Witness string       `json:"witness,omitempty"` // operator token / human-principal event id
}

// scope resolves the op's scope, defaulting to session (the safe, self-expiring one).
func (op PolicyOp) scope() PolicyScope {
	if op.Scope == ScopeDurable {
		return ScopeDurable
	}
	return ScopeSession
}

func (op PolicyOp) widens() bool {
	switch op.Kind {
	case PolicyAddRules:
		for _, r := range op.Rules {
			if r.Allow {
				return true // adding a grant widens
			}
		}
		return false // adding only denies tightens
	case PolicyRemoveRules:
		for _, r := range op.Rules {
			if !r.Allow {
				return true // removing a deny widens
			}
		}
		return false // removing only allows tightens
	case PolicySetRegime:
		return true // a pivot may widen — fail closed
	default:
		return true // unknown kind: fail closed
	}
}

type PolicyRegime struct {
	mu      sync.Mutex
	regime  string
	durable map[string]bool            // tool -> allowed (durable floor)
	session map[string]map[string]bool // traceID -> tool -> allowed (session overlay)
	epoch   uint64
	admits  []policyAdmission
	jnl     *journal.Journal
}

type policyAdmission struct {
	traceID string
	tool    string
	epoch   uint64
	evicted bool
}

func NewPolicyRegime(regime string, jnl *journal.Journal) *PolicyRegime {
	if strings.TrimSpace(regime) == "" {
		regime = "default"
	}
	return &PolicyRegime{
		regime:  regime,
		durable: map[string]bool{},
		session: map[string]map[string]bool{},
		jnl:     jnl,
	}
}

func (pr *PolicyRegime) Apply(traceID string, op PolicyOp) (abi.Verdict, error) {
	pr.mu.Lock()
	defer pr.mu.Unlock()

	switch op.Kind {
	case PolicyAddRules, PolicyRemoveRules, PolicySetRegime:
	default:
		return abi.Verdict{Kind: abi.VerdictDeny, Reason: abi.ReasonMalformed, By: "policy-regime"},
			fmt.Errorf("policy: unknown op kind %q (want add_rules|remove_rules|set_regime)", op.Kind)
	}

	scope := op.scope()
	if scope == ScopeDurable && op.widens() && strings.TrimSpace(op.Witness) == "" {
		v := abi.Verdict{
			Kind:    abi.VerdictRequireWitness,
			Reason:  abi.ReasonUnwitnessed,
			By:      "policy-regime",
			Payload: abi.WitnessPayload{Claim: "durable policy widening requires a witness (operator token or human-principal event)"},
		}
		pr.journal(string(op.Kind), "", "DENY", abi.ReasonName(abi.ReasonUnwitnessed), pr.epoch)
		return v, fmt.Errorf("policy: durable widening op %q refused: %s", op.Kind, abi.ReasonName(abi.ReasonUnwitnessed))
	}

	// Admitted: mint the epoch that will be cited by everything this op newly allows.
	pr.epoch++
	verdictLabel := "ALLOW"
	if scope == ScopeDurable && op.widens() {
		verdictLabel = "WITNESS" // a witness-corroborated durable promotion
	}

	switch op.Kind {
	case PolicyAddRules:
		dst := pr.dst(traceID, scope)
		for _, r := range op.Rules {
			dst[r.Tool] = r.Allow
		}
	case PolicyRemoveRules:
		dst := pr.dst(traceID, scope)
		for _, r := range op.Rules {
			delete(dst, r.Tool)
		}
	case PolicySetRegime:
		if scope == ScopeDurable {
			pr.regime = op.Regime
		}
	}

	journalTrace := traceID
	if scope == ScopeDurable {
		journalTrace = "" // a durable op is not bound to a session
	}
	pr.journal(string(op.Kind), journalTrace, verdictLabel, "", pr.epoch)
	return abi.Verdict{Kind: abi.VerdictAllow, By: "policy-regime"}, nil
}

// dst returns the rule map an op at scope should mutate for traceID.
func (pr *PolicyRegime) dst(traceID string, scope PolicyScope) map[string]bool {
	if scope == ScopeDurable {
		return pr.durable
	}
	m := pr.session[traceID]
	if m == nil {
		m = map[string]bool{}
		pr.session[traceID] = m
	}
	return m
}

func (pr *PolicyRegime) IsAllowed(traceID, tool string) bool {
	pr.mu.Lock()
	defer pr.mu.Unlock()
	if m := pr.session[traceID]; m != nil {
		if allow, ok := m[tool]; ok {
			return allow
		}
	}
	if allow, ok := pr.durable[tool]; ok {
		return allow
	}
	return false
}

func (pr *PolicyRegime) EndSession(traceID string) {
	pr.mu.Lock()
	defer pr.mu.Unlock()
	delete(pr.session, traceID)
}

func (pr *PolicyRegime) RecordAdmission(traceID, tool string) uint64 {
	pr.mu.Lock()
	defer pr.mu.Unlock()
	pr.admits = append(pr.admits, policyAdmission{traceID: traceID, tool: tool, epoch: pr.epoch})
	return pr.epoch
}

func (pr *PolicyRegime) Revoke(epoch uint64) int {
	pr.mu.Lock()
	defer pr.mu.Unlock()
	n := 0
	for i := range pr.admits {
		if !pr.admits[i].evicted && pr.admits[i].epoch >= epoch {
			pr.admits[i].evicted = true
			n++
		}
	}
	return n
}

func (pr *PolicyRegime) LiveAdmissions() []string {
	pr.mu.Lock()
	defer pr.mu.Unlock()
	var out []string
	for _, a := range pr.admits {
		if !a.evicted {
			out = append(out, a.tool)
		}
	}
	sort.Strings(out)
	return out
}

func (pr *PolicyRegime) Epoch() uint64 {
	pr.mu.Lock()
	defer pr.mu.Unlock()
	return pr.epoch
}

func (pr *PolicyRegime) Dump() string {
	pr.mu.Lock()
	defer pr.mu.Unlock()
	var b strings.Builder
	fmt.Fprintf(&b, "regime: %s\n", pr.regime)
	fmt.Fprintf(&b, "durable:\n")
	for _, tool := range policySortedKeys(pr.durable) {
		fmt.Fprintf(&b, "  %s -> %s\n", tool, allowWord(pr.durable[tool]))
	}
	for _, trace := range policySortedTraces(pr.session) {
		fmt.Fprintf(&b, "session[%s]:\n", trace)
		for _, tool := range policySortedKeys(pr.session[trace]) {
			fmt.Fprintf(&b, "  %s -> %s\n", tool, allowWord(pr.session[trace][tool]))
		}
	}
	return b.String()
}

func (pr *PolicyRegime) journal(verb, traceID, verdict, reason string, epoch uint64) {
	if pr.jnl == nil {
		return
	}
	pr.jnl.AppendPolicyOp(verb, traceID, verdict, reason, epoch)
}

func allowWord(allow bool) string {
	if allow {
		return "allow"
	}
	return "deny"
}

func policySortedKeys(m map[string]bool) []string {
	out := maputil.SortedKeys(m)
	return out
}

func policySortedTraces(m map[string]map[string]bool) []string {
	out := maputil.SortedKeys(m)
	return out
}
