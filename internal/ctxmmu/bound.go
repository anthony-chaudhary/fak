package ctxmmu

import (
	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

// DefaultResidentContextBound is the default enforced resident-context token
// ceiling (~250k tokens). When resident context reaches or exceeds the
// effective bound, ctxmmu emits a structured closed-vocabulary refusal instead
// of overflowing mid-stream.
const DefaultResidentContextBound = 250000

// ResidentBoundRefusalReason is the closed-vocabulary refusal code emitted when
// resident context reaches or exceeds the enforced bound (dos.toml: OVERSIZE,
// category OPERATOR_GATE).
const ResidentBoundRefusalReason = abi.ReasonOversize

// ResidentBound is a first-class ctxmmu input defining the enforced upper bound
// on resident context tokens. By construction, EffectiveLimit is strictly below
// Envelope.HardContextCap - Envelope.OutputReserve whenever an envelope with a
// positive HardContextCap is bound.
type ResidentBound struct {
	// MaxTokens is the requested resident token ceiling. A non-positive value
	// defaults to DefaultResidentContextBound (250,000).
	MaxTokens int

	// Envelope optionally binds the ceiling to a model's EffectiveContextEnvelope
	// (e.g. from ctxplan.EnvelopeForModel). When Envelope.HardContextCap > 0,
	// EffectiveLimit is clamped strictly below HardContextCap - OutputReserve.
	Envelope ctxplan.EffectiveContextEnvelope
}

// DefaultResidentBound returns the default resident-context bound (~250k tokens)
// with no model envelope attached yet.
func DefaultResidentBound() ResidentBound {
	return ResidentBound{
		MaxTokens: DefaultResidentContextBound,
	}
}

// WithModel binds b to the routine-agent-turn envelope for model from
// ctxplan.EnvelopeForModel so EffectiveLimit is strictly below the model's
// HardContextCap - OutputReserve by construction.
func (b ResidentBound) WithModel(model string) ResidentBound {
	b.Envelope = ctxplan.EnvelopeForModel(model)
	return b
}

// WithEnvelope binds b to an explicit EffectiveContextEnvelope so
// EffectiveLimit is strictly below env.HardContextCap - env.OutputReserve by
// construction.
func (b ResidentBound) WithEnvelope(env ctxplan.EffectiveContextEnvelope) ResidentBound {
	b.Envelope = env
	return b
}

// EnvelopeCeiling returns HardContextCap - OutputReserve (floored at 0) when an
// envelope with HardContextCap > 0 is bound, or 0 if no envelope is bound.
func (b ResidentBound) EnvelopeCeiling() int {
	if b.Envelope.HardContextCap <= 0 {
		return 0
	}
	ceiling := b.Envelope.HardContextCap - b.Envelope.OutputReserve
	if ceiling < 0 {
		return 0
	}
	return ceiling
}

// EffectiveLimit returns the enforced resident-context token bound. When an
// envelope with HardContextCap > 0 is bound, the returned limit is guaranteed
// strictly below HardContextCap - OutputReserve (clamping to 0 if the usable
// window is <= 1 token so admission fails closed).
func (b ResidentBound) EffectiveLimit() int {
	limit := b.MaxTokens
	if limit <= 0 {
		limit = DefaultResidentBound().MaxTokens
	}
	if b.Envelope.HardContextCap > 0 {
		hardMinusReserve := b.Envelope.HardContextCap - b.Envelope.OutputReserve
		if hardMinusReserve <= 1 {
			return 0
		}
		strictCeiling := hardMinusReserve - 1
		if limit > strictCeiling {
			limit = strictCeiling
		}
	}
	return limit
}

// ResidentBoundDecision is the structured admission verdict returned when
// checking resident context against a ResidentBound. On refusal, Reason and
// ReasonToken carry the closed-vocabulary refusal token (OVERSIZE) and History
// preserves the caller's message history intact without mutation or loss.
type ResidentBoundDecision struct {
	Admit           bool
	Reason          abi.ReasonCode
	ReasonToken     string
	ResidentTokens  int
	BoundTokens     int
	EnvelopeCeiling int
	History         []TokenPage
}

// CheckTokens evaluates residentTokens against b.EffectiveLimit().
// Strictly below-bound admits; at-bound or over-bound refuses with the
// closed-vocabulary OVERSIZE token.
func (b ResidentBound) CheckTokens(residentTokens int) ResidentBoundDecision {
	if residentTokens < 0 {
		residentTokens = 0
	}
	limit := b.EffectiveLimit()
	ceiling := b.EnvelopeCeiling()
	if limit <= 0 || residentTokens >= limit {
		return ResidentBoundDecision{
			Admit:           false,
			Reason:          ResidentBoundRefusalReason,
			ReasonToken:     abi.ReasonName(ResidentBoundRefusalReason),
			ResidentTokens:  residentTokens,
			BoundTokens:     limit,
			EnvelopeCeiling: ceiling,
		}
	}
	return ResidentBoundDecision{
		Admit:           true,
		Reason:          abi.ReasonNone,
		ReasonToken:     "",
		ResidentTokens:  residentTokens,
		BoundTokens:     limit,
		EnvelopeCeiling: ceiling,
	}
}

// Enforce evaluates the resident token count of history against b. Below-bound
// admits normally; at-bound or over-bound refuses with the closed-vocabulary
// OVERSIZE token while preserving history intact and unmutated (non-lossy).
func (b ResidentBound) Enforce(history []TokenPage) ResidentBoundDecision {
	dec := b.CheckTokens(countResidentTokens(history))
	dec.History = history
	return dec
}

// EnforceResidentBound checks history against bound on an MMU instance without
// mutating existing admission state or the caller's history. Safe on a nil MMU.
func (m *MMU) EnforceResidentBound(bound ResidentBound, history []TokenPage) ResidentBoundDecision {
	return bound.Enforce(history)
}

func countResidentTokens(pages []TokenPage) int {
	total := 0
	for i := range pages {
		p := &pages[i]
		if !p.Resident {
			continue
		}
		if p.Tokens > 0 {
			total += p.Tokens
		} else if len(p.Content) > 0 {
			total += EstimateTokens(p.Content)
		}
	}
	return total
}
