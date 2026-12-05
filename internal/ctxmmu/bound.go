package ctxmmu

import (
	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

const DefaultResidentContextBound = 250000

const ResidentBoundRefusalReason = abi.ReasonOversize

type ResidentBound struct {
	MaxTokens int

	Envelope ctxplan.EffectiveContextEnvelope
}

func DefaultResidentBound() ResidentBound {
	return ResidentBound{
		MaxTokens: DefaultResidentContextBound,
	}
}

func (b ResidentBound) WithModel(model string) ResidentBound {
	b.Envelope = ctxplan.EnvelopeForModel(model)
	return b
}

func (b ResidentBound) WithEnvelope(env ctxplan.EffectiveContextEnvelope) ResidentBound {
	b.Envelope = env
	return b
}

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

type ResidentBoundDecision struct {
	Admit           bool
	Reason          abi.ReasonCode
	ReasonToken     string
	ResidentTokens  int
	BoundTokens     int
	EnvelopeCeiling int
	History         []TokenPage
}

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

func (b ResidentBound) Enforce(history []TokenPage) ResidentBoundDecision {
	dec := b.CheckTokens(countResidentTokens(history))
	dec.History = history
	return dec
}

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
