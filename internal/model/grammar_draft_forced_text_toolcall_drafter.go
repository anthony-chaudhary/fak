package model

import (
	"errors"
	"slices"
)

const defaultGrammarDraftMaxTokens = 8

var (
	// ErrGrammarDraftConfig is returned when the grammar drafter is misconfigured.
	ErrGrammarDraftConfig = errors.New("model: invalid grammar forced-text tool-call drafter config")
)

// GrammarForcedTextSource supplies grammar-constrained deterministic forced-text
// continuations and optional allowed-token sets for tool-call drafting.
type GrammarForcedTextSource interface {
	ForcedPrefix(history []uint32) (tokens []uint32, ok bool)
	AllowedTokens(history []uint32) ([]uint32, error)
}

// GrammarTokenSampler selects one token from a non-empty allowed-token slice.
type GrammarTokenSampler func(allowed []uint32) (uint32, bool)

// GrammarDraftConfig configures forced-text and optional sampled drafting under a grammar.
type GrammarDraftConfig struct {
	Enabled        bool
	Sampled        bool
	MaxDraftTokens int
}

// GrammarSpeculationTiming records speculation counters for grammar-guided drafting.
type GrammarSpeculationTiming struct {
	DraftedTokens  int `json:"drafted_tokens"`
	ForcedTokens   int `json:"forced_tokens"`
	SampledTokens  int `json:"sampled_tokens"`
	AcceptedTokens int `json:"accepted_tokens"`
	Rounds         int `json:"rounds"`
}

// GrammarDraftProposal holds the drafted tokens from one drafting round.
type GrammarDraftProposal struct {
	Tokens       []uint32
	ForcedCount  int
	SampledCount int
}

// GrammarForcedTextToolCallDrafter drafts tool-call tokens under a grammar by
// emitting deterministic forced-text prefixes and optionally sampling when
// multiple grammar continuations are valid.
type GrammarForcedTextToolCallDrafter struct {
	cfg     GrammarDraftConfig
	source  GrammarForcedTextSource
	sampler GrammarTokenSampler
	timings GrammarSpeculationTiming
}

// NewGrammarForcedTextToolCallDrafter constructs a grammar-guided tool-call drafter.
func NewGrammarForcedTextToolCallDrafter(
	cfg GrammarDraftConfig,
	source GrammarForcedTextSource,
	sampler GrammarTokenSampler,
) (*GrammarForcedTextToolCallDrafter, error) {
	if source == nil {
		return nil, ErrGrammarDraftConfig
	}
	if cfg.MaxDraftTokens <= 0 {
		cfg.MaxDraftTokens = defaultGrammarDraftMaxTokens
	}
	return &GrammarForcedTextToolCallDrafter{
		cfg:     cfg,
		source:  source,
		sampler: sampler,
	}, nil
}

// Draft proposes up to MaxDraftTokens continuations for history under the grammar.
func (d *GrammarForcedTextToolCallDrafter) Draft(history []uint32) (GrammarDraftProposal, error) {
	if !d.cfg.Enabled {
		return GrammarDraftProposal{}, nil
	}

	cur := slices.Clone(history)
	var proposal GrammarDraftProposal

	for len(proposal.Tokens) < d.cfg.MaxDraftTokens {
		remaining := d.cfg.MaxDraftTokens - len(proposal.Tokens)
		if forced, ok := d.source.ForcedPrefix(cur); ok && len(forced) > 0 {
			if len(forced) > remaining {
				forced = forced[:remaining]
			}
			proposal.Tokens = append(proposal.Tokens, forced...)
			proposal.ForcedCount += len(forced)
			cur = append(cur, forced...)
			continue
		}

		if !d.cfg.Sampled || d.sampler == nil {
			break
		}

		allowed, err := d.source.AllowedTokens(cur)
		if err != nil {
			return GrammarDraftProposal{}, err
		}
		if len(allowed) == 0 {
			break
		}
		if len(allowed) == 1 {
			tok := allowed[0]
			proposal.Tokens = append(proposal.Tokens, tok)
			proposal.ForcedCount++
			cur = append(cur, tok)
			continue
		}

		tok, ok := d.sampler(allowed)
		if !ok || !slices.Contains(allowed, tok) {
			break
		}
		proposal.Tokens = append(proposal.Tokens, tok)
		proposal.SampledCount++
		cur = append(cur, tok)
	}

	if len(proposal.Tokens) > 0 {
		d.timings.Rounds++
		d.timings.DraftedTokens += len(proposal.Tokens)
		d.timings.ForcedTokens += proposal.ForcedCount
		d.timings.SampledTokens += proposal.SampledCount
	}
	return proposal, nil
}

// RecordAccepted records the number of drafted tokens accepted by target verification.
func (d *GrammarForcedTextToolCallDrafter) RecordAccepted(accepted int) {
	if accepted > 0 {
		d.timings.AcceptedTokens += accepted
	}
}

// Timings returns a snapshot of the accumulated grammar speculation timings.
func (d *GrammarForcedTextToolCallDrafter) Timings() GrammarSpeculationTiming {
	return d.timings
}
