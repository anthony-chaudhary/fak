package mtpeval

import (
	"errors"
	"fmt"
)

// EquivalenceTier distinguishes exact greedy-equivalent verification from
// priced tolerance verification (where wide-M parallel verification can flip
// near-tie argmax tokens).
type EquivalenceTier string

const (
	// TierExactLossless requires bit/token-exact equivalence against the
	// reference golden.
	TierExactLossless EquivalenceTier = "exact_lossless"
	// TierSimilarNotLossless permits bounded, priced divergence per verify
	// width and must never be labelled lossless.
	TierSimilarNotLossless EquivalenceTier = "similar_not_lossless"

	// LosslessLabel is emitted only for passing TierExactLossless evaluations.
	LosslessLabel = "lossless"
	// SimilarNotLosslessLabel is always emitted for TierSimilarNotLossless
	// evaluations, even when all tolerance bounds pass.
	SimilarNotLosslessLabel = "similar, not lossless"
)

var (
	// ErrMissingWidthGolden indicates no golden was registered for the
	// evaluated verify width M.
	ErrMissingWidthGolden = errors.New("mtpeval: missing golden for verify width")
	// ErrTokenLengthMismatch indicates observed tokens and golden length differ.
	ErrTokenLengthMismatch = errors.New("mtpeval: token length mismatch")
)

// WidthGolden holds the expected reference tokens and optional logit-diff
// bounds for a specific verification width M.
type WidthGolden struct {
	Width           int     `json:"width"`
	Tokens          []int   `json:"tokens"`
	MaxAbsLogitDiff float64 `json:"max_abs_logit_diff,omitempty"`
	MaxMismatchRate float64 `json:"max_mismatch_rate,omitempty"`
}

// EvalConfig configures an MTP equivalence evaluation.
type EvalConfig struct {
	Tier            EquivalenceTier     `json:"tier"`
	PerWidthGoldens map[int]WidthGolden `json:"per_width_goldens"`
}

// EvalResult records the outcome of evaluating a candidate output against
// a per-width golden under the configured equivalence tier.
type EvalResult struct {
	Tier            EquivalenceTier `json:"tier"`
	Label           string          `json:"label"`
	Lossless        bool            `json:"lossless"`
	Width           int             `json:"width"`
	MatchedTokens   int             `json:"matched_tokens"`
	TotalTokens     int             `json:"total_tokens"`
	MismatchRate    float64         `json:"mismatch_rate"`
	MaxObservedDiff float64         `json:"max_observed_diff"`
	Passed          bool            `json:"passed"`
	Reason          string          `json:"reason,omitempty"`
}

// Evaluate checks observed tokens (and optional max logit diff) at verify
// width M against the configured per-width golden. TierExactLossless requires
// zero mismatches; TierSimilarNotLossless enforces the golden's priced
// tolerance bounds and always labels the result "similar, not lossless" with
// Lossless=false.
func Evaluate(cfg EvalConfig, width int, observedTokens []int, maxObservedLogitDiff float64) (EvalResult, error) {
	golden, ok := cfg.PerWidthGoldens[width]
	if !ok {
		return EvalResult{}, fmt.Errorf("%w: width=%d", ErrMissingWidthGolden, width)
	}
	if len(observedTokens) != len(golden.Tokens) {
		return EvalResult{}, fmt.Errorf("%w: got %d, want %d", ErrTokenLengthMismatch, len(observedTokens), len(golden.Tokens))
	}

	matched := 0
	for i := range observedTokens {
		if observedTokens[i] == golden.Tokens[i] {
			matched++
		}
	}
	total := len(golden.Tokens)
	mismatchRate := 0.0
	if total > 0 {
		mismatchRate = float64(total-matched) / float64(total)
	}

	if cfg.Tier == TierExactLossless {
		passed := matched == total
		reason := ""
		label := LosslessLabel
		if !passed {
			reason = fmt.Sprintf("exact gate failed: %d/%d tokens matched", matched, total)
			label = "divergent"
		}
		return EvalResult{
			Tier:            TierExactLossless,
			Label:           label,
			Lossless:        passed,
			Width:           width,
			MatchedTokens:   matched,
			TotalTokens:     total,
			MismatchRate:    mismatchRate,
			MaxObservedDiff: maxObservedLogitDiff,
			Passed:          passed,
			Reason:          reason,
		}, nil
	}

	// Priced tolerance tier: never labelled lossless.
	passed := mismatchRate <= golden.MaxMismatchRate &&
		(golden.MaxAbsLogitDiff <= 0 || maxObservedLogitDiff <= golden.MaxAbsLogitDiff)
	reason := ""
	if !passed {
		reason = fmt.Sprintf("tolerance exceeded: mismatch_rate=%.4f (max %.4f), logit_diff=%.4g (max %.4g)",
			mismatchRate, golden.MaxMismatchRate, maxObservedLogitDiff, golden.MaxAbsLogitDiff)
	}
	return EvalResult{
		Tier:            TierSimilarNotLossless,
		Label:           SimilarNotLosslessLabel,
		Lossless:        false,
		Width:           width,
		MatchedTokens:   matched,
		TotalTokens:     total,
		MismatchRate:    mismatchRate,
		MaxObservedDiff: maxObservedLogitDiff,
		Passed:          passed,
		Reason:          reason,
	}, nil
}

// CanClaimLossless reports whether res is an exact-tier pass that may be
// cited as lossless.
func CanClaimLossless(res EvalResult) bool {
	return res.Tier == TierExactLossless && res.Lossless && res.Passed
}
