package mtpbench

import (
	"errors"
	"fmt"
	"time"
)

var (
	// ErrInvalidPhaseInput is returned when phase durations or token counts are invalid.
	ErrInvalidPhaseInput = errors.New("mtpbench: invalid phase ledger input")
	// ErrWindowRegression is returned when candidate steady-state window throughput regresses.
	ErrWindowRegression = errors.New("mtpbench: steady-state window throughput regressed")
)

// PhaseMetrics captures timing and throughput for a single execution phase.
type PhaseMetrics struct {
	Tokens       int     `json:"tokens"`
	DurationNs   int64   `json:"duration_ns"`
	DurationMs   float64 `json:"duration_ms"`
	TokensPerSec float64 `json:"tokens_per_sec"`
	MsPerToken   float64 `json:"ms_per_token"`
}

// CompositeMetrics captures the folded end-to-end metric (seed prefill + window)
// and explicitly marks Folded=true so it cannot masquerade as steady-state window speed.
type CompositeMetrics struct {
	Tokens       int     `json:"tokens"`
	DurationNs   int64   `json:"duration_ns"`
	DurationMs   float64 `json:"duration_ms"`
	TokensPerSec float64 `json:"tokens_per_sec"`
	MsPerToken   float64 `json:"ms_per_token"`
	Folded       bool    `json:"folded"`
}

// PhaseLedger separates seed prefill from the steady-state decode window,
// speculative round/acceptance counters, and the explicitly tagged composite.
type PhaseLedger struct {
	SeedPrefill    PhaseMetrics     `json:"seed_prefill"`
	Window         PhaseMetrics     `json:"window"`
	Rounds         int              `json:"rounds"`
	AcceptedTokens int              `json:"accepted_tokens"`
	DraftedTokens  int              `json:"drafted_tokens"`
	AcceptanceRate float64          `json:"acceptance_rate"`
	Composite      CompositeMetrics `json:"composite"`
}

// PhaseLedgerInput supplies raw counters and durations for BuildPhaseLedger.
type PhaseLedgerInput struct {
	SeedPrefillTokens   int
	SeedPrefillDuration time.Duration
	WindowTokens        int
	WindowDuration      time.Duration
	Rounds              int
	AcceptedTokens      int
	DraftedTokens       int
}

// BuildPhaseLedger validates raw phase timings and counters and constructs a
// phase-separated PhaseLedger.
func BuildPhaseLedger(in PhaseLedgerInput) (PhaseLedger, error) {
	if in.SeedPrefillTokens < 0 || in.SeedPrefillDuration < 0 {
		return PhaseLedger{}, fmt.Errorf("%w: seed prefill tokens and duration must be non-negative", ErrInvalidPhaseInput)
	}
	if in.WindowTokens <= 0 || in.WindowDuration <= 0 {
		return PhaseLedger{}, fmt.Errorf("%w: window tokens and duration must be positive", ErrInvalidPhaseInput)
	}
	if in.Rounds < 0 || in.AcceptedTokens < 0 || in.DraftedTokens < 0 {
		return PhaseLedger{}, fmt.Errorf("%w: rounds, accepted, and drafted tokens must be non-negative", ErrInvalidPhaseInput)
	}
	if in.DraftedTokens > 0 && in.AcceptedTokens > in.DraftedTokens {
		return PhaseLedger{}, fmt.Errorf("%w: accepted_tokens (%d) > drafted_tokens (%d)", ErrInvalidPhaseInput, in.AcceptedTokens, in.DraftedTokens)
	}

	seed := computePhaseMetrics(in.SeedPrefillTokens, in.SeedPrefillDuration)
	win := computePhaseMetrics(in.WindowTokens, in.WindowDuration)

	totalTokens := in.SeedPrefillTokens + in.WindowTokens
	totalDur := in.SeedPrefillDuration + in.WindowDuration
	compPhase := computePhaseMetrics(totalTokens, totalDur)

	acceptRate := 0.0
	if in.DraftedTokens > 0 {
		acceptRate = float64(in.AcceptedTokens) / float64(in.DraftedTokens)
	}

	return PhaseLedger{
		SeedPrefill:    seed,
		Window:         win,
		Rounds:         in.Rounds,
		AcceptedTokens: in.AcceptedTokens,
		DraftedTokens:  in.DraftedTokens,
		AcceptanceRate: acceptRate,
		Composite: CompositeMetrics{
			Tokens:       compPhase.Tokens,
			DurationNs:   compPhase.DurationNs,
			DurationMs:   compPhase.DurationMs,
			TokensPerSec: compPhase.TokensPerSec,
			MsPerToken:   compPhase.MsPerToken,
			Folded:       true,
		},
	}, nil
}

func computePhaseMetrics(tokens int, dur time.Duration) PhaseMetrics {
	ns := dur.Nanoseconds()
	ms := float64(ns) / 1e6
	tps := 0.0
	if ns > 0 && tokens > 0 {
		tps = float64(tokens) / dur.Seconds()
	}
	msPerTok := 0.0
	if tokens > 0 && ns > 0 {
		msPerTok = ms / float64(tokens)
	}
	return PhaseMetrics{
		Tokens:       tokens,
		DurationNs:   ns,
		DurationMs:   ms,
		TokensPerSec: tps,
		MsPerToken:   msPerTok,
	}
}

// PhaseComparison summarizes window and composite deltas between a baseline
// and candidate PhaseLedger.
type PhaseComparison struct {
	WindowDeltaPct    float64 `json:"window_delta_pct"`
	CompositeDeltaPct float64 `json:"composite_delta_pct"`
	WindowRegressed   bool    `json:"window_regressed"`
	CompositeImproved bool    `json:"composite_improved"`
}

// ComparePhaseLedgers compares candidate against baseline on both steady-state
// window throughput and folded composite throughput, gating regressions on the
// window metric regardless of whether the folded composite improved.
func ComparePhaseLedgers(baseline, candidate PhaseLedger, maxWindowRegressionPct float64) (PhaseComparison, error) {
	if baseline.Window.TokensPerSec <= 0 || candidate.Window.TokensPerSec <= 0 {
		return PhaseComparison{}, fmt.Errorf("%w: both ledgers must have positive window throughput", ErrInvalidPhaseInput)
	}
	if maxWindowRegressionPct < 0 {
		return PhaseComparison{}, fmt.Errorf("%w: maxWindowRegressionPct must be non-negative", ErrInvalidPhaseInput)
	}

	winDelta := ((candidate.Window.TokensPerSec - baseline.Window.TokensPerSec) / baseline.Window.TokensPerSec) * 100.0
	compDelta := 0.0
	if baseline.Composite.TokensPerSec > 0 {
		compDelta = ((candidate.Composite.TokensPerSec - baseline.Composite.TokensPerSec) / baseline.Composite.TokensPerSec) * 100.0
	}

	regressed := winDelta < -maxWindowRegressionPct
	comp := PhaseComparison{
		WindowDeltaPct:    winDelta,
		CompositeDeltaPct: compDelta,
		WindowRegressed:   regressed,
		CompositeImproved: compDelta > 0,
	}
	if regressed {
		return comp, fmt.Errorf("%w: window delta %.2f%% exceeds allowed -%.2f%% (composite delta %.2f%%)",
			ErrWindowRegression, winDelta, maxWindowRegressionPct, compDelta)
	}
	return comp, nil
}
