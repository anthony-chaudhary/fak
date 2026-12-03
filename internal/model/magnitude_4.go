package model

import (
	"fmt"
	"math"
)

// PairedSignConfig configures an anytime-valid sequential paired sign test
// using a uniform-p mixture martingale (Ville's inequality).
type PairedSignConfig struct {
	Alpha          float64
	MinRounds      int
	MaxRounds      int
	StopOnNotAhead bool
}

// DefaultPairedSignConfig returns the default sequential test configuration
// (alpha = 0.05, minimum 7 rounds, stop on first not-ahead round).
func DefaultPairedSignConfig() PairedSignConfig {
	return PairedSignConfig{
		Alpha:          0.05,
		MinRounds:      7,
		MaxRounds:      0,
		StopOnNotAhead: true,
	}
}

// PairedRound holds one in-round paired timing measurement where lower is better.
type PairedRound struct {
	Challenger float64
	Incumbent  float64
}

// PairedSignVerdict describes the state of the sequential paired sign test.
type PairedSignVerdict int

const (
	PairedSignContinue PairedSignVerdict = iota
	PairedSignChallengerWins
	PairedSignStoppedNotAhead
	PairedSignMaxRoundsReached
)

func (v PairedSignVerdict) String() string {
	switch v {
	case PairedSignContinue:
		return "continue"
	case PairedSignChallengerWins:
		return "challenger_wins"
	case PairedSignStoppedNotAhead:
		return "stopped_not_ahead"
	case PairedSignMaxRoundsReached:
		return "max_rounds_reached"
	default:
		return "unknown"
	}
}

// PairedSignResult summarizes a completed or in-progress sequential paired sign test.
type PairedSignResult struct {
	Verdict    PairedSignVerdict
	Rounds     int
	Wins       int
	Martingale float64
	Threshold  float64
}

// PairedSignTester tracks an anytime-valid sequential paired sign test.
type PairedSignTester struct {
	cfg     PairedSignConfig
	rounds  int
	wins    int
	verdict PairedSignVerdict
}

// NewPairedSignTester creates a validated sequential paired sign tester.
func NewPairedSignTester(cfg PairedSignConfig) (*PairedSignTester, error) {
	if cfg.Alpha <= 0 || cfg.Alpha >= 1 || math.IsNaN(cfg.Alpha) {
		return nil, fmt.Errorf("paired sign test: Alpha must be in (0,1), got %v", cfg.Alpha)
	}
	if cfg.MinRounds < 1 {
		return nil, fmt.Errorf("paired sign test: MinRounds must be >= 1, got %d", cfg.MinRounds)
	}
	if cfg.MaxRounds < 0 {
		return nil, fmt.Errorf("paired sign test: MaxRounds must be >= 0, got %d", cfg.MaxRounds)
	}
	if cfg.MaxRounds > 0 && cfg.MaxRounds < cfg.MinRounds {
		return nil, fmt.Errorf("paired sign test: MaxRounds (%d) < MinRounds (%d)", cfg.MaxRounds, cfg.MinRounds)
	}
	return &PairedSignTester{
		cfg:     cfg,
		verdict: PairedSignContinue,
	}, nil
}

// UniformMixtureMartingale computes M_n = 2^n * k!(n-k)! / (n+1)! for k wins
// out of n rounds under the uniform-p mixture over H0: p <= 0.5.
func UniformMixtureMartingale(wins, rounds int) float64 {
	if rounds <= 0 {
		return 1.0
	}
	if wins < 0 {
		wins = 0
	}
	if wins > rounds {
		wins = rounds
	}
	lgK, _ := math.Lgamma(float64(wins + 1))
	lgNK, _ := math.Lgamma(float64(rounds - wins + 1))
	lgN1, _ := math.Lgamma(float64(rounds + 2))
	logM := float64(rounds)*math.Ln2 + lgK + lgNK - lgN1
	return math.Exp(logM)
}

// RecordRound records one paired round (challenger vs incumbent, lower is better)
// and returns the updated verdict.
func (t *PairedSignTester) RecordRound(challenger, incumbent float64) (PairedSignResult, error) {
	if math.IsNaN(challenger) || math.IsNaN(incumbent) || challenger <= 0 || incumbent <= 0 {
		return PairedSignResult{}, fmt.Errorf("paired sign test: measurements must be finite and > 0, got (%v, %v)", challenger, incumbent)
	}
	if t.verdict != PairedSignContinue {
		return t.Result(), nil
	}

	t.rounds++
	ahead := challenger < incumbent
	if ahead {
		t.wins++
	}

	if t.cfg.StopOnNotAhead && !ahead {
		t.verdict = PairedSignStoppedNotAhead
		return t.Result(), nil
	}

	m := UniformMixtureMartingale(t.wins, t.rounds)
	threshold := 1.0 / t.cfg.Alpha
	if t.rounds >= t.cfg.MinRounds && m >= threshold {
		t.verdict = PairedSignChallengerWins
		return t.Result(), nil
	}
	if t.cfg.MaxRounds > 0 && t.rounds >= t.cfg.MaxRounds {
		t.verdict = PairedSignMaxRoundsReached
		return t.Result(), nil
	}
	return t.Result(), nil
}

// Result returns the current snapshot of the sequential paired sign test.
func (t *PairedSignTester) Result() PairedSignResult {
	return PairedSignResult{
		Verdict:    t.verdict,
		Rounds:     t.rounds,
		Wins:       t.wins,
		Martingale: UniformMixtureMartingale(t.wins, t.rounds),
		Threshold:  1.0 / t.cfg.Alpha,
	}
}

// EvaluatePairedSignTest runs the sequential paired sign test over a slice of rounds.
func EvaluatePairedSignTest(rounds []PairedRound, cfg PairedSignConfig) (PairedSignResult, error) {
	tester, err := NewPairedSignTester(cfg)
	if err != nil {
		return PairedSignResult{}, err
	}
	for _, r := range rounds {
		res, err := tester.RecordRound(r.Challenger, r.Incumbent)
		if err != nil {
			return PairedSignResult{}, err
		}
		if res.Verdict != PairedSignContinue {
			return res, nil
		}
	}
	return tester.Result(), nil
}
