package model

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

// EnvHalogenMTPGateP configures the minimum draft token probability threshold
// below which an MTP draft chain is terminated.
const EnvHalogenMTPGateP = "HALOGEN_MTP_GATE_P"

// MTPConfidenceGate gates speculative MTP draft chains by cutting off at the
// first draft token whose probability falls below Threshold.
type MTPConfidenceGate struct {
	Threshold float64
}

// MTPGateResult summarizes the outcome of evaluating a draft probability chain.
type MTPGateResult struct {
	AcceptedPrefixLen int
	StoppedAtIndex    int
	StoppedProb       float64
	Gated             bool
}

// NewMTPConfidenceGate constructs a validated MTPConfidenceGate with a
// threshold in [0.0, 1.0].
func NewMTPConfidenceGate(threshold float64) (MTPConfidenceGate, error) {
	if math.IsNaN(threshold) || math.IsInf(threshold, 0) || threshold < 0.0 || threshold > 1.0 {
		return MTPConfidenceGate{}, fmt.Errorf("invalid %s threshold %v: must be in [0.0, 1.0]", EnvHalogenMTPGateP, threshold)
	}
	return MTPConfidenceGate{Threshold: threshold}, nil
}

// ParseMTPConfidenceGateFromEnv reads HALOGEN_MTP_GATE_P from getenv (or
// os.Getenv if nil). An empty value disables gating (Threshold = 0).
func ParseMTPConfidenceGateFromEnv(getenv func(string) string) (MTPConfidenceGate, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	raw := strings.TrimSpace(getenv(EnvHalogenMTPGateP))
	if raw == "" {
		return MTPConfidenceGate{Threshold: 0}, nil
	}
	p, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return MTPConfidenceGate{}, fmt.Errorf("parse %s=%q: %w", EnvHalogenMTPGateP, raw, err)
	}
	return NewMTPConfidenceGate(p)
}

// EvaluateChain inspects draft token probabilities in order. The first draft
// token with probability < Threshold (or NaN) ends the draft chain.
func (g MTPConfidenceGate) EvaluateChain(probs []float64) MTPGateResult {
	if len(probs) == 0 || g.Threshold <= 0 {
		return MTPGateResult{
			AcceptedPrefixLen: len(probs),
			StoppedAtIndex:    -1,
			Gated:             false,
		}
	}
	for i, p := range probs {
		if math.IsNaN(p) || p < g.Threshold {
			return MTPGateResult{
				AcceptedPrefixLen: i,
				StoppedAtIndex:    i,
				StoppedProb:       p,
				Gated:             true,
			}
		}
	}
	return MTPGateResult{
		AcceptedPrefixLen: len(probs),
		StoppedAtIndex:    -1,
		Gated:             false,
	}
}

// TruncateDraftChain returns the accepted prefix of tokens alongside the
// gate result. If len(probs) < len(tokens), only the covered prefix is
// eligible.
func (g MTPConfidenceGate) TruncateDraftChain(tokens []int32, probs []float64) ([]int32, MTPGateResult) {
	n := len(tokens)
	if len(probs) < n {
		n = len(probs)
	}
	res := g.EvaluateChain(probs[:n])
	return tokens[:res.AcceptedPrefixLen], res
}
