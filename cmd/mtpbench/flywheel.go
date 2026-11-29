// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
)

// DriftAction identifies the speculator lifecycle action for an acceptance trace window.
type DriftAction string

const (
	DriftKeep    DriftAction = "keep"
	DriftRetrain DriftAction = "retrain"
	DriftFork    DriftAction = "fork"
	DriftRetire  DriftAction = "retire"
)

// AcceptanceTrace records one speculative decoding acceptance observation for a domain.
type AcceptanceTrace struct {
	Domain         string  `json:"domain"`
	DraftLength    int     `json:"draft_length"`
	Proposed       int     `json:"proposed"`
	Accepted       int     `json:"accepted"`
	Rollbacks      int     `json:"rollbacks"`
	AcceptanceRate float64 `json:"acceptance_rate"`
}

// NewAcceptanceTrace validates counters and constructs an AcceptanceTrace.
func NewAcceptanceTrace(domain string, draftLength, proposed, accepted, rollbacks int) (AcceptanceTrace, error) {
	if domain == "" {
		domain = "default"
	}
	if draftLength <= 0 {
		return AcceptanceTrace{}, fmt.Errorf("mtpbench: draft length %d must be > 0", draftLength)
	}
	if proposed < 0 || accepted < 0 || rollbacks < 0 || accepted > proposed {
		return AcceptanceTrace{}, fmt.Errorf("mtpbench: invalid acceptance counters proposed=%d accepted=%d rollbacks=%d", proposed, accepted, rollbacks)
	}
	rate := 0.0
	if proposed > 0 {
		rate = float64(accepted) / float64(proposed)
	}
	return AcceptanceTrace{
		Domain:         domain,
		DraftLength:    draftLength,
		Proposed:       proposed,
		Accepted:       accepted,
		Rollbacks:      rollbacks,
		AcceptanceRate: rate,
	}, nil
}

// DriftPolicy configures thresholds for keep/retrain/fork/retire decisions.
type DriftPolicy struct {
	BaselineRate  float64
	RetrainDrop   float64
	RetireFloor   float64
	DivergenceGap float64
}

// DefaultDriftPolicy returns conservative thresholds for speculator drift evaluation.
func DefaultDriftPolicy(baselineRate float64) DriftPolicy {
	return DriftPolicy{
		BaselineRate:  baselineRate,
		RetrainDrop:   0.10,
		RetireFloor:   0.25,
		DivergenceGap: 0.15,
	}
}

// EvaluateDrift selects keep, retrain, fork, or retire for a window of acceptance traces.
// Workload mixtures with divergent per-domain acceptance rates fork domain-specific
// speculators rather than retraining a single global speculator.
func EvaluateDrift(traces []AcceptanceTrace, policy DriftPolicy) (DriftAction, string, error) {
	if len(traces) == 0 {
		return "", "", errors.New("mtpbench: at least one acceptance trace is required")
	}
	if policy.BaselineRate < 0 || policy.BaselineRate > 1 {
		return "", "", fmt.Errorf("mtpbench: baseline rate %v out of [0,1]", policy.BaselineRate)
	}
	type domainAgg struct {
		proposed int
		accepted int
	}
	byDomain := make(map[string]domainAgg)
	totalProposed := 0
	totalAccepted := 0
	for _, tr := range traces {
		if tr.Proposed < 0 || tr.Accepted < 0 || tr.Accepted > tr.Proposed {
			return "", "", fmt.Errorf("mtpbench: invalid trace counters for domain %q", tr.Domain)
		}
		dom := tr.Domain
		if dom == "" {
			dom = "default"
		}
		agg := byDomain[dom]
		agg.proposed += tr.Proposed
		agg.accepted += tr.Accepted
		byDomain[dom] = agg
		totalProposed += tr.Proposed
		totalAccepted += tr.Accepted
	}
	if totalProposed == 0 {
		return "", "", errors.New("mtpbench: total proposed tokens must be > 0")
	}
	overallRate := float64(totalAccepted) / float64(totalProposed)
	if overallRate < policy.RetireFloor {
		return DriftRetire, fmt.Sprintf("overall acceptance %.3f below retire floor %.3f", overallRate, policy.RetireFloor), nil
	}
	if len(byDomain) >= 2 {
		minRate, maxRate := 1.0, 0.0
		for _, agg := range byDomain {
			if agg.proposed == 0 {
				continue
			}
			r := float64(agg.accepted) / float64(agg.proposed)
			if r < minRate {
				minRate = r
			}
			if r > maxRate {
				maxRate = r
			}
		}
		if maxRate-minRate >= policy.DivergenceGap {
			return DriftFork, fmt.Sprintf("domain acceptance gap %.3f >= %.3f; fork domain-specific speculators", maxRate-minRate, policy.DivergenceGap), nil
		}
	}
	if policy.BaselineRate-overallRate >= policy.RetrainDrop {
		return DriftRetrain, fmt.Sprintf("acceptance dropped %.3f from baseline %.3f", policy.BaselineRate-overallRate, policy.BaselineRate), nil
	}
	return DriftKeep, fmt.Sprintf("acceptance %.3f within baseline %.3f", overallRate, policy.BaselineRate), nil
}

// AppendAcceptanceTraceJSONL appends a single trace record as a JSONL line.
func AppendAcceptanceTraceJSONL(path string, trace AcceptanceTrace) error {
	if path == "" {
		return errors.New("mtpbench: trace path is required")
	}
	line, err := json.Marshal(trace)
	if err != nil {
		return err
	}
	line = append(line, '\n')
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(line)
	return err
}
