package rsi

import (
	"context"
	"fmt"
	"sort"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

type ScriptedProposer struct {
	Label     string
	Proposals []Proposal
}

func (s *ScriptedProposer) Name() string {
	if s.Label != "" {
		return s.Label
	}
	return "scripted"
}

func (s *ScriptedProposer) Propose(_ context.Context, input ProposalInput) (Proposal, error) {
	if len(s.Proposals) == 0 {
		return Proposal{Hypothesis: "noop"}, nil
	}
	idx := input.Round - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(s.Proposals) {
		idx = len(s.Proposals) - 1
	}
	return s.Proposals[idx], nil
}

type TrafficHeuristicProposer struct{}

func (t *TrafficHeuristicProposer) Name() string {
	return "traffic-heuristic"
}

func (t *TrafficHeuristicProposer) Propose(_ context.Context, input ProposalInput) (Proposal, error) {
	if len(input.PriorRounds) == 0 {
		return Proposal{
			Hypothesis: "increase batch size globally to maximize throughput",
			Policy: enginekit.ExternalPolicy{
				Version:    "v1",
				Author:     t.Name(),
				Hypothesis: "global batch=8",
				Objective:  input.Objective.Name,
				ControlOverrides: &enginekit.ControlAction{
					BatchSize:      8,
					DraftDepth:     0,
					KVTier:         "fp16",
					MaxConcurrency: 4,
					Reason:         "test-global-batch",
				},
				CustomParams: map[string]string{
					"kv_eviction": "fifo",
				},
			},
		}, nil
	}

	if len(input.PriorRounds) == 1 {
		return Proposal{
			Hypothesis: "pin interactive prefixes and shed background batch under KV pressure",
			Policy: enginekit.ExternalPolicy{
				Version:    "v1",
				Author:     t.Name(),
				Hypothesis: "interactive prefix pin + background KV pressure shedding",
				Objective:  input.Objective.Name,
				ControlOverrides: &enginekit.ControlAction{
					BatchSize:      2,
					DraftDepth:     2,
					KVTier:         "fp8",
					MaxConcurrency: 2,
					Reason:         "interactive-slo",
				},
				WorkloadRules: []enginekit.WorkloadRule{
					{
						Name:      "pin-interactive",
						Workload:  "interactive",
						Priority:  10,
						PrefixPin: true,
						BatchCap:  1,
					},
					{
						Name:             "shed-background-on-pressure",
						Workload:         "background",
						Priority:         1,
						ShedOnKVPressure: 0.70,
					},
				},
				CustomParams: map[string]string{
					"kv_eviction": "lru-pinned",
				},
			},
		}, nil
	}

	candidates := buildAdaptiveCandidates(t.Name(), input)
	if len(candidates) == 0 {
		return Proposal{
			Hypothesis: "retain baseline traffic policy",
			Policy:     input.BestPolicy,
		}, nil
	}
	idx := (input.Round - 3) % len(candidates)
	if idx < 0 {
		idx = 0
	}
	return candidates[idx].prop, nil
}

type AdaptiveHeuristicProposer struct{}

func (a *AdaptiveHeuristicProposer) Name() string {
	return "adaptive-heuristic"
}

func (a *AdaptiveHeuristicProposer) Propose(ctx context.Context, input ProposalInput) (Proposal, error) {
	batch, err := a.ProposeBatch(ctx, input, 1)
	if err != nil {
		return Proposal{}, err
	}
	if len(batch) == 0 {
		return Proposal{Hypothesis: "noop"}, nil
	}
	return batch[0], nil
}

func (a *AdaptiveHeuristicProposer) ProposeBatch(_ context.Context, input ProposalInput, k int) ([]Proposal, error) {
	if k <= 0 {
		k = 1
	}
	ranked := buildAdaptiveCandidates(a.Name(), input)
	if len(ranked) == 0 {
		return []Proposal{{
			Hypothesis: "retain incumbent best policy",
			Policy:     input.BestPolicy,
		}}, nil
	}
	if k > len(ranked) {
		k = len(ranked)
	}
	out := make([]Proposal, k)
	for i := 0; i < k; i++ {
		out[i] = ranked[i].prop
	}
	return out, nil
}

type rankedCandidate struct {
	prop  Proposal
	score float64
	order int
}

type heuristicArm struct {
	batchSize      int
	draftDepth     int
	kvTier         string
	maxConcurrency int
	shedPressure   float64
	prefixPin      bool
	kvEviction     string
}

func buildAdaptiveCandidates(author string, input ProposalInput) []rankedCandidate {
	seen := make(map[string]bool, len(input.SeenDigests))
	for _, d := range input.SeenDigests {
		seen[d] = true
	}

	hints := make(map[string]bool, len(input.BottleneckHints))
	for _, h := range input.BottleneckHints {
		hints[h] = true
	}

	arms := []heuristicArm{
		{batchSize: 1, draftDepth: 2, kvTier: "fp8", maxConcurrency: 2, shedPressure: 0.65, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 1, draftDepth: 3, kvTier: "fp8", maxConcurrency: 2, shedPressure: 0.70, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 2, draftDepth: 2, kvTier: "fp8", maxConcurrency: 2, shedPressure: 0.70, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 2, draftDepth: 1, kvTier: "fp8", maxConcurrency: 3, shedPressure: 0.75, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 1, draftDepth: 4, kvTier: "fp16", maxConcurrency: 2, shedPressure: 0.60, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 2, draftDepth: 3, kvTier: "fp16", maxConcurrency: 3, shedPressure: 0.75, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 3, draftDepth: 2, kvTier: "fp8", maxConcurrency: 3, shedPressure: 0.80, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 4, draftDepth: 1, kvTier: "fp8", maxConcurrency: 4, shedPressure: 0.80, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 4, draftDepth: 2, kvTier: "fp16", maxConcurrency: 4, shedPressure: 0.85, prefixPin: true, kvEviction: "lru"},
		{batchSize: 2, draftDepth: 0, kvTier: "fp8", maxConcurrency: 2, shedPressure: 0.65, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 1, draftDepth: 1, kvTier: "fp8", maxConcurrency: 1, shedPressure: 0.55, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 6, draftDepth: 0, kvTier: "fp16", maxConcurrency: 4, shedPressure: 0.85, prefixPin: false, kvEviction: "lru"},
		{batchSize: 8, draftDepth: 0, kvTier: "fp16", maxConcurrency: 4, shedPressure: 0.0, prefixPin: false, kvEviction: "fifo"},
		{batchSize: 3, draftDepth: 1, kvTier: "fp8", maxConcurrency: 2, shedPressure: 0.72, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 2, draftDepth: 4, kvTier: "fp8", maxConcurrency: 3, shedPressure: 0.68, prefixPin: true, kvEviction: "lru-pinned"},
		{batchSize: 4, draftDepth: 0, kvTier: "fp8", maxConcurrency: 3, shedPressure: 0.78, prefixPin: true, kvEviction: "lru-pinned"},
	}

	g := input.Spec.Cybernetics.Guardrails
	var ranked []rankedCandidate
	localSeen := make(map[string]bool)

	for i, arm := range arms {
		clamped := clampArm(arm, g)
		pol := armToPolicy(author, input.Objective.Name, clamped)
		digest := canonicalPolicyDigest(pol)
		if seen[digest] || localSeen[digest] {
			continue
		}
		localSeen[digest] = true

		score := scoreArm(clamped, hints)
		hyp := fmt.Sprintf("adaptive batch=%d draft=%d kv=%s conc=%d pin=%v shed=%.2f evict=%s",
			clamped.batchSize, clamped.draftDepth, clamped.kvTier, clamped.maxConcurrency, clamped.prefixPin, clamped.shedPressure, clamped.kvEviction)

		ranked = append(ranked, rankedCandidate{
			prop: Proposal{
				Hypothesis: hyp,
				Policy:     pol,
			},
			score: score,
			order: i,
		})
	}

	sort.SliceStable(ranked, func(i, j int) bool {
		if ranked[i].score != ranked[j].score {
			return ranked[i].score > ranked[j].score
		}
		return ranked[i].order < ranked[j].order
	})
	return ranked
}

func clampArm(arm heuristicArm, g enginekit.ControlGuardrails) heuristicArm {
	if !g.Enabled {
		return arm
	}
	if g.MinBatchSize > 0 && arm.batchSize < g.MinBatchSize {
		arm.batchSize = g.MinBatchSize
	}
	if g.MaxBatchSize > 0 && arm.batchSize > g.MaxBatchSize {
		arm.batchSize = g.MaxBatchSize
	}
	if arm.draftDepth < g.MinDraftDepth {
		arm.draftDepth = g.MinDraftDepth
	}
	if g.MaxDraftDepth > 0 && arm.draftDepth > g.MaxDraftDepth {
		arm.draftDepth = g.MaxDraftDepth
	}
	if g.MinConcurrency > 0 && arm.maxConcurrency < g.MinConcurrency {
		arm.maxConcurrency = g.MinConcurrency
	}
	if g.MaxConcurrency > 0 && arm.maxConcurrency > g.MaxConcurrency {
		arm.maxConcurrency = g.MaxConcurrency
	}
	if len(g.AllowedKVTIers) > 0 {
		allowed := false
		for _, t := range g.AllowedKVTIers {
			if t == arm.kvTier {
				allowed = true
				break
			}
		}
		if !allowed {
			arm.kvTier = g.AllowedKVTIers[0]
		}
	}
	return arm
}

func armToPolicy(author, objective string, arm heuristicArm) enginekit.ExternalPolicy {
	var rules []enginekit.WorkloadRule
	if arm.prefixPin {
		rules = append(rules, enginekit.WorkloadRule{
			Name:      "pin-interactive",
			Workload:  "interactive",
			Priority:  10,
			PrefixPin: true,
			BatchCap:  1,
		})
	}
	if arm.shedPressure > 0 {
		rules = append(rules, enginekit.WorkloadRule{
			Name:             "shed-background-on-pressure",
			Workload:         "background",
			Priority:         1,
			ShedOnKVPressure: arm.shedPressure,
		})
	}
	return enginekit.ExternalPolicy{
		Version:    "v1",
		Author:     author,
		Hypothesis: fmt.Sprintf("b%d-d%d-%s-c%d", arm.batchSize, arm.draftDepth, arm.kvTier, arm.maxConcurrency),
		Objective:  objective,
		ControlOverrides: &enginekit.ControlAction{
			BatchSize:      arm.batchSize,
			DraftDepth:     arm.draftDepth,
			KVTier:         arm.kvTier,
			MaxConcurrency: arm.maxConcurrency,
		},
		WorkloadRules: rules,
		CustomParams: map[string]string{
			"kv_eviction": arm.kvEviction,
		},
	}
}

func scoreArm(arm heuristicArm, hints map[string]bool) float64 {
	score := 0.0
	if arm.prefixPin {
		score += 2.0
	}
	if arm.kvEviction == "lru-pinned" {
		score += 2.0
	} else if arm.kvEviction == "fifo" {
		score -= 2.0
	}

	if hints["kv_pressure_high"] {
		if arm.kvEviction == "lru-pinned" {
			score += 4.0
		}
		if arm.shedPressure > 0 && arm.shedPressure <= 0.75 {
			score += 3.0
		}
		if arm.kvTier == "fp8" {
			score += 2.0
		}
	}

	if hints["ttft_above_slo"] {
		if arm.prefixPin {
			score += 4.0
		}
		if arm.batchSize <= 2 {
			score += 3.0
		}
		if arm.draftDepth >= 1 {
			score += 1.5
		}
	}

	if hints["admit_rate_low"] {
		if arm.shedPressure >= 0.75 || arm.shedPressure == 0 {
			score += 2.5
		}
		if arm.maxConcurrency >= 3 {
			score += 2.0
		}
	}

	if hints["error_rate_high"] {
		if arm.batchSize <= 2 {
			score += 2.0
		}
		if arm.maxConcurrency <= 2 {
			score += 2.0
		}
	}

	return score
}
