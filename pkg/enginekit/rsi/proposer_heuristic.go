package rsi

import (
	"context"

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
	for _, r := range input.PriorRounds {
		if r.Decision == "keep" {
			return Proposal{
				Hypothesis: "retain winning traffic policy and tighten kv eviction",
				Policy: enginekit.ExternalPolicy{
					Version:    "v1",
					Author:     t.Name(),
					Hypothesis: "retain winning traffic policy",
					Objective:  input.Objective.Name,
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
	}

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
