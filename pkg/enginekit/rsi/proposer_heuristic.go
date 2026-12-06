package rsi

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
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

type AdaptiveHeuristicProposer struct {
	PriorScorer climb.PriorScorer
}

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

func (a *AdaptiveHeuristicProposer) ProposeBatch(ctx context.Context, input ProposalInput, k int) ([]Proposal, error) {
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
	if a.PriorScorer != nil {
		for i := range ranked {
			pc := climb.PriorCandidate{
				ID:         canonicalPolicyDigest(ranked[i].prop.Policy),
				Name:       ranked[i].prop.Policy.Hypothesis,
				OpFamily:   input.Objective.Name,
				Hypothesis: ranked[i].prop.Hypothesis,
				Config:     ranked[i].prop.Policy.CustomParams,
			}
			ps, err := a.PriorScorer.Score(ctx, pc)
			if err != nil {
				return nil, fmt.Errorf("rsi: prior scorer: %w", err)
			}
			ranked[i].score += ps.EffectiveScore()
		}
		sort.SliceStable(ranked, func(i, j int) bool {
			if ranked[i].score != ranked[j].score {
				return ranked[i].score > ranked[j].score
			}
			return ranked[i].order < ranked[j].order
		})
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

type leverWeights struct {
	batch  map[int]float64
	draft  map[int]float64
	kvTier map[string]float64
	conc   map[int]float64
	evict  map[string]float64
	pin    float64
}

func deriveLeverWeights(rounds []RoundReceipt, failureLessons []string) leverWeights {
	w := leverWeights{
		batch:  make(map[int]float64),
		draft:  make(map[int]float64),
		kvTier: make(map[string]float64),
		conc:   make(map[int]float64),
		evict:  make(map[string]float64),
	}
	for _, r := range rounds {
		var delta float64
		switch r.Decision {
		case "keep":
			delta = 2.0
			if r.DeltaPct > 0 {
				bonus := r.DeltaPct / 10.0
				if bonus > 2.0 {
					bonus = 2.0
				}
				delta += bonus
			}
		case "revert":
			delta = -1.5
		case "rejected":
			delta = -2.5
		default:
			continue
		}
		applyLeverTokens(&w, r.Hypothesis, delta)
	}
	for _, lesson := range failureLessons {
		applyLeverTokens(&w, lesson, -2.5)
	}
	return w
}

func applyLeverTokens(w *leverWeights, text string, delta float64) {
	for _, tok := range strings.Fields(text) {
		tok = strings.Trim(tok, ".,;:()[]{}\"'")
		k, v, ok := strings.Cut(tok, "=")
		if !ok || v == "" {
			continue
		}
		switch k {
		case "batch":
			if n, err := strconv.Atoi(v); err == nil {
				w.batch[n] += delta
			}
		case "draft":
			if n, err := strconv.Atoi(v); err == nil {
				w.draft[n] += delta
			}
		case "kv":
			w.kvTier[v] += delta
		case "conc":
			if n, err := strconv.Atoi(v); err == nil {
				w.conc[n] += delta
			}
		case "pin":
			if v == "true" {
				w.pin += delta
			} else if v == "false" {
				w.pin -= delta
			}
		case "evict":
			w.evict[v] += delta
		}
	}
}

func armFromPolicy(pol enginekit.ExternalPolicy) heuristicArm {
	arm := heuristicArm{
		batchSize:      2,
		draftDepth:     2,
		kvTier:         "fp8",
		maxConcurrency: 2,
		shedPressure:   0.70,
		prefixPin:      true,
		kvEviction:     "lru-pinned",
	}
	if pol.ControlOverrides != nil {
		if pol.ControlOverrides.BatchSize > 0 {
			arm.batchSize = pol.ControlOverrides.BatchSize
		}
		if pol.ControlOverrides.DraftDepth >= 0 {
			arm.draftDepth = pol.ControlOverrides.DraftDepth
		}
		if pol.ControlOverrides.KVTier != "" {
			arm.kvTier = pol.ControlOverrides.KVTier
		}
		if pol.ControlOverrides.MaxConcurrency > 0 {
			arm.maxConcurrency = pol.ControlOverrides.MaxConcurrency
		}
	}
	for _, r := range pol.WorkloadRules {
		if r.PrefixPin {
			arm.prefixPin = true
		}
		if r.ShedOnKVPressure > 0 {
			arm.shedPressure = r.ShedOnKVPressure
		}
	}
	if ev := strings.TrimSpace(pol.CustomParams["kv_eviction"]); ev != "" {
		arm.kvEviction = ev
	}
	return arm
}

func perturbAroundBest(pol enginekit.ExternalPolicy) []heuristicArm {
	base := armFromPolicy(pol)
	var out []heuristicArm
	for _, db := range []int{-1, 1, 2} {
		if nb := base.batchSize + db; nb >= 1 {
			a := base
			a.batchSize = nb
			out = append(out, a)
		}
	}
	for _, dd := range []int{-1, 1, 2} {
		if nd := base.draftDepth + dd; nd >= 0 {
			a := base
			a.draftDepth = nd
			out = append(out, a)
		}
	}
	for _, dc := range []int{-1, 1} {
		if nc := base.maxConcurrency + dc; nc >= 1 {
			a := base
			a.maxConcurrency = nc
			out = append(out, a)
		}
	}
	for _, ds := range []float64{-0.05, 0.05, -0.10, 0.10} {
		ns := base.shedPressure + ds
		if ns >= 0.45 && ns <= 0.95 {
			a := base
			a.shedPressure = ns
			out = append(out, a)
		}
	}
	altTier := "fp16"
	if base.kvTier == "fp16" {
		altTier = "fp8"
	}
	aTier := base
	aTier.kvTier = altTier
	out = append(out, aTier)

	altEvict := "lru"
	if base.kvEviction == "lru" {
		altEvict = "lru-pinned"
	}
	aEvict := base
	aEvict.kvEviction = altEvict
	out = append(out, aEvict)

	aPin := base
	aPin.prefixPin = !base.prefixPin
	out = append(out, aPin)
	return out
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

	weights := deriveLeverWeights(input.PriorRounds, input.FailureLessons)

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

	addArms := func(pool []heuristicArm, baseOrder int) {
		for i, arm := range pool {
			clamped := clampArm(arm, g)
			pol := armToPolicy(author, input.Objective.Name, clamped)
			digest := canonicalPolicyDigest(pol)
			if seen[digest] || localSeen[digest] {
				continue
			}
			localSeen[digest] = true

			score := scoreArm(clamped, hints, weights)
			hyp := fmt.Sprintf("adaptive batch=%d draft=%d kv=%s conc=%d pin=%v shed=%.2f evict=%s",
				clamped.batchSize, clamped.draftDepth, clamped.kvTier, clamped.maxConcurrency, clamped.prefixPin, clamped.shedPressure, clamped.kvEviction)

			ranked = append(ranked, rankedCandidate{
				prop: Proposal{
					Hypothesis: hyp,
					Policy:     pol,
				},
				score: score,
				order: baseOrder + i,
			})
		}
	}

	addArms(arms, 0)
	if len(ranked) == 0 {
		addArms(perturbAroundBest(input.BestPolicy), len(arms))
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

func scoreArm(arm heuristicArm, hints map[string]bool, weights leverWeights) float64 {
	score := 0.0
	if arm.prefixPin {
		score += 2.0
		score += weights.pin
	} else {
		score -= weights.pin
	}
	score += weights.batch[arm.batchSize]
	score += weights.draft[arm.draftDepth]
	score += weights.kvTier[arm.kvTier]
	score += weights.conc[arm.maxConcurrency]
	score += weights.evict[arm.kvEviction]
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
