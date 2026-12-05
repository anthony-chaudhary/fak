package model

import (
	"fmt"
	"sort"
)

type ExpertWarmProfileIdentity struct {
	// Checkpoint is the checkpoint artifact identity (e.g. a revision or content digest).
	Checkpoint string
	// Quantization is the expert-slab representation identity (e.g. "Q2_K").
	Quantization string
	// Layout is the tensor-layout identity (e.g. the fused-tensor naming scheme).
	Layout string
}

func (id ExpertWarmProfileIdentity) Equal(other ExpertWarmProfileIdentity) bool {
	return id.Checkpoint == other.Checkpoint &&
		id.Quantization == other.Quantization &&
		id.Layout == other.Layout
}

type ExpertWarmDemandEntry struct {
	Layer  int
	Expert int
	Count  float64
}

type ExpertWarmProfile struct {
	Identity ExpertWarmProfileIdentity
	Entries  []ExpertWarmDemandEntry
}

type ExpertWarmReason string

const (
	// ExpertWarmReasonPlanned: at least one expert was selected within budget.
	ExpertWarmReasonPlanned ExpertWarmReason = "planned"
	// ExpertWarmReasonNoProfile: the profile carried no entries (absent or empty).
	ExpertWarmReasonNoProfile ExpertWarmReason = "no_profile"
	// ExpertWarmReasonStaleIdentity: the profile's identity did not match the caller's.
	ExpertWarmReasonStaleIdentity ExpertWarmReason = "stale_identity"
	ExpertWarmReasonBudgetZero    ExpertWarmReason = "budget_zero"
	// ExpertWarmReasonNoIndexedExpert: the profile named experts, but none is indexed by the tier.
	ExpertWarmReasonNoIndexedExpert ExpertWarmReason = "no_indexed_expert"
	// ExpertWarmReasonNoFit: indexed experts existed, but none fit the remaining budget.
	ExpertWarmReasonNoFit ExpertWarmReason = "no_fit"
)

type ExpertWarmSelection struct {
	Name    string
	Layer   int
	Expert  int
	Demand  float64
	Bytes   int64
	Project string
}

type ExpertWarmPlan struct {
	Reason     ExpertWarmReason
	Identity   ExpertWarmProfileIdentity
	Selected   []ExpertWarmSelection
	Bytes      int64
	Budget     int64
	Skipped    int
	NoFit      int
	NotIndexed int
}

func (p ExpertWarmPlan) Empty() bool { return len(p.Selected) == 0 }

type expertWarmPlanCandidate struct {
	name    string
	layer   int
	expert  int
	demand  float64
	bytes   int64
	project string
}

func (t *ExpertCheckpointTier) ExpertWarmPlanFor(profile ExpertWarmProfile, identity ExpertWarmProfileIdentity, budgetBytes int64) ExpertWarmPlan {
	plan := ExpertWarmPlan{Identity: identity, Budget: budgetBytes}
	if budgetBytes <= 0 {
		plan.Reason = ExpertWarmReasonBudgetZero
		return plan
	}
	if len(profile.Entries) == 0 {
		plan.Reason = ExpertWarmReasonNoProfile
		return plan
	}
	if !profile.Identity.Equal(identity) {
		plan.Reason = ExpertWarmReasonStaleIdentity
		return plan
	}
	if t == nil {
		// A profile exists but there is no checkpoint tier to warm from; every row is unindexed.
		plan.Reason = ExpertWarmReasonNoIndexedExpert
		plan.NotIndexed = len(profile.Entries)
		return plan
	}

	candidates := t.warmPlanCandidates(profile)
	if len(candidates) == 0 {
		plan.Reason = ExpertWarmReasonNoIndexedExpert
		plan.NotIndexed = len(profile.Entries)
		return plan
	}

	sort.Slice(candidates, func(i, j int) bool {
		a, b := candidates[i], candidates[j]
		if a.demand != b.demand {
			return a.demand > b.demand
		}
		if a.layer != b.layer {
			return a.layer < b.layer
		}
		if a.expert != b.expert {
			return a.expert < b.expert
		}
		return a.name < b.name
	})

	var used int64
	for _, c := range candidates {
		if c.bytes > budgetBytes-used {
			plan.NoFit++
			continue
		}
		used += c.bytes
		plan.Selected = append(plan.Selected, ExpertWarmSelection{
			Name: c.name, Layer: c.layer, Expert: c.expert,
			Demand: c.demand, Bytes: c.bytes, Project: c.project,
		})
	}
	plan.Bytes = used
	plan.Skipped = plan.NotIndexed + plan.NoFit
	if len(plan.Selected) == 0 {
		plan.Reason = ExpertWarmReasonNoFit
		return plan
	}
	plan.Reason = ExpertWarmReasonPlanned
	return plan
}

func (t *ExpertCheckpointTier) warmPlanCandidates(profile ExpertWarmProfile) []expertWarmPlanCandidate {
	t.mu.Lock()
	index := t.index
	t.mu.Unlock()

	seen := make(map[string]struct{}, len(profile.Entries)*3)
	out := make([]expertWarmPlanCandidate, 0, len(profile.Entries)*3)
	for _, row := range profile.Entries {
		if row.Layer < 0 || row.Expert < 0 || row.Count <= 0 {
			continue
		}
		for proj, leaf := range v41ExpertLeafMap {
			name := layerName(row.Layer, "ffn.experts."+itoa(row.Expert)+"."+leaf+".weight")
			if _, dup := seen[name]; dup {
				continue
			}
			entry, ok := index[name]
			if !ok {
				// Try the historical spelling too, so a non-V4.1 profile selects correctly.
				name = expertName(row.Layer, row.Expert, proj+".weight")
				if _, dup := seen[name]; dup {
					continue
				}
				entry, ok = index[name]
				if !ok {
					continue
				}
			}
			seen[name] = struct{}{}
			out = append(out, expertWarmPlanCandidate{
				name: name, layer: row.Layer, expert: row.Expert,
				demand: row.Count, bytes: entry.stride, project: proj,
			})
		}
	}
	return out
}

func (p ExpertWarmPlan) String() string {
	return fmt.Sprintf("v41 expert warm plan reason=%s selected=%d bytes=%d/%d not_indexed=%d no_fit=%d",
		p.Reason, len(p.Selected), p.Bytes, p.Budget, p.NotIndexed, p.NoFit)
}
