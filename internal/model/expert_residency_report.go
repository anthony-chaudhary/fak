package model

import (
	"fmt"
	"os"
	"sort"
)

// MoEResidencyOptions parameterizes the two things the report cannot know on its own.
type MoEResidencyOptions struct {
	Tokens int64
	Regret bool
	// RegretOptions is passed through to the replay; its zero value is the ring's own decay cadence.
	RegretOptions ExpertResidencyLFUOptions
}

type MoEShape struct {
	Experts           int     `json:"experts"`
	ExpertsPerToken   int     `json:"experts_per_token"`
	Layers            int     `json:"layers"`
	ActivatedFraction float64 `json:"activated_fraction"`
}

type ExpertPlacementReport struct {
	// Basis is "pin-set", "resident-set", or "none" (with Reason set).
	Basis           string  `json:"basis"`
	Coverage        float64 `json:"coverage"`
	Drift           float64 `json:"drift"`
	BasisWidth      int     `json:"basis_width"`
	ObservedUnits   int     `json:"observed_units"`
	ObservedTouches int64   `json:"observed_touches"`
	Reason          string  `json:"reason,omitempty"`
}

type MoEResidencyRates struct {
	// Tokens is the window size the byte rates are over, echoed from the options.
	Tokens                  int64   `json:"tokens"`
	HitRate                 float64 `json:"hit_rate"`
	RefusalRate             float64 `json:"refusal_rate"`
	ActivatedResidentShare  float64 `json:"activated_resident_share"`
	AsyncOverlap            float64 `json:"async_overlap"`
	BudgetUsed              float64 `json:"budget_used"`
	PeakBudgetUsed          float64 `json:"peak_budget_used"`
	ExpertBytesPerToken     float64 `json:"expert_bytes_per_token"`
	CheckpointBytesPerToken float64 `json:"checkpoint_bytes_per_token"`
	CrossAgentHitRate       float64 `json:"cross_agent_hit_rate,omitempty"`
	AgentsPerPageIn         float64 `json:"agents_per_page_in,omitempty"`
}

type MoEResidencyCheck struct {
	Name   string `json:"name"`
	OK     bool   `json:"ok"`
	Detail string `json:"detail"`
}

type MoEResidencyReconciliation struct {
	OK     bool                `json:"ok"`
	Checks []MoEResidencyCheck `json:"checks"`
}

// MoEResidencyReport is the whole operator view of activated-expert residency for one session.
type MoEResidencyReport struct {
	Shape MoEShape        `json:"shape"`
	Ring  ExpertRingStats `json:"ring"`
	// Shared is the cross-agent coalescing ledger (R7/#5618), absent on a private ring.
	Shared *SharedExpertRingStats `json:"shared,omitempty"`
	// Checkpoint is the R5 tier's host-IO ledger, Enabled=false when experts are fully resident.
	Checkpoint     ExpertCheckpointStats      `json:"checkpoint"`
	Placement      ExpertPlacementReport      `json:"placement"`
	Regret         *ExpertRingEvictDecision   `json:"regret,omitempty"`
	Rates          MoEResidencyRates          `json:"rates"`
	Reconciliation MoEResidencyReconciliation `json:"reconciliation"`
}

func (s *Session) MoEResidency(opts MoEResidencyOptions) MoEResidencyReport {
	if s == nil {
		return MoEResidencyReport{}
	}
	rep := MoEResidencyReport{Shape: moeShapeOf(s.M)}
	if s.M != nil {
		rep.Checkpoint = s.M.ExpertCheckpointStats()
	}

	if r := s.expertRing; r != nil {
		var trace ExpertAccessTrace
		func() {
			done := s.ringEnter(r)
			defer done()
			rep.Ring = r.stats()
			rep.Placement = r.placementReport(rep.Shape.Experts)
			if sh := s.sharedRing; sh != nil {
				st := sh.statsLocked()
				rep.Shared = &st
				rep.Ring = st.Ring
			}
			if opts.Regret {
				trace = s.ExpertRingTrace()
			}
		}()
		if opts.Regret && len(trace.Events) > 0 {
			if _, d, err := SelectExpertRingEvictPolicy(trace, opts.RegretOptions); err == nil {
				rep.Regret = &d
			}
		}
	} else {
		rep.Placement = ExpertPlacementReport{Basis: "none", Reason: "session has no routed-expert ring"}
	}

	rep.Rates = moeResidencyRates(rep, opts)
	rep.Reconciliation = reconcileMoEResidency(rep)
	return rep
}

func moeShapeOf(m *Model) MoEShape {
	if m == nil {
		return MoEShape{}
	}
	sh := MoEShape{
		Experts:         m.Cfg.NumExperts,
		ExpertsPerToken: m.Cfg.NumExpertsPerTok,
		Layers:          m.Cfg.NumLayers,
	}
	if sh.Experts > 0 && sh.ExpertsPerToken > 0 {
		sh.ActivatedFraction = float64(sh.ExpertsPerToken) / float64(sh.Experts)
	}
	return sh
}

func (r *pagedRing) placementReport(numExperts int) ExpertPlacementReport {
	if numExperts <= 0 {
		return ExpertPlacementReport{Basis: "none", Reason: "model declares no routed experts"}
	}
	if len(r.trace) == 0 {
		return ExpertPlacementReport{Basis: "none", Reason: "no routed-expert access observed yet"}
	}

	basis, planned := r.basisUnits()
	if len(planned) == 0 {
		return ExpertPlacementReport{
			Basis:  "none",
			Reason: "no expert is planned resident: the ring holds nothing and declares no pin-set",
		}
	}

	width := 0
	freq := map[int]int64{}
	var touches int64
	for _, e := range r.trace {
		if e.Expert < 0 || e.Expert >= numExperts || e.Layer < 0 {
			continue // not addressable in this id space; skip rather than fold two experts into one
		}
		id := e.Layer*numExperts + e.Expert
		freq[id]++
		touches++
		if id+1 > width {
			width = id + 1
		}
	}
	if touches == 0 {
		return ExpertPlacementReport{Basis: basis, Reason: "observed accesses fall outside the declared expert range"}
	}
	for _, u := range planned {
		if u.expert < 0 || u.expert >= numExperts || u.layer < 0 {
			continue
		}
		if id := u.layer*numExperts + u.expert; id+1 > width {
			width = id + 1
		}
	}

	hist := make([]int64, width)
	for id, n := range freq {
		hist[id] = n
	}
	mask := make([]bool, width)
	basisWidth := 0
	for _, u := range planned {
		if u.expert < 0 || u.expert >= numExperts || u.layer < 0 {
			continue
		}
		if id := u.layer*numExperts + u.expert; !mask[id] {
			mask[id] = true
			basisWidth++
		}
	}

	score := ScoreExpertPlacement(hist, mask, basisWidth)
	if os.Getenv("FAK_MODEL_EPLB_REPLICA_SHUFFLE") == "1" && numExperts > 0 && len(hist) >= numExperts {
		_, _ = NewV4ExpertReplicaPlacement([][]int64{hist[:numExperts]}, numExperts, numExperts)
	}
	return ExpertPlacementReport{
		Basis:           basis,
		Coverage:        score.Coverage,
		Drift:           score.Drift,
		BasisWidth:      basisWidth,
		ObservedUnits:   len(freq),
		ObservedTouches: touches,
	}
}

// expertUnit is one (layer, expert) placement unit — the granularity the plan is scored at.
type expertUnit struct{ layer, expert int }

func (r *pagedRing) basisUnits() (string, []expertUnit) {
	if r.pins != nil && r.pins.Len() > 0 {
		pins := r.pins.Pins()
		units := make([]expertUnit, 0, len(pins))
		for _, p := range pins {
			units = append(units, expertUnit{p.Layer, p.Expert})
		}
		return "pin-set", units
	}
	seen := map[expertUnit]bool{}
	units := make([]expertUnit, 0, len(r.resident))
	for id := range r.resident {
		layer, expert, ok := routedExpertIdentity(string(id))
		if !ok {
			continue
		}
		u := expertUnit{layer, expert}
		if !seen[u] {
			seen[u] = true
			units = append(units, u)
		}
	}
	sort.Slice(units, func(i, j int) bool {
		if units[i].layer != units[j].layer {
			return units[i].layer < units[j].layer
		}
		return units[i].expert < units[j].expert
	})
	return "resident-set", units
}

func moeResidencyRates(rep MoEResidencyReport, opts MoEResidencyOptions) MoEResidencyRates {
	rt := MoEResidencyRates{Tokens: opts.Tokens}
	ring := rep.Ring
	if served := ring.Hits + ring.PageIns; served > 0 {
		rt.HitRate = float64(ring.Hits) / float64(served)
	}
	if ring.Lookups > 0 {
		rt.RefusalRate = float64(ring.Refusals) / float64(ring.Lookups)
	}
	if ring.ActivatedExperts > 0 {
		rt.ActivatedResidentShare = float64(ring.ActivatedCovered) / float64(ring.ActivatedExperts)
	}
	rt.AsyncOverlap = ring.AsyncOverlapFraction()
	if ring.BudgetBytes > 0 {
		rt.BudgetUsed = float64(ring.ResidentBytes) / float64(ring.BudgetBytes)
		rt.PeakBudgetUsed = float64(ring.PeakBytes) / float64(ring.BudgetBytes)
	}
	if opts.Tokens > 0 {
		rt.ExpertBytesPerToken = float64(ring.PageInBytes) / float64(opts.Tokens)
		rt.CheckpointBytesPerToken = float64(rep.Checkpoint.BytesRead) / float64(opts.Tokens)
	}
	if sh := rep.Shared; sh != nil {
		if sh.Demands > 0 {
			rt.CrossAgentHitRate = float64(sh.CrossAgentHits) / float64(sh.Demands)
		}
		rt.AgentsPerPageIn = sh.AgentsPerPageIn()
	}
	return rt
}

func reconcileMoEResidency(rep MoEResidencyReport) MoEResidencyReconciliation {
	var rc MoEResidencyReconciliation
	add := func(name string, ok bool, format string, args ...any) {
		rc.Checks = append(rc.Checks, MoEResidencyCheck{Name: name, OK: ok, Detail: fmt.Sprintf(format, args...)})
	}
	ring := rep.Ring
	if !ring.Enabled {
		add("ring-absent", true, "no routed-expert ring on this session; the unbounded halW path keeps no ledger to reconcile")
		rc.OK = true
		return rc
	}

	outcomes := ring.Hits + ring.PageIns + ring.Refusals
	add("lookups-identity", outcomes == ring.Lookups,
		"hits(%d) + page_ins(%d) + refusals(%d) = %d vs lookups(%d)",
		ring.Hits, ring.PageIns, ring.Refusals, outcomes, ring.Lookups)

	if ring.BudgetBytes > 0 {
		add("resident-within-budget", ring.ResidentBytes <= ring.BudgetBytes,
			"resident_bytes(%d) <= budget_bytes(%d)", ring.ResidentBytes, ring.BudgetBytes)
		add("peak-within-budget", ring.PeakBytes <= ring.BudgetBytes,
			"peak_bytes(%d) <= budget_bytes(%d)", ring.PeakBytes, ring.BudgetBytes)
	}
	add("coverage-bounded", ring.ActivatedCovered <= ring.ActivatedExperts,
		"activated_covered(%d) <= activated_experts(%d)", ring.ActivatedCovered, ring.ActivatedExperts)

	if sh := rep.Shared; sh != nil {
		add("shared-refusals-agree", sh.Refusals == int64(ring.Refusals),
			"shared ledger refusals(%d) vs ring refusals(%d)", sh.Refusals, ring.Refusals)
		add("shared-page-in-bytes-agree", sh.PageInBytes == ring.PageInBytes,
			"shared ledger page_in_bytes(%d) vs ring page_in_bytes(%d)", sh.PageInBytes, ring.PageInBytes)
		add("shared-demands-bounded", sh.Demands <= int64(ring.Lookups),
			"demands(%d) <= lookups(%d) — prefetch hints are excluded from demands", sh.Demands, ring.Lookups)
		add("shared-serves-bounded", sh.DistinctServes <= sh.Demands,
			"distinct_serves(%d) <= demands(%d)", sh.DistinctServes, sh.Demands)
	}

	if ck := rep.Checkpoint; ck.Enabled && ck.BudgetBytes > 0 {
		add("checkpoint-peak-within-budget", ck.PeakBytes <= ck.BudgetBytes,
			"checkpoint peak_bytes(%d) <= budget_bytes(%d)", ck.PeakBytes, ck.BudgetBytes)
	}

	rc.OK = true
	for _, c := range rc.Checks {
		if !c.OK {
			rc.OK = false
			break
		}
	}
	return rc
}
