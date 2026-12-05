package model

import (
	"fmt"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

type ExpertRingEvictPolicy int

const (
	ExpertRingEvictLRU ExpertRingEvictPolicy = iota
	ExpertRingEvictValueAware
)

// String names the policy for a report or a log line.
func (p ExpertRingEvictPolicy) String() string {
	switch p {
	case ExpertRingEvictValueAware:
		return "value-aware"
	default:
		return "lru"
	}
}

func (p ExpertRingEvictPolicy) valid() bool {
	return p == ExpertRingEvictLRU || p == ExpertRingEvictValueAware
}

type ExpertRingPolicySwapReceipt struct {
	Changed            bool                  `json:"changed"`
	PreviousPolicy     ExpertRingEvictPolicy `json:"previous_policy"`
	Policy             ExpertRingEvictPolicy `json:"policy"`
	PreviousGeneration uint64                `json:"previous_generation"`
	PolicyGeneration   uint64                `json:"policy_generation"`
	PriorStats         ExpertRingStats       `json:"prior_stats"`
	PriorTrace         ExpertAccessTrace     `json:"prior_trace"`
}

func (r *pagedRing) swapPolicy(policy ExpertRingEvictPolicy) (ExpertRingPolicySwapReceipt, error) {
	if !policy.valid() {
		return ExpertRingPolicySwapReceipt{}, fmt.Errorf("expert ring: unknown eviction policy %d", policy)
	}
	receipt := ExpertRingPolicySwapReceipt{
		PreviousPolicy:     r.policy,
		Policy:             r.policy,
		PreviousGeneration: r.policyGeneration,
		PolicyGeneration:   r.policyGeneration,
		PriorStats:         r.stats(),
		PriorTrace:         r.traceSnapshot(),
	}
	if policy == r.policy {
		return receipt, nil
	}
	r.policy = policy
	r.policyGeneration++
	r.heat = nil
	r.lastUse = nil
	r.clock = 0
	r.accesses = 0
	r.trace = nil
	r.traceDropped = 0
	receipt.Changed = true
	receipt.Policy = policy
	receipt.PolicyGeneration = r.policyGeneration
	return receipt, nil
}

func (s *Session) SwapExpertRingEvictPolicy(policy ExpertRingEvictPolicy) (ExpertRingPolicySwapReceipt, error) {
	if s == nil || s.expertRing == nil {
		return ExpertRingPolicySwapReceipt{}, fmt.Errorf("expert ring: not enabled")
	}
	done := s.ringEnter(s.expertRing)
	defer done()
	return s.expertRing.swapPolicy(policy)
}

const expertRingDecayEveryAccesses = defaultDecayEveryAccesses

const expertRingTraceLimit = 1 << 16

func (r *pagedRing) noteAccess(id polymodel.ModelID) {
	r.clock++
	if r.lastUse == nil {
		r.lastUse = map[polymodel.ModelID]uint64{}
	}
	r.lastUse[id] = r.clock
	if r.policy == ExpertRingEvictLRU || r.prefetching {
		return
	}
	if r.heat == nil {
		r.heat = map[polymodel.ModelID]int{}
	}
	r.accesses++
	if r.accesses%expertRingDecayEveryAccesses == 0 {
		for k := range r.heat {
			r.heat[k] >>= 1
		}
	}
	r.heat[id]++ // counted on a hit AND a miss, exactly as the simulation counts a touch
}

func (r *pagedRing) evictForPolicy(weightBytes int64) {
	if r.policy == ExpertRingEvictLRU || weightBytes <= 0 {
		return
	}
	budget := r.pool.Budget()
	if weightBytes > budget || weightBytes <= budget-r.pool.Used() {
		return
	}
	victims, ok := r.victimsByHeat(budget - weightBytes)
	if !ok {
		return // no set of unpinned residents makes room; leave the ring untouched
	}
	for _, id := range victims {
		if h, live := r.resident[id]; live {
			r.discardStaged(id)
			r.be.Free(h)
			delete(r.resident, id)
		}
		r.pool.Evict(id)
		delete(r.lastUse, id)
		r.evict++
	}
}

func (r *pagedRing) victimsByHeat(target int64) ([]polymodel.ModelID, bool) {
	ids := make([]polymodel.ModelID, 0, len(r.resident))
	for id := range r.resident {
		if m, ok := r.pool.Get(id); ok && m.Pinned {
			continue // durable pin (R2) or a live hold span — never a victim
		}
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool {
		hi, hj := r.heat[ids[i]], r.heat[ids[j]]
		if hi != hj {
			return hi < hj
		}
		ui, uj := r.lastUse[ids[i]], r.lastUse[ids[j]]
		if ui != uj {
			return ui < uj
		}
		return ids[i] < ids[j]
	})
	used := r.pool.Used()
	for n, id := range ids {
		if used <= target {
			return ids[:n], true
		}
		if m, ok := r.pool.Get(id); ok {
			used -= m.WeightBytes
		}
	}
	if used <= target {
		return ids, true
	}
	return nil, false
}

func (r *pagedRing) observeTrace(layer, expert int, weightBytes int64) {
	if r == nil || weightBytes <= 0 || layer < 0 || expert < 0 {
		return
	}
	if n := len(r.trace); n > 0 {
		if last := &r.trace[n-1]; last.Layer == layer && last.Expert == expert {
			last.WeightBytes += weightBytes
			return
		}
	}
	if len(r.trace) >= expertRingTraceLimit {
		r.traceDropped++
		return
	}
	r.trace = append(r.trace, ExpertAccessTraceEvent{Layer: layer, Expert: expert, WeightBytes: weightBytes})
}

func (s *Session) ExpertRingTrace() ExpertAccessTrace {
	if s == nil || s.expertRing == nil {
		return ExpertAccessTrace{}
	}
	r := s.expertRing
	done := s.ringEnter(r)
	defer done()
	return r.traceSnapshot()
}

// traceSnapshot copies a policy epoch. The caller holds the shared-ring mutex when applicable.
func (r *pagedRing) traceSnapshot() ExpertAccessTrace {
	type key struct{ layer, expert int }
	size := map[key]int64{}
	for _, e := range r.trace {
		if k := (key{e.Layer, e.Expert}); e.WeightBytes > size[k] {
			size[k] = e.WeightBytes
		}
	}
	events := make([]ExpertAccessTraceEvent, len(r.trace))
	for i, e := range r.trace {
		events[i] = ExpertAccessTraceEvent{Layer: e.Layer, Expert: e.Expert, WeightBytes: size[key{e.Layer, e.Expert}]}
	}
	return ExpertAccessTrace{
		Schema:           ExpertReplayTraceSchema,
		Name:             "observed-expert-ring",
		Source:           fmt.Sprintf("paged-ring policy=%s budget_bytes=%d", r.policy, r.budget()),
		Policy:           r.policy,
		PolicyGeneration: r.policyGeneration,
		BudgetBytes:      r.budget(),
		Events:           events,
		UnsizedTouches:   r.traceDropped,
	}
}

type ExpertRingEvictDecision struct {
	Policy                     ExpertRingEvictPolicy `json:"policy"`
	Promoted                   bool                  `json:"promoted"`
	Reason                     string                `json:"reason"`
	EvictionDelta              int                   `json:"eviction_delta"`
	HitDelta                   int                   `json:"hit_delta"`
	LRUGoodDecisionRatio       float64               `json:"lru_good_decision_ratio"`
	CandidateGoodDecisionRatio float64               `json:"candidate_good_decision_ratio"`
}

func SelectExpertRingEvictPolicy(trace ExpertAccessTrace, opts ExpertResidencyLFUOptions) (ExpertRingEvictPolicy, ExpertRingEvictDecision, error) {
	events, err := trace.replayEvents()
	if err == nil {
		var budget int
		if budget, err = replayInt(trace.BudgetBytes, "budget_bytes"); err == nil {
			return decideExpertRingEvictPolicy(events, budget, opts)
		}
	}
	return ExpertRingEvictLRU, ExpertRingEvictDecision{
		Policy: ExpertRingEvictLRU, Reason: "trace not replayable: " + err.Error(),
	}, err
}

func decideExpertRingEvictPolicy(events []compute.KVReplayEvent, budget int, opts ExpertResidencyLFUOptions) (ExpertRingEvictPolicy, ExpertRingEvictDecision, error) {
	decayEvery := opts.DecayEveryAccesses
	if decayEvery <= 0 {
		decayEvery = expertRingDecayEveryAccesses
	}
	oracle := compute.BeladyKVReplayOracle(events, budget)
	lru := compute.ReplayKVCacheMulti(events, budget, compute.KVEvictLRU)[compute.KVEvictLRU]
	cand := simulateHeatResidency(events, budget, decayEvery, false)
	cand.GoodDecisionRatio = ratioAgainstOracle(cand.HitTokens, oracle.HitTokens)

	d := ExpertRingEvictDecision{
		Policy:                     ExpertRingEvictLRU,
		EvictionDelta:              lru.Evictions - cand.Evictions,
		HitDelta:                   cand.HitTokens - lru.HitTokens,
		LRUGoodDecisionRatio:       lru.GoodDecisionRatio,
		CandidateGoodDecisionRatio: cand.GoodDecisionRatio,
	}
	switch {
	case d.HitDelta < 0:
		d.Reason = fmt.Sprintf("hit regression: candidate is %d hit tokens behind LRU", -d.HitDelta)
	case d.EvictionDelta <= 0:
		d.Reason = fmt.Sprintf("no eviction win: delta %d (needs > 0)", d.EvictionDelta)
	default:
		d.Policy, d.Promoted = ExpertRingEvictValueAware, true
		d.Reason = fmt.Sprintf("%d fewer evictions with no hit regression (good-decision ratio %.3f vs LRU %.3f)",
			d.EvictionDelta, d.CandidateGoodDecisionRatio, d.LRUGoodDecisionRatio)
	}
	return d.Policy, d, nil
}

func (s *Session) SelectExpertRingEvictPolicy(opts ExpertResidencyLFUOptions) (ExpertRingEvictPolicy, ExpertRingEvictDecision, error) {
	return SelectExpertRingEvictPolicy(s.ExpertRingTrace(), opts)
}

type BatchAwareExpertCachePolicy struct {
	Enabled       bool
	PerStreamGain float64 // marginal hot-set gain per extra admitted stream
	MaxScale      float64 // ceiling on the multiplier so the hot-set cannot swallow the ring
}

const DefaultBatchAwarePerStreamGain = 0.12

const maxInt64AsFloat = float64(9223372036854775807)

func (p BatchAwareExpertCachePolicy) BatchScale(batch int) float64 {
	if !p.Enabled || batch <= 1 {
		return 1.0
	}
	gain := p.PerStreamGain
	if gain <= 0 {
		gain = DefaultBatchAwarePerStreamGain
	}
	maxScale := p.MaxScale
	if maxScale < 1 {
		maxScale = 1
	}
	scale := 1.0 + float64(batch-1)*gain
	if scale > maxScale {
		scale = maxScale
	}
	return scale
}

func BatchAwareHotSetBytes(base int64, batch int, policy BatchAwareExpertCachePolicy) int64 {
	if base <= 0 || batch <= 1 || !policy.Enabled {
		return base
	}
	scale := policy.BatchScale(batch)
	if scale <= 1 {
		return base
	}
	if scaled := float64(base) * scale; scaled >= maxInt64AsFloat {
		return int64(9223372036854775807)
	}
	if out := int64(float64(base) * scale); out > base {
		return out
	}
	return base
}

type BatchAwarePolicyReceipt struct {
	Enabled               bool    `json:"enabled"`
	Batch                 int     `json:"batch"`
	Scale                 float64 `json:"scale"`
	BaseBudgetBytes       int64   `json:"base_budget_bytes"`
	EffectiveBudgetBytes  int64   `json:"effective_budget_bytes"`
	PrefetchDepthBase     int     `json:"prefetch_depth_base"`
	PrefetchDepthBatch    int     `json:"prefetch_depth_batch"`
	ActivatedCoveredBase  int     `json:"activated_covered_base"`
	ActivatedCoveredBatch int     `json:"activated_covered_batch"`
	HitRateBase           float64 `json:"hit_rate_base"`
	HitRateBatch          float64 `json:"hit_rate_batch"`
	HitRateDelta          float64 `json:"hit_rate_delta"`
}

// batchAwareHitRate is Hits/(Hits+PageIns) for a ring snapshot; 0 when nothing was admitted.
func batchAwareHitRate(s ExpertRingStats) float64 {
	den := s.Hits + s.PageIns
	if den <= 0 {
		return 0
	}
	return float64(s.Hits) / float64(den)
}

func (s *Session) BatchAwareReceipt() BatchAwarePolicyReceipt {
	if s == nil || !s.ExpertRingBatchAware.Enabled {
		return BatchAwarePolicyReceipt{}
	}
	st := s.ExpertRing()
	base := st.BudgetBytes
	effective := BatchAwareHotSetBytes(base, s.ExpertAdmittedBatch, s.ExpertRingBatchAware)
	rate := batchAwareHitRate(st)

	depthBase, depthBatch := st.ActivatedCovered, st.ActivatedCovered
	if st.PageIns > 0 {
		if avg := 3 * st.PageInBytes / int64(st.PageIns); avg > 0 {
			depthBase = int(base / avg)
			depthBatch = int(effective / avg)
		}
	}
	return BatchAwarePolicyReceipt{
		Enabled:               true,
		Batch:                 s.ExpertAdmittedBatch,
		Scale:                 s.ExpertRingBatchAware.BatchScale(s.ExpertAdmittedBatch),
		BaseBudgetBytes:       base,
		EffectiveBudgetBytes:  effective,
		PrefetchDepthBase:     depthBase,
		PrefetchDepthBatch:    depthBatch,
		ActivatedCoveredBase:  st.ActivatedCovered,
		ActivatedCoveredBatch: st.ActivatedCovered,
		HitRateBase:           rate,
		HitRateBatch:          rate,
		HitRateDelta:          0,
	}
}
