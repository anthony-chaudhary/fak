package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"

	"github.com/anthony-chaudhary/fak/internal/mathx"
)

// hysteresisMarginDescriptor is the human-readable admit rule, mirrored from colibri tier.h.
const hysteresisMarginDescriptor = "hot > victim + victim/4 + 4"

// defaultDecayEveryAccesses is the LFU-decay pass interval when the caller leaves it unset.
const defaultDecayEveryAccesses = 16

type ExpertResidencyLFUOptions struct {
	DecayEveryAccesses int
}

type ExpertResidencyPolicyRow struct {
	HitTokens         int     `json:"hit_tokens"`
	AccessTokens      int     `json:"access_tokens"`
	PageIns           int     `json:"page_ins"`
	Evictions         int     `json:"evictions"`
	Bypasses          int     `json:"bypasses"`
	EvictionsPerHit   float64 `json:"evictions_per_hit"`
	GoodDecisionRatio float64 `json:"good_decision_ratio"`
}

type ExpertResidencyLFUReport struct {
	Name               string                       `json:"name"`
	Source             string                       `json:"source"`
	BudgetBytes        int64                        `json:"budget_bytes"`
	DecayEveryAccesses int                          `json:"decay_every_accesses"`
	HysteresisMargin   string                       `json:"hysteresis_margin"`
	LFUDecay           ExpertResidencyPolicyRow     `json:"lfu_decay"`
	LRU                compute.KVReplayResult       `json:"lru"`
	Oracle             compute.KVReplayOracleResult `json:"oracle"`
	// EvictionDelta = LRU.Evictions - LFUDecay.Evictions (positive = value-aware thrashes less).
	EvictionDelta int `json:"eviction_delta"`
	// HitDelta = LFUDecay.HitTokens - LRU.HitTokens (>=0 = no hit regression vs LRU).
	HitDelta       int `json:"hit_delta"`
	UnsizedTouches int `json:"unsized_touches,omitempty"`
}

func ReplayExpertResidencyLFUDecay(trace ExpertAccessTrace, opts ExpertResidencyLFUOptions) (ExpertResidencyLFUReport, error) {
	events, err := trace.replayEvents()
	if err != nil {
		return ExpertResidencyLFUReport{}, err
	}
	budget, err := replayInt(trace.BudgetBytes, "budget_bytes")
	if err != nil {
		return ExpertResidencyLFUReport{}, err
	}
	decayEvery := opts.DecayEveryAccesses
	if decayEvery <= 0 {
		decayEvery = defaultDecayEveryAccesses
	}

	oracle := compute.BeladyKVReplayBypassOracle(events, budget)
	lru := compute.ReplayKVCacheResult(events, budget, compute.KVEvictLRU)
	lru.GoodDecisionRatio = mathx.AgainstOracle(lru.HitTokens, oracle.HitTokens)
	row := simulateLFUDecayResidency(events, budget, decayEvery)
	row.GoodDecisionRatio = mathx.AgainstOracle(row.HitTokens, oracle.HitTokens)

	return ExpertResidencyLFUReport{
		Name: trace.Name, Source: trace.Source, BudgetBytes: trace.BudgetBytes,
		DecayEveryAccesses: decayEvery, HysteresisMargin: hysteresisMarginDescriptor,
		LFUDecay: row, LRU: lru, Oracle: oracle,
		EvictionDelta:  lru.Evictions - row.Evictions,
		HitDelta:       row.HitTokens - lru.HitTokens,
		UnsizedTouches: trace.UnsizedTouches,
	}, nil
}

func simulateLFUDecayResidency(events []compute.KVReplayEvent, budget, decayEvery int) ExpertResidencyPolicyRow {
	return simulateHeatResidency(events, budget, decayEvery, true)
}

func simulateHeatResidency(events []compute.KVReplayEvent, budget, decayEvery int, hysteresis bool) ExpertResidencyPolicyRow {
	heat := map[int]int{}
	resident := map[int]int{} // spanID -> tokens
	lastUsed := map[int]uint64{}
	residentTokens := 0
	var clock uint64
	var row ExpertResidencyPolicyRow
	accesses := 0

	// coldestVictim returns the resident span the policy would evict first, or -1 if none.
	coldestVictim := func() int {
		victim := -1
		var vHeat int
		var vLast uint64
		for id := range resident {
			h, lu := heat[id], lastUsed[id]
			switch {
			case victim == -1, h < vHeat, h == vHeat && lu < vLast,
				h == vHeat && lu == vLast && id < victim:
				victim, vHeat, vLast = id, h, lu
			}
		}
		return victim
	}

	for _, ev := range events {
		if ev.Tokens <= 0 {
			continue
		}
		accesses++
		if decayEvery > 0 && accesses%decayEvery == 0 {
			for id := range heat {
				heat[id] >>= 1
			}
		}
		row.AccessTokens += ev.Tokens
		clock++
		heat[ev.SpanID]++ // colibri increments the heat counter on every touch, resident or not.

		if _, ok := resident[ev.SpanID]; ok {
			row.HitTokens += ev.Tokens
			lastUsed[ev.SpanID] = clock
			continue
		}
		if ev.Tokens > budget {
			continue // larger than the whole ring: a permanent miss, never resident.
		}
		if residentTokens+ev.Tokens > budget {
			if hysteresis {
				victim := coldestVictim()
				vHeat := heat[victim]
				if heat[ev.SpanID] <= vHeat+vHeat/4+4 {
					row.Bypasses++ // newcomer not decisively hotter: decline to thrash the hot set.
					continue
				}
			}
			for residentTokens+ev.Tokens > budget && len(resident) > 0 {
				vid := coldestVictim()
				residentTokens -= resident[vid]
				delete(resident, vid)
				delete(lastUsed, vid)
				// heat[vid] is intentionally retained as shadow/ghost heat.
				row.Evictions++
			}
		}
		resident[ev.SpanID] = ev.Tokens
		lastUsed[ev.SpanID] = clock
		residentTokens += ev.Tokens
		row.PageIns++
	}
	row.EvictionsPerHit = residencyEvictionsPerHit(row.Evictions, row.HitTokens)
	return row
}

func ratioAgainstOracle(hitTokens, oracleHitTokens int) float64 {
	return mathx.AgainstOracle(hitTokens, oracleHitTokens)
}

func residencyEvictionsPerHit(evictions, hitTokens int) float64 {
	if hitTokens <= 0 {
		if evictions == 0 {
			return 0
		}
		return float64(evictions) // undefined ratio surfaced as the raw eviction count.
	}
	return float64(evictions) / float64(hitTokens)
}

func GenerateHotSetJitterTrace(hotExperts, coldOneOffs int, weightBytes, budgetBytes int64) ExpertAccessTrace {
	if hotExperts < 1 {
		hotExperts = 2
	}
	if coldOneOffs < 1 {
		coldOneOffs = 6
	}
	if weightBytes <= 0 {
		weightBytes = q4kBlockBytes
	}
	if budgetBytes <= 0 {
		budgetBytes = weightBytes * int64(hotExperts)
	}
	events := make([]ExpertAccessTraceEvent, 0, hotExperts*2+coldOneOffs*(hotExperts+1))
	touchHot := func() {
		for e := 0; e < hotExperts; e++ {
			events = append(events, ExpertAccessTraceEvent{Layer: 0, Expert: e, WeightBytes: weightBytes})
		}
	}
	// Warm the hot set so it accumulates heat before the jitter starts.
	touchHot()
	touchHot()
	// Each cold one-off (ids past the hot range) is a single touch, followed by a hot re-touch.
	for c := 0; c < coldOneOffs; c++ {
		events = append(events, ExpertAccessTraceEvent{Layer: 0, Expert: hotExperts + c, WeightBytes: weightBytes})
		touchHot()
	}
	return ExpertAccessTrace{
		Schema: ExpertReplayTraceSchema, Name: "hot-set-plus-routing-jitter",
		Source:      fmt.Sprintf("synthetic-hysteresis-fixture hot=%d cold=%d", hotExperts, coldOneOffs),
		BudgetBytes: budgetBytes, Events: events,
	}
}
