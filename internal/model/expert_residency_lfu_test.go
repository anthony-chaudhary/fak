package model

import (
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestExpertResidencyLFUDecayBeatsLRUOnRoutingJitter(t *testing.T) {
	const hot, cold = 2, 6
	weight := int64(q4kBlockBytes)
	trace := GenerateHotSetJitterTrace(hot, cold, weight, weight*int64(hot))

	report, err := ReplayExpertResidencyLFUDecay(trace, ExpertResidencyLFUOptions{})
	if err != nil {
		t.Fatalf("ReplayExpertResidencyLFUDecay: %v", err)
	}
	if !report.Oracle.Exact {
		t.Fatal("8-span jitter fixture unexpectedly used the approximate Belady fallback")
	}
	if report.LFUDecay.HitTokens != report.Oracle.HitTokens {
		t.Fatalf("LFU-decay hit bytes=%d, want Belady optimum %d", report.LFUDecay.HitTokens, report.Oracle.HitTokens)
	}
	if report.HitDelta <= 0 {
		t.Fatalf("HitDelta=%d, want value-aware strictly above LRU (%d vs %d)", report.HitDelta, report.LFUDecay.HitTokens, report.LRU.HitTokens)
	}
	if report.EvictionDelta <= 0 {
		t.Fatalf("EvictionDelta=%d, want value-aware to thrash less than LRU (%d vs %d)", report.EvictionDelta, report.LFUDecay.Evictions, report.LRU.Evictions)
	}
	if report.LFUDecay.Bypasses != cold {
		t.Fatalf("bypasses=%d, want one per cold one-off (%d)", report.LFUDecay.Bypasses, cold)
	}
	if report.LFUDecay.Evictions != 0 || report.LFUDecay.PageIns != hot {
		t.Fatalf("LFU-decay evictions/pageIns=%d/%d, want 0/%d", report.LFUDecay.Evictions, report.LFUDecay.PageIns, hot)
	}
	if report.LFUDecay.GoodDecisionRatio <= report.LRU.GoodDecisionRatio {
		t.Fatalf("LFU-decay good-decision ratio=%.4f, want > LRU %.4f", report.LFUDecay.GoodDecisionRatio, report.LRU.GoodDecisionRatio)
	}
	t.Logf("routing-jitter witness: LFU-decay hits=%d evict=%d bypass=%d gdr=%.3f | LRU hits=%d evict=%d gdr=%.3f | oracle=%d",
		report.LFUDecay.HitTokens, report.LFUDecay.Evictions, report.LFUDecay.Bypasses, report.LFUDecay.GoodDecisionRatio,
		report.LRU.HitTokens, report.LRU.Evictions, report.LRU.GoodDecisionRatio, report.Oracle.HitTokens)
}

func TestExpertResidencyLFUDecayReducesToLRUWhenWorkingSetFits(t *testing.T) {
	w := int64(q4kBlockBytes)
	trace := ExpertAccessTrace{
		Schema: ExpertReplayTraceSchema, Name: "fits-in-budget", Source: "deterministic-unit",
		BudgetBytes: 2 * w,
		Events: []ExpertAccessTraceEvent{
			{Layer: 0, Expert: 0, WeightBytes: w}, {Layer: 0, Expert: 1, WeightBytes: w},
			{Layer: 0, Expert: 0, WeightBytes: w}, {Layer: 0, Expert: 1, WeightBytes: w},
			{Layer: 0, Expert: 0, WeightBytes: w}, {Layer: 0, Expert: 1, WeightBytes: w},
		},
	}
	report, err := ReplayExpertResidencyLFUDecay(trace, ExpertResidencyLFUOptions{})
	if err != nil {
		t.Fatalf("ReplayExpertResidencyLFUDecay: %v", err)
	}
	if report.LFUDecay.HitTokens != report.LRU.HitTokens {
		t.Fatalf("LFU-decay hits=%d, want LRU-identical %d", report.LFUDecay.HitTokens, report.LRU.HitTokens)
	}
	if report.LFUDecay.Evictions != 0 || report.LRU.Evictions != 0 {
		t.Fatalf("evictions LFU/LRU=%d/%d, want 0/0 when the working set fits", report.LFUDecay.Evictions, report.LRU.Evictions)
	}
	if report.LFUDecay.Bypasses != 0 {
		t.Fatalf("bypasses=%d, want 0 when no eviction is ever forced", report.LFUDecay.Bypasses)
	}
}

func TestExpertResidencyLFUDecayNoBenefitWithoutReuse(t *testing.T) {
	w := int64(q4kBlockBytes)
	events := make([]ExpertAccessTraceEvent, 0, 6)
	for e := 0; e < 6; e++ {
		events = append(events, ExpertAccessTraceEvent{Layer: 0, Expert: e, WeightBytes: w})
	}
	trace := ExpertAccessTrace{
		Schema: ExpertReplayTraceSchema, Name: "no-reuse", Source: "deterministic-unit",
		BudgetBytes: 2 * w, Events: events,
	}
	report, err := ReplayExpertResidencyLFUDecay(trace, ExpertResidencyLFUOptions{})
	if err != nil {
		t.Fatalf("ReplayExpertResidencyLFUDecay: %v", err)
	}
	if report.LFUDecay.HitTokens != 0 || report.LRU.HitTokens != 0 {
		t.Fatalf("hits LFU/LRU=%d/%d, want 0/0 on a no-reuse trace", report.LFUDecay.HitTokens, report.LRU.HitTokens)
	}
	if report.HitDelta != 0 {
		t.Fatalf("HitDelta=%d, want 0: the value-aware policy earns no hit advantage without reuse", report.HitDelta)
	}
}

func TestExpertResidencyLFUDecayDeterministic(t *testing.T) {
	trace := GenerateHotSetJitterTrace(3, 5, int64(q4kBlockBytes), 0)
	first, err := ReplayExpertResidencyLFUDecay(trace, ExpertResidencyLFUOptions{DecayEveryAccesses: 8})
	if err != nil {
		t.Fatalf("ReplayExpertResidencyLFUDecay (first): %v", err)
	}
	second, err := ReplayExpertResidencyLFUDecay(trace, ExpertResidencyLFUOptions{DecayEveryAccesses: 8})
	if err != nil {
		t.Fatalf("ReplayExpertResidencyLFUDecay (second): %v", err)
	}
	if !reflect.DeepEqual(first, second) {
		t.Fatal("value-aware residency report changed for identical inputs")
	}
}

func TestExpertResidencyLFUDecayRejectsInvalidTrace(t *testing.T) {
	if _, err := ReplayExpertResidencyLFUDecay(ExpertAccessTrace{Schema: "wrong"}, ExpertResidencyLFUOptions{}); err == nil {
		t.Fatal("replay accepted a trace with the wrong schema")
	}
	if compute.KVEvictLRU == compute.KVEvictCostAware {
		t.Fatal("KV evict policy identities collapsed")
	}
}

func TestExpertResidencyLFUDecayGoodDecisionRatioNeverBeatsTheOracle(t *testing.T) {
	weight := int64(q4kBlockBytes)
	for _, tc := range []struct{ hot, cold int }{
		{2, 6}, {3, 4}, {4, 10}, {2, 1},
	} {
		trace := GenerateHotSetJitterTrace(tc.hot, tc.cold, weight, weight*int64(tc.hot))
		report, err := ReplayExpertResidencyLFUDecay(trace, ExpertResidencyLFUOptions{})
		if err != nil {
			t.Fatalf("hot=%d cold=%d: ReplayExpertResidencyLFUDecay: %v", tc.hot, tc.cold, err)
		}
		if report.Oracle.Exact == false {
			t.Fatalf("hot=%d cold=%d: expected the exact oracle path for %d spans", tc.hot, tc.cold, tc.hot+tc.cold)
		}
		if report.LFUDecay.GoodDecisionRatio > 1 {
			t.Fatalf("hot=%d cold=%d: value-aware GoodDecisionRatio=%.4f exceeds the offline optimum "+
				"(%d hits vs oracle %d); the policy can bypass a miss, so it must be scored against "+
				"the admission-control oracle, not the demand-paging one",
				tc.hot, tc.cold, report.LFUDecay.GoodDecisionRatio, report.LFUDecay.HitTokens, report.Oracle.HitTokens)
		}
		if report.LRU.GoodDecisionRatio > 1 {
			t.Fatalf("hot=%d cold=%d: LRU GoodDecisionRatio=%.4f exceeds the offline optimum (%d vs %d)",
				tc.hot, tc.cold, report.LRU.GoodDecisionRatio, report.LRU.HitTokens, report.Oracle.HitTokens)
		}
	}
}
