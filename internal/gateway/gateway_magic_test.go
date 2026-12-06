package gateway

import (
	"testing"
	"time"
)

func TestScalarConfigValidateBoundaries(t *testing.T) {
	valid := ScalarConfig{
		CompletionDeadlineMs:    maxCompletionDeadlineMs,
		StreamProgressTimeoutMs: minStreamProgressTimeoutMs,
		MaxWaitingSeqs:          maxWaitingSeqsCeiling,
		CompactHistoryBudget:    maxCompactHistoryBudgetTokens,
		CompactAnchorHead:       1,
		LogLevel:                "info",
	}
	if err := valid.Validate(); err != nil {
		t.Fatalf("expected valid config, got %v", err)
	}

	invalid := []ScalarConfig{
		{CompletionDeadlineMs: maxCompletionDeadlineMs + 1},
		{StreamProgressTimeoutMs: minStreamProgressTimeoutMs - 1},
		{StreamProgressTimeoutMs: maxStreamProgressTimeoutMs + 1},
		{MaxWaitingSeqs: maxWaitingSeqsCeiling + 1},
		{CompactHistoryBudget: -1},
		{CompactHistoryBudget: maxCompactHistoryBudgetTokens + 1},
	}
	for i, cfg := range invalid {
		if err := cfg.Validate(); err == nil {
			t.Fatalf("case %d: expected validation error", i)
		}
	}

	var srv Server
	if got := srv.VersionedConfig().Config.MaxWaitingSeqs; got != defaultMaxWaitingSeqs {
		t.Fatalf("default MaxWaitingSeqs = %d, want %d", got, defaultMaxWaitingSeqs)
	}
}

func TestDemandUsageDefaultsAndThresholds(t *testing.T) {
	def := DefaultDemandUsageConfig()
	if def.RequestsPerGPU != 4 || def.KVUtilTarget != 0.75 || def.MaxClusterGPUs != 8 || def.StandbyCostRatio != 0.05 {
		t.Fatalf("unexpected DefaultDemandUsageConfig: %+v", def)
	}
	m := NewDemandUsageMapper(DemandUsageConfig{StandbyCostRatio: -1})
	if m.cfg != def {
		t.Fatalf("normalized cfg = %+v, want %+v", m.cfg, def)
	}

	var b IdleGapBuckets
	bucketIdleGap(&b, idleGapActiveThreshold-time.Millisecond)
	bucketIdleGap(&b, idleGapActiveThreshold)
	bucketIdleGap(&b, idleGapShortThreshold)
	bucketIdleGap(&b, idleGapWarmThreshold)
	bucketIdleGap(&b, idleGapNVMeThreshold)
	if b.Under5s != 1 || b.From5sTo60s != 1 || b.From60sTo5m != 1 || b.From5mTo30m != 1 || b.Over30m != 1 {
		t.Fatalf("unexpected buckets: %+v", b)
	}

	if got := chooseDormancyRung(1, idleGapNVMeThreshold); got != "R0_ACTIVE" {
		t.Fatalf("recMin=1 got %q, want R0_ACTIVE", got)
	}
	if got := chooseDormancyRung(0, idleGapActiveThreshold-time.Second); got != "R0_ACTIVE" {
		t.Fatalf("sub-active gap got %q, want R0_ACTIVE", got)
	}
	if got := chooseDormancyRung(0, idleGapWarmThreshold-time.Second); got != "R1_VMM_STANDBY" {
		t.Fatalf("warm gap got %q, want R1_VMM_STANDBY", got)
	}
	if got := chooseDormancyRung(0, idleGapNVMeThreshold-time.Second); got != "R2_NVME_SNAPSHOT" {
		t.Fatalf("nvme gap got %q, want R2_NVME_SNAPSHOT", got)
	}
	if got := chooseDormancyRung(0, idleGapNVMeThreshold); got != "R3_COLD_PARKED" {
		t.Fatalf("cold gap got %q, want R3_COLD_PARKED", got)
	}
}

func TestResidencyAndFleetMagicDefaults(t *testing.T) {
	skew := DefaultSkewThreshold()
	if skew.AbsLoad != defaultSkewAbsLoad || skew.RelLoad != defaultSkewRelLoad {
		t.Fatalf("DefaultSkewThreshold() = %+v, want abs=%d rel=%v", skew, defaultSkewAbsLoad, defaultSkewRelLoad)
	}

	now := time.Unix(1_700_000_000, 0)
	pol := NewCacheAwarePolicy(nil, SkewThreshold{}).WithClock(func() time.Time { return now })
	if pol.index.capacity != defaultResidencyCapacityPerWorker {
		t.Fatalf("default residency capacity = %d, want %d", pol.index.capacity, defaultResidencyCapacityPerWorker)
	}
	if pol.affinityTTL != defaultAffinityTTL {
		t.Fatalf("default affinityTTL = %v, want %v", pol.affinityTTL, defaultAffinityTTL)
	}

	pol.WithAffinityTTL(0)
	pol.SetAffinity("session-1", "w0")
	now = now.Add(defaultAffinityTTL - time.Second)
	if w, ok := pol.GetAffinity("session-1"); !ok || w != "w0" {
		t.Fatalf("GetAffinity before defaultAffinityTTL = (%q, %v), want (w0, true)", w, ok)
	}
	now = now.Add(2 * time.Second)
	if _, ok := pol.GetAffinity("session-1"); ok {
		t.Fatalf("expected affinity expiry after defaultAffinityTTL")
	}

	if got := pol.affinityEvictBudget(64); got != minAffinityEvictBudget {
		t.Fatalf("min affinityEvictBudget = %d, want %d", got, minAffinityEvictBudget)
	}
	if got := pol.affinityEvictBudget(100_000); got != maxAffinityEvictBudget {
		t.Fatalf("max affinityEvictBudget = %d, want %d", got, maxAffinityEvictBudget)
	}

	spec := DefaultKVFleetWorkloadSpec()
	if spec.Instances != defaultKVFleetInstances || spec.CapPerInstance != defaultKVFleetCapPerInstance ||
		spec.PrefixFamilies != defaultKVFleetPrefixFamilies || spec.HotWeight != defaultKVFleetHotWeight {
		t.Fatalf("DefaultKVFleetWorkloadSpec() = %+v", spec)
	}
}
