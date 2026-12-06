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
