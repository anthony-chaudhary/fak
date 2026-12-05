package gateway

import (
	"testing"
	"time"
)

func TestRecordCacheCreationTierSplitObservesThe5mTier(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.recordCacheCreationTierSplit(300, false, false)
	m.recordCacheCreationTierSplit(700, false, false)

	sum := m.adjudicationSummary()
	if sum.CacheCreationTokensTierObserved != 1000 {
		t.Fatalf("CacheCreationTokensTierObserved = %d, want 1000 — an observed 5m tier is still an observation", sum.CacheCreationTokensTierObserved)
	}
	if sum.CacheCreationTokensUpgraded != 0 {
		t.Fatalf("CacheCreationTokensUpgraded = %d, want 0 on an all-5m session", sum.CacheCreationTokensUpgraded)
	}
	if sum.CacheCreationTokensHeadOnly != 0 || sum.CacheCreationTokensMessagePrefix != 0 {
		t.Fatalf("5m writes leaked into the upgrade arms: head %d, message prefix %d",
			sum.CacheCreationTokensHeadOnly, sum.CacheCreationTokensMessagePrefix)
	}
}

func TestRecordCacheCreationTierSplitObservedSpanCoversBothTiers(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.recordCacheCreationTierSplit(300, false, false) // 5m
	m.recordCacheCreationTierSplit(700, true, false)  // 1h, head only
	m.recordCacheCreationTierSplit(500, true, true)   // 1h, message prefix
	m.recordCacheCreationTierSplit(0, true, true)     // no write: nothing to observe
	m.recordCacheCreationTierSplit(-42, false, false) // guard: a negative counter is not an observation

	sum := m.adjudicationSummary()
	if sum.CacheCreationTokensTierObserved != 1500 {
		t.Fatalf("CacheCreationTokensTierObserved = %d, want 1500 (300 at 5m + 1200 at 1h)", sum.CacheCreationTokensTierObserved)
	}
	if sum.CacheCreationTokensUpgraded != 1200 {
		t.Fatalf("CacheCreationTokensUpgraded = %d, want 1200", sum.CacheCreationTokensUpgraded)
	}
	if sum.CacheCreationTokensUpgraded > sum.CacheCreationTokensTierObserved {
		t.Fatalf("upgraded %d exceeds observed %d — the 1h split must stay a subset of what was observed",
			sum.CacheCreationTokensUpgraded, sum.CacheCreationTokensTierObserved)
	}
	if sum.CacheCreationTokensHeadOnly != 700 || sum.CacheCreationTokensMessagePrefix != 500 {
		t.Fatalf("upgrade arms = head %d, message prefix %d; want 700/500",
			sum.CacheCreationTokensHeadOnly, sum.CacheCreationTokensMessagePrefix)
	}
}

func TestRecordCacheCreationTierSplitNilMetricsIsInert(t *testing.T) {
	var m *gatewayMetrics
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("nil metrics panicked: %v", r)
		}
	}()
	m.recordCacheCreationTierSplit(100, false, false)
	m.recordCacheCreationTierSplit(100, true, true)
}
