package perfledger

import (
	"math"
	"testing"
)

func TestEffectiveLatencySummaryAndClamping(t *testing.T) {
	// Negative delta clamps to 0; unissued credit returns false.
	if d, ok := EffectiveLatencyDeltaMS(100, 0); ok || d != 0 {
		t.Fatalf("expected (0, false) for unissued credit, got (%v, %v)", d, ok)
	}
	if d, ok := EffectiveLatencyDeltaMS(950, 1000); !ok || d != 0 {
		t.Fatalf("expected (0, true) for negative skew delta, got (%v, %v)", d, ok)
	}

	records := []EffectiveLatencyRecord{
		// 10ms queue wait + 40ms server = 50ms effective
		{CreditIssuedNS: 1_000_000, RequestStartNS: 11_000_000, EndNS: 51_000_000},
		// 20ms queue wait + 80ms server = 100ms effective
		{CreditIssuedNS: 2_000_000, RequestStartNS: 22_000_000, EndNS: 102_000_000},
		// Errored record with credit: excluded from Effective, inflates Adjusted
		{CreditIssuedNS: 3_000_000, RequestStartNS: 13_000_000, EndNS: 30_000_000, Errored: true},
		// Unissued credit: excluded from all metrics
		{CreditIssuedNS: 0, RequestStartNS: 5_000_000, EndNS: 15_000_000},
	}

	got := SummarizeEffectiveLatency(records)
	if got.IssuedCount != 3 || got.UnissuedCount != 1 || got.ErrorCount != 1 {
		t.Fatalf("unexpected counts: %+v", got)
	}
	if got.Effective == nil || got.Effective.Count != 2 {
		t.Fatalf("expected 2 success samples in Effective, got %+v", got.Effective)
	}
	if math.Abs(got.Effective.AvgMS-75.0) > 1e-9 {
		t.Fatalf("expected Effective.AvgMS=75.0, got %v", got.Effective.AvgMS)
	}
	if got.QueueWait == nil || math.Abs(got.QueueWait.AvgMS-15.0) > 1e-9 {
		t.Fatalf("expected QueueWait.AvgMS=15.0, got %+v", got.QueueWait)
	}
	if got.Adjusted == nil || !math.IsInf(got.Adjusted.MaxMS, 1) {
		t.Fatalf("expected +Inf MaxMS in Adjusted, got %+v", got.Adjusted)
	}
}
