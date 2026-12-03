package perfledger

import (
	"math"
	"testing"
)

func TestAiperfMetrics20BoundedListMetricBatch(t *testing.T) {
	t.Run("no_replay_bounded_memory_and_parallel_merge", func(t *testing.T) {
		b1, err := NewBoundedListMetricBatch(0, ReplayCapability{SupportsPerRecordReplay: false})
		if err != nil {
			t.Fatalf("NewBoundedListMetricBatch(b1): %v", err)
		}
		b2, err := NewBoundedListMetricBatch(0, ReplayCapability{SupportsPerRecordReplay: false})
		if err != nil {
			t.Fatalf("NewBoundedListMetricBatch(b2): %v", err)
		}

		for i := 1; i <= 50; i++ {
			if err := b1.AddRecord([]float64{float64(i)}); err != nil {
				t.Fatalf("b1.AddRecord(%d): %v", i, err)
			}
		}
		for i := 51; i <= 100; i++ {
			if err := b2.AddRecord([]float64{float64(i)}); err != nil {
				t.Fatalf("b2.AddRecord(%d): %v", i, err)
			}
		}
		if err := b1.Merge(b2); err != nil {
			t.Fatalf("Merge: %v", err)
		}

		res, err := b1.Finalize()
		if err != nil {
			t.Fatalf("Finalize: %v", err)
		}
		if res.Count != 100 || res.Sum != 5050 || res.Min != 1 || res.Max != 100 {
			t.Fatalf("unexpected exact stats: %+v", res)
		}
		if math.Abs(res.Mean-50.5) > 1e-9 {
			t.Fatalf("Mean = %v, want 50.5", res.Mean)
		}
		if res.ReplayedValues != nil {
			t.Fatalf("expected nil ReplayedValues when SupportsPerRecordReplay=false, got %d", len(res.ReplayedValues))
		}
		if math.Abs(res.Percentiles.P50-50.5) > 1.5 {
			t.Fatalf("P50 = %v, want ~50.5", res.Percentiles.P50)
		}
	})

	t.Run("replay_enabled_retains_values_across_merge", func(t *testing.T) {
		b1, err := NewBoundedListMetricBatch(100, ReplayCapability{SupportsPerRecordReplay: true})
		if err != nil {
			t.Fatalf("NewBoundedListMetricBatch(b1): %v", err)
		}
		b2, err := NewBoundedListMetricBatch(100, ReplayCapability{SupportsPerRecordReplay: true})
		if err != nil {
			t.Fatalf("NewBoundedListMetricBatch(b2): %v", err)
		}
		if err := b1.AddRecord([]float64{10, 20}); err != nil {
			t.Fatalf("b1.AddRecord: %v", err)
		}
		if err := b2.AddRecord([]float64{30, 40}); err != nil {
			t.Fatalf("b2.AddRecord: %v", err)
		}
		if err := b1.Merge(b2); err != nil {
			t.Fatalf("Merge: %v", err)
		}
		res, err := b1.Finalize()
		if err != nil {
			t.Fatalf("Finalize: %v", err)
		}
		if len(res.ReplayedValues) != 4 {
			t.Fatalf("ReplayedValues len = %d, want 4", len(res.ReplayedValues))
		}
		if res.Count != 4 || res.Sum != 100 {
			t.Fatalf("unexpected count/sum: %+v", res)
		}
	})
}
