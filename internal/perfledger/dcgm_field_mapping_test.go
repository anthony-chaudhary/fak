package perfledger

import (
	"math"
	"testing"
)

func TestAIPerfMetrics22NormalizeScalingAndDedup(t *testing.T) {
	samples := []DCGMPromSample{
		{MetricName: "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION", GPU: "0", UUID: "gpu-0", TimestampMS: 1000, Value: 2_000_000_000}, // 2 MJ
		{MetricName: "DCGM_FI_DEV_FB_USED", GPU: "0", UUID: "gpu-0", TimestampMS: 1000, Value: 1000},                           // 1.048576 GB
		{MetricName: "DCGM_FI_PROF_SM_ACTIVE", GPU: "0", UUID: "gpu-0", TimestampMS: 1000, Value: 0.75},                        // 75%
		// Duplicate scrape at same timestamp -> skipped
		{MetricName: "DCGM_FI_PROF_SM_ACTIVE", GPU: "0", UUID: "gpu-0", TimestampMS: 1000, Value: 0.99},
		// Non-finite -> skipped
		{MetricName: "DCGM_FI_DEV_GPU_UTIL", GPU: "0", UUID: "gpu-0", TimestampMS: 1000, Value: math.NaN()},
		{MetricName: "DCGM_FI_DEV_POWER_USAGE", GPU: "0", UUID: "gpu-0", TimestampMS: 1000, Value: math.Inf(1)},
		// Unknown metric -> skipped
		{MetricName: "DCGM_UNKNOWN_METRIC", GPU: "0", UUID: "gpu-0", TimestampMS: 1000, Value: 42},
	}

	got := NormalizeDCGMPromSamples(samples)
	if len(got) != 3 {
		t.Fatalf("expected 3 normalized points, got %d: %+v", len(got), got)
	}
	if got[0].FieldName != "energy_consumption_mj" || got[0].Unit != "MJ" || math.Abs(got[0].Value-2.0) > 1e-9 {
		t.Fatalf("unexpected energy point: %+v", got[0])
	}
	if got[1].FieldName != "gpu_memory_used_gb" || got[1].Unit != "GB" || math.Abs(got[1].Value-1.048576) > 1e-9 {
		t.Fatalf("unexpected memory point: %+v", got[1])
	}
	if got[2].FieldName != "sm_active_pct" || got[2].Unit != "%" || math.Abs(got[2].Value-75.0) > 1e-9 {
		t.Fatalf("unexpected sm_active point: %+v", got[2])
	}
}

func TestAIPerfMetrics22LookupSpec(t *testing.T) {
	spec, ok := LookupDCGMFieldSpec("DCGM_FI_PROF_SM_OCCUPANCY")
	if !ok || spec.FieldName != "sm_occupancy_pct" || spec.ScaleFactor != 100.0 {
		t.Fatalf("unexpected spec lookup: ok=%v spec=%+v", ok, spec)
	}
	if _, ok := LookupDCGMFieldSpec("NOT_A_DCGM_METRIC"); ok {
		t.Fatalf("expected false for unknown DCGM metric")
	}
}
