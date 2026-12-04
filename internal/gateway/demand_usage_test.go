package gateway

import (
	"testing"
	"time"
)

func TestDemandUsageMapperDiurnalMidTierWorkload(t *testing.T) {
	m := NewDemandUsageMapper(DemandUsageConfig{
		RequestsPerGPU:   4,
		KVUtilTarget:     0.75,
		MaxClusterGPUs:   8,
		StandbyCostRatio: 0.05,
	})
	t0 := time.Unix(1_700_000_000, 0)

	m.Observe(t0, DemandSample{ActiveGPUs: 1, StandbyGPUs: 1, InFlightRequests: 4, KVUtilization: 0.50})
	m.Observe(t0.Add(4*time.Hour), DemandSample{ActiveGPUs: 2, StandbyGPUs: 0, InFlightRequests: 7, KVUtilization: 0.65})
	m.Observe(t0.Add(8*time.Hour), DemandSample{ActiveGPUs: 0, StandbyGPUs: 1, InFlightRequests: 0, QueueDepth: 0})

	rep := m.Report(t0.Add(24 * time.Hour))
	if rep.WindowSeconds != 24*3600 {
		t.Fatalf("WindowSeconds = %v, want %v", rep.WindowSeconds, float64(24*3600))
	}
	if rep.RecommendedMinGPUs != 0 {
		t.Fatalf("RecommendedMinGPUs = %d, want 0", rep.RecommendedMinGPUs)
	}
	if rep.RecommendedMaxGPUs != 2 {
		t.Fatalf("RecommendedMaxGPUs = %d, want 2", rep.RecommendedMaxGPUs)
	}
	if rep.RecommendedDormancyRung != "R3_COLD_PARKED" {
		t.Fatalf("RecommendedDormancyRung = %s, want R3_COLD_PARKED", rep.RecommendedDormancyRung)
	}
	if rep.SavingsVs8GPUCluster < 0.85 {
		t.Fatalf("SavingsVs8GPUCluster = %.4f, want >= 0.85", rep.SavingsVs8GPUCluster)
	}
	if rep.ResidencySeconds[0] != 16*3600 {
		t.Fatalf("ResidencySeconds[0] = %v, want %v", rep.ResidencySeconds[0], float64(16*3600))
	}
}

func TestDemandUsageMapperBurstyStandbyWake(t *testing.T) {
	m := NewDemandUsageMapper(DemandUsageConfig{RequestsPerGPU: 4, MaxClusterGPUs: 8})
	t0 := time.Unix(1_700_000_000, 0)

	m.Observe(t0, DemandSample{ActiveGPUs: 0, StandbyGPUs: 1})
	m.Observe(t0.Add(90*time.Second), DemandSample{ActiveGPUs: 1, StandbyGPUs: 0, InFlightRequests: 2, WakeLatencyMs: 39.57})
	m.Observe(t0.Add(150*time.Second), DemandSample{ActiveGPUs: 4, StandbyGPUs: 0, InFlightRequests: 14, WakeLatencyMs: 49.30})
	m.Observe(t0.Add(210*time.Second), DemandSample{ActiveGPUs: 0, StandbyGPUs: 1})

	rep := m.Report(t0.Add(330 * time.Second))
	if rep.WakeCount != 2 {
		t.Fatalf("WakeCount = %d, want 2", rep.WakeCount)
	}
	if rep.WakeLatencyP50Ms != 39.57 || rep.WakeLatencyP95Ms != 49.30 {
		t.Fatalf("wake p50/p95 = %.2f/%.2f, want 39.57/49.30", rep.WakeLatencyP50Ms, rep.WakeLatencyP95Ms)
	}
	if rep.RecommendedMinGPUs != 0 || rep.RecommendedMaxGPUs != 4 {
		t.Fatalf("recommended min/max = %d/%d, want 0/4", rep.RecommendedMinGPUs, rep.RecommendedMaxGPUs)
	}
	if rep.RecommendedDormancyRung != "R1_VMM_STANDBY" {
		t.Fatalf("RecommendedDormancyRung = %s, want R1_VMM_STANDBY", rep.RecommendedDormancyRung)
	}
	if rep.IdleGaps.From60sTo5m != 2 {
		t.Fatalf("IdleGaps.From60sTo5m = %d, want 2", rep.IdleGaps.From60sTo5m)
	}
}

func TestDemandUsageMapperSteadyInteractive(t *testing.T) {
	m := NewDemandUsageMapper(DemandUsageConfig{RequestsPerGPU: 4})
	t0 := time.Unix(1_700_000_000, 0)

	m.Observe(t0, DemandSample{ActiveGPUs: 1, InFlightRequests: 3, KVUtilization: 0.40})
	rep := m.Report(t0.Add(2 * time.Hour))
	if rep.RecommendedMinGPUs != 1 {
		t.Fatalf("RecommendedMinGPUs = %d, want 1", rep.RecommendedMinGPUs)
	}
	if rep.RecommendedDormancyRung != "R0_ACTIVE" {
		t.Fatalf("RecommendedDormancyRung = %s, want R0_ACTIVE", rep.RecommendedDormancyRung)
	}
}
