package amdgpu

import (
	"math"
	"testing"
)

func TestERTPlateauMultiTierDetection(t *testing.T) {
	t.Run("three_tier_L1_L2_DRAM_with_transition_noise", func(t *testing.T) {
		var pts []SweepPoint
		for i := 0; i < 10; i++ {
			pts = append(pts, SweepPoint{
				SizeBytes:     int64((i + 1) * 4 * 1024),
				BandwidthGBps: 3200.0 - float64(i)*8.0,
			})
		}
		pts = append(pts, SweepPoint{SizeBytes: 128 * 1024, BandwidthGBps: 2100.0})
		for i := 0; i < 10; i++ {
			pts = append(pts, SweepPoint{
				SizeBytes:     int64((i + 1) * 512 * 1024),
				BandwidthGBps: 1120.0 - float64(i)*4.0,
			})
		}
		pts = append(pts, SweepPoint{SizeBytes: 24 * 1024 * 1024, BandwidthGBps: 540.0})
		for i := 0; i < 10; i++ {
			pts = append(pts, SweepPoint{
				SizeBytes:     int64((64 + i*16) * 1024 * 1024),
				BandwidthGBps: 216.0 - float64(i)*0.4,
			})
		}

		plateaus, err := DetectERTPlateaus(pts, DefaultERTPlateauConfig())
		if err != nil {
			t.Fatalf("DetectERTPlateaus failed: %v", err)
		}
		if len(plateaus) != 3 {
			t.Fatalf("got %d plateaus, want 3: %+v", len(plateaus), plateaus)
		}
		if plateaus[0].Tier != "L1" || plateaus[1].Tier != "L2" || plateaus[2].Tier != "DRAM" {
			t.Errorf("unexpected tier labels: %s, %s, %s", plateaus[0].Tier, plateaus[1].Tier, plateaus[2].Tier)
		}
		if plateaus[0].BandwidthGBps < 3000 || plateaus[0].BandwidthGBps > 3300 {
			t.Errorf("L1 plateau = %.2f, want ~3160", plateaus[0].BandwidthGBps)
		}
		if plateaus[1].BandwidthGBps < 1000 || plateaus[1].BandwidthGBps > 1200 {
			t.Errorf("L2 plateau = %.2f, want ~1100", plateaus[1].BandwidthGBps)
		}
		if plateaus[2].BandwidthGBps < 200 || plateaus[2].BandwidthGBps > 230 {
			t.Errorf("DRAM plateau = %.2f, want ~214", plateaus[2].BandwidthGBps)
		}
	})

	t.Run("merges_peaks_within_1_15x_ratio", func(t *testing.T) {
		var pts []SweepPoint
		for i := 0; i < 8; i++ {
			pts = append(pts, SweepPoint{SizeMB: 4 + i, BandwidthGBps: 850.0})
		}
		for i := 0; i < 8; i++ {
			pts = append(pts, SweepPoint{SizeMB: 16 + i, BandwidthGBps: 780.0})
		}
		for i := 0; i < 8; i++ {
			pts = append(pts, SweepPoint{SizeMB: 64 + i*8, BandwidthGBps: 215.0})
		}

		plateaus, err := DetectERTPlateaus(pts, DefaultERTPlateauConfig())
		if err != nil {
			t.Fatalf("DetectERTPlateaus failed: %v", err)
		}
		if len(plateaus) != 2 {
			t.Fatalf("got %d plateaus, want 2 after 1.15x merge: %+v", len(plateaus), plateaus)
		}
		if plateaus[0].Tier != "MALL" || plateaus[1].Tier != "DRAM" {
			t.Errorf("unexpected tier labels: %+v", plateaus)
		}
	})

	t.Run("flat_curve_returns_single_plateau_and_fails_mall_inflection", func(t *testing.T) {
		pts := []SweepPoint{
			{SizeMB: 8, BandwidthGBps: 214.0},
			{SizeMB: 16, BandwidthGBps: 212.5},
			{SizeMB: 32, BandwidthGBps: 211.0},
			{SizeMB: 64, BandwidthGBps: 210.0},
		}
		plateaus, err := DetectERTPlateaus(pts, DefaultERTPlateauConfig())
		if err != nil {
			t.Fatalf("DetectERTPlateaus failed: %v", err)
		}
		if len(plateaus) != 1 {
			t.Fatalf("got %d plateaus, want 1", len(plateaus))
		}
		if _, _, _, err := DetectMALLInflection(pts); err == nil {
			t.Fatal("expected DetectMALLInflection error on flat curve, got nil")
		}
	})

	t.Run("log_footprint_integral_ranks_higher_curve", func(t *testing.T) {
		low := []SweepPoint{
			{SizeMB: 1, BandwidthGBps: 400},
			{SizeMB: 16, BandwidthGBps: 300},
			{SizeMB: 64, BandwidthGBps: 200},
		}
		high := []SweepPoint{
			{SizeMB: 1, BandwidthGBps: 900},
			{SizeMB: 16, BandwidthGBps: 800},
			{SizeMB: 64, BandwidthGBps: 220},
		}
		if ERTLogFootprintIntegral(high) <= ERTLogFootprintIntegral(low) {
			t.Fatalf("expected high curve integral %.2f > low %.2f",
				ERTLogFootprintIntegral(high), ERTLogFootprintIntegral(low))
		}
	})
}

func TestERTPlateauFMALadderInvariant(t *testing.T) {
	for _, fmaDepth := range []int{1, 2, 8, 64, 1024} {
		cfg := DefaultERTFMALadderConfig(128, fmaDepth)
		res, err := RunERTFMALadder(cfg)
		if err != nil {
			t.Fatalf("RunERTFMALadder(depth=%d) failed: %v", fmaDepth, err)
		}
		if !res.InvariantPreserved {
			t.Errorf("depth=%d: invariant broken, maxDrift=%g", fmaDepth, res.MaxAbsDrift)
		}
		if res.MaxAbsDrift != 0 {
			t.Errorf("depth=%d: MaxAbsDrift=%g, want 0", fmaDepth, res.MaxAbsDrift)
		}
		wantChecksum := float64(cfg.Elements) * ERTInitA
		if res.Checksum != wantChecksum {
			t.Errorf("depth=%d: Checksum=%g, want %g", fmaDepth, res.Checksum, wantChecksum)
		}
		wantAI := float64(fmaDepth) / 8.0
		if math.Abs(res.ArithmeticIntensity-wantAI) > 1e-9 {
			t.Errorf("depth=%d: ArithmeticIntensity=%g, want %g", fmaDepth, res.ArithmeticIntensity, wantAI)
		}
	}

	if _, err := RunERTFMALadder(ERTFMALadderConfig{Elements: 0, FMACount: 4}); err == nil {
		t.Error("expected error for elements=0")
	}
	if _, err := RunERTFMALadder(ERTFMALadderConfig{Elements: 4, FMACount: 0}); err == nil {
		t.Error("expected error for fma_count=0")
	}
}
