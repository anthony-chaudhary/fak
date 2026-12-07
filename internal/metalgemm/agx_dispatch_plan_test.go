package metalgemm

import "testing"

func TestAGXSplitKVPlanning(t *testing.T) {
	m3Pro := DefaultAGXDispatchProfile(18)
	plan := PlanAGXSplitKV(m3Pro, 32, 1, 4096, 512)
	if !plan.Active {
		t.Fatalf("expected Split-KV active for 32 heads on 18 cores at 4096 tokens, got %+v", plan)
	}
	if plan.NumSplits != 8 || plan.TotalGridTGs != 256 || plan.ThreadsPerTG != 32 {
		t.Fatalf("unexpected Split-KV plan: %+v", plan)
	}

	shortPlan := PlanAGXSplitKV(m3Pro, 32, 1, 256, 512)
	if shortPlan.Active || shortPlan.NumSplits != 1 {
		t.Fatalf("expected Split-KV inactive below 512 tokens, got %+v", shortPlan)
	}

	saturatedPlan := PlanAGXSplitKV(m3Pro, 32, 8, 4096, 512)
	if saturatedPlan.Active || saturatedPlan.Reason != "base_grid_saturates_cores" {
		t.Fatalf("expected saturated base grid to skip Split-KV, got %+v", saturatedPlan)
	}

	clampedPlan := PlanAGXSplitKV(m3Pro, 8, 1, 100000, 512)
	if !clampedPlan.Active || clampedPlan.NumSplits != 64 {
		t.Fatalf("expected split count clamped to 64, got %+v", clampedPlan)
	}
}

func TestAGXGEMVDispatchPlanning(t *testing.T) {
	m3Pro := DefaultAGXDispatchProfile(18)

	normal := PlanAGXGEMVDispatch(m3Pro, 4096, 4096, 48)
	if normal.ThreadsPerTG%32 != 0 || normal.ThreadsPerTG != 128 {
		t.Fatalf("normal GEMV ThreadsPerTG = %d, want 128", normal.ThreadsPerTG)
	}
	if normal.PreferHalfStaging {
		t.Fatal("expected PreferHalfStaging=false at 48 GPR32")
	}
	if normal.GridTGs != 512 {
		t.Fatalf("normal GridTGs = %d, want 512", normal.GridTGs)
	}

	highGPR := PlanAGXGEMVDispatch(m3Pro, 4096, 4096, 96)
	if !highGPR.PreferHalfStaging {
		t.Fatal("expected PreferHalfStaging=true at 96 GPR32")
	}
	if highGPR.RowsPerSIMDgroup != 1 || highGPR.ThreadsPerTG%32 != 0 {
		t.Fatalf("unexpected high-GPR plan: %+v", highGPR)
	}
	if highGPR.EstOccupancy >= normal.EstOccupancy {
		t.Fatalf("expected high-GPR occupancy (%f) < normal (%f)", highGPR.EstOccupancy, normal.EstOccupancy)
	}

	smallOut := PlanAGXGEMVDispatch(m3Pro, 32, 4096, 48)
	if smallOut.SIMDgroupsPerTG != 1 || smallOut.RowsPerSIMDgroup != 1 || smallOut.GridTGs != 32 {
		t.Fatalf("unexpected small-out plan: %+v", smallOut)
	}
}

func TestAGXPrefillTilePlanning(t *testing.T) {
	m4Max := DefaultAGXDispatchProfile(40)

	halfTile := PlanAGXPrefillTile(m4Max, 128, 4096, true)
	if !halfTile.FitsTGMem || halfTile.TGMemBytes > m4Max.TGMemBytes {
		t.Fatalf("half tile exceeds TGMemBytes: %+v", halfTile)
	}
	if !halfTile.UseHalfWeights || halfTile.ThreadsPerTG != 128 {
		t.Fatalf("unexpected half tile: %+v", halfTile)
	}

	f32Tile := PlanAGXPrefillTile(m4Max, 128, 4096, false)
	if !f32Tile.FitsTGMem || f32Tile.TGMemBytes > m4Max.TGMemBytes {
		t.Fatalf("f32 tile exceeds TGMemBytes: %+v", f32Tile)
	}
	if halfTile.BM*halfTile.BN < f32Tile.BM*f32Tile.BN {
		t.Fatalf("expected half-weight tile (%dx%d) >= f32 tile (%dx%d)",
			halfTile.BM, halfTile.BN, f32Tile.BM, f32Tile.BN)
	}

	smallPrompt := PlanAGXPrefillTile(m4Max, 8, 64, true)
	if !smallPrompt.FitsTGMem || smallPrompt.BM != 16 {
		t.Fatalf("unexpected small prompt tile: %+v", smallPrompt)
	}
}
