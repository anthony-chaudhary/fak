package model

import "testing"

const govBasePageIns = 660.0

func TestSelfSpecGovernorColdCacheDisables(t *testing.T) {
	g := SelfSpecGovernor{MaxDraftDepth: 4, WarmupDrafts: 32, BasePageInsPerToken: govBasePageIns}

	if d := g.DraftDepth(0.30, 440, 200); d != 0 {
		t.Fatalf("cold cache past warmup: DraftDepth=%d, want 0 (auto-off charged against page-ins)", d)
	}

	if d := g.DraftDepth(0.85, 20, 200); d != g.MaxDraftDepth {
		t.Fatalf("warm cache past warmup: DraftDepth=%d, want %d (drafting pays)", d, g.MaxDraftDepth)
	}
}

func TestSelfSpecGovernorWarmupInvests(t *testing.T) {
	g := SelfSpecGovernor{MaxDraftDepth: 4, WarmupDrafts: 32, BasePageInsPerToken: govBasePageIns}

	if d := g.DraftDepth(0.30, 440, 5); d != g.MaxDraftDepth {
		t.Fatalf("below warmup: DraftDepth=%d, want %d (invest through warmup)", d, g.MaxDraftDepth)
	}
}

func TestSelfSpecGovernorDefaultOff(t *testing.T) {
	var g SelfSpecGovernor
	for _, tc := range []struct {
		accept, pageIns float64
		observed        int
	}{{0.9, 0, 0}, {0.9, 5, 1000}, {0.1, 440, 200}} {
		if d := g.DraftDepth(tc.accept, tc.pageIns, tc.observed); d != 0 {
			t.Fatalf("default-off: DraftDepth(%v,%v,%d)=%d, want 0", tc.accept, tc.pageIns, tc.observed, d)
		}
	}
}

func TestSelfSpecGovernorFreePageInsKeepsDrafting(t *testing.T) {
	g := SelfSpecGovernor{MaxDraftDepth: 4, WarmupDrafts: 32, BasePageInsPerToken: govBasePageIns}

	if d := g.DraftDepth(0.05, 0, 500); d != g.MaxDraftDepth {
		t.Fatalf("free page-ins, accept>0: DraftDepth=%d, want %d", d, g.MaxDraftDepth)
	}
	if d := g.DraftDepth(0, 0, 500); d != 0 {
		t.Fatalf("free page-ins, accept=0: DraftDepth=%d, want 0 (no bonus token)", d)
	}
}

func TestSelfSpecGovernorUnarmedCostModelNeverDisables(t *testing.T) {
	g := SelfSpecGovernor{MaxDraftDepth: 4, WarmupDrafts: 32}
	if d := g.DraftDepth(0.30, 440, 200); d != g.MaxDraftDepth {
		t.Fatalf("unarmed cost model: DraftDepth=%d, want %d (no baseline => no auto-off)", d, g.MaxDraftDepth)
	}
}

func TestSelfSpecGovernorDefaultWarmupFloor(t *testing.T) {
	g := SelfSpecGovernor{MaxDraftDepth: 4, BasePageInsPerToken: govBasePageIns}
	if d := g.DraftDepth(0.30, 440, defaultSelfSpecWarmupDrafts-1); d != g.MaxDraftDepth {
		t.Fatalf("just below default warmup: DraftDepth=%d, want %d", d, g.MaxDraftDepth)
	}
	if d := g.DraftDepth(0.30, 440, defaultSelfSpecWarmupDrafts); d != 0 {
		t.Fatalf("at default warmup with cold signal: DraftDepth=%d, want 0", d)
	}
}

func TestExpectedTokensPerCycle(t *testing.T) {
	if got := expectedTokensPerCycle(1, 4); got != 5 {
		t.Fatalf("expectedTokensPerCycle(1,4)=%v, want 5", got)
	}
	if got := expectedTokensPerCycle(0, 4); got != 1 {
		t.Fatalf("expectedTokensPerCycle(0,4)=%v, want 1", got)
	}
	if got := expectedTokensPerCycle(0.5, 0); got != 1 {
		t.Fatalf("expectedTokensPerCycle(0.5,0)=%v, want 1 (no drafts)", got)
	}
	lo, hi := expectedTokensPerCycle(0.3, 4), expectedTokensPerCycle(0.8, 4)
	if !(hi > lo && lo >= 1) {
		t.Fatalf("expected monotonic yield >=1: lo(0.3)=%v hi(0.8)=%v", lo, hi)
	}
}
