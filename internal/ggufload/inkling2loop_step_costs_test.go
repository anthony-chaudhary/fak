package ggufload

import (
	"testing"
	"time"
)

func TestInkling2StepCostsAdaptiveDepthAndDraftOff(t *testing.T) {
	sc := newInkling2StepCosts(6)

	// Record realistic latencies: 1-row plain = 8ms, draft = 1.7ms,
	// verify widths 2..7 grow with per-row expert cost.
	sc.ObserveCost(1, 8*time.Millisecond)
	sc.ObserveDraftCost(1700 * time.Microsecond)
	sc.ObserveCost(2, 10*time.Millisecond)
	sc.ObserveCost(3, 12*time.Millisecond)
	sc.ObserveCost(4, 14*time.Millisecond)
	sc.ObserveCost(5, 17*time.Millisecond)
	sc.ObserveCost(6, 21*time.Millisecond)
	sc.ObserveCost(7, 26*time.Millisecond)

	// 1. Low acceptance (e.g. Czech/noisy text, ~10%): automatic 1-row draft-off (depth 0).
	for i := 0; i < 20; i++ {
		sc.ObserveAcceptance(4, 0)
	}
	if got := sc.SelectDepth(6); got != 0 {
		t.Fatalf("low acceptance SelectDepth(6) = %d, want 0 (auto 1-row draft-off)", got)
	}

	// 2. High acceptance (~90%, e.g. code/copy): selects deeper verify width (> 2).
	for i := 0; i < 40; i++ {
		sc.ObserveAcceptance(4, 4)
	}
	gotHigh := sc.SelectDepth(6)
	if gotHigh < 3 {
		t.Fatalf("high acceptance SelectDepth(6) = %d, want >= 3", gotHigh)
	}

	// 3. Moderate acceptance (~55%): selects intermediate depth in [1, 4].
	sc2 := newInkling2StepCosts(6)
	sc2.ObserveCost(1, 8*time.Millisecond)
	sc2.ObserveDraftCost(1700 * time.Microsecond)
	sc2.ObserveCost(2, 10*time.Millisecond)
	sc2.ObserveCost(3, 11*time.Millisecond)
	sc2.ObserveCost(4, 13*time.Millisecond)
	sc2.ObserveCost(5, 17*time.Millisecond)
	sc2.ObserveCost(6, 23*time.Millisecond)
	sc2.ObserveCost(7, 30*time.Millisecond)
	for i := 0; i < 30; i++ {
		sc2.ObserveAcceptance(4, 2)
	}
	gotMid := sc2.SelectDepth(6)
	if gotMid < 1 || gotMid > 4 {
		t.Fatalf("moderate acceptance SelectDepth(6) = %d, want in [1,4]", gotMid)
	}
}
