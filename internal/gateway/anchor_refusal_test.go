package gateway

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/metrics"
)

func observe(m *gatewayMetrics, outcome string, n int) {
	for i := 0; i < n; i++ {
		m.observePlacement(agent.BreakpointOutcome{Reason: outcome})
	}
}

func TestAnchorPlacementIsNilUntilAPlacementIsAttempted(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	if got := m.adjudicationSummary().AnchorPlacement; got != nil {
		t.Fatalf("AnchorPlacement = %+v on a session with no placements, want nil", got)
	}
	sum := m.adjudicationSummary()
	if sum.AnchorRefusedRising() || sum.AnchorRefusalAlarmed() {
		t.Error("a session that never placed must not raise or alarm")
	}
	if sum.AnchorRefusalBanner() != "" {
		t.Errorf("banner = %q, want empty on a session that never placed", sum.AnchorRefusalBanner())
	}
	if sum.AnchorRefusalOutcomes() != nil {
		t.Error("outcomes must be nil on a session that never placed")
	}
	b, err := json.Marshal(sum)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "anchor_placement") {
		t.Errorf("the summary wire must omit anchor_placement entirely, got: %s", b)
	}
}

func TestObservePlacementFeedsTheLiveMonitor(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	observe(m, metrics.AnchorOutcomePlaced, 3)
	observe(m, "volatile_head", 2)

	r := m.adjudicationSummary().AnchorPlacement
	if r == nil {
		t.Fatal("AnchorPlacement is nil after 5 observed placements: the monitor is not wired")
	}
	if r.Turns != 5 {
		t.Errorf("Turns = %d, want 5", r.Turns)
	}
	if r.Earned != 3 || r.Refused != 2 {
		t.Errorf("(earned, refused) = (%d, %d), want (3, 2)", r.Earned, r.Refused)
	}
	m.compactMu.Lock()
	placed, volatile := m.placementAttempts[metrics.AnchorOutcomePlaced], m.placementAttempts["volatile_head"]
	m.compactMu.Unlock()
	if int(placed) != r.Earned || int(volatile) != r.Refused {
		t.Errorf("counter (%d placed, %d volatile) disagrees with monitor (%d earned, %d refused)",
			placed, volatile, r.Earned, r.Refused)
	}
}

func TestAlreadySetNeverRaisesAtTheGateway(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	observe(m, "already_set", 40)

	sum := m.adjudicationSummary()
	r := sum.AnchorPlacement
	if r == nil {
		t.Fatal("a session that attempted 40 placements must report, even when all deferred")
	}
	if r.Deferred != 40 || r.Refused != 0 {
		t.Errorf("(deferred, refused) = (%d, %d), want (40, 0)", r.Deferred, r.Refused)
	}
	if sum.AnchorRefusedRising() || sum.AnchorRefusalAlarmed() {
		t.Error("an all-already_set session must never raise ANCHOR_REFUSED_RISING")
	}
	if got := sum.AnchorRefusalOutcomes(); len(got) != 0 {
		t.Errorf("refused outcomes = %v, want none: already_set is deferred, not refused", got)
	}
}

func TestRisingKeysOnCrossingNotEndState(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	observe(m, "volatile_head", 8)             // go volatile: cross the threshold
	observe(m, metrics.AnchorOutcomePlaced, 8) // then fully recover

	sum := m.adjudicationSummary()
	if sum.AnchorPlacement == nil {
		t.Fatal("AnchorPlacement is nil after 16 placements")
	}
	if !sum.AnchorRefusedRising() {
		t.Errorf("AnchorRefusedRising = false after a volatile stretch (findings=%d): a recovered "+
			"session must still report that it degraded", sum.AnchorPlacement.Findings)
	}
	if sum.AnchorRefusalAlarmed() {
		t.Error("AnchorRefusalAlarmed = true after full recovery: the end-state twin must clear")
	}
	if sum.AnchorRefusalBanner() == "" {
		t.Error("a session with a finding must render a banner row")
	}
}

func TestAnchorRefusalOutcomesReturnsOnlyRefusals(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	observe(m, metrics.AnchorOutcomePlaced, 2)
	observe(m, "already_set", 2)
	observe(m, "volatile_head", 5)
	observe(m, "no_stable_head", 1)

	got := m.adjudicationSummary().AnchorRefusalOutcomes()
	if len(got) != 2 {
		t.Fatalf("refused outcomes = %v, want exactly the two refusal buckets", got)
	}
	for _, tal := range got {
		if tal.Class != metrics.AnchorRefused {
			t.Errorf("outcome %q has class %q in the refusal drilldown", tal.Outcome, tal.Class)
		}
	}
	if got[0].Outcome != "volatile_head" || got[0].Turns != 5 {
		t.Errorf("first refusal = %+v, want volatile_head with 5 turns", got[0])
	}
}

func TestMonitorIsBuiltLazilyForADirectlyConstructedMetrics(t *testing.T) {
	m := &gatewayMetrics{}
	if m.anchorRefusalReport() != nil {
		t.Fatal("a metrics with no monitor and no observations must report nil")
	}
	observe(m, "volatile_head", 1)
	r := m.anchorRefusalReport()
	if r == nil || r.Turns != 1 || r.Refused != 1 {
		t.Fatalf("report = %+v, want 1 refused turn from a lazily built monitor", r)
	}
}
