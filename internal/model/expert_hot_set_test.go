package model

import (
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strings"
	"testing"
)

func expertHotSetLearner(t *testing.T, budget int, counts []int) []ExpertUsageCount {
	t.Helper()
	l := NewExpertHotSetLearner(budget, DefaultExpertHotSetHysteresis)
	for expert, n := range counts {
		for i := 0; i < n; i++ {
			l.Observe(0, expert)
		}
	}
	l.Learn()
	return l.HotSet()
}

func TestExpertHotSetLearnerConvergesToHighFrequencyExperts(t *testing.T) {
	got := expertHotSetLearner(t, 4, []int{4, 20, 4, 4})
	want := []ExpertUsageCount{
		{Layer: 0, Expert: 1, Count: 20},
		{Layer: 0, Expert: 0, Count: 4},
		{Layer: 0, Expert: 2, Count: 4},
		{Layer: 0, Expert: 3, Count: 4},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("budget-4 hot-set = %+v, want the four observed units in ported order %+v", got, want)
	}

	got = expertHotSetLearner(t, 2, []int{4, 20, 4, 4})
	want = []ExpertUsageCount{
		{Layer: 0, Expert: 1, Count: 20},
		{Layer: 0, Expert: 0, Count: 4},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("budget-2 hot-set = %+v, want the two hottest experts %+v", got, want)
	}
}

func TestExpertHotSetLearnerHysteresisPreventsOscillation(t *testing.T) {
	base := []int{10, 0, 0, 0} // expert 0 at heat 10 is the incumbent; budget 1
	l := NewExpertHotSetLearner(1, DefaultExpertHotSetHysteresis)
	for expert, n := range base {
		for i := 0; i < n; i++ {
			l.Observe(0, expert)
		}
	}
	if sw := l.Learn(); len(sw) != 1 || sw[0].InExpert != 0 || sw[0].OutExpert != -1 {
		t.Fatalf("initial fill = %+v, want one free-slot admission of expert 0", sw)
	}

	for i := 0; i < 16; i++ {
		l.Observe(0, 1)
	}
	if sw := l.Learn(); len(sw) != 0 {
		t.Fatalf("inside-band challenger (heat 16 vs 10, margin 16.5) performed %+v, want zero swaps", sw)
	}
	if hs := l.HotSet(); len(hs) != 1 || hs[0].Expert != 0 || hs[0].Count != 10 {
		t.Fatalf("inside-band HotSet = %+v, want the unchanged incumbent expert 0", hs)
	}

	l.Observe(0, 1)
	sw := l.Learn()
	want := ExpertHotSetSwap{OutLayer: 0, OutExpert: 0, InLayer: 0, InExpert: 1, OutHeat: 10, InHeat: 17}
	if len(sw) != 1 || sw[0] != want {
		t.Fatalf("above-band challenger = %+v, want the single displacement %+v", sw, want)
	}
	if hs := l.HotSet(); len(hs) != 1 || hs[0].Expert != 1 {
		t.Fatalf("above-band HotSet = %+v, want expert 1", hs)
	}

	if sw := l.Learn(); sw != nil {
		t.Fatalf("second Learn on unchanged heat = %+v, want nil (stable, no oscillation)", sw)
	}

	for round := 0; round < 5; round++ {
		for i := 0; i < 2; i++ {
			l.Observe(0, 2)
		}
		for i := 0; i < 2; i++ {
			l.Observe(0, 3)
		}
		if sw := l.Learn(); sw != nil {
			t.Fatalf("round %d flipped the committed set on near-tied challengers: %+v", round, sw)
		}
	}
	if hs := l.HotSet(); len(hs) != 1 || hs[0].Expert != 1 {
		t.Fatalf("after the near-tie loop HotSet = %+v, want expert 1 unchanged", hs)
	}
}

func TestExpertHotSetLearnerDefaultMarginsAndBudgetEdges(t *testing.T) {
	for _, budget := range []int{0, -1} {
		l := NewExpertHotSetLearner(budget, DefaultExpertHotSetHysteresis)
		l.Observe(0, 0)
		if sw := l.Learn(); sw != nil {
			t.Fatalf("budget %d Learn = %+v, want nil (no-op)", budget, sw)
		}
		if hs := l.HotSet(); len(hs) != 0 {
			t.Fatalf("budget %d HotSet = %+v, want empty", budget, hs)
		}
	}

	for _, hyst := range []float64{0, -1, DefaultExpertHotSetHysteresis} {
		l := NewExpertHotSetLearner(1, hyst)
		for i := 0; i < 10; i++ {
			l.Observe(0, 0)
		}
		l.Learn()
		for i := 0; i < 16; i++ { // heat 16: exactly the default band's edge, must refuse
			l.Observe(0, 1)
		}
		if sw := l.Learn(); len(sw) != 0 {
			t.Fatalf("hysteresis %v admitted a challenger at the band edge: %+v", hyst, sw)
		}
		l.Observe(0, 1) // heat 17 clears it
		if sw := l.Learn(); len(sw) != 1 {
			t.Fatalf("hysteresis %v refused a challenger past the band: %+v", hyst, sw)
		}
	}

	l := NewExpertHotSetLearner(4, DefaultExpertHotSetHysteresis)
	l.Observe(-1, 0)
	l.Observe(0, -1)
	l.Observe(-5, -5)
	if sw := l.Learn(); sw != nil {
		t.Fatalf("malformed activations produced %+v, want nil", sw)
	}
	if hs := l.HotSet(); len(hs) != 0 {
		t.Fatalf("malformed activations produced a hot-set %+v, want empty", hs)
	}
}

func TestExpertHotSetLearnerSeedsPins(t *testing.T) {
	l := NewExpertHotSetLearner(2, DefaultExpertHotSetHysteresis)
	for i := 0; i < 9; i++ {
		l.Observe(0, 1)
	}
	for i := 0; i < 5; i++ {
		l.Observe(0, 2)
	}
	for i := 0; i < 2; i++ {
		l.Observe(0, 3)
	}
	l.Learn() // commits the two hottest: experts 1 and 2

	p := WarmStartExpertPins(NewExpertUsageHistogram(), 2)
	l.SeedPins(p)

	for _, c := range l.HotSet() {
		if !p.IsPinned(c.Layer, c.Expert) {
			t.Fatalf("learned unit (%d,%d) was not pinned by SeedPins", c.Layer, c.Expert)
		}
		if got := p.heat.Count(c.Layer, c.Expert); got != c.Count {
			t.Fatalf("pin-set heat for (%d,%d) = %v, want the learner's %v", c.Layer, c.Expert, got, c.Count)
		}
	}
	if got := p.Len(); got != 2 {
		t.Fatalf("pin-set length = %d, want the learned budget 2", got)
	}
	if p.IsPinned(0, 3) {
		t.Fatal("SeedPins pinned expert 3, which the learner did not commit")
	}
}

func TestExpertHotSetDefaultOffLeavesRingUnchanged(t *testing.T) {
	const H, E = 256, 8
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 6
	window := expertJitterWindow(2, 6)

	plain := expertPinSession(m, budget, 4, "")
	defer plain.Close()
	driveExpertWindow(plain, m, window)
	if _, err := plain.ExpertRingEndTurn(0.9, 2); err != nil {
		t.Fatalf("ExpertRingEndTurn (R2 reference): %v", err)
	}
	plainStats := plain.ExpertRing()

	off := expertPinSession(m, budget, 4, "")
	defer off.Close()
	driveExpertWindow(off, m, window)
	if _, err := off.ExpertRingEndTurn(0.9, 2); err != nil {
		t.Fatalf("ExpertRingEndTurn (default-off): %v", err)
	}
	if off.expertRing.hotSet != nil {
		t.Fatal("hysteresis 0 allocated a hot-set learner; the default must build no extra state")
	}
	if offStats := off.ExpertRing(); offStats != plainStats {
		t.Fatalf("hysteresis 0 changed the ring ledger: %+v vs R2 %+v", offStats, plainStats)
	}

	on := expertPinSession(m, budget, 4, "")
	on.ExpertHotSetHysteresis = DefaultExpertHotSetHysteresis
	defer on.Close()
	onStats := driveExpertWindow(on, m, window)
	if _, err := on.ExpertRingEndTurn(0.9, 2); err != nil {
		t.Fatalf("ExpertRingEndTurn (enabled): %v", err)
	}
	if on.expertRing.hotSet == nil {
		t.Fatal("hysteresis > 0 did not build a hot-set learner")
	}
	if onStats.PeakBytes > onStats.BudgetBytes {
		t.Fatalf("enabled peak resident %d exceeds budget %d", onStats.PeakBytes, onStats.BudgetBytes)
	}
	st := on.ExpertRing()
	if st.PinnedCount > 4 {
		t.Fatalf("PinnedCount = %d, want <= the 4-slot pin budget", st.PinnedCount)
	}
	if st.PeakBytes > st.BudgetBytes {
		t.Fatalf("enabled final peak %d exceeds budget %d", st.PeakBytes, st.BudgetBytes)
	}
	if plainStats != onStats {
		t.Logf("enabled run differed from default (allowed): default=%+v enabled=%+v", plainStats, onStats)
	}
}

func TestExpertHotSetLearnerDeterministic(t *testing.T) {
	counts := []int{3, 11, 7, 2, 5, 7, 1, 9}
	run := func() ([]ExpertHotSetSwap, []ExpertUsageCount) {
		l := NewExpertHotSetLearner(4, DefaultExpertHotSetHysteresis)
		for expert, n := range counts {
			for i := 0; i < n; i++ {
				l.Observe(0, expert)
			}
		}
		swaps := l.Learn()
		return swaps, l.HotSet()
	}
	wantSwaps, wantHot := run()
	for rep := 0; rep < 8; rep++ {
		swaps, hot := run()
		if !reflect.DeepEqual(swaps, wantSwaps) {
			t.Fatalf("rep %d swaps = %+v, want %+v (map iteration leaked)", rep, swaps, wantSwaps)
		}
		if !reflect.DeepEqual(hot, wantHot) {
			t.Fatalf("rep %d HotSet = %+v, want %+v (map iteration leaked)", rep, hot, wantHot)
		}
	}
}

func TestExpertHotSetLearnerResidentFirstOrdering(t *testing.T) {
	l := NewExpertHotSetLearner(2, DefaultExpertHotSetHysteresis)
	for i := 0; i < 9; i++ {
		l.Observe(0, 1)
	}
	for i := 0; i < 3; i++ {
		l.Observe(0, 5)
	}
	l.MarkResident(0, 5)
	sw := l.Learn()
	if len(sw) != 2 || sw[0].OutLayer != -1 || sw[0].InLayer != 0 || sw[0].InExpert != 5 {
		t.Fatalf("first admission = %+v, want the resident (0,5) filling the first slot", sw)
	}
	if sw[1].InExpert != 1 {
		t.Fatalf("second admission = %+v, want the hotter non-resident (0,1)", sw)
	}
	if hs := l.HotSet(); len(hs) != 2 || hs[0].Expert != 5 || hs[1].Expert != 1 {
		t.Fatalf("HotSet = %+v, want the resident leading ahead of the hotter non-resident", hs)
	}

	for i := 0; i < 50; i++ {
		l.Observe(0, 7)
	}
	sw = l.Learn()
	if len(sw) != 1 || sw[0].OutExpert != 1 || sw[0].InExpert != 7 {
		t.Fatalf("displacement = %+v, want the non-resident (0,1) evicted in favor of (0,7)", sw)
	}
	if hs := l.HotSet(); len(hs) != 2 || hs[0].Expert != 5 || hs[1].Expert != 7 {
		t.Fatalf("HotSet = %+v, want the surviving resident still leading", hs)
	}
}

func TestExpertHotSetLearnerWarmStartProfileRankTieBreak(t *testing.T) {
	l := NewExpertHotSetLearner(2, DefaultExpertHotSetHysteresis)
	for i := 0; i < 5; i++ {
		l.Observe(0, 1)
	}
	for i := 0; i < 5; i++ {
		l.Observe(0, 3)
	}
	l.LoadWarmStartProfile([]ExpertUsageCount{
		{Layer: 0, Expert: 3},
		{Layer: 0, Expert: 1},
		{Layer: 0, Expert: 3},
	})
	sw := l.Learn()
	if len(sw) != 2 || sw[0].InExpert != 3 || sw[1].InExpert != 1 {
		t.Fatalf("admissions = %+v, want the profile-ranked (0,3) first, then (0,1)", sw)
	}
	if hs := l.HotSet(); len(hs) != 2 || hs[0].Expert != 3 || hs[1].Expert != 1 {
		t.Fatalf("HotSet = %+v, want the profile rank to break the heat tie", hs)
	}
}

func TestExpertHotSetLearnerIndexTieBreak(t *testing.T) {
	l := NewExpertHotSetLearner(1, DefaultExpertHotSetHysteresis)
	for i := 0; i < 4; i++ {
		l.Observe(0, 7)
	}
	for i := 0; i < 4; i++ {
		l.Observe(1, 0)
	}
	sw := l.Learn()
	if len(sw) != 1 || sw[0].InLayer != 0 || sw[0].InExpert != 7 {
		t.Fatalf("admission = %+v, want the index-lower (0,7) to win the single slot over (1,0)", sw)
	}
	if hs := l.HotSet(); len(hs) != 1 || hs[0] != (ExpertUsageCount{Layer: 0, Expert: 7, Count: 4}) {
		t.Fatalf("HotSet = %+v, want exactly (0,7) at heat 4", hs)
	}
}

func TestExpertHotSetLearnerIgnoresOutOfRangeProfilePairs(t *testing.T) {
	l := NewExpertHotSetLearner(2, DefaultExpertHotSetHysteresis)
	for i := 0; i < 3; i++ {
		l.Observe(0, 4)
	}
	for i := 0; i < 3; i++ {
		l.Observe(0, 6)
	}
	l.LoadWarmStartProfile([]ExpertUsageCount{
		{Layer: -1, Expert: 5},
		{Layer: 3, Expert: -2},
		{Layer: 0, Expert: 4},
	})
	sw := l.Learn()
	if len(sw) != 2 || sw[0].InExpert != 4 || sw[1].InExpert != 6 {
		t.Fatalf("admissions = %+v, want the valid ranked (0,4) first, then the unranked (0,6)", sw)
	}
	l.MarkResident(-1, 5)
	l.ClearResident(3, -2)
	if hs := l.HotSet(); len(hs) != 2 || hs[0].Expert != 4 || hs[1].Expert != 6 {
		t.Fatalf("HotSet = %+v, want the malformed marks to have changed nothing", hs)
	}
}

func TestExpertHotSetLearnerDefaultOrderingRegressionPin(t *testing.T) {
	l := NewExpertHotSetLearner(2, DefaultExpertHotSetHysteresis)
	counts := []int{4, 20, 4, 4}
	for expert, n := range counts {
		for i := 0; i < n; i++ {
			l.Observe(0, expert)
		}
	}
	sw := l.Learn()
	if len(sw) != 2 || sw[0].InExpert != 1 || sw[1].InExpert != 0 {
		t.Fatalf("fills = %+v, want expert 1 then expert 0 (heat desc, index tie-break)", sw)
	}
	if sw2 := l.Learn(); sw2 != nil {
		t.Fatalf("second Learn on unchanged heat = %+v, want nil", sw2)
	}

	l2 := NewExpertHotSetLearner(2, DefaultExpertHotSetHysteresis)
	for i := 0; i < 5; i++ {
		l2.Observe(0, 1)
		l2.Observe(0, 2)
	}
	l2.Learn()
	for i := 0; i < 11; i++ {
		l2.Observe(0, 3)
	}
	sw2 := l2.Learn()
	if len(sw2) != 1 || sw2[0].OutExpert != 2 || sw2[0].InExpert != 3 {
		t.Fatalf("displacement = %+v, want the exact-heat tie to evict the highest index (0,2)", sw2)
	}
}

func TestExpertHotSetLearnerPinsStayWithinBudgetUnderWarmPrior(t *testing.T) {
	const budget = 2

	prior := NewExpertUsageHistogram()
	prior.Observe(0, 7, 9)
	prior.Observe(0, 8, 3)
	p := WarmStartExpertPins(prior, budget)
	if p.Len() != budget {
		t.Fatalf("warm-start pinned %d units, want the budget %d (%+v)", p.Len(), budget, p.Pins())
	}
	if !p.IsPinned(0, 7) || !p.IsPinned(0, 8) {
		t.Fatalf("warm-start pins = %+v, want the prior's two hottest (0,7) and (0,8)", p.Pins())
	}

	l := NewExpertHotSetLearner(budget, DefaultExpertHotSetHysteresis)
	for i := 0; i < 20; i++ {
		l.Observe(0, 1)
	}
	swaps := l.Learn()
	if len(swaps) != 1 || swaps[0].OutLayer != -1 || swaps[0].InLayer != 0 || swaps[0].InExpert != 1 {
		t.Fatalf("learner over a disjoint prior emitted %+v, want one fill of (0,1)", swaps)
	}

	before := p.Len()
	p.applyHotSetSwaps(swaps)
	if got := p.Len(); got > budget {
		t.Fatalf("applyHotSetSwaps grew the pin-set to %d, past the budget %d: a disjoint learner "+
			"fill overran the pin budget (was %d before)", got, budget, before)
	}
	for _, c := range p.Pins() {
		if p.heat.Count(c.Layer, c.Expert) <= 0 {
			t.Fatalf("pinned unit (%d,%d) carries no heat; pins=%+v", c.Layer, c.Expert, p.Pins())
		}
	}

	fresh := WarmStartExpertPins(NewExpertUsageHistogram(), budget)
	if fresh.Len() != 0 {
		t.Fatalf("empty prior pinned %d units, want 0", fresh.Len())
	}
	fresh.applyHotSetSwaps(swaps)
	if !fresh.IsPinned(0, 1) {
		t.Fatalf("with a free slot, applyHotSetSwaps did not pin the challenger; pins=%+v", fresh.Pins())
	}
	if got := fresh.heat.Count(0, 1); got <= 0 {
		t.Fatalf("newly pinned (0,1) heat = %v, want the fill's InHeat > 0", got)
	}

	const H, E = 256, 4
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)
	usage := filepath.Join(t.TempDir(), "expert-usage.json")
	priorFile := NewExpertUsageHistogram()
	priorFile.Observe(0, 0, 100)
	if err := priorFile.Persist(usage); err != nil {
		t.Fatalf("persist prior: %v", err)
	}

	s := expertPinSession(m, perWeight*6, 1, usage)
	defer s.Close()
	s.ExpertHotSetHysteresis = DefaultExpertHotSetHysteresis
	window := make([]int, 20)
	for i := range window {
		window[i] = 1 // touch ONLY expert 1, disjoint from the prior's pinned expert 0
	}
	driveExpertWindow(s, m, window)
	if _, err := s.ExpertRingEndTurn(1.0, 2); err != nil {
		t.Fatalf("ExpertRingEndTurn: %v", err)
	}
	st := s.ExpertRing()
	if st.PinnedCount > s.ExpertPinBudget {
		t.Fatalf("PinnedCount = %d, want <= ExpertPinBudget %d: a disjoint learner fill overran the "+
			"session's pin budget", st.PinnedCount, s.ExpertPinBudget)
	}
	if st.PeakBytes > st.BudgetBytes {
		t.Fatalf("peak resident %d exceeds budget %d across the disjoint-prior turn", st.PeakBytes, st.BudgetBytes)
	}
}

func TestExpertHotSetLearnerHasExactlyOneLearnerSymbol(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatalf("read package dir: %v", err)
	}

	typeDecl := regexp.MustCompile(`(?m)^type\s+([A-Za-z0-9_]+)\s+struct\b`)
	var hotSetTypes []string
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		src, err := os.ReadFile(filepath.Join(".", name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		for _, m := range typeDecl.FindAllStringSubmatch(string(src), -1) {
			if strings.Contains(m[1], "HotSet") && m[1] != "ExpertHotSetSwap" && m[1] != "ExpertHotSetAdvisor" {
				hotSetTypes = append(hotSetTypes, m[1])
			}
		}
	}
	sort.Strings(hotSetTypes)

	if len(hotSetTypes) != 1 || hotSetTypes[0] != "ExpertHotSetLearner" {
		t.Fatalf("hot-set learner types in internal/model = %v, want exactly [ExpertHotSetLearner]; a "+
			"second learner (e.g. OnlineExpertHotSet) is the #13040 duplicate-concept trap and must be "+
			"reconciled, not added", hotSetTypes)
	}

	l := NewExpertHotSetLearner(2, DefaultExpertHotSetHysteresis)
	l.Observe(0, 7)
	l.Observe(0, 7)
	l.Observe(0, 8)
	if sw := l.Learn(); len(sw) == 0 {
		t.Fatalf("canonical ExpertHotSetLearner.Learn() produced no swaps for a clear top-2 population")
	}
	if got := l.HotSet(); len(got) != 2 {
		t.Fatalf("canonical learner committed %d units, want 2", len(got))
	}
}
