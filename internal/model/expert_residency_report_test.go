package model

import (
	"encoding/json"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/pkg/moecache"
)

func moeReportWindow(m *Model, s *Session, x []float32, window []int) [][]float32 {
	out := make([][]float32, len(window))
	for i, e := range window {
		out[i] = expertSwiGLU(m, 0, e, x, sessionQ4KKernel{s: s})
	}
	return out
}

func moeReportCheck(t *testing.T, rep MoEResidencyReport, name string) MoEResidencyCheck {
	t.Helper()
	for _, c := range rep.Reconciliation.Checks {
		if c.Name == name {
			return c
		}
	}
	t.Fatalf("reconciliation has no check %q; it reported %+v", name, rep.Reconciliation.Checks)
	return MoEResidencyCheck{}
}

func TestMoEResidencyReportReconcilesWithTheRingsOwnAccounting(t *testing.T) {
	const H, E = 256, 6
	m := expertRingTestModel(t, H, E)
	m.Cfg.NumExpertsPerTok = 2
	x := expertRingTestInput(H)
	weight := expertRingWeightBytes(t, m)
	budget := weight * 6 // two whole experts; a six-expert window must evict

	s := expertRingSession(m, budget)
	window := []int{0, 1, 2, 3, 0, 1, 4, 5, 0}
	moeReportWindow(m, s, x, window)

	rep := s.MoEResidency(MoEResidencyOptions{Tokens: int64(len(window))})
	if !rep.Ring.Enabled {
		t.Fatal("report says the ring is disabled after a window that staged routed experts")
	}
	if !rep.Reconciliation.OK {
		t.Fatalf("reconciliation failed on a healthy ring: %+v", rep.Reconciliation.Checks)
	}

	wantLookups := len(window) * 3
	if rep.Ring.Lookups != wantLookups {
		t.Fatalf("ring booked %d lookups over %d activations, want %d (3 projections each)",
			rep.Ring.Lookups, len(window), wantLookups)
	}
	if got := rep.Ring.Hits + rep.Ring.PageIns + rep.Ring.Refusals; got != rep.Ring.Lookups {
		t.Fatalf("hits(%d)+page_ins(%d)+refusals(%d)=%d != lookups(%d)",
			rep.Ring.Hits, rep.Ring.PageIns, rep.Ring.Refusals, got, rep.Ring.Lookups)
	}
	if rep.Ring.Evictions == 0 {
		t.Fatal("no eviction over a six-expert window through a two-expert budget; the bound was never exercised")
	}
	if rep.Ring.PeakBytes > budget {
		t.Fatalf("peak resident %d exceeds budget %d", rep.Ring.PeakBytes, budget)
	}
	if want := int64(rep.Ring.PageIns) * weight; rep.Ring.PageInBytes != want {
		t.Fatalf("page_in_bytes=%d, want %d (%d page-ins x %d B)",
			rep.Ring.PageInBytes, want, rep.Ring.PageIns, weight)
	}

	if rep.Shape.Experts != E || rep.Shape.ExpertsPerToken != 2 {
		t.Fatalf("shape %+v does not carry the routing shape the rates are read against", rep.Shape)
	}
	if want := 2.0 / float64(E); rep.Shape.ActivatedFraction != want {
		t.Fatalf("activated fraction %.4f, want %.4f", rep.Shape.ActivatedFraction, want)
	}

	wantHit := float64(rep.Ring.Hits) / float64(rep.Ring.Hits+rep.Ring.PageIns)
	if rep.Rates.HitRate != wantHit {
		t.Fatalf("hit rate %.6f, want %.6f", rep.Rates.HitRate, wantHit)
	}
	if want := float64(rep.Ring.PageInBytes) / float64(len(window)); rep.Rates.ExpertBytesPerToken != want {
		t.Fatalf("expert bytes/token %.3f, want %.3f", rep.Rates.ExpertBytesPerToken, want)
	}
	if rep.Rates.RefusalRate != 0 {
		t.Fatalf("refusal rate %.4f on a budget that fits an expert; a refusal means the ring gave up "+
			"the bound and promoted a weight to permanent halW residency", rep.Rates.RefusalRate)
	}

	s.expertRing.hit++
	bad := s.MoEResidency(MoEResidencyOptions{Tokens: int64(len(window))})
	if bad.Reconciliation.OK {
		t.Fatal("reconciliation still reports OK after a counter was made to drift by one; the check " +
			"is not reading the ring's accounting")
	}
	if c := moeReportCheck(t, bad, "lookups-identity"); c.OK {
		t.Fatalf("lookups-identity passed on a drifted ring: %s", c.Detail)
	}
	s.expertRing.hit-- // leave the ring honest for anything that follows
}

func TestMoEResidencyPlacementDriftFallsWhenThePinSetIsRepinned(t *testing.T) {
	const H, E = 256, 6
	m := expertRingTestModel(t, H, E)
	x := expertRingTestInput(H)
	budget := expertRingWeightBytes(t, m) * 9

	stale := NewExpertUsageHistogram()
	stale.Observe(0, 4, 100)
	stale.Observe(0, 5, 90)
	path := filepath.Join(t.TempDir(), "expert-usage.json")
	if err := stale.Persist(path); err != nil {
		t.Fatalf("persist prior: %v", err)
	}

	s := expertRingSession(m, budget)
	s.ExpertPinBudget = 2
	s.ExpertUsagePath = path
	window := make([]int, 0, 32)
	for i := 0; i < 16; i++ {
		window = append(window, 0, 1)
	}
	moeReportWindow(m, s, x, window)

	before := s.MoEResidency(MoEResidencyOptions{})
	if before.Placement.Basis != "pin-set" {
		t.Fatalf("placement basis %q, want pin-set: a declared plan must be scored in preference to "+
			"whatever recency happens to have left resident", before.Placement.Basis)
	}
	if before.Placement.BasisWidth != 2 {
		t.Fatalf("basis width %d, want the declared pin budget 2", before.Placement.BasisWidth)
	}
	if before.Placement.Drift != 1 {
		t.Fatalf("drift %.3f against a pin-set disjoint from every expert the window routed, want 1.0",
			before.Placement.Drift)
	}
	if before.Placement.Coverage != 0 {
		t.Fatalf("coverage %.3f: no touch was served by a pinned expert, so it must be 0",
			before.Placement.Coverage)
	}
	if before.Placement.ObservedTouches == 0 {
		t.Fatal("gauge scored a plan against zero observed touches; that is not evidence")
	}

	swaps, err := s.ExpertRingEndTurn(0.1, 2)
	if err != nil {
		t.Fatalf("ExpertRingEndTurn: %v", err)
	}
	if len(swaps) != 2 {
		t.Fatalf("repin made %d swaps over a turn that routed only unpinned experts, want 2: %+v",
			len(swaps), swaps)
	}
	after := s.MoEResidency(MoEResidencyOptions{})
	if after.Placement.Drift >= before.Placement.Drift {
		t.Fatalf("drift %.3f did not fall after repinning against the observed routing (was %.3f); "+
			"the gauge is not reading the live plan", after.Placement.Drift, before.Placement.Drift)
	}
	if after.Placement.Coverage <= before.Placement.Coverage {
		t.Fatalf("coverage %.3f did not rise after repinning (was %.3f)",
			after.Placement.Coverage, before.Placement.Coverage)
	}
	if after.Placement.Drift != 0 {
		t.Fatalf("drift %.3f after repinning onto exactly the two experts the window routed, want 0",
			after.Placement.Drift)
	}
}

func TestMoEResidencyReportDoesNotPerturbTheRingItObserves(t *testing.T) {
	const H, E = 256, 6
	m := expertRingTestModel(t, H, E)
	x := expertRingTestInput(H)
	budget := expertRingWeightBytes(t, m) * 6
	window := []int{0, 1, 2, 0, 3, 1, 4, 0}

	quiet := expertRingSession(m, budget)
	quietOut := moeReportWindow(m, quiet, x, window)

	polled := expertRingSession(m, budget)
	polledOut := make([][]float32, len(window))
	for i, e := range window {
		polledOut[i] = expertSwiGLU(m, 0, e, x, sessionQ4KKernel{s: polled})
		polled.MoEResidency(MoEResidencyOptions{Tokens: int64(i + 1), Regret: true})
	}

	for i := range window {
		if len(quietOut[i]) != len(polledOut[i]) {
			t.Fatalf("step %d: polled len=%d, quiet len=%d", i, len(polledOut[i]), len(quietOut[i]))
		}
		for j := range quietOut[i] {
			if quietOut[i][j] != polledOut[i][j] {
				t.Fatalf("step %d out[%d]=%v, unpolled=%v — reading a meter must not change the answer",
					i, j, polledOut[i][j], quietOut[i][j])
			}
		}
	}
	q, p := quiet.MoEResidency(MoEResidencyOptions{}), polled.MoEResidency(MoEResidencyOptions{})
	if q.Ring != p.Ring {
		t.Fatalf("polling changed the ring's ledger:\n polled %+v\n quiet  %+v", p.Ring, q.Ring)
	}

	off := expertRingSession(m, 0)
	moeReportWindow(m, off, x, window)
	if off.expertRing != nil {
		t.Fatal("a session with no declared budget built a ring; the ladder must be inert by default")
	}
	rep := off.MoEResidency(MoEResidencyOptions{Tokens: int64(len(window))})
	if rep.Ring.Enabled {
		t.Fatalf("report claims a ring on a session that has none: %+v", rep.Ring)
	}
	if !rep.Reconciliation.OK || len(rep.Reconciliation.Checks) != 1 {
		t.Fatalf("ringless reconciliation %+v, want exactly one check saying there is nothing to reconcile",
			rep.Reconciliation)
	}
	if c := moeReportCheck(t, rep, "ring-absent"); !c.OK {
		t.Fatalf("ring-absent check failed: %s", c.Detail)
	}
	if rep.Placement.Basis != "none" || rep.Placement.Reason == "" {
		t.Fatalf("placement %+v: with no ring there is no plan to score, and the report must say so",
			rep.Placement)
	}
}

func TestMoEResidencyReportsCoalescingAndReconcilesTheSharedLedger(t *testing.T) {
	const H, E, B = 256, 6, 3
	m := expertRingTestModel(t, H, E)
	x := expertRingTestInput(H)
	budget := expertRingWeightBytes(t, m) * 12

	be := &sharedRingBackend{Backend: compute.Default()}
	sh, err := NewSharedExpertRing(SharedExpertRingConfig{Model: m, Backend: be, BudgetBytes: budget})
	if err != nil {
		t.Fatalf("NewSharedExpertRing: %v", err)
	}
	agents := make([]*Session, B)
	for a := range agents {
		agents[a] = sharedRingAgent(m, be)
		if err := sh.Attach(agents[a], agentName(a)); err != nil {
			t.Fatalf("attach %d: %v", a, err)
		}
	}
	windows := [B][]int{{0, 1, 2, 3, 0, 1}, {0, 1, 2, 4, 0, 1}, {0, 1, 2, 5, 0, 1}}
	for step := 0; step < len(windows[0]); step++ {
		for a := 0; a < B; a++ {
			expertSwiGLU(m, 0, windows[a][step], x, sessionQ4KKernel{s: agents[a]})
			sh.NoteAgentToken()
		}
	}

	rep := agents[0].MoEResidency(MoEResidencyOptions{Tokens: int64(B * len(windows[0]))})
	if rep.Shared == nil {
		t.Fatal("report from a session on a shared ring carries no coalescing ledger")
	}
	if !rep.Reconciliation.OK {
		t.Fatalf("shared reconciliation failed: %+v", rep.Reconciliation.Checks)
	}
	for _, name := range []string{"shared-refusals-agree", "shared-page-in-bytes-agree", "shared-demands-bounded", "shared-serves-bounded"} {
		if c := moeReportCheck(t, rep, name); !c.OK {
			t.Fatalf("%s failed: %s", name, c.Detail)
		}
	}
	if rep.Shared.Agents != B {
		t.Fatalf("report says %d agents attached, want %d", rep.Shared.Agents, B)
	}
	if rep.Ring != rep.Shared.Ring {
		t.Fatalf("report's ring %+v differs from the shared ring's %+v", rep.Ring, rep.Shared.Ring)
	}
	if rep.Rates.AgentsPerPageIn <= 1 {
		t.Fatalf("agents per page-in %.3f, want > 1: at 1.0 every page-in served only the agent that "+
			"paid for it, which is B private rings wearing one name", rep.Rates.AgentsPerPageIn)
	}
	if rep.Rates.CrossAgentHitRate <= 0 {
		t.Fatalf("cross-agent hit rate %.3f, want > 0", rep.Rates.CrossAgentHitRate)
	}
	for _, a := range agents {
		sh.Detach(a)
	}
	if err := sh.Close(); err != nil {
		t.Fatalf("Close after every agent detached: %v", err)
	}
}

func TestMoEResidencyRegretIsReportedOnlyWhenAsked(t *testing.T) {
	const H, E = 256, 6
	m := expertRingTestModel(t, H, E)
	x := expertRingTestInput(H)
	s := expertRingSession(m, expertRingWeightBytes(t, m)*6)
	moeReportWindow(m, s, x, []int{0, 1, 2, 3, 0, 1, 2, 4, 0, 1})

	if rep := s.MoEResidency(MoEResidencyOptions{}); rep.Regret != nil {
		t.Fatalf("regret replay ran without being asked for: %+v", rep.Regret)
	}
	rep := s.MoEResidency(MoEResidencyOptions{Regret: true})
	if rep.Regret == nil {
		t.Fatal("regret was asked for over a window with a replayable trace and none came back")
	}
	if rep.Regret.Reason == "" {
		t.Fatal("regret verdict carries no reason; a gate that only explains its promotions turns " +
			"every demotion into an unexplained default")
	}
	if rep.Regret.LRUGoodDecisionRatio < 0 || rep.Regret.LRUGoodDecisionRatio > 1 {
		t.Fatalf("LRU good-decision ratio %.3f is outside [0,1]", rep.Regret.LRUGoodDecisionRatio)
	}
}

func TestMoEResidencyTelemetryUnknownsAreNotZeros(t *testing.T) {
	const H, E = 256, 6
	m := expertRingTestModel(t, H, E)
	s := expertRingSession(m, 0) // no ring: the unbounded halW path
	rep := s.MoEResidency(MoEResidencyOptions{})
	tel := rep.Telemetry()

	if tel.Schema != moecache.Schema {
		t.Fatalf("telemetry schema %q, want %q", tel.Schema, moecache.Schema)
	}
	if _, ok := tel.Find(moecache.TierDRAM); ok {
		t.Fatal("ringless session emitted a DRAM tier; an absent ring must not fabricate a zeroed tier")
	}
	for name, got := range map[string]string{
		"coverage.lookups":       tel.Coverage.Lookups.Reason,
		"coverage.refusals":      tel.Coverage.Refusals.Reason,
		"coverage.activated":     tel.Coverage.ActivatedExperts.Reason,
		"coverage.covered":       tel.Coverage.ActivatedCovered.Reason,
		"coverage.async_overlap": tel.Coverage.AsyncOverlap.Reason,
	} {
		if got != moecache.ReasonNoRing {
			t.Fatalf("%s reason %q, want %q", name, got, moecache.ReasonNoRing)
		}
	}
	if tel.Coverage.Lookups.Known || tel.Coverage.Refusals.Known || tel.Coverage.AsyncOverlap.Known {
		t.Fatalf("ringless metrics reported known: %+v", tel.Coverage)
	}

	b, err := json.Marshal(tel)
	if err != nil {
		t.Fatalf("marshal telemetry: %v", err)
	}
	var wire struct {
		Coverage map[string]map[string]json.RawMessage `json:"coverage"`
	}
	if err := json.Unmarshal(b, &wire); err != nil {
		t.Fatalf("unmarshal telemetry: %v\n%s", err, b)
	}
	for _, key := range []string{"lookups", "refusals", "async_overlap", "activated_experts"} {
		if _, present := wire.Coverage[key]["value"]; present {
			t.Fatalf("ringless %s serialized a value: %s", key, b)
		}
		if string(wire.Coverage[key]["known"]) != "false" {
			t.Fatalf("ringless %s known=%s, want false: %s", key, wire.Coverage[key]["known"], b)
		}
	}
}

func TestMoEResidencyTelemetryKnownHitRate(t *testing.T) {
	const H, E = 256, 6
	m := expertRingTestModel(t, H, E)
	m.Cfg.NumExpertsPerTok = 2
	x := expertRingTestInput(H)
	weight := expertRingWeightBytes(t, m)
	s := expertRingSession(m, weight*6)
	window := []int{0, 1, 2, 3, 0, 1, 4, 5, 0}
	moeReportWindow(m, s, x, window)

	rep := s.MoEResidency(MoEResidencyOptions{Tokens: int64(len(window))})
	tel := rep.Telemetry()
	dram, ok := tel.Find(moecache.TierDRAM)
	if !ok {
		t.Fatal("a session with a live ring emitted no DRAM tier")
	}
	rate, known := dram.HitRate.Get()
	if !known {
		t.Fatalf("hit rate is unknown over a window with %d hits + %d page-ins", rep.Ring.Hits, rep.Ring.PageIns)
	}
	want := float64(rep.Ring.Hits) / float64(rep.Ring.Hits+rep.Ring.PageIns)
	if rate != want {
		t.Fatalf("hit rate %.6f, want Hits/(Hits+PageIns)=%.6f", rate, want)
	}
	if v, k := dram.MissBytes.Get(); !k || v != rep.Ring.PageInBytes {
		t.Fatalf("miss bytes %d known=%v, want ring page-in bytes %d", v, k, rep.Ring.PageInBytes)
	}
	if v, k := dram.EvictionCount.Get(); !k || v != int64(rep.Ring.Evictions) {
		t.Fatalf("eviction count %d known=%v, want %d", v, k, rep.Ring.Evictions)
	}
	if _, k := dram.ByteWeightedHitRate.Get(); k {
		t.Fatal("byte-weighted hit rate reported a value the ring's counters cannot derive")
	}
	if _, k := dram.HitBytes.Get(); k {
		t.Fatal("hit bytes reported as known without a per-hit byte counter")
	}
}

func TestMoEResidencyTelemetryRegretHonesty(t *testing.T) {
	const H, E = 256, 6
	m := expertRingTestModel(t, H, E)
	x := expertRingTestInput(H)
	s := expertRingSession(m, expertRingWeightBytes(t, m)*6)
	moeReportWindow(m, s, x, []int{0, 1, 2, 3, 0, 1, 2, 4, 0, 1})

	quiet := s.MoEResidency(MoEResidencyOptions{}).Telemetry()
	dram, ok := quiet.Find(moecache.TierDRAM)
	if !ok {
		t.Fatal("window emitted no DRAM tier")
	}
	if v, known := dram.BeladyRegret.Get(); known {
		t.Fatalf("regret reported known=%v value=%v without a replay", known, v)
	}
	if dram.BeladyRegret.Reason != moecache.ReasonNoReplayTrace {
		t.Fatalf("absent regret reason %q, want %q", dram.BeladyRegret.Reason, moecache.ReasonNoReplayTrace)
	}

	asked := s.MoEResidency(MoEResidencyOptions{Regret: true}).Telemetry()
	dram, _ = asked.Find(moecache.TierDRAM)
	regret, known := dram.BeladyRegret.Get()
	if !known {
		t.Fatal("regret reported unknown after a replay ran over a replayable trace")
	}
	rep := s.MoEResidency(MoEResidencyOptions{Regret: true})
	if rep.Regret == nil {
		t.Fatal("regret replay produced no decision")
	}
	if want := 1 - rep.Regret.LRUGoodDecisionRatio; regret != want {
		t.Fatalf("belady regret %.6f, want 1 - LRUGoodDecisionRatio = %.6f", regret, want)
	}
}
