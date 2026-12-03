package quality

import (
	"errors"
	"testing"
)

type failingRunner struct {
	name string
	err  error
}

func (r failingRunner) Name() string { return r.name }
func (r failingRunner) Run(QualityCase) (Trace, error) {
	return Trace{}, r.err
}

func TestRunCascadeCheapestFirstAndCertifiedParity(t *testing.T) {
	c := DemoCase()
	oracles, err := Lookup(c.Oracles)
	if err != nil {
		t.Fatal(err)
	}

	// Pass rungs out of cost order to verify cheapest-first sorting.
	rungs := []CascadeRung{
		{Name: "full-suite", Tier: TierRelease, CostSec: 3600, Cases: []QualityCase{c}, Oracles: oracles, CertifyPass: true},
		{Name: "logit-oracle", Tier: TierPR, CostSec: 2.0, Cases: []QualityCase{c}, Oracles: oracles, CertifyPass: true},
		{Name: "deterministic", Tier: TierPR, CostSec: 0.2, Cases: []QualityCase{c}, Oracles: oracles, CertifyPass: false},
	}

	cache := NewTraceCache()
	report, err := RunCascade(rungs, ReferenceRunner{}, DemoEngine(""), cache)
	if err != nil {
		t.Fatalf("RunCascade failed: %v", err)
	}
	if !report.Pass || report.Inconclusive {
		t.Fatalf("expected clean pass, got %+v", report)
	}
	if report.StopReason != "certified_parity" || report.StoppedAtRung != "logit-oracle" {
		t.Fatalf("unexpected stop: reason=%q rung=%q", report.StopReason, report.StoppedAtRung)
	}
	if report.Efficiency.RungsRun != 2 || report.Efficiency.RungsSkipped != 1 {
		t.Fatalf("unexpected rung counts: %+v", report.Efficiency)
	}
	if report.Rungs[0].Name != "deterministic" || report.Rungs[1].Name != "logit-oracle" || report.Rungs[2].Status != "skipped" {
		t.Fatalf("unexpected rung order/status: %+v", report.Rungs)
	}
	// Baseline = (0.2 + 2.0 + 3600) * 2 = 7204.4; Actual = 0.4 + 4.0 = 4.4
	if report.Efficiency.SpeedupX <= 1000 {
		t.Fatalf("expected >1000x speedup, got %.2fx", report.Efficiency.SpeedupX)
	}
}

func TestRunCascadeEarlyExitOnDefect(t *testing.T) {
	for _, defect := range []struct {
		inject   string
		wantRung string
	}{
		{"decode", "deterministic"},
		{"stop", "deterministic"},
		{"report", "logit-oracle"},
	} {
		t.Run(defect.inject, func(t *testing.T) {
			report, err := DemoCascade(defect.inject)
			if err != nil {
				t.Fatalf("DemoCascade(%q) error: %v", defect.inject, err)
			}
			if report.Pass || report.Inconclusive {
				t.Fatalf("expected fail without inconclusive, got %+v", report)
			}
			if report.StopReason != "defect_caught" || report.StoppedAtRung != defect.wantRung {
				t.Fatalf("got stop=(%q, %q), want (defect_caught, %q)", report.StopReason, report.StoppedAtRung, defect.wantRung)
			}
		})
	}
}

func TestRunCascadeFailClosedOnErrorAndMissingEvidence(t *testing.T) {
	c := DemoCase()
	oracles, err := Lookup(c.Oracles)
	if err != nil {
		t.Fatal(err)
	}

	t.Run("runner_error", func(t *testing.T) {
		rungs := []CascadeRung{
			{Name: "deterministic", Tier: TierPR, CostSec: 0.2, Cases: []QualityCase{c}, Oracles: oracles},
			{Name: "full-suite", Tier: TierRelease, CostSec: 3600, Cases: []QualityCase{c}, Oracles: oracles},
		}
		report, err := RunCascade(rungs, ReferenceRunner{}, failingRunner{name: "broken", err: errors.New("connection refused")}, NewTraceCache())
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if report.Pass || !report.Inconclusive || report.StopReason != "inconclusive" {
			t.Fatalf("expected fail-closed inconclusive report, got %+v", report)
		}
		if report.Efficiency.RungsSkipped != 1 {
			t.Fatalf("expected downstream rung skipped, got %+v", report.Efficiency)
		}
	})

	t.Run("missing_cases", func(t *testing.T) {
		rungs := []CascadeRung{
			{Name: "empty-rung", Tier: TierPR, CostSec: 0.2, Cases: nil, Oracles: oracles},
		}
		report, err := RunCascade(rungs, ReferenceRunner{}, DemoEngine(""), NewTraceCache())
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if report.Pass || !report.Inconclusive || report.StopReason != "inconclusive" {
			t.Fatalf("expected fail-closed inconclusive on missing cases, got %+v", report)
		}
	})

	t.Run("empty_rungs", func(t *testing.T) {
		report, err := RunCascade(nil, ReferenceRunner{}, DemoEngine(""), NewTraceCache())
		if err == nil {
			t.Fatal("expected error for empty rungs")
		}
		if report.Pass || !report.Inconclusive {
			t.Fatalf("expected fail-closed report, got %+v", report)
		}
	})
}

func TestRunCascadeWarmCacheSavesReferenceCost(t *testing.T) {
	rungs, err := DemoCascadeRungs()
	if err != nil {
		t.Fatal(err)
	}
	cache := NewTraceCache()
	ref := ReferenceRunner{}
	// Warm the cache for all rungs.
	for _, rung := range rungs {
		for _, c := range rung.Cases {
			tr, err := ref.Run(c)
			if err != nil {
				t.Fatal(err)
			}
			cache.Put(TraceCacheKey(c, ref.Name()), tr)
		}
	}

	report, err := DemoCascadeWithCache("", cache)
	if err != nil {
		t.Fatal(err)
	}
	if !report.Pass {
		t.Fatalf("expected pass, got %+v", report)
	}
	if report.Efficiency.CacheHits != 2 {
		t.Fatalf("expected 2 cache hits across 2 run rungs, got %d", report.Efficiency.CacheHits)
	}
	// Actual cost with warm cache should be 0.2 + 2.0 = 2.2s (engine only).
	if report.Efficiency.ActualCostSec != 2.2 {
		t.Fatalf("expected actual cost 2.2s, got %.2fs", report.Efficiency.ActualCostSec)
	}
}
