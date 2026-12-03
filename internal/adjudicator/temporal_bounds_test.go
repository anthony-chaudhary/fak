package adjudicator

import (
	"testing"
	"time"
)

func TestEvaluateTemporalBoundsSoftWarnVsHardClose(t *testing.T) {
	now := time.Unix(1000, 0)
	cfg := TemporalBoundsConfig{
		SoftFutureDrift:     50 * time.Millisecond,
		HardFutureDrift:     500 * time.Millisecond,
		SoftStaleness:       1000 * time.Millisecond,
		HardStaleness:       5000 * time.Millisecond,
		RequireCausalParent: true,
	}
	parents := map[string]bool{"parent-1": true}

	// Clean call within bounds with valid parent.
	ok := EvaluateTemporalBounds(now, now.Add(10*time.Millisecond), "parent-1", parents, cfg)
	if !ok.Allowed || ok.HardClosed || ok.SoftWarned || len(ok.Findings) != 0 {
		t.Fatalf("expected clean evaluation, got %+v", ok)
	}

	// Soft future drift (100ms) -> Allowed=true, SoftWarned=true, HardClosed=false.
	softDrift := EvaluateTemporalBounds(now, now.Add(100*time.Millisecond), "parent-1", parents, cfg)
	if !softDrift.Allowed || !softDrift.SoftWarned || softDrift.HardClosed {
		t.Fatalf("expected soft warn on moderate future drift, got %+v", softDrift)
	}
	if softDrift.Findings[0].Wall != TemporalWallFutureDrift || softDrift.Findings[0].Severity != TemporalSeveritySoftWarn {
		t.Fatalf("unexpected finding: %+v", softDrift.Findings[0])
	}

	// Hard staleness (6000ms) + missing causal parent -> Allowed=false, HardClosed=true, 2 findings.
	hardBoth := EvaluateTemporalBounds(now, now.Add(-6000*time.Millisecond), "unknown-parent", parents, cfg)
	if hardBoth.Allowed || !hardBoth.HardClosed || len(hardBoth.Findings) != 2 {
		t.Fatalf("expected hard close with 2 findings, got %+v", hardBoth)
	}
	if hardBoth.Findings[0].Wall != TemporalWallStaleness || hardBoth.Findings[1].Wall != TemporalWallCausalParentMissing {
		t.Fatalf("unexpected findings: %+v", hardBoth.Findings)
	}

	// SoftWarnMissingParent downgrades causal_parent_missing to soft warn.
	softParentCfg := cfg
	softParentCfg.SoftWarnMissingParent = true
	softParent := EvaluateTemporalBounds(now, now, "", parents, softParentCfg)
	if !softParent.Allowed || !softParent.SoftWarned || softParent.HardClosed {
		t.Fatalf("expected soft warn for missing causal parent, got %+v", softParent)
	}
}
