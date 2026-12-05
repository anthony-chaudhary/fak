package model

import (
	"testing"
	"time"
)

func TestVerificationWidthNoPeriodicWidestProbe(t *testing.T) {
	const (
		targetLatNS = int64(11_000_000) // one serial target step, ns
		steadySteps = 60
		warmSteps   = 6 // favorable transient: ramps 2 -> 3 -> 4 (hysteresis 3 + 3)
	)
	stepLatNS := map[int]int64{
		1: 11_578_947, // 11e6*1/11_578_947 ~= 0.95 < 1.00
		2: 20_000_000, // 11e6*2/20e6    = 1.10 exactly
		3: 30_000_000, // 11e6*3/30e6    = 1.10 exactly
		4: 30_344_827, // 11e6*4/30_344_827 ~= 1.45
	}
	favorableLatNS := map[int]int64{
		2: 15_172_413, // 11e6*2/15_172_413 ~= 1.45
		3: 22_758_620, // 11e6*3/22_758_620 ~= 1.45
		4: 30_344_827, // 11e6*4/30_344_827 ~= 1.45
	}
	newGov := func() *Qwen38MTPAdaptiveDepthGovernor {
		gov, err := NewQwen38MTPAdaptiveDepthGovernor(DefaultQwen38AdaptiveConfig())
		if err != nil {
			t.Fatalf("NewQwen38MTPAdaptiveDepthGovernor: %v", err)
		}
		return gov
	}
	obsAt := func(depth int, latNS int64) Qwen38AdaptiveStepObservation {
		return Qwen38AdaptiveStepObservation{
			ProposedTokens: depth,
			AcceptedTokens: depth - 1,
			StepLatency:    time.Duration(latNS),
			TargetLatency:  time.Duration(targetLatNS),
		}
	}

	govA := newGov()
	for i := 0; i < steadySteps; i++ {
		d := govA.CurrentDepth()
		if _, _, err := govA.ObserveStep(obsAt(d, stepLatNS[d])); err != nil {
			t.Fatalf("trajectory A step %d: %v", i+1, err)
		}
	}
	if got := govA.CurrentDepth(); got != 2 {
		t.Fatalf("trajectory A final depth = %d, want 2 (deadband lock at cold start)", got)
	}
	recsA := govA.Trace()
	if len(recsA) != steadySteps {
		t.Fatalf("trajectory A trace length = %d, want %d", len(recsA), steadySteps)
	}
	for i, r := range recsA {
		if r.DepthBefore != 2 || r.DepthAfter != 2 {
			t.Fatalf("trajectory A step %d visited depth %d->%d; widths 3 and 4 were never sampled", i+1, r.DepthBefore, r.DepthAfter)
		}
		if r.Action != "hold" {
			t.Fatalf("trajectory A step %d action = %q, want hold in deadband", i+1, r.Action)
		}
	}
	if rcpt := govA.Receipt(); rcpt.ProbesExecuted != 0 {
		t.Fatalf("trajectory A probes executed = %d, want 0 (no widest-width probing while active)", rcpt.ProbesExecuted)
	} else if err := rcpt.Validate(); err != nil {
		t.Fatalf("trajectory A receipt validation: %v", err)
	}

	govB := newGov()
	for i := 0; i < warmSteps; i++ {
		d := govB.CurrentDepth()
		if _, _, err := govB.ObserveStep(obsAt(d, favorableLatNS[d])); err != nil {
			t.Fatalf("trajectory B warm step %d: %v", i+1, err)
		}
	}
	if got := govB.CurrentDepth(); got != 4 {
		t.Fatalf("trajectory B post-warm depth = %d, want 4 (ramp to MaxDepth is reachable)", got)
	}
	for i := 0; i < steadySteps-warmSteps; i++ {
		d := govB.CurrentDepth()
		if _, _, err := govB.ObserveStep(obsAt(d, stepLatNS[d])); err != nil {
			t.Fatalf("trajectory B steady step %d: %v", i+1, err)
		}
	}
	if got := govB.CurrentDepth(); got != 4 {
		t.Fatalf("trajectory B final depth = %d, want 4 (steady at best width)", got)
	}
	ramps := 0
	for _, r := range govB.Trace() {
		if r.Action == "ramp_up" {
			ramps++
		}
	}
	if ramps != 2 {
		t.Fatalf("trajectory B ramp_up actions = %d, want 2 (2->3 and 3->4)", ramps)
	}
	if err := govB.Receipt().Validate(); err != nil {
		t.Fatalf("trajectory B receipt validation: %v", err)
	}

	t.Logf("steady world: width 2 settles at ~1.10x (locked), width 4 yields ~1.45x; cold-start governor never probed width 4")
}

func TestVerificationWidthScoreBlindToMeasuredLatencyWhenBaselineUnset(t *testing.T) {
	newGov := func() *Qwen38MTPAdaptiveDepthGovernor {
		gov, err := NewQwen38MTPAdaptiveDepthGovernor(DefaultQwen38AdaptiveConfig())
		if err != nil {
			t.Fatalf("NewQwen38MTPAdaptiveDepthGovernor: %v", err)
		}
		return gov
	}
	roundAt := func(depth int, targetLat, stepLat time.Duration) Qwen38AdaptiveStepObservation {
		return Qwen38AdaptiveStepObservation{
			ProposedTokens: depth,
			AcceptedTokens: max(0, depth-1),
			StepLatency:    stepLat,
			TargetLatency:  targetLat,
		}
	}
	runStream := func(gov *Qwen38MTPAdaptiveDepthGovernor, targetLat, stepLat time.Duration) []Qwen38AdaptiveTraceRecord {
		for i := 0; i < 6; i++ {
			d := gov.CurrentDepth()
			if _, _, err := gov.ObserveStep(roundAt(d, targetLat, stepLat)); err != nil {
				t.Fatalf("step %d: %v", i+1, err)
			}
		}
		return gov.Trace()
	}

	cheap := newGov()
	expensive := newGov()
	traceCheap := runStream(cheap, 0, 40*time.Millisecond)
	traceExpensive := runStream(expensive, 0, 400*time.Millisecond)

	if got := cheap.CurrentDepth(); got != 4 {
		t.Fatalf("cheap-world final depth = %d, want 4 (analytic score ramps to max)", got)
	}
	if got := expensive.CurrentDepth(); got != 4 {
		t.Fatalf("expensive-world final depth = %d, want 4: a 10x higher measured step cost is invisible without a target-latency baseline", got)
	}
	for i := range traceCheap {
		if traceCheap[i].Speedup != traceExpensive[i].Speedup {
			t.Fatalf("step %d speedup differs (%g vs %g) despite identical acceptance: baseline must be unset for both",
				i+1, traceCheap[i].Speedup, traceExpensive[i].Speedup)
		}
	}

	armed := newGov()
	traceArmed := runStream(armed, 10*time.Millisecond, 400*time.Millisecond)
	if got := armed.CurrentDepth(); got != 0 {
		t.Fatalf("armed expensive-world final depth = %d, want 0 (measured speedup 0.05 escapes to target-only)", got)
	}
	if traceArmed[0].Action != "escape" {
		t.Fatalf("armed expensive-world step 1 action = %q, want escape", traceArmed[0].Action)
	}
	for i, r := range traceArmed[1:] {
		if r.DepthBefore != 0 || r.ProposedTokens != 0 || r.AcceptedTokens != 0 {
			t.Fatalf("armed expensive-world step %d: want target-only with no draft tokens, got %+v", i+2, r)
		}
	}
	t.Logf("baseline unset: 40ms and 400ms step costs score identically (%.4f on the final round); baseline armed: 400ms step cost escapes to target-only", traceExpensive[5].Speedup)
}
