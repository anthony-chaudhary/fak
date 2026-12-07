package gateway

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"
)

// fak-test:runtime fast est=100ms lane=default
func TestTopologyControllerSwitchesTPToDPOnConcurrencySurgeAndCooldown(t *testing.T) {
	t0 := time.Date(2026, 12, 7, 0, 0, 0, 0, time.UTC)
	tp4 := TopologySpec{TopologyID: "tp4-dp1", TP: 4, DP: 1}
	dp2 := TopologySpec{TopologyID: "tp2-dp2", TP: 2, DP: 2}

	var calls []string
	var lastKV KVTPTransferStrategyReceipt

	cfg := DefaultTopologyControllerConfig()
	cfg.Incumbent = tp4
	cfg.NumKVHeads = 8
	cfg.ShadowOnly = false
	cfg.MinSamples = 4
	cfg.WindowSize = 4
	cfg.GainStdErrFactor = 2.0
	cfg.PostSwitchCooldown = 30 * time.Second
	cfg.Hooks = TopologyActuatorHooks{
		Drain: func(_ context.Context, from, to TopologySpec) error {
			calls = append(calls, "drain:"+from.TopologyID+"->"+to.TopologyID)
			return nil
		},
		Switch: func(_ context.Context, from, to TopologySpec, kv KVTPTransferStrategyReceipt) error {
			lastKV = kv
			calls = append(calls, "switch:"+from.TopologyID+"->"+to.TopologyID)
			return nil
		},
		Verify: func(_ context.Context, target TopologySpec) error {
			calls = append(calls, "verify:"+target.TopologyID)
			return nil
		},
	}

	ctrl := NewTopologyController(cfg)
	ctx := t.Context()

	noisyGains := []float64{-0.20, 0.35, -0.15, 0.25}
	for i, g := range noisyGains {
		rec := ctrl.Observe(ctx, TopologyObservation{
			Timestamp:     t0.Add(time.Duration(i) * time.Second),
			Concurrency:   8,
			PredictedGain: g,
			Candidate:     dp2,
		})
		if rec.Switched {
			t.Fatalf("tick %d: unexpected switch on noisy gain: %+v", i, rec)
		}
		if i < cfg.MinSamples-1 && rec.Reason != "insufficient_samples" {
			t.Fatalf("tick %d: got reason %q, want insufficient_samples", i, rec.Reason)
		}
		if i == cfg.MinSamples-1 && rec.Reason != "gain_below_hysteresis_threshold" {
			t.Fatalf("tick %d: got reason %q, want gain_below_hysteresis_threshold (mean=%v threshold=%v)", i, rec.Reason, rec.MeanGain, rec.GainThreshold)
		}
	}

	surgeGains := []float64{0.32, 0.34, 0.33, 0.35}
	var switchedRec TopologyTransitionReceipt
	for i, g := range surgeGains {
		rec := ctrl.Observe(ctx, TopologyObservation{
			Timestamp:     t0.Add(time.Duration(10+i) * time.Second),
			Concurrency:   32,
			PredictedGain: g,
			Candidate:     dp2,
		})
		if rec.Switched {
			switchedRec = rec
			break
		}
	}

	if !switchedRec.Switched {
		t.Fatal("expected transition to tp2-dp2 after sustained positive gain")
	}
	wantTrace := []TopologyState{
		TopologyStateStable,
		TopologyStateDraining,
		TopologyStateSwitching,
		TopologyStateVerifying,
		TopologyStateStable,
	}
	if !reflect.DeepEqual(switchedRec.StateTrace, wantTrace) {
		t.Fatalf("state trace mismatch: got %v, want %v", switchedRec.StateTrace, wantTrace)
	}
	wantCalls := []string{
		"drain:tp4-dp1->tp2-dp2",
		"switch:tp4-dp1->tp2-dp2",
		"verify:tp2-dp2",
	}
	if !reflect.DeepEqual(calls, wantCalls) {
		t.Fatalf("hook call order mismatch: got %v, want %v", calls, wantCalls)
	}
	if lastKV.Mode != KVTPTransferFanIn || lastKV.SrcTP != 4 || lastKV.DstTP != 2 {
		t.Fatalf("unexpected KV transfer receipt: %+v", lastKV)
	}
	if ctrl.Incumbent() != dp2 || ctrl.State() != TopologyStateStable {
		t.Fatalf("post-switch state mismatch: incumbent=%+v state=%s", ctrl.Incumbent(), ctrl.State())
	}

	switchTime := switchedRec.Timestamp
	for i := 0; i < 4; i++ {
		rec := ctrl.Observe(ctx, TopologyObservation{
			Timestamp:     switchTime.Add(time.Duration(i+1) * time.Second),
			Concurrency:   2,
			PredictedGain: 0.40,
			Candidate:     tp4,
		})
		if rec.Switched {
			t.Fatalf("cooldown violation at +%ds: %+v", i+1, rec)
		}
		if rec.Reason != "cooldown_active" || rec.CooldownRemainingMS <= 0 {
			t.Fatalf("expected cooldown_active, got reason=%q remaining=%d", rec.Reason, rec.CooldownRemainingMS)
		}
	}
	if ctrl.Incumbent() != dp2 {
		t.Fatalf("incumbent flapped during cooldown: %+v", ctrl.Incumbent())
	}

	afterCooldown := ctrl.Observe(ctx, TopologyObservation{
		Timestamp:     switchTime.Add(31 * time.Second),
		Concurrency:   2,
		PredictedGain: 0.40,
		Candidate:     tp4,
	})
	if !afterCooldown.Switched || ctrl.Incumbent() != tp4 {
		t.Fatalf("expected switch back after cooldown, got %+v", afterCooldown)
	}
	if afterCooldown.KVTransfer == nil || afterCooldown.KVTransfer.Mode != KVTPTransferFanOut {
		t.Fatalf("expected fan-out KV remap on TP=2->4, got %+v", afterCooldown.KVTransfer)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestTopologyControllerFailClosedOnIncompatibleKVRemap(t *testing.T) {
	t0 := time.Date(2026, 12, 7, 1, 0, 0, 0, time.UTC)
	incumbent := TopologySpec{TopologyID: "tp4-dp1", TP: 4, DP: 1}
	incompatible := TopologySpec{TopologyID: "tp3-dp1", TP: 3, DP: 1}

	invoked := false
	cfg := DefaultTopologyControllerConfig()
	cfg.Incumbent = incumbent
	cfg.NumKVHeads = 8
	cfg.ShadowOnly = false
	cfg.MinSamples = 2
	cfg.WindowSize = 4
	cfg.GainStdErrFactor = 2.0
	cfg.Hooks = TopologyActuatorHooks{
		Drain: func(context.Context, TopologySpec, TopologySpec) error {
			invoked = true
			return nil
		},
		Switch: func(context.Context, TopologySpec, TopologySpec, KVTPTransferStrategyReceipt) error {
			invoked = true
			return nil
		},
		Verify: func(context.Context, TopologySpec) error {
			invoked = true
			return nil
		},
	}

	ctrl := NewTopologyController(cfg)
	ctx := t.Context()

	ctrl.Observe(ctx, TopologyObservation{
		Timestamp:     t0,
		Concurrency:   16,
		PredictedGain: 0.50,
		Candidate:     incompatible,
	})
	rec := ctrl.Observe(ctx, TopologyObservation{
		Timestamp:     t0.Add(time.Second),
		Concurrency:   16,
		PredictedGain: 0.52,
		Candidate:     incompatible,
	})

	if rec.Switched || !rec.Aborted {
		t.Fatalf("expected fail-closed abort, got %+v", rec)
	}
	if rec.Action != "abort_kv_remap_refused" || !strings.HasPrefix(rec.Reason, "kv_remap_refused:") {
		t.Fatalf("unexpected refusal action/reason: action=%q reason=%q", rec.Action, rec.Reason)
	}
	if rec.KVTransfer == nil || rec.KVTransfer.Mode != KVTPTransferRefused {
		t.Fatalf("expected KVTPTransferRefused receipt, got %+v", rec.KVTransfer)
	}
	if invoked {
		t.Fatal("actuator hooks must not run when KV remap is refused")
	}
	if ctrl.Incumbent() != incumbent || ctrl.State() != TopologyStateStable {
		t.Fatalf("incumbent or state corrupted on KV refusal: incumbent=%+v state=%s", ctrl.Incumbent(), ctrl.State())
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestTopologyControllerShadowDefaultAndRevertOnHookFailure(t *testing.T) {
	t0 := time.Date(2026, 12, 7, 2, 0, 0, 0, time.UTC)
	tp4 := TopologySpec{TopologyID: "tp4-dp1", TP: 4, DP: 1}
	dp2 := TopologySpec{TopologyID: "tp2-dp2", TP: 2, DP: 2}

	shadowHookCalled := false
	shadowCfg := DefaultTopologyControllerConfig()
	if !shadowCfg.ShadowOnly {
		t.Fatal("DefaultTopologyControllerConfig must default ShadowOnly to true")
	}
	shadowCfg.Incumbent = tp4
	shadowCfg.NumKVHeads = 8
	shadowCfg.MinSamples = 2
	shadowCfg.Hooks = TopologyActuatorHooks{
		Drain: func(context.Context, TopologySpec, TopologySpec) error {
			shadowHookCalled = true
			return nil
		},
	}

	shadowCtrl := NewTopologyController(shadowCfg)
	shadowCtrl.Observe(t.Context(), TopologyObservation{Timestamp: t0, Concurrency: 16, PredictedGain: 0.4, Candidate: dp2})
	shadowRec := shadowCtrl.Observe(t.Context(), TopologyObservation{Timestamp: t0.Add(time.Second), Concurrency: 16, PredictedGain: 0.42, Candidate: dp2})
	if shadowRec.Switched || !shadowRec.ShadowOnly || shadowRec.Action != "shadow_recommend_switch" {
		t.Fatalf("unexpected shadow receipt: %+v", shadowRec)
	}
	if shadowHookCalled || shadowCtrl.Incumbent() != tp4 {
		t.Fatalf("shadow mode mutated state or called hook: called=%v incumbent=%+v", shadowHookCalled, shadowCtrl.Incumbent())
	}

	reverted := false
	failCfg := DefaultTopologyControllerConfig()
	failCfg.Incumbent = tp4
	failCfg.NumKVHeads = 8
	failCfg.ShadowOnly = false
	failCfg.MinSamples = 2
	failCfg.Hooks = TopologyActuatorHooks{
		Verify: func(context.Context, TopologySpec) error {
			return errors.New("probe_unhealthy")
		},
		Revert: func(_ context.Context, inc TopologySpec) error {
			reverted = inc == tp4
			return nil
		},
	}
	failCtrl := NewTopologyController(failCfg)
	failCtrl.Observe(t.Context(), TopologyObservation{Timestamp: t0, Concurrency: 16, PredictedGain: 0.4, Candidate: dp2})
	failRec := failCtrl.Observe(t.Context(), TopologyObservation{Timestamp: t0.Add(time.Second), Concurrency: 16, PredictedGain: 0.42, Candidate: dp2})
	if failRec.Switched || !failRec.Aborted || failRec.Action != "abort_verify_failed" {
		t.Fatalf("expected abort_verify_failed, got %+v", failRec)
	}
	if !reverted || failCtrl.Incumbent() != tp4 || failCtrl.State() != TopologyStateStable {
		t.Fatalf("expected clean revert to incumbent: reverted=%v incumbent=%+v state=%s", reverted, failCtrl.Incumbent(), failCtrl.State())
	}
}
