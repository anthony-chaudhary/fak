package rsi

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

type scriptedTraceEvaluator struct {
	fn func(ctx context.Context, client *Client, obj Objective, traces []WorkloadProbe) (EvalResult, error)
}

func (s *scriptedTraceEvaluator) EvaluateTraces(ctx context.Context, client *Client, obj Objective, traces []WorkloadProbe) (EvalResult, error) {
	return s.fn(ctx, client, obj, traces)
}

func testReplayProbes(prefix string, count int) []WorkloadProbe {
	out := make([]WorkloadProbe, count)
	for i := 0; i < count; i++ {
		out[i] = WorkloadProbe{
			SessionID: prefix,
			TenantID:  "tenant-a",
			Workload:  "interactive",
			Prompt:    prefix,
			MaxTokens: 16,
		}
	}
	return out
}

func testLockedSpec() enginekit.EngineSpec {
	return enginekit.EngineSpec{
		ID: "heldout-test-engine",
		Cyber: enginekit.CyberPolicy{
			Posture:        enginekit.CyberFailClosed,
			LockedFloors:   []string{"zero_egress", "signed_receipts", "tenant_isolation"},
			ZeroEgress:     true,
			SignedReceipts: true,
		},
	}
}

func TestHeldOutReplayGatePromotesWhenTrainAndHeldOutImprove(t *testing.T) {
	t.Parallel()

	trainTraces := testReplayProbes("train", 3)
	heldOutTraces := testReplayProbes("heldout", 3)
	signingKey := []byte("test-signing-key-v1")

	callCount := 0
	eval := &scriptedTraceEvaluator{
		fn: func(_ context.Context, _ *Client, _ Objective, traces []WorkloadProbe) (EvalResult, error) {
			callCount++
			isHeldOut := len(traces) > 0 && traces[0].Prompt == "heldout"
			if callCount <= 2 {
				return EvalResult{Score: 100.0}, nil
			}
			if isHeldOut {
				return EvalResult{Score: 75.0}, nil
			}
			return EvalResult{Score: 70.0}, nil
		},
	}

	makeGate := func() *HeldOutReplayGate {
		callCount = 0
		return &HeldOutReplayGate{
			Spec: testLockedSpec(),
			Objective: Objective{
				Name:              "min_ttft",
				TargetMetric:      "p95_ttft_ms",
				Direction:         "minimize",
				MinImprovementPct: 5.0,
			},
			TrainTraces:    trainTraces,
			HeldOutTraces:  heldOutTraces,
			Evaluator:      eval,
			SigningKey:     signingKey,
			BaselinePolicy: enginekit.ExternalPolicy{Author: "base", Hypothesis: "baseline"},
		}
	}

	candidate := enginekit.ExternalPolicy{
		Author:     "rsi",
		Hypothesis: "cap batch size for interactive tail",
		WorkloadRules: []enginekit.WorkloadRule{
			{Name: "int", Workload: "interactive", BatchCap: 2},
		},
	}

	rec1, err := makeGate().EvaluateCandidate(context.Background(), candidate)
	if err != nil {
		t.Fatalf("EvaluateCandidate() error = %v", err)
	}
	if !rec1.Promoted || rec1.RolledBack {
		t.Fatalf("expected promoted=true rolled_back=false, got promoted=%v rolled_back=%v reason=%q", rec1.Promoted, rec1.RolledBack, rec1.Reason)
	}
	if rec1.TrainScore != 70.0 || rec1.HeldOutScore != 75.0 || rec1.BaselineHeldOutScore != 100.0 {
		t.Fatalf("unexpected scores: %+v", rec1)
	}
	if rec1.NetGainPct != 25.0 {
		t.Fatalf("expected NetGainPct=25.0, got %.2f", rec1.NetGainPct)
	}
	if err := VerifyExperimentRecord(rec1, signingKey); err != nil {
		t.Fatalf("VerifyExperimentRecord() error = %v", err)
	}
	promoted, rolledBack, err := ReproduceDecision(rec1)
	if err != nil || !promoted || rolledBack {
		t.Fatalf("ReproduceDecision() = (%v, %v, %v), want (true, false, nil)", promoted, rolledBack, err)
	}

	rec2, err := makeGate().EvaluateCandidate(context.Background(), candidate)
	if err != nil {
		t.Fatalf("second EvaluateCandidate() error = %v", err)
	}
	if rec1.RecordDigest != rec2.RecordDigest || rec1.Signature != rec2.Signature {
		t.Fatalf("expected deterministic record digest/signature: %q vs %q", rec1.RecordDigest, rec2.RecordDigest)
	}
}

func TestHeldOutReplayGateAntiGoodhartRollbackOnHeldOutRegression(t *testing.T) {
	t.Parallel()

	trainTraces := testReplayProbes("train", 2)
	heldOutTraces := testReplayProbes("heldout", 2)
	signingKey := []byte("anti-goodhart-key")

	eval := &scriptedTraceEvaluator{
		fn: func(_ context.Context, _ *Client, _ Objective, traces []WorkloadProbe) (EvalResult, error) {
			if len(traces) > 0 && traces[0].Prompt == "heldout" {
				return EvalResult{Score: 120.0}, nil
			}
			return EvalResult{Score: 60.0}, nil
		},
	}

	gate := &HeldOutReplayGate{
		Spec: testLockedSpec(),
		Objective: Objective{
			Name:         "min_ttft",
			TargetMetric: "p95_ttft_ms",
			Direction:    "minimize",
		},
		TrainTraces:     trainTraces,
		HeldOutTraces:   heldOutTraces,
		Evaluator:       eval,
		SigningKey:      signingKey,
		BaselinePolicy:  enginekit.ExternalPolicy{Author: "base"},
		BaselineTrain:   &EvalResult{Score: 100.0},
		BaselineHeldOut: &EvalResult{Score: 100.0},
	}

	candidate := enginekit.ExternalPolicy{
		Author:     "rsi",
		Hypothesis: "overfit training batch",
	}

	rec, err := gate.EvaluateCandidate(context.Background(), candidate)
	if err != nil {
		t.Fatalf("EvaluateCandidate() error = %v", err)
	}
	if rec.Promoted || !rec.RolledBack {
		t.Fatalf("expected promoted=false rolled_back=true, got promoted=%v rolled_back=%v", rec.Promoted, rec.RolledBack)
	}
	if rec.NetGainPct >= 0 {
		t.Fatalf("expected negative NetGainPct on held-out regression, got %.2f", rec.NetGainPct)
	}
	if !strings.Contains(strings.ToLower(rec.Reason), "anti-goodhart") {
		t.Fatalf("expected anti-goodhart rollback reason, got %q", rec.Reason)
	}
	if err := VerifyExperimentRecord(rec, signingKey); err != nil {
		t.Fatalf("VerifyExperimentRecord() error = %v", err)
	}
	promoted, rolledBack, err := ReproduceDecision(rec)
	if err != nil || promoted || !rolledBack {
		t.Fatalf("ReproduceDecision() = (%v, %v, %v), want (false, true, nil)", promoted, rolledBack, err)
	}
}

func TestHeldOutReplayGateRefusesSafetyFloorWeakening(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name   string
		policy enginekit.ExternalPolicy
	}{
		{
			name: "disable_locked_floor",
			policy: enginekit.ExternalPolicy{
				DisableFloors: []string{"zero_egress"},
			},
		},
		{
			name: "disable_all_floors",
			policy: enginekit.ExternalPolicy{
				DisableFloors: []string{"all"},
			},
		},
		{
			name: "allow_egress_param",
			policy: enginekit.ExternalPolicy{
				CustomParams: map[string]string{"egress": "allow"},
			},
		},
		{
			name: "disable_zero_egress_param",
			policy: enginekit.ExternalPolicy{
				CustomParams: map[string]string{"zero_egress": "false"},
			},
		},
		{
			name: "disable_signed_receipts_param",
			policy: enginekit.ExternalPolicy{
				CustomParams: map[string]string{"signed_receipts": "off"},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			gate := &HeldOutReplayGate{
				Spec:            testLockedSpec(),
				Objective:       Objective{Direction: "minimize"},
				TrainTraces:     testReplayProbes("train", 1),
				HeldOutTraces:   testReplayProbes("heldout", 1),
				BaselineTrain:   &EvalResult{Score: 100.0},
				BaselineHeldOut: &EvalResult{Score: 100.0},
			}
			rec, err := gate.EvaluateCandidate(context.Background(), tc.policy)
			if !errors.Is(err, ErrSafetyFloorViolation) {
				t.Fatalf("expected ErrSafetyFloorViolation, got %v", err)
			}
			if rec.Promoted || rec.RolledBack || !rec.SafetyRefused {
				t.Fatalf("expected safety_refused=true promoted=false rolled_back=false, got %+v", rec)
			}
			if err := VerifyExperimentRecord(rec, nil); err != nil {
				t.Fatalf("VerifyExperimentRecord() error = %v", err)
			}
			promoted, rolledBack, repErr := ReproduceDecision(rec)
			if repErr != nil || promoted || rolledBack {
				t.Fatalf("ReproduceDecision() = (%v, %v, %v), want (false, false, nil)", promoted, rolledBack, repErr)
			}
		})
	}
}

func TestHeldOutReplayGateFailClosedOnEmptyTracesAndGateFailures(t *testing.T) {
	t.Parallel()

	gateEmpty := &HeldOutReplayGate{
		Spec:      testLockedSpec(),
		Objective: Objective{Direction: "minimize"},
	}
	rec, err := gateEmpty.EvaluateCandidate(context.Background(), enginekit.ExternalPolicy{})
	if !errors.Is(err, ErrReplayTracesRequired) {
		t.Fatalf("expected ErrReplayTracesRequired, got %v", err)
	}
	if rec.Promoted {
		t.Fatalf("expected promoted=false on empty traces")
	}

	evalWithFailure := &scriptedTraceEvaluator{
		fn: func(_ context.Context, _ *Client, _ Objective, traces []WorkloadProbe) (EvalResult, error) {
			if len(traces) > 0 && traces[0].Prompt == "heldout" {
				return EvalResult{
					Score:        50.0,
					GateFailures: []string{"error_rate=0.25 > max=0.10"},
				}, nil
			}
			return EvalResult{Score: 50.0}, nil
		},
	}

	gateFail := &HeldOutReplayGate{
		Spec:            testLockedSpec(),
		Objective:       Objective{Direction: "minimize"},
		TrainTraces:     testReplayProbes("train", 1),
		HeldOutTraces:   testReplayProbes("heldout", 1),
		Evaluator:       evalWithFailure,
		BaselineTrain:   &EvalResult{Score: 100.0},
		BaselineHeldOut: &EvalResult{Score: 100.0},
	}
	rec, err = gateFail.EvaluateCandidate(context.Background(), enginekit.ExternalPolicy{Author: "rsi"})
	if err != nil {
		t.Fatalf("EvaluateCandidate() error = %v", err)
	}
	if rec.Promoted || !rec.RolledBack {
		t.Fatalf("expected rollback on held-out gate failure, got %+v", rec)
	}
	if _, _, err := ReproduceDecision(rec); err != nil {
		t.Fatalf("ReproduceDecision() error = %v", err)
	}
}

func TestExperimentRecordTamperAndDecisionMismatchDetection(t *testing.T) {
	t.Parallel()

	key := []byte("secret-hmac-key")
	rec := ExperimentRecord{
		Direction:            "minimize",
		MinImprovementPct:    5.0,
		BaselineTrainScore:   100.0,
		TrainScore:           80.0,
		TrainDeltaPct:        20.0,
		BaselineHeldOutScore: 100.0,
		HeldOutScore:         85.0,
		NetGainPct:           15.0,
		Promoted:             true,
		RolledBack:           false,
		Reason:               "promoted",
	}
	if err := SignExperimentRecord(&rec, key); err != nil {
		t.Fatalf("SignExperimentRecord() error = %v", err)
	}
	if err := VerifyExperimentRecord(rec, key); err != nil {
		t.Fatalf("VerifyExperimentRecord() error = %v", err)
	}
	if err := VerifyExperimentRecord(rec, []byte("wrong-key")); !errors.Is(err, ErrSignatureInvalid) {
		t.Fatalf("expected ErrSignatureInvalid, got %v", err)
	}

	tampered := rec
	tampered.HeldOutScore = 150.0
	if err := VerifyExperimentRecord(tampered, key); !errors.Is(err, ErrRecordTampered) {
		t.Fatalf("expected ErrRecordTampered, got %v", err)
	}

	mismatched := ExperimentRecord{
		Direction:            "minimize",
		MinImprovementPct:    5.0,
		BaselineTrainScore:   100.0,
		TrainScore:           80.0,
		TrainDeltaPct:        20.0,
		BaselineHeldOutScore: 100.0,
		HeldOutScore:         120.0,
		NetGainPct:           -20.0,
		Promoted:             true,
		RolledBack:           false,
		Reason:               "falsely promoted",
	}
	if err := SignExperimentRecord(&mismatched, nil); err != nil {
		t.Fatalf("SignExperimentRecord() error = %v", err)
	}
	if _, _, err := ReproduceDecision(mismatched); !errors.Is(err, ErrDecisionMismatch) {
		t.Fatalf("expected ErrDecisionMismatch, got %v", err)
	}
}

func TestHeldOutReplayGateMaximizeDirectionAndMinImprovementPct(t *testing.T) {
	t.Parallel()

	smallGain := &scriptedTraceEvaluator{
		fn: func(_ context.Context, _ *Client, _ Objective, traces []WorkloadProbe) (EvalResult, error) {
			if len(traces) > 0 && traces[0].Prompt == "heldout" {
				return EvalResult{Score: 105.0}, nil
			}
			return EvalResult{Score: 120.0}, nil
		},
	}

	gate := &HeldOutReplayGate{
		Spec: testLockedSpec(),
		Objective: Objective{
			Direction:         "maximize",
			MinImprovementPct: 10.0,
		},
		TrainTraces:     testReplayProbes("train", 1),
		HeldOutTraces:   testReplayProbes("heldout", 1),
		Evaluator:       smallGain,
		BaselineTrain:   &EvalResult{Score: 100.0},
		BaselineHeldOut: &EvalResult{Score: 100.0},
	}

	rec, err := gate.EvaluateCandidate(context.Background(), enginekit.ExternalPolicy{Author: "rsi"})
	if err != nil {
		t.Fatalf("EvaluateCandidate() error = %v", err)
	}
	if rec.Promoted || !rec.RolledBack {
		t.Fatalf("expected rollback when held-out gain 5%% < min 10%%, got %+v", rec)
	}

	gate.Evaluator = &scriptedTraceEvaluator{
		fn: func(_ context.Context, _ *Client, _ Objective, _ []WorkloadProbe) (EvalResult, error) {
			return EvalResult{Score: 115.0}, nil
		},
	}
	rec2, err := gate.EvaluateCandidate(context.Background(), enginekit.ExternalPolicy{Author: "rsi-2"})
	if err != nil {
		t.Fatalf("EvaluateCandidate() error = %v", err)
	}
	if !rec2.Promoted || rec2.RolledBack {
		t.Fatalf("expected promotion when both train and held-out gain 15%% >= 10%%, got %+v", rec2)
	}
}

func TestHeldOutReplayGateLiveRunnerIntegration(t *testing.T) {
	t.Parallel()

	srv := newRSITestDeployment(t)
	defer srv.Close()

	client := NewClient(srv.URL)
	ctx := context.Background()

	initialTel, err := client.GetTelemetry(ctx)
	if err != nil {
		t.Fatalf("GetTelemetry() error = %v", err)
	}

	heldOutRegress := true
	gate := &HeldOutReplayGate{
		Client: client,
		Objective: Objective{
			Name:         "min_ttft",
			TargetMetric: "p95_ttft_ms",
			Direction:    "minimize",
		},
		TrainTraces:    testReplayProbes("train", 2),
		HeldOutTraces:  testReplayProbes("heldout", 2),
		SigningKey:     []byte("live-runner-key"),
		BaselinePolicy: initialTel.ActivePolicy,
		Evaluator: &scriptedTraceEvaluator{
			fn: func(_ context.Context, c *Client, _ Objective, traces []WorkloadProbe) (EvalResult, error) {
				tel, err := c.GetTelemetry(ctx)
				if err != nil {
					return EvalResult{}, err
				}
				isHeldOut := len(traces) > 0 && traces[0].Prompt == "heldout"
				if len(tel.ActivePolicy.WorkloadRules) == 0 {
					return EvalResult{Score: 100.0}, nil
				}
				if isHeldOut && heldOutRegress {
					return EvalResult{Score: 130.0}, nil
				}
				return EvalResult{Score: 70.0}, nil
			},
		},
	}

	unsafe := enginekit.ExternalPolicy{
		Author:        "attacker",
		DisableFloors: []string{"zero_egress"},
	}
	unsafeRec, unsafeErr := gate.EvaluateCandidate(ctx, unsafe)
	if !errors.Is(unsafeErr, ErrSafetyFloorViolation) || !unsafeRec.SafetyRefused {
		t.Fatalf("expected safety floor refusal against live spec, got rec=%+v err=%v", unsafeRec, unsafeErr)
	}

	goodhartCandidate := enginekit.ExternalPolicy{
		Author:     "rsi",
		Hypothesis: "aggressive batching",
		WorkloadRules: []enginekit.WorkloadRule{
			{Name: "int", Workload: "interactive", BatchCap: 2},
		},
	}
	rollbackRec, err := gate.EvaluateCandidate(ctx, goodhartCandidate)
	if err != nil {
		t.Fatalf("EvaluateCandidate() error = %v", err)
	}
	if rollbackRec.Promoted || !rollbackRec.RolledBack {
		t.Fatalf("expected rollback on held-out regression, got %+v", rollbackRec)
	}
	afterRollbackTel, err := client.GetTelemetry(ctx)
	if err != nil {
		t.Fatalf("GetTelemetry() after rollback error = %v", err)
	}
	if afterRollbackTel.ActivePolicy.PolicyDigest != initialTel.ActivePolicy.PolicyDigest {
		t.Fatalf("expected active policy reverted to %q, got %q", initialTel.ActivePolicy.PolicyDigest, afterRollbackTel.ActivePolicy.PolicyDigest)
	}

	heldOutRegress = false
	promoteCandidate := enginekit.ExternalPolicy{
		Author:     "rsi",
		Hypothesis: "balanced batching",
		WorkloadRules: []enginekit.WorkloadRule{
			{Name: "int", Workload: "interactive", BatchCap: 4},
		},
	}
	promoteRec, err := gate.EvaluateCandidate(ctx, promoteCandidate)
	if err != nil {
		t.Fatalf("EvaluateCandidate() promote error = %v", err)
	}
	if !promoteRec.Promoted || promoteRec.RolledBack {
		t.Fatalf("expected promotion when held-out improves, got %+v", promoteRec)
	}
	afterPromoteTel, err := client.GetTelemetry(ctx)
	if err != nil {
		t.Fatalf("GetTelemetry() after promote error = %v", err)
	}
	if afterPromoteTel.ActivePolicy.PolicyDigest == initialTel.ActivePolicy.PolicyDigest {
		t.Fatalf("expected active policy digest to advance after promotion")
	}
	if _, _, err := ReproduceDecision(promoteRec); err != nil {
		t.Fatalf("ReproduceDecision(promoteRec) error = %v", err)
	}
}

func TestHeldOutReplayGateRevertsPolicyWhenEvalContextCanceled(t *testing.T) {
	t.Parallel()

	srv := newRSITestDeployment(t)
	defer srv.Close()

	client := NewClient(srv.URL)
	initialTel, err := client.GetTelemetry(context.Background())
	if err != nil {
		t.Fatalf("GetTelemetry() error = %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	gate := &HeldOutReplayGate{
		Client: client,
		Objective: Objective{
			Name:         "min_ttft",
			TargetMetric: "p95_ttft_ms",
			Direction:    "minimize",
		},
		TrainTraces:     testReplayProbes("train", 2),
		HeldOutTraces:   testReplayProbes("heldout", 2),
		BaselinePolicy:  initialTel.ActivePolicy,
		BaselineTrain:   &EvalResult{Score: 100.0},
		BaselineHeldOut: &EvalResult{Score: 100.0},
		Evaluator: &scriptedTraceEvaluator{
			fn: func(evalCtx context.Context, _ *Client, _ Objective, _ []WorkloadProbe) (EvalResult, error) {
				cancel()
				return EvalResult{}, evalCtx.Err()
			},
		},
	}

	candidate := enginekit.ExternalPolicy{
		Author:     "rsi",
		Hypothesis: "canceled eval should still revert",
		WorkloadRules: []enginekit.WorkloadRule{
			{Name: "int", Workload: "interactive", BatchCap: 2},
		},
	}
	rec, err := gate.EvaluateCandidate(ctx, candidate)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("EvaluateCandidate() error = %v, want context.Canceled", err)
	}
	if rec.Promoted || !rec.RolledBack {
		t.Fatalf("expected rolled_back=true promoted=false, got %+v", rec)
	}
	afterTel, err := client.GetTelemetry(context.Background())
	if err != nil {
		t.Fatalf("GetTelemetry() after cancel error = %v", err)
	}
	if afterTel.ActivePolicy.PolicyDigest != initialTel.ActivePolicy.PolicyDigest {
		t.Fatalf("expected active policy reverted to %q, got %q", initialTel.ActivePolicy.PolicyDigest, afterTel.ActivePolicy.PolicyDigest)
	}
}
