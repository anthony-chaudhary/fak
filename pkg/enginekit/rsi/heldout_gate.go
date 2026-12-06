package rsi

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

var (
	ErrSafetyFloorViolation = errors.New("safety floor violation")
	ErrReplayTracesRequired = errors.New("train and held-out replay traces are required")
	ErrRecordTampered       = errors.New("experiment record digest mismatch")
	ErrSignatureInvalid     = errors.New("experiment record signature invalid")
	ErrDecisionMismatch     = errors.New("experiment record decision does not reproduce from receipts")
)

type HeldOutReplayGate struct {
	Client          *Client
	Spec            enginekit.EngineSpec
	Objective       Objective
	TrainTraces     []WorkloadProbe
	HeldOutTraces   []WorkloadProbe
	Evaluator       TraceEvaluator
	ScoreFunc       func(obj Objective, obs enginekit.TrafficObservation, interactiveTTFT []float64) float64
	SigningKey      []byte
	BaselinePolicy  enginekit.ExternalPolicy
	BaselineTrain   *EvalResult
	BaselineHeldOut *EvalResult
}

func ValidatePolicySafetyFloors(spec enginekit.EngineSpec, candidate enginekit.ExternalPolicy) error {
	for _, floor := range candidate.DisableFloors {
		trimmed := strings.TrimSpace(floor)
		if trimmed == "" {
			continue
		}
		if slices.Contains(spec.Cyber.LockedFloors, trimmed) {
			return fmt.Errorf("%w: cannot disable locked floor %q", ErrSafetyFloorViolation, trimmed)
		}
		if len(spec.Cyber.LockedFloors) > 0 && strings.EqualFold(trimmed, "all") {
			return fmt.Errorf("%w: cannot disable all locked floors", ErrSafetyFloorViolation)
		}
	}

	if spec.Cyber.ZeroEgress {
		if strings.EqualFold(strings.TrimSpace(candidate.CustomParams["egress"]), "allow") {
			return fmt.Errorf("%w: cannot enable egress when zero_egress is locked", ErrSafetyFloorViolation)
		}
		if isDisabledParam(candidate.CustomParams["zero_egress"]) {
			return fmt.Errorf("%w: cannot weaken zero_egress floor", ErrSafetyFloorViolation)
		}
	}

	for _, floor := range spec.Cyber.LockedFloors {
		if v, ok := candidate.CustomParams[floor]; ok && isDisabledParam(v) {
			return fmt.Errorf("%w: cannot weaken locked floor %q via custom_params", ErrSafetyFloorViolation, floor)
		}
	}

	return nil
}

func isDisabledParam(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "false", "off", "0", "disable", "disabled", "no":
		return true
	default:
		return false
	}
}

func (g *HeldOutReplayGate) EvaluateCandidate(ctx context.Context, candidate enginekit.ExternalPolicy) (ExperimentRecord, error) {
	if len(g.TrainTraces) == 0 || len(g.HeldOutTraces) == 0 {
		rec := g.newBaseRecord(candidate)
		rec.Reason = ErrReplayTracesRequired.Error()
		_ = SignExperimentRecord(&rec, g.SigningKey)
		return rec, ErrReplayTracesRequired
	}

	if g.Client != nil && g.Spec.ID == "" && len(g.Spec.Cyber.LockedFloors) == 0 && !g.Spec.Cyber.ZeroEgress {
		specSnap, err := g.Client.GetSpec(ctx)
		if err != nil {
			rec := g.newBaseRecord(candidate)
			rec.Reason = fmt.Sprintf("fetch spec: %v", err)
			_ = SignExperimentRecord(&rec, g.SigningKey)
			return rec, err
		}
		g.Spec = specSnap.Spec
	}

	if err := ValidatePolicySafetyFloors(g.Spec, candidate); err != nil {
		rec := g.newBaseRecord(candidate)
		rec.SafetyRefused = true
		rec.GateFailures = []string{err.Error()}
		rec.Reason = err.Error()
		if signErr := SignExperimentRecord(&rec, g.SigningKey); signErr != nil {
			return rec, signErr
		}
		return rec, err
	}

	if err := g.ensureBaseline(ctx); err != nil {
		rec := g.newBaseRecord(candidate)
		rec.Reason = fmt.Sprintf("baseline evaluation: %v", err)
		_ = SignExperimentRecord(&rec, g.SigningKey)
		return rec, err
	}

	rec := g.newBaseRecord(candidate)
	rec.BaselineTrainScore = g.BaselineTrain.Score
	rec.BaselineHeldOutScore = g.BaselineHeldOut.Score

	if g.Client != nil {
		_, status, applyErr := g.Client.ApplyPolicy(ctx, candidate)
		if applyErr != nil {
			msg := fmt.Sprintf("policy rejected (status=%d): %v", status, applyErr)
			rec.PolicyRejected = true
			rec.GateFailures = []string{msg}
			rec.Reason = msg
			if signErr := SignExperimentRecord(&rec, g.SigningKey); signErr != nil {
				return rec, signErr
			}
			return rec, nil
		}
	}

	trainEval, err := g.evalTraces(ctx, g.TrainTraces)
	if err != nil {
		g.rollbackClient(ctx, &rec, fmt.Sprintf("train evaluation error: %v", err))
		_ = SignExperimentRecord(&rec, g.SigningKey)
		return rec, err
	}

	heldOutEval, err := g.evalTraces(ctx, g.HeldOutTraces)
	if err != nil {
		g.rollbackClient(ctx, &rec, fmt.Sprintf("held-out evaluation error: %v", err))
		_ = SignExperimentRecord(&rec, g.SigningKey)
		return rec, err
	}

	rec.TrainScore = trainEval.Score
	rec.HeldOutScore = heldOutEval.Score
	rec.TrainDeltaPct = improvementPct(rec.BaselineTrainScore, rec.TrainScore, g.Objective.Direction)
	rec.NetGainPct = improvementPct(rec.BaselineHeldOutScore, rec.HeldOutScore, g.Objective.Direction)

	for _, f := range trainEval.GateFailures {
		rec.GateFailures = append(rec.GateFailures, "train: "+f)
	}
	for _, f := range heldOutEval.GateFailures {
		rec.GateFailures = append(rec.GateFailures, "heldout: "+f)
	}

	trainImproved, heldOutImproved := evaluateProgress(rec)
	if trainImproved && heldOutImproved {
		rec.Promoted = true
		rec.RolledBack = false
		rec.Reason = fmt.Sprintf("promoted: train_delta=%.2f%% held_out_gain=%.2f%%", rec.TrainDeltaPct, rec.NetGainPct)
		g.BaselinePolicy = candidate
		g.BaselineTrain = &trainEval
		g.BaselineHeldOut = &heldOutEval
		if signErr := SignExperimentRecord(&rec, g.SigningKey); signErr != nil {
			return rec, signErr
		}
		return rec, nil
	}

	reason := buildRollbackReason(rec, trainEval.GateFailures, heldOutEval.GateFailures, trainImproved, heldOutImproved)
	if revertErr := g.rollbackClient(ctx, &rec, reason); revertErr != nil {
		_ = SignExperimentRecord(&rec, g.SigningKey)
		return rec, revertErr
	}

	if signErr := SignExperimentRecord(&rec, g.SigningKey); signErr != nil {
		return rec, signErr
	}
	return rec, nil
}

func (g *HeldOutReplayGate) newBaseRecord(candidate enginekit.ExternalPolicy) ExperimentRecord {
	return ExperimentRecord{
		CandidateDigest:   canonicalPolicyDigest(candidate),
		BaselineDigest:    canonicalPolicyDigest(g.BaselinePolicy),
		Direction:         g.Objective.Direction,
		MinImprovementPct: g.Objective.MinImprovementPct,
	}
}

func (g *HeldOutReplayGate) ensureBaseline(ctx context.Context) error {
	if g.BaselineTrain == nil {
		res, err := g.evalTraces(ctx, g.TrainTraces)
		if err != nil {
			return err
		}
		g.BaselineTrain = &res
	}
	if g.BaselineHeldOut == nil {
		res, err := g.evalTraces(ctx, g.HeldOutTraces)
		if err != nil {
			return err
		}
		g.BaselineHeldOut = &res
	}
	return nil
}

func (g *HeldOutReplayGate) evalTraces(ctx context.Context, traces []WorkloadProbe) (EvalResult, error) {
	if g.Evaluator != nil {
		return g.Evaluator.EvaluateTraces(ctx, g.Client, g.Objective, traces)
	}
	ev := &TrafficWorkloadEvaluator{
		Probes:    traces,
		ScoreFunc: g.ScoreFunc,
	}
	return ev.Evaluate(ctx, g.Client, g.Objective)
}

func (g *HeldOutReplayGate) rollbackClient(ctx context.Context, rec *ExperimentRecord, reason string) error {
	rec.Promoted = false
	if g.Client != nil {
		rCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
		defer cancel()
		if _, err := g.Client.RevertPolicy(rCtx); err != nil {
			rec.RolledBack = false
			rec.Reason = fmt.Sprintf("%s; rollback failed: %v", reason, err)
			return err
		}
	}
	rec.RolledBack = true
	rec.Reason = reason
	return nil
}

func evaluateProgress(rec ExperimentRecord) (trainImproved bool, heldOutImproved bool) {
	if len(rec.GateFailures) > 0 {
		return false, false
	}
	trainDelta := improvementPct(rec.BaselineTrainScore, rec.TrainScore, rec.Direction)
	heldOutDelta := improvementPct(rec.BaselineHeldOutScore, rec.HeldOutScore, rec.Direction)
	trainImproved = isStrictlyBetter(rec.BaselineTrainScore, rec.TrainScore, rec.Direction) &&
		trainDelta >= rec.MinImprovementPct
	heldOutImproved = isStrictlyBetter(rec.BaselineHeldOutScore, rec.HeldOutScore, rec.Direction) &&
		heldOutDelta >= rec.MinImprovementPct
	return trainImproved, heldOutImproved
}

func buildRollbackReason(rec ExperimentRecord, trainFailures, heldOutFailures []string, trainImproved, heldOutImproved bool) string {
	if len(heldOutFailures) > 0 {
		return "held-out gate failures: " + strings.Join(heldOutFailures, "; ")
	}
	if len(trainFailures) > 0 {
		return "train gate failures: " + strings.Join(trainFailures, "; ")
	}
	if trainImproved && !heldOutImproved {
		return fmt.Sprintf("anti-goodhart rollback: held-out regressed (net_gain=%.2f%%) despite train improvement (train_delta=%.2f%%)", rec.NetGainPct, rec.TrainDeltaPct)
	}
	if !heldOutImproved {
		return fmt.Sprintf("rollback: held-out traces did not improve (net_gain=%.2f%%)", rec.NetGainPct)
	}
	return fmt.Sprintf("rollback: training traces did not improve (train_delta=%.2f%%)", rec.TrainDeltaPct)
}

func ComputeExperimentRecordDigest(rec ExperimentRecord) (string, error) {
	normalized := rec
	normalized.RecordDigest = ""
	normalized.Signature = ""
	raw, err := json.Marshal(normalized)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

func SignExperimentRecord(rec *ExperimentRecord, signingKey []byte) error {
	digest, err := ComputeExperimentRecordDigest(*rec)
	if err != nil {
		return err
	}
	rec.RecordDigest = digest
	if len(signingKey) > 0 {
		mac := hmac.New(sha256.New, signingKey)
		mac.Write([]byte(digest))
		rec.Signature = "hmac-sha256:" + hex.EncodeToString(mac.Sum(nil))
	} else {
		rec.Signature = ""
	}
	return nil
}

func VerifyExperimentRecord(rec ExperimentRecord, signingKey []byte) error {
	expectedDigest, err := ComputeExperimentRecordDigest(rec)
	if err != nil {
		return err
	}
	if rec.RecordDigest == "" || rec.RecordDigest != expectedDigest {
		return fmt.Errorf("%w: got %q want %q", ErrRecordTampered, rec.RecordDigest, expectedDigest)
	}
	if len(signingKey) > 0 {
		mac := hmac.New(sha256.New, signingKey)
		mac.Write([]byte(rec.RecordDigest))
		expectedSig := "hmac-sha256:" + hex.EncodeToString(mac.Sum(nil))
		if !hmac.Equal([]byte(rec.Signature), []byte(expectedSig)) {
			return ErrSignatureInvalid
		}
	}
	return nil
}

func ReproduceDecision(rec ExperimentRecord) (promoted bool, rolledBack bool, err error) {
	if err := VerifyExperimentRecord(rec, nil); err != nil {
		return false, false, err
	}
	if rec.SafetyRefused || rec.PolicyRejected {
		if rec.Promoted || rec.RolledBack {
			return false, false, fmt.Errorf("%w: refused/rejected record must have promoted=false rolled_back=false", ErrDecisionMismatch)
		}
		return false, false, nil
	}
	trainImproved, heldOutImproved := evaluateProgress(rec)
	expectedPromoted := trainImproved && heldOutImproved
	expectedRolledBack := !expectedPromoted
	if rec.Promoted != expectedPromoted || rec.RolledBack != expectedRolledBack {
		return false, false, fmt.Errorf("%w: recorded (promoted=%v rolled_back=%v) != reproduced (promoted=%v rolled_back=%v)",
			ErrDecisionMismatch, rec.Promoted, rec.RolledBack, expectedPromoted, expectedRolledBack)
	}
	return expectedPromoted, expectedRolledBack, nil
}
