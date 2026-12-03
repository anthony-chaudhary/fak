package toolcallcontrol

import (
	"fmt"
	"math"
	"strings"
)

// ResultBudgetScorecardSchema identifies the paired net-true scorecard contract.
const ResultBudgetScorecardSchema = "fak-tool-result-budget-scorecard/1"

// ResultBudgetBasis classifies whether an axis was directly observed or estimated.
type ResultBudgetBasis string

const (
	ResultBudgetBasisObserved    ResultBudgetBasis = "observed"
	ResultBudgetBasisEstimated   ResultBudgetBasis = "estimated"
	ResultBudgetBasisUnavailable ResultBudgetBasis = "unavailable"
)

// ResultBudgetScoreVerdict is the closed outcome of a paired scorecard evaluation.
type ResultBudgetScoreVerdict string

const (
	ResultBudgetVerdictNetTrue ResultBudgetScoreVerdict = "net_true"
	ResultBudgetVerdictRefused ResultBudgetScoreVerdict = "refused"
)

// ResultBudgetScoreReason is the closed typed reason vocabulary for scorecard verdicts.
type ResultBudgetScoreReason string

const (
	ResultBudgetReasonNetTrueObserved    ResultBudgetScoreReason = "net_true_observed_improvement"
	ResultBudgetReasonMissingProvenance  ResultBudgetScoreReason = "missing_provenance"
	ResultBudgetReasonProvenanceMismatch ResultBudgetScoreReason = "provenance_mismatch"
	ResultBudgetReasonSampleMismatch     ResultBudgetScoreReason = "sample_mismatch"
	ResultBudgetReasonInvalidTotals      ResultBudgetScoreReason = "invalid_totals"
	ResultBudgetReasonEstimatedBasis     ResultBudgetScoreReason = "estimated_basis"
	ResultBudgetReasonQualityRegression  ResultBudgetScoreReason = "quality_regression"
	ResultBudgetReasonCostRegression     ResultBudgetScoreReason = "cost_regression"
	ResultBudgetReasonNoObservedGain     ResultBudgetScoreReason = "no_observed_cost_gain"
)

// ResultBudgetWorkload identifies the matched workload and execution envelope.
type ResultBudgetWorkload struct {
	WorkloadDigest string `json:"workload_digest"`
	EnvelopeDigest string `json:"envelope_digest"`
}

// ResultBudgetAxisBasis records the measurement basis for each independent cost axis.
type ResultBudgetAxisBasis struct {
	ResponseBytes         ResultBudgetBasis `json:"response_bytes"`
	ToolLatency           ResultBudgetBasis `json:"tool_latency"`
	BranchLatency         ResultBudgetBasis `json:"branch_latency"`
	BranchInputTokens     ResultBudgetBasis `json:"branch_input_tokens"`
	BranchOutputTokens    ResultBudgetBasis `json:"branch_output_tokens"`
	BranchModelRoundTrips ResultBudgetBasis `json:"branch_model_round_trips"`
}

// ResultBudgetArmObservation holds one arm's provenance, unit-separated totals, overhead, and quality signals.
type ResultBudgetArmObservation struct {
	ArtifactID                 string                `json:"artifact_id"`
	Policy                     ResultBudgetArtifact  `json:"policy"`
	Workload                   ResultBudgetWorkload  `json:"workload"`
	Samples                    int64                 `json:"samples"`
	RequestedItems             int64                 `json:"requested_items"`
	EffectiveItems             int64                 `json:"effective_items"`
	ActualItems                int64                 `json:"actual_items"`
	ResponseBytes              int64                 `json:"response_bytes"`
	ToolLatencyNanos           int64                 `json:"tool_latency_ns"`
	BranchLatencyNanos         int64                 `json:"branch_latency_ns"`
	BranchInputTokens          int64                 `json:"branch_input_tokens"`
	BranchOutputTokens         int64                 `json:"branch_output_tokens"`
	BranchModelRoundTrips      int64                 `json:"branch_model_round_trips"`
	OverheadBytes              int64                 `json:"overhead_bytes"`
	OverheadLatencyNanos       int64                 `json:"overhead_latency_ns"`
	OverheadInputTokens        int64                 `json:"overhead_input_tokens"`
	OverheadOutputTokens       int64                 `json:"overhead_output_tokens"`
	OverheadModelRoundTrips    int64                 `json:"overhead_model_round_trips"`
	TaskSuccesses              int64                 `json:"task_successes"`
	MissingEvidenceCorrections int64                 `json:"missing_evidence_corrections"`
	Overrides                  int64                 `json:"overrides"`
	Continuations              int64                 `json:"continuations"`
	ImmediateRefetches         int64                 `json:"immediate_refetches"`
	Basis                      ResultBudgetAxisBasis `json:"basis"`
}

// ResultBudgetScoreInput pairs a baseline control arm with a candidate arm.
type ResultBudgetScoreInput struct {
	Baseline  ResultBudgetArmObservation `json:"baseline"`
	Candidate ResultBudgetArmObservation `json:"candidate"`
}

// ResultBudgetCostAxisDelta reports one unit-separated cost axis without cross-unit conversion.
type ResultBudgetCostAxisDelta struct {
	Axis               string            `json:"axis"`
	Unit               string            `json:"unit"`
	BaselineBasis      ResultBudgetBasis `json:"baseline_basis"`
	CandidateBasis     ResultBudgetBasis `json:"candidate_basis"`
	ComparableObserved bool              `json:"comparable_observed"`
	BaselineEffective  int64             `json:"baseline_effective"`
	CandidateEffective int64             `json:"candidate_effective"`
	Delta              int64             `json:"delta"`
}

// ResultBudgetItemCountsSummary reports descriptive-only item counts (never used for gain verdicts).
type ResultBudgetItemCountsSummary struct {
	BaselineRequested  int64 `json:"baseline_requested_items"`
	CandidateRequested int64 `json:"candidate_requested_items"`
	BaselineEffective  int64 `json:"baseline_effective_items"`
	CandidateEffective int64 `json:"candidate_effective_items"`
	BaselineActual     int64 `json:"baseline_actual_items"`
	CandidateActual    int64 `json:"candidate_actual_items"`
}

// ResultBudgetQualityDelta reports task quality and recovery signals across the paired arms.
type ResultBudgetQualityDelta struct {
	BaselineTaskSuccesses               int64 `json:"baseline_task_successes"`
	CandidateTaskSuccesses              int64 `json:"candidate_task_successes"`
	BaselineMissingEvidenceCorrections  int64 `json:"baseline_missing_evidence_corrections"`
	CandidateMissingEvidenceCorrections int64 `json:"candidate_missing_evidence_corrections"`
	BaselineImmediateRefetches          int64 `json:"baseline_immediate_refetches"`
	CandidateImmediateRefetches         int64 `json:"candidate_immediate_refetches"`
	BaselineOverrides                   int64 `json:"baseline_overrides"`
	CandidateOverrides                  int64 `json:"candidate_overrides"`
	BaselineContinuations               int64 `json:"baseline_continuations"`
	CandidateContinuations              int64 `json:"candidate_continuations"`
}

// ResultBudgetScorecard is the deterministic, JSON-publishable paired comparison verdict.
type ResultBudgetScorecard struct {
	Schema              string                        `json:"schema"`
	Verdict             ResultBudgetScoreVerdict      `json:"verdict"`
	Reason              ResultBudgetScoreReason       `json:"reason"`
	Detail              string                        `json:"detail,omitempty"`
	BaselineArtifactID  string                        `json:"baseline_artifact_id"`
	CandidateArtifactID string                        `json:"candidate_artifact_id"`
	Policy              ResultBudgetArtifact          `json:"policy"`
	Workload            ResultBudgetWorkload          `json:"workload"`
	Samples             int64                         `json:"samples"`
	CostAxes            []ResultBudgetCostAxisDelta   `json:"cost_axes,omitempty"`
	ItemCounts          ResultBudgetItemCountsSummary `json:"item_counts"`
	Quality             ResultBudgetQualityDelta      `json:"quality"`
}

// ScoreResultBudgetPair deterministically grades one matched baseline/candidate pair.
func ScoreResultBudgetPair(input ResultBudgetScoreInput) ResultBudgetScorecard {
	base := normalizeScoreArm(input.Baseline)
	cand := normalizeScoreArm(input.Candidate)

	card := ResultBudgetScorecard{
		Schema:              ResultBudgetScorecardSchema,
		Verdict:             ResultBudgetVerdictRefused,
		BaselineArtifactID:  base.ArtifactID,
		CandidateArtifactID: cand.ArtifactID,
		Policy:              cand.Policy,
		Workload:            cand.Workload,
		Samples:             cand.Samples,
		ItemCounts: ResultBudgetItemCountsSummary{
			BaselineRequested:  base.RequestedItems,
			CandidateRequested: cand.RequestedItems,
			BaselineEffective:  base.EffectiveItems,
			CandidateEffective: cand.EffectiveItems,
			BaselineActual:     base.ActualItems,
			CandidateActual:    cand.ActualItems,
		},
		Quality: ResultBudgetQualityDelta{
			BaselineTaskSuccesses:               base.TaskSuccesses,
			CandidateTaskSuccesses:              cand.TaskSuccesses,
			BaselineMissingEvidenceCorrections:  base.MissingEvidenceCorrections,
			CandidateMissingEvidenceCorrections: cand.MissingEvidenceCorrections,
			BaselineImmediateRefetches:          base.ImmediateRefetches,
			CandidateImmediateRefetches:         cand.ImmediateRefetches,
			BaselineOverrides:                   base.Overrides,
			CandidateOverrides:                  cand.Overrides,
			BaselineContinuations:               base.Continuations,
			CandidateContinuations:              cand.Continuations,
		},
	}

	if reason, detail := validateScoreProvenancePresence(base, cand); reason != "" {
		card.Reason, card.Detail = reason, detail
		return card
	}
	if reason, detail := validateScoreArmTotals("baseline", base); reason != "" {
		card.Reason, card.Detail = reason, detail
		return card
	}
	if reason, detail := validateScoreArmTotals("candidate", cand); reason != "" {
		card.Reason, card.Detail = reason, detail
		return card
	}
	if reason, detail := validateScorePairMatch(base, cand); reason != "" {
		card.Reason, card.Detail = reason, detail
		return card
	}

	axes, err := buildScoreCostAxes(base, cand)
	if err != nil {
		card.Reason = ResultBudgetReasonInvalidTotals
		card.Detail = err.Error()
		return card
	}
	card.CostAxes = axes

	if detail := checkScoreQualityRegression(card.Quality); detail != "" {
		card.Reason = ResultBudgetReasonQualityRegression
		card.Detail = detail
		return card
	}

	if reason, detail := evaluateScoreCostAxes(axes); reason != "" {
		card.Reason, card.Detail = reason, detail
		return card
	}

	card.Verdict = ResultBudgetVerdictNetTrue
	card.Reason = ResultBudgetReasonNetTrueObserved
	card.Detail = "observed same-unit improvement with no cost or quality regression"
	return card
}

func normalizeScoreArm(arm ResultBudgetArmObservation) ResultBudgetArmObservation {
	arm.ArtifactID = strings.TrimSpace(arm.ArtifactID)
	arm.Policy.Name = strings.TrimSpace(arm.Policy.Name)
	arm.Policy.Version = strings.TrimSpace(arm.Policy.Version)
	arm.Policy.SHA256 = strings.TrimSpace(arm.Policy.SHA256)
	arm.Workload.WorkloadDigest = strings.TrimSpace(arm.Workload.WorkloadDigest)
	arm.Workload.EnvelopeDigest = strings.TrimSpace(arm.Workload.EnvelopeDigest)
	arm.Basis.ResponseBytes = ResultBudgetBasis(strings.TrimSpace(string(arm.Basis.ResponseBytes)))
	arm.Basis.ToolLatency = ResultBudgetBasis(strings.TrimSpace(string(arm.Basis.ToolLatency)))
	arm.Basis.BranchLatency = ResultBudgetBasis(strings.TrimSpace(string(arm.Basis.BranchLatency)))
	arm.Basis.BranchInputTokens = ResultBudgetBasis(strings.TrimSpace(string(arm.Basis.BranchInputTokens)))
	arm.Basis.BranchOutputTokens = ResultBudgetBasis(strings.TrimSpace(string(arm.Basis.BranchOutputTokens)))
	arm.Basis.BranchModelRoundTrips = ResultBudgetBasis(strings.TrimSpace(string(arm.Basis.BranchModelRoundTrips)))
	return arm
}

func validateScoreProvenancePresence(base, cand ResultBudgetArmObservation) (ResultBudgetScoreReason, string) {
	for _, arm := range []struct {
		label string
		obs   ResultBudgetArmObservation
	}{
		{label: "baseline", obs: base},
		{label: "candidate", obs: cand},
	} {
		requiredStrings := []struct {
			name string
			val  string
		}{
			{"artifact_id", arm.obs.ArtifactID},
			{"policy.name", arm.obs.Policy.Name},
			{"policy.version", arm.obs.Policy.Version},
			{"policy.sha256", arm.obs.Policy.SHA256},
			{"workload.workload_digest", arm.obs.Workload.WorkloadDigest},
			{"workload.envelope_digest", arm.obs.Workload.EnvelopeDigest},
			{"basis.response_bytes", string(arm.obs.Basis.ResponseBytes)},
			{"basis.tool_latency", string(arm.obs.Basis.ToolLatency)},
			{"basis.branch_latency", string(arm.obs.Basis.BranchLatency)},
			{"basis.branch_input_tokens", string(arm.obs.Basis.BranchInputTokens)},
			{"basis.branch_output_tokens", string(arm.obs.Basis.BranchOutputTokens)},
			{"basis.branch_model_round_trips", string(arm.obs.Basis.BranchModelRoundTrips)},
		}
		for _, field := range requiredStrings {
			if field.val == "" {
				return ResultBudgetReasonMissingProvenance, fmt.Sprintf("%s %s is required", arm.label, field.name)
			}
		}
	}
	return "", ""
}

func validateScoreArmTotals(label string, arm ResultBudgetArmObservation) (ResultBudgetScoreReason, string) {
	if arm.Samples <= 0 {
		return ResultBudgetReasonInvalidTotals, fmt.Sprintf("%s samples must be positive", label)
	}
	nonNegative := []struct {
		name string
		val  int64
	}{
		{"requested_items", arm.RequestedItems},
		{"effective_items", arm.EffectiveItems},
		{"actual_items", arm.ActualItems},
		{"response_bytes", arm.ResponseBytes},
		{"tool_latency_ns", arm.ToolLatencyNanos},
		{"branch_latency_ns", arm.BranchLatencyNanos},
		{"branch_input_tokens", arm.BranchInputTokens},
		{"branch_output_tokens", arm.BranchOutputTokens},
		{"branch_model_round_trips", arm.BranchModelRoundTrips},
		{"overhead_bytes", arm.OverheadBytes},
		{"overhead_latency_ns", arm.OverheadLatencyNanos},
		{"overhead_input_tokens", arm.OverheadInputTokens},
		{"overhead_output_tokens", arm.OverheadOutputTokens},
		{"overhead_model_round_trips", arm.OverheadModelRoundTrips},
		{"task_successes", arm.TaskSuccesses},
		{"missing_evidence_corrections", arm.MissingEvidenceCorrections},
		{"overrides", arm.Overrides},
		{"continuations", arm.Continuations},
		{"immediate_refetches", arm.ImmediateRefetches},
	}
	for _, field := range nonNegative {
		if field.val < 0 {
			return ResultBudgetReasonInvalidTotals, fmt.Sprintf("%s %s must be non-negative", label, field.name)
		}
	}
	if arm.TaskSuccesses > arm.Samples {
		return ResultBudgetReasonInvalidTotals, fmt.Sprintf("%s task_successes (%d) exceeds samples (%d)", label, arm.TaskSuccesses, arm.Samples)
	}

	basisChecks := []struct {
		name  string
		basis ResultBudgetBasis
		val   int64
	}{
		{"response_bytes", arm.Basis.ResponseBytes, arm.ResponseBytes},
		{"tool_latency", arm.Basis.ToolLatency, arm.ToolLatencyNanos},
		{"branch_latency", arm.Basis.BranchLatency, arm.BranchLatencyNanos},
		{"branch_input_tokens", arm.Basis.BranchInputTokens, arm.BranchInputTokens},
		{"branch_output_tokens", arm.Basis.BranchOutputTokens, arm.BranchOutputTokens},
		{"branch_model_round_trips", arm.Basis.BranchModelRoundTrips, arm.BranchModelRoundTrips},
	}
	for _, check := range basisChecks {
		switch check.basis {
		case ResultBudgetBasisObserved, ResultBudgetBasisEstimated:
		case ResultBudgetBasisUnavailable:
			if check.val > 0 {
				return ResultBudgetReasonInvalidTotals, fmt.Sprintf("%s %s is marked unavailable but has non-zero total %d", label, check.name, check.val)
			}
		default:
			return ResultBudgetReasonInvalidTotals, fmt.Sprintf("%s %s has invalid basis %q", label, check.name, check.basis)
		}
	}
	return "", ""
}

func validateScorePairMatch(base, cand ResultBudgetArmObservation) (ResultBudgetScoreReason, string) {
	if base.ArtifactID == cand.ArtifactID {
		return ResultBudgetReasonProvenanceMismatch, fmt.Sprintf("baseline and candidate artifact_id must differ (%q)", base.ArtifactID)
	}
	if base.Workload != cand.Workload {
		return ResultBudgetReasonProvenanceMismatch, "baseline and candidate workload/envelope digests do not match"
	}
	if base.Policy != cand.Policy {
		return ResultBudgetReasonProvenanceMismatch, "baseline and candidate policy identity do not match"
	}
	if base.Samples != cand.Samples {
		return ResultBudgetReasonSampleMismatch, fmt.Sprintf("baseline samples (%d) != candidate samples (%d)", base.Samples, cand.Samples)
	}
	return "", ""
}

func buildScoreCostAxes(base, cand ResultBudgetArmObservation) ([]ResultBudgetCostAxisDelta, error) {
	baseBytes, err := addScoreInt64("baseline bytes", base.ResponseBytes, base.OverheadBytes)
	if err != nil {
		return nil, err
	}
	candBytes, err := addScoreInt64("candidate bytes", cand.ResponseBytes, cand.OverheadBytes)
	if err != nil {
		return nil, err
	}

	baseLat, err := addScoreLatency(base)
	if err != nil {
		return nil, err
	}
	candLat, err := addScoreLatency(cand)
	if err != nil {
		return nil, err
	}

	baseInTok, err := addScoreInt64("baseline input tokens", base.BranchInputTokens, base.OverheadInputTokens)
	if err != nil {
		return nil, err
	}
	candInTok, err := addScoreInt64("candidate input tokens", cand.BranchInputTokens, cand.OverheadInputTokens)
	if err != nil {
		return nil, err
	}

	baseOutTok, err := addScoreInt64("baseline output tokens", base.BranchOutputTokens, base.OverheadOutputTokens)
	if err != nil {
		return nil, err
	}
	candOutTok, err := addScoreInt64("candidate output tokens", cand.BranchOutputTokens, cand.OverheadOutputTokens)
	if err != nil {
		return nil, err
	}

	baseTurns, err := addScoreInt64("baseline model round trips", base.BranchModelRoundTrips, base.OverheadModelRoundTrips)
	if err != nil {
		return nil, err
	}
	candTurns, err := addScoreInt64("candidate model round trips", cand.BranchModelRoundTrips, cand.OverheadModelRoundTrips)
	if err != nil {
		return nil, err
	}

	latBaseBasis := combineScoreLatencyBasis(base.Basis.ToolLatency, base.Basis.BranchLatency)
	latCandBasis := combineScoreLatencyBasis(cand.Basis.ToolLatency, cand.Basis.BranchLatency)

	specs := []struct {
		axis      string
		unit      string
		baseBasis ResultBudgetBasis
		candBasis ResultBudgetBasis
		baseVal   int64
		candVal   int64
	}{
		{"response_bytes", "bytes", base.Basis.ResponseBytes, cand.Basis.ResponseBytes, baseBytes, candBytes},
		{"latency_ns", "ns", latBaseBasis, latCandBasis, baseLat, candLat},
		{"branch_input_tokens", "tokens", base.Basis.BranchInputTokens, cand.Basis.BranchInputTokens, baseInTok, candInTok},
		{"branch_output_tokens", "tokens", base.Basis.BranchOutputTokens, cand.Basis.BranchOutputTokens, baseOutTok, candOutTok},
		{"branch_model_round_trips", "turns", base.Basis.BranchModelRoundTrips, cand.Basis.BranchModelRoundTrips, baseTurns, candTurns},
	}

	axes := make([]ResultBudgetCostAxisDelta, 0, len(specs))
	for _, spec := range specs {
		axes = append(axes, ResultBudgetCostAxisDelta{
			Axis:               spec.axis,
			Unit:               spec.unit,
			BaselineBasis:      spec.baseBasis,
			CandidateBasis:     spec.candBasis,
			ComparableObserved: spec.baseBasis == ResultBudgetBasisObserved && spec.candBasis == ResultBudgetBasisObserved,
			BaselineEffective:  spec.baseVal,
			CandidateEffective: spec.candVal,
			Delta:              spec.baseVal - spec.candVal,
		})
	}
	return axes, nil
}

func addScoreLatency(arm ResultBudgetArmObservation) (int64, error) {
	sum, err := addScoreInt64("tool+branch latency", arm.ToolLatencyNanos, arm.BranchLatencyNanos)
	if err != nil {
		return 0, err
	}
	return addScoreInt64("effective latency", sum, arm.OverheadLatencyNanos)
}

func addScoreInt64(name string, a, b int64) (int64, error) {
	if b > math.MaxInt64-a {
		return 0, fmt.Errorf("%s overflow", name)
	}
	return a + b, nil
}

func combineScoreLatencyBasis(toolBasis, branchBasis ResultBudgetBasis) ResultBudgetBasis {
	if toolBasis == ResultBudgetBasisObserved && branchBasis == ResultBudgetBasisObserved {
		return ResultBudgetBasisObserved
	}
	if toolBasis == ResultBudgetBasisUnavailable && branchBasis == ResultBudgetBasisUnavailable {
		return ResultBudgetBasisUnavailable
	}
	return ResultBudgetBasisEstimated
}

func checkScoreQualityRegression(q ResultBudgetQualityDelta) string {
	if q.CandidateTaskSuccesses < q.BaselineTaskSuccesses {
		return fmt.Sprintf("task_successes regressed from %d to %d", q.BaselineTaskSuccesses, q.CandidateTaskSuccesses)
	}
	if q.CandidateMissingEvidenceCorrections > q.BaselineMissingEvidenceCorrections {
		return fmt.Sprintf("missing_evidence_corrections increased from %d to %d", q.BaselineMissingEvidenceCorrections, q.CandidateMissingEvidenceCorrections)
	}
	if q.CandidateImmediateRefetches > q.BaselineImmediateRefetches {
		return fmt.Sprintf("immediate_refetches increased from %d to %d", q.BaselineImmediateRefetches, q.CandidateImmediateRefetches)
	}
	if q.CandidateOverrides > q.BaselineOverrides {
		return fmt.Sprintf("overrides increased from %d to %d", q.BaselineOverrides, q.CandidateOverrides)
	}
	if q.CandidateContinuations > q.BaselineContinuations {
		return fmt.Sprintf("continuations increased from %d to %d", q.BaselineContinuations, q.CandidateContinuations)
	}
	return ""
}

func evaluateScoreCostAxes(axes []ResultBudgetCostAxisDelta) (ResultBudgetScoreReason, string) {
	var observedGains int
	var estimatedGains []string

	for _, axis := range axes {
		if axis.ComparableObserved {
			if axis.Delta < 0 {
				return ResultBudgetReasonCostRegression, fmt.Sprintf("observed %s regressed by %d %s", axis.Axis, -axis.Delta, axis.Unit)
			}
			if axis.Delta > 0 {
				observedGains++
			}
			continue
		}
		if axis.Delta > 0 {
			estimatedGains = append(estimatedGains, axis.Axis)
		}
	}

	if len(estimatedGains) > 0 {
		return ResultBudgetReasonEstimatedBasis, fmt.Sprintf("non-observed basis cannot support gain claim on %s", strings.Join(estimatedGains, ", "))
	}
	if observedGains == 0 {
		return ResultBudgetReasonNoObservedGain, "no observed cost axis improved (item counts are descriptive only)"
	}
	return "", ""
}
