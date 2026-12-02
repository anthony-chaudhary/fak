package bench

import (
	"math"
	"math/big"
	"strings"
)

const (
	EvidenceReceiptSchema = "fak.bench-evidence-receipt/1"
	wilsonZ95             = 1.959963984540054
)

type EvidenceState string

const (
	EvidenceNotMeasured         EvidenceState = "not_measured"
	EvidenceNoCounterexample    EvidenceState = "no_counterexample"
	EvidenceFiniteSampleLimited EvidenceState = "finite_sample_limited"
	EvidenceSignalLimited       EvidenceState = "signal_limited"
	EvidenceCertified           EvidenceState = "certified"
	EvidenceRefused             EvidenceState = "refused"
)

type EvidenceReason string

const (
	ReasonNotMeasured      EvidenceReason = "no samples were observed"
	ReasonNoCounterexample EvidenceReason = "no known counterexample was covered"
	ReasonFiniteSample     EvidenceReason = "the observed signal can meet the target but its 95% Wilson lower bound is below it"
	ReasonSignalLimited    EvidenceReason = "the observed success rate does not exceed the target"
	ReasonCertified        EvidenceReason = "known counterexamples were covered and the 95% Wilson lower bound meets the target"
	ReasonInvalidMetric    EvidenceReason = "metric must be nonempty"
	ReasonInvalidTarget    EvidenceReason = "target must be finite and strictly between zero and one"
	ReasonInvalidCounts    EvidenceReason = "successes and counterexamples must not exceed samples"
	ReasonCountIDMismatch  EvidenceReason = "counterexamples must equal the number of counterexample identities"
	ReasonInvalidID        EvidenceReason = "counterexample identities must be nonempty canonical strings"
	ReasonDuplicateID      EvidenceReason = "counterexample identities must be unique"
	ReasonNumericOverflow  EvidenceReason = "the integer-realizable same-rate sample requirement exceeds uint64"
)

type EvidenceAction string

const (
	ActionMeasure            EvidenceAction = "collect_initial_samples"
	ActionAddCounterexamples EvidenceAction = "add_known_counterexamples"
	ActionCollectSamples     EvidenceAction = "collect_qualified_successes_and_samples"
	ActionChangeMechanism    EvidenceAction = "change_mechanism"
	ActionAccept             EvidenceAction = "accept_certified_evidence"
	ActionCorrectInput       EvidenceAction = "correct_input"
)

type EvidenceObservation struct {
	Successes         uint64   `json:"successes"`
	Samples           uint64   `json:"samples"`
	Counterexamples   uint64   `json:"counterexamples"`
	CounterexampleIDs []string `json:"counterexample_ids,omitempty"`
}

type EvidenceRequest struct {
	Metric    string               `json:"metric"`
	Target    float64              `json:"target"`
	Candidate EvidenceObservation  `json:"candidate"`
	Baseline  *EvidenceObservation `json:"baseline,omitempty"`
}

// EvidenceReceiptRequest retains auditable request fields while replacing an
// invalid non-finite target with JSON null. The refusal still names the defect.
type EvidenceReceiptRequest struct {
	Metric    string               `json:"metric"`
	Target    *float64             `json:"target"`
	Candidate EvidenceObservation  `json:"candidate"`
	Baseline  *EvidenceObservation `json:"baseline,omitempty"`
}

type EvidenceAssessment struct {
	Observation         EvidenceObservation `json:"observation"`
	State               EvidenceState       `json:"state"`
	Reason              EvidenceReason      `json:"reason"`
	Action              EvidenceAction      `json:"action"`
	Rate                *float64            `json:"rate,omitempty"`
	WilsonLower95       *float64            `json:"wilson_lower_95,omitempty"`
	AdditionalSamples   *uint64             `json:"additional_samples,omitempty"`
	AdditionalSuccesses *uint64             `json:"additional_successes,omitempty"`
}

type EvidenceProgress struct {
	Kind           string         `json:"kind"`
	MetricDeclined bool           `json:"metric_declined"`
	CoverageGained bool           `json:"coverage_gained"`
	CoverageLost   bool           `json:"coverage_lost"`
	Gated          bool           `json:"gated"`
	Reason         EvidenceReason `json:"reason"`
	Action         EvidenceAction `json:"action"`
}

type EvidenceRefusal struct {
	Code   string         `json:"code"`
	Reason EvidenceReason `json:"reason"`
	Action EvidenceAction `json:"action"`
}

type EvidenceReceipt struct {
	Schema    string                 `json:"schema"`
	Request   EvidenceReceiptRequest `json:"request"`
	Candidate EvidenceAssessment     `json:"candidate"`
	Baseline  *EvidenceAssessment    `json:"baseline,omitempty"`
	Progress  *EvidenceProgress      `json:"progress,omitempty"`
	Accepted  bool                   `json:"accepted"`
	Refusal   *EvidenceRefusal       `json:"refusal,omitempty"`
}

// AssessEvidence evaluates one candidate with a fixed 95% Wilson score bound.
// The certification comparison and same-rate sample ceiling use exact rational
// arithmetic over the supplied binary float target and integer counts.
func AssessEvidence(req EvidenceRequest) EvidenceReceipt {
	receipt := EvidenceReceipt{Schema: EvidenceReceiptSchema}
	receipt.Request = EvidenceReceiptRequest{
		Metric: req.Metric, Candidate: cloneObservationValue(req.Candidate), Baseline: cloneObservation(req.Baseline),
	}
	if isFinite(req.Target) {
		target := req.Target
		receipt.Request.Target = &target
	}

	if strings.TrimSpace(req.Metric) == "" {
		return refuseRequest(receipt, req, "invalid_metric", ReasonInvalidMetric)
	}
	if !isFinite(req.Target) || req.Target <= 0 || req.Target >= 1 {
		return refuseRequest(receipt, req, "invalid_target", ReasonInvalidTarget)
	}
	if validation := validateObservation(req.Candidate); validation.code != "" {
		receipt.Candidate = refusedAssessment(req.Candidate, validation.reason)
		receipt.Baseline = assessOptional(req.Baseline, req.Target)
		return withRefusal(receipt, validation.code, validation.reason, ActionCorrectInput)
	}
	if req.Baseline != nil {
		if validation := validateObservation(*req.Baseline); validation.code != "" {
			receipt.Candidate = assessObservation(req.Candidate, req.Target)
			baseline := refusedAssessment(*req.Baseline, validation.reason)
			receipt.Baseline = &baseline
			return withRefusal(receipt, "invalid_baseline", validation.reason, ActionCorrectInput)
		}
	}

	receipt.Candidate = assessObservation(req.Candidate, req.Target)
	receipt.Baseline = assessOptional(req.Baseline, req.Target)
	if receipt.Candidate.State == EvidenceRefused {
		return withRefusal(receipt, "numeric_overflow", receipt.Candidate.Reason, receipt.Candidate.Action)
	}
	if receipt.Baseline != nil && receipt.Baseline.State == EvidenceRefused {
		return withRefusal(receipt, "baseline_numeric_overflow", receipt.Baseline.Reason, receipt.Baseline.Action)
	}
	if req.Baseline != nil {
		receipt.Progress = compareEvidence(*req.Baseline, req.Candidate, receipt.Candidate)
	}
	receipt.Accepted = receipt.Candidate.State == EvidenceCertified && (receipt.Progress == nil || !receipt.Progress.Gated)
	if !receipt.Accepted {
		if receipt.Progress != nil && receipt.Progress.Gated {
			return withRefusal(receipt, receipt.Progress.Kind, receipt.Progress.Reason, receipt.Progress.Action)
		}
		return withRefusal(receipt, string(receipt.Candidate.State), receipt.Candidate.Reason, receipt.Candidate.Action)
	}
	return receipt
}

func refuseRequest(receipt EvidenceReceipt, req EvidenceRequest, code string, reason EvidenceReason) EvidenceReceipt {
	receipt.Candidate = refusedAssessment(req.Candidate, reason)
	if req.Baseline != nil {
		baseline := refusedAssessment(*req.Baseline, reason)
		receipt.Baseline = &baseline
	}
	return withRefusal(receipt, code, reason, ActionCorrectInput)
}

func withRefusal(receipt EvidenceReceipt, code string, reason EvidenceReason, action EvidenceAction) EvidenceReceipt {
	receipt.Accepted = false
	receipt.Refusal = &EvidenceRefusal{Code: code, Reason: reason, Action: action}
	return receipt
}

func assessOptional(observation *EvidenceObservation, target float64) *EvidenceAssessment {
	if observation == nil {
		return nil
	}
	assessment := assessObservation(*observation, target)
	return &assessment
}

func assessObservation(observation EvidenceObservation, target float64) EvidenceAssessment {
	assessment := EvidenceAssessment{Observation: cloneObservationValue(observation)}
	if observation.Samples == 0 {
		assessment.State, assessment.Reason, assessment.Action = EvidenceNotMeasured, ReasonNotMeasured, ActionMeasure
		return assessment
	}
	rate := float64(observation.Successes) / float64(observation.Samples)
	lower := wilsonLower95(observation.Successes, observation.Samples)
	assessment.Rate, assessment.WilsonLower95 = &rate, &lower
	if observation.Counterexamples == 0 {
		assessment.State, assessment.Reason, assessment.Action = EvidenceNoCounterexample, ReasonNoCounterexample, ActionAddCounterexamples
		return assessment
	}
	if compareRateToTarget(observation, target) <= 0 {
		assessment.State, assessment.Reason, assessment.Action = EvidenceSignalLimited, ReasonSignalLimited, ActionChangeMechanism
		return assessment
	}
	requirement, overflow := sameRateRequirementFor(observation, target)
	if overflow {
		return refusedAssessmentWithMeasurements(observation, ReasonNumericOverflow, rate, lower)
	}
	if requirement.TotalSamples > observation.Samples {
		assessment.State, assessment.Reason, assessment.Action = EvidenceFiniteSampleLimited, ReasonFiniteSample, ActionCollectSamples
		assessment.AdditionalSamples = &requirement.AdditionalSamples
		assessment.AdditionalSuccesses = &requirement.AdditionalSuccesses
		return assessment
	}
	if lower < target {
		// The exact score inequality is authoritative at a floating boundary.
		lower = target
		assessment.WilsonLower95 = &lower
	}
	assessment.State, assessment.Reason, assessment.Action = EvidenceCertified, ReasonCertified, ActionAccept
	return assessment
}

func refusedAssessment(observation EvidenceObservation, reason EvidenceReason) EvidenceAssessment {
	return EvidenceAssessment{Observation: cloneObservationValue(observation), State: EvidenceRefused, Reason: reason, Action: ActionCorrectInput}
}

func refusedAssessmentWithMeasurements(observation EvidenceObservation, reason EvidenceReason, rate, lower float64) EvidenceAssessment {
	return EvidenceAssessment{Observation: cloneObservationValue(observation), State: EvidenceRefused, Reason: reason, Action: ActionCorrectInput, Rate: &rate, WilsonLower95: &lower}
}

type observationValidation struct {
	code   string
	reason EvidenceReason
}

func validateObservation(observation EvidenceObservation) observationValidation {
	if observation.Successes > observation.Samples || observation.Counterexamples > observation.Samples {
		return observationValidation{code: "invalid_counts", reason: ReasonInvalidCounts}
	}
	if observation.Counterexamples != uint64(len(observation.CounterexampleIDs)) {
		return observationValidation{code: "counterexample_count_mismatch", reason: ReasonCountIDMismatch}
	}
	seen := make(map[string]struct{}, len(observation.CounterexampleIDs))
	for _, id := range observation.CounterexampleIDs {
		if id == "" || strings.TrimSpace(id) != id {
			return observationValidation{code: "invalid_counterexample_id", reason: ReasonInvalidID}
		}
		if _, duplicate := seen[id]; duplicate {
			return observationValidation{code: "duplicate_counterexample_id", reason: ReasonDuplicateID}
		}
		seen[id] = struct{}{}
	}
	return observationValidation{}
}

func compareEvidence(baseline, candidate EvidenceObservation, candidateAssessment EvidenceAssessment) *EvidenceProgress {
	declined := compareRates(candidate, baseline) < 0
	baselineCovered := len(baseline.CounterexampleIDs) > 0
	candidateCovered := len(candidate.CounterexampleIDs) > 0
	retainedBaseline := counterexampleSubset(baseline.CounterexampleIDs, candidate.CounterexampleIDs)
	progress := &EvidenceProgress{MetricDeclined: declined}
	switch {
	case baselineCovered && !retainedBaseline:
		progress.Kind = "lost_counterexample_coverage"
		progress.CoverageLost, progress.Gated = true, true
		progress.Reason = "candidate lost one or more counterexample identities held by the calibrated baseline"
		progress.Action = ActionAddCounterexamples
	case baselineCovered && candidateCovered && declined:
		progress.Kind = "calibrated_metric_decline"
		progress.Gated = true
		progress.Reason = "candidate metric declined from a calibrated baseline"
		progress.Action = ActionChangeMechanism
	case !baselineCovered && candidateCovered:
		progress.Kind = "first_counterexample_coverage"
		progress.CoverageGained = true
		progress.Reason = "candidate gained first counterexample coverage"
		progress.Action = candidateAssessment.Action
	case declined:
		progress.Kind = "uncalibrated_metric_decline"
		progress.Reason = "metric declined, but the baseline was not calibrated so the decline is not gated"
		progress.Action = ActionAddCounterexamples
	default:
		progress.Kind = "no_regression"
		progress.Reason = "candidate did not lose calibrated evidence"
		progress.Action = ActionAccept
	}
	return progress
}

func counterexampleSubset(baseline, candidate []string) bool {
	known := make(map[string]struct{}, len(candidate))
	for _, id := range candidate {
		known[id] = struct{}{}
	}
	for _, id := range baseline {
		if _, present := known[id]; !present {
			return false
		}
	}
	return true
}

func compareRates(a, b EvidenceObservation) int {
	if a.Samples == 0 {
		if b.Samples == 0 {
			return 0
		}
		return -1
	}
	if b.Samples == 0 {
		return 1
	}
	left := new(big.Int).Mul(new(big.Int).SetUint64(a.Successes), new(big.Int).SetUint64(b.Samples))
	right := new(big.Int).Mul(new(big.Int).SetUint64(b.Successes), new(big.Int).SetUint64(a.Samples))
	return left.Cmp(right)
}

func compareRateToTarget(observation EvidenceObservation, target float64) int {
	rate := new(big.Rat).SetFrac(new(big.Int).SetUint64(observation.Successes), new(big.Int).SetUint64(observation.Samples))
	targetRat := new(big.Rat).SetFloat64(target)
	return rate.Cmp(targetRat)
}

type sameRateRequirement struct {
	TotalSamples        uint64
	AdditionalSamples   uint64
	AdditionalSuccesses uint64
}

func sameRateRequirementFor(observation EvidenceObservation, target float64) (sameRateRequirement, bool) {
	p := new(big.Rat).SetFrac(new(big.Int).SetUint64(observation.Successes), new(big.Int).SetUint64(observation.Samples))
	t := new(big.Rat).SetFloat64(target)
	delta := new(big.Rat).Sub(p, t)
	if delta.Sign() <= 0 {
		return sameRateRequirement{}, false
	}
	z2 := new(big.Rat).SetFloat64(wilsonZ95 * wilsonZ95)
	numerator := new(big.Rat).Mul(z2, t)
	numerator.Mul(numerator, new(big.Rat).Sub(big.NewRat(1, 1), t))
	needed := new(big.Rat).Quo(numerator, new(big.Rat).Mul(delta, delta))
	minimum, remainder := new(big.Int).QuoRem(needed.Num(), needed.Denom(), new(big.Int))
	if remainder.Sign() != 0 {
		minimum.Add(minimum, big.NewInt(1))
	}
	denominator := new(big.Int).Set(p.Denom())
	multiples, multipleRemainder := new(big.Int).QuoRem(minimum, denominator, new(big.Int))
	if multipleRemainder.Sign() != 0 {
		multiples.Add(multiples, big.NewInt(1))
	}
	total := new(big.Int).Mul(multiples, denominator)
	if total.Sign() < 0 || total.BitLen() > 64 {
		return sameRateRequirement{}, true
	}
	totalSamples := total.Uint64()
	if totalSamples <= observation.Samples {
		return sameRateRequirement{TotalSamples: totalSamples}, false
	}
	additionalSamples := totalSamples - observation.Samples
	additionalSuccessesBig := new(big.Int).Mul(new(big.Int).SetUint64(additionalSamples), p.Num())
	additionalSuccessesBig.Quo(additionalSuccessesBig, denominator)
	if additionalSuccessesBig.Sign() < 0 || additionalSuccessesBig.BitLen() > 64 {
		return sameRateRequirement{}, true
	}
	return sameRateRequirement{
		TotalSamples: totalSamples, AdditionalSamples: additionalSamples,
		AdditionalSuccesses: additionalSuccessesBig.Uint64(),
	}, false
}

func wilsonLower95(successes, samples uint64) float64 {
	n := float64(samples)
	p := float64(successes) / n
	z2 := wilsonZ95 * wilsonZ95
	center := p + z2/(2*n)
	spread := wilsonZ95 * math.Sqrt((p*(1-p)+z2/(4*n))/n)
	return (center - spread) / (1 + z2/n)
}

func isFinite(value float64) bool { return !math.IsNaN(value) && !math.IsInf(value, 0) }

func cloneObservation(observation *EvidenceObservation) *EvidenceObservation {
	if observation == nil {
		return nil
	}
	copy := cloneObservationValue(*observation)
	return &copy
}

func cloneObservationValue(observation EvidenceObservation) EvidenceObservation {
	copy := observation
	copy.CounterexampleIDs = append([]string(nil), observation.CounterexampleIDs...)
	return copy
}
