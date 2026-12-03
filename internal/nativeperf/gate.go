package nativeperf

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/systembaseline"
)

const (
	GateRequestSchemaV1 = "fak-native-performance-gate-request/v1"
	GateRequestSchemaV2 = "fak-native-performance-gate-request/v2"
	GateRequestSchema   = GateRequestSchemaV2
	GatePolicySchemaV1  = "fak-native-performance-gate-policy/v1"
	GatePolicySchemaV2  = "fak-native-performance-gate-policy/v2"
	GatePolicySchema    = GatePolicySchemaV2
	GateVerdictSchema   = "fak-native-performance-gate-verdict/v1"
	BisectPacketSchema  = "fak-native-performance-bisect-packet/v1"
	GatePass            = "pass"
	GateInvestigate     = "investigate"
	GateRegression      = "regression"
)

// QualityMetric binds quality evidence to the same end-to-end receipt.
type QualityMetric struct {
	Name           string  `json:"name"`
	Score          float64 `json:"score"`
	HigherIsBetter bool    `json:"higher_is_better"`
}

// ModuleRevision is a derived module@rev identity at the measured commit.
type ModuleRevision struct {
	Module   string `json:"module"`
	Revision string `json:"revision"`
}

// GatePolicy is valid only for one exact envelope and accepted revision.
type GatePolicy struct {
	Schema                        string  `json:"schema"`
	EnvelopeID                    string  `json:"envelope_id"`
	ChangedLeverID                string  `json:"changed_lever_id"`
	AcceptedRevision              string  `json:"accepted_revision"`
	MinimumRepetitions            int     `json:"minimum_repetitions"`
	MinimumCleanRepetitions       int     `json:"minimum_clean_repetitions,omitempty"`
	MaximumNoisePercent           float64 `json:"maximum_noise_percent"`
	InvestigateDropPercent        float64 `json:"investigate_drop_percent"`
	RegressionDropPercent         float64 `json:"regression_drop_percent"`
	MinimumThroughput             float64 `json:"minimum_throughput_tokens_per_second"`
	MinimumPrefillTokensPerSecond float64 `json:"minimum_prefill_tokens_per_second,omitempty"`
	MinimumDecodeTokensPerSecond  float64 `json:"minimum_decode_tokens_per_second,omitempty"`
	PrefillRegressionDropPercent  float64 `json:"prefill_regression_drop_percent,omitempty"`
	DecodeRegressionDropPercent   float64 `json:"decode_regression_drop_percent,omitempty"`
	MaximumPeakBytes              uint64  `json:"maximum_peak_bytes"`
	QualityMetric                 string  `json:"quality_metric"`
	MinimumQualityScore           float64 `json:"minimum_quality_score"`
	QualityHigherIsBetter         bool    `json:"quality_higher_is_better"`
	RequiredEngine                string  `json:"required_engine"`
	RequiredForwardPath           string  `json:"required_forward_path"`
	RequireAmbientEvidence        bool    `json:"require_ambient_evidence,omitempty"`
	RequireSystemBaseline         bool    `json:"require_system_baseline,omitempty"`
	AllowSampledSystemBaseline    bool    `json:"allow_sampled_system_baseline,omitempty"`
}

// GateRequest compares one candidate with the envelope's last accepted witness.
type GateRequest struct {
	Schema       string            `json:"schema"`
	Policy       GatePolicy        `json:"policy"`
	LastAccepted ExperimentReceipt `json:"last_accepted"`
	Candidate    ExperimentReceipt `json:"candidate"`
}
type GateCheck struct {
	Name   string `json:"name"`
	Status string `json:"status"`
	Detail string `json:"detail"`
}
type SuspectModule struct {
	Module            string `json:"module"`
	AcceptedRevision  string `json:"accepted_revision"`
	CandidateRevision string `json:"candidate_revision"`
}
type BisectPacket struct {
	Schema          string          `json:"schema"`
	EnvelopeID      string          `json:"envelope_id"`
	GoodRevision    string          `json:"good_revision"`
	BadRevision     string          `json:"bad_revision"`
	SuspectModules  []SuspectModule `json:"suspect_modules"`
	GuardedCommands []string        `json:"guarded_commands"`
	StopCondition   string          `json:"stop_condition"`
}
type GateVerdict struct {
	Schema                        string              `json:"schema"`
	EnvelopeID                    string              `json:"envelope_id"`
	CriterionDigest               string              `json:"criterion_digest"`
	Classification                string              `json:"classification"`
	AcceptedRevision              string              `json:"accepted_revision"`
	CandidateRevision             string              `json:"candidate_revision"`
	AcceptedMeanTokensPerS        float64             `json:"accepted_mean_tokens_per_second"`
	CandidateMeanTokensPerS       float64             `json:"candidate_mean_tokens_per_second"`
	ThroughputDeltaPercent        float64             `json:"throughput_delta_percent"`
	AcceptedMedianTokensPerS      float64             `json:"accepted_median_tokens_per_second,omitempty"`
	CandidateMedianTokensPerS     float64             `json:"candidate_median_tokens_per_second,omitempty"`
	MedianThroughputDeltaPercent  float64             `json:"median_throughput_delta_percent,omitempty"`
	AcceptedPrefillTokensPerS     float64             `json:"accepted_prefill_tokens_per_second,omitempty"`
	CandidatePrefillTokensPerS    float64             `json:"candidate_prefill_tokens_per_second,omitempty"`
	PrefillThroughputDeltaPercent float64             `json:"prefill_throughput_delta_percent,omitempty"`
	AcceptedDecodeTokensPerS      float64             `json:"accepted_decode_tokens_per_second,omitempty"`
	CandidateDecodeTokensPerS     float64             `json:"candidate_decode_tokens_per_second,omitempty"`
	DecodeThroughputDeltaPercent  float64             `json:"decode_throughput_delta_percent,omitempty"`
	AcceptedNoisePercent          float64             `json:"accepted_noise_percent"`
	CandidateNoisePercent         float64             `json:"candidate_noise_percent"`
	AcceptedSamples               RepetitionSummaries `json:"accepted_samples"`
	CandidateSamples              RepetitionSummaries `json:"candidate_samples"`
	Checks                        []GateCheck         `json:"checks"`
	SuspectModules                []SuspectModule     `json:"suspect_modules,omitempty"`
	Bisect                        *BisectPacket       `json:"bisect,omitempty"`
}

// Gate returns a typed verdict and, for non-pass results, a guarded bisect packet.
func Gate(r GateRequest) (GateVerdict, error) {
	if r.Schema != GateRequestSchemaV1 && r.Schema != GateRequestSchemaV2 {
		return GateVerdict{}, fmt.Errorf("gate request schema must be %q or %q", GateRequestSchemaV1, GateRequestSchemaV2)
	}
	p := r.Policy
	a, c := r.LastAccepted, r.Candidate
	criterion, err := ResolveComparisonCriterion(a)
	if err != nil {
		return GateVerdict{}, fmt.Errorf("last accepted comparison criterion: %w", err)
	}
	if err := validatePolicyCriterion(p, criterion); err != nil {
		return GateVerdict{}, err
	}
	if err := validateGatePolicy(p); err != nil {
		return GateVerdict{}, err
	}
	if r.Schema == GateRequestSchemaV1 && p.Schema != GatePolicySchemaV1 {
		return GateVerdict{}, fmt.Errorf("v1 gate requests require a v1 gate policy")
	}
	g := ActiveGraph()
	acceptedEvidence := a
	if p.RequireSystemBaseline {
		// Ambient evidence has its own investigate classification below; do not
		// turn malformed measurement evidence into a structural gate error.
		acceptedEvidence = withoutSystemBaselineEvidence(acceptedEvidence)
	}
	if err := ValidateReceipt(g, acceptedEvidence); err != nil {
		return GateVerdict{}, fmt.Errorf("last accepted: %w", err)
	}
	// Identity and fallback are gate dimensions, so normalize only those fields
	// for structural validation and classify their observed values below.
	candidateEvidence := c
	candidateEvidence.Execution.Engine = "fak-native"
	candidateEvidence.Execution.ForwardPath = a.Execution.ForwardPath
	candidateEvidence.Execution.FallbackCount = 0
	candidateEvidence.Comparison = a.Comparison
	if p.RequireSystemBaseline {
		candidateEvidence = withoutSystemBaselineEvidence(candidateEvidence)
	}
	if err := ValidateReceipt(g, candidateEvidence); err != nil {
		return GateVerdict{}, fmt.Errorf("candidate: %w", err)
	}
	if a.Revision != p.AcceptedRevision {
		return GateVerdict{}, fmt.Errorf("policy is bound to accepted revision %q, got %q", p.AcceptedRevision, a.Revision)
	}
	if a.Role != RoleBaseline || c.Role != RoleCandidate {
		return GateVerdict{}, fmt.Errorf("gate requires last_accepted baseline and candidate roles")
	}
	if a.EnvelopeID != p.EnvelopeID || c.EnvelopeID != p.EnvelopeID {
		return GateVerdict{}, fmt.Errorf("policy and receipts must use exact envelope %q", p.EnvelopeID)
	}
	if a.ChangedLeverID != p.ChangedLeverID || c.ChangedLeverID != p.ChangedLeverID {
		return GateVerdict{}, fmt.Errorf("policy and receipts must use exact lever %q", p.ChangedLeverID)
	}
	if a.ArtifactSHA256 != c.ArtifactSHA256 || a.Machine != c.Machine || a.Controls != c.Controls || a.ChangedLeverID != c.ChangedLeverID || a.Comparison != c.Comparison || !sameStrings(a.UnchangedControls, c.UnchangedControls) {
		return GateVerdict{}, fmt.Errorf("receipts are incomparable: an envelope control axis drifted")
	}
	if len(a.Repetitions) < p.MinimumRepetitions || len(c.Repetitions) < p.MinimumRepetitions {
		return GateVerdict{}, fmt.Errorf("policy requires at least %d repetitions", p.MinimumRepetitions)
	}
	acceptedSamples := SummarizeRepetitions(a.Repetitions, a.AmbientEvidence)
	candidateSamples := SummarizeRepetitions(c.Repetitions, c.AmbientEvidence)
	if p.RequireAmbientEvidence {
		for _, pair := range []struct {
			name    string
			receipt ExperimentReceipt
		}{{"last accepted", a}, {"candidate", c}} {
			if len(pair.receipt.AmbientEvidence) != len(pair.receipt.Repetitions) {
				return GateVerdict{}, fmt.Errorf("%s ambient evidence must align 1:1 with repetitions", pair.name)
			}
			for i, evidence := range pair.receipt.AmbientEvidence {
				if err := ValidateAmbientEvidence(evidence); err != nil {
					return GateVerdict{}, fmt.Errorf("%s ambient evidence %d: %w", pair.name, i, err)
				}
				if p.MinimumCleanRepetitions == 0 && evidence.Verdict != AmbientClean {
					return GateVerdict{Schema: GateVerdictSchema, Classification: GateInvestigate, EnvelopeID: c.EnvelopeID, AcceptedRevision: a.Revision, CandidateRevision: c.Revision, AcceptedSamples: acceptedSamples, CandidateSamples: candidateSamples, Checks: []GateCheck{{Name: "ambient_evidence", Status: "fail", Detail: fmt.Sprintf("%s repetition %d verdict=%s", pair.name, i, evidence.Verdict)}}}, nil
				}
			}
		}
	}
	if err := requireCleanSamples("last accepted", acceptedSamples, p.MinimumCleanRepetitions); err != nil {
		return GateVerdict{}, err
	}
	if err := requireCleanSamples("candidate", candidateSamples, p.MinimumCleanRepetitions); err != nil {
		return GateVerdict{}, err
	}
	acceptedForGate, candidateForGate := a.Repetitions, c.Repetitions
	if p.MinimumCleanRepetitions > 0 {
		acceptedForGate = cleanRepetitions(a.Repetitions, a.AmbientEvidence)
		candidateForGate = cleanRepetitions(c.Repetitions, c.AmbientEvidence)
	}
	am, cm := meanTPS(acceptedForGate), meanTPS(candidateForGate)
	an, cn := noisePercent(acceptedForGate), noisePercent(candidateForGate)
	drop := (am - cm) / am * 100
	aMed, aMedOK := filteredMedianTPS(acceptedForGate)
	cMed, cMedOK := filteredMedianTPS(candidateForGate)
	var medianDrop float64
	if aMedOK && aMed > 0 && cMedOK {
		medianDrop = (aMed - cMed) / aMed * 100
	}
	aPrefill, aPrefillOK := phasePrefillTPS(acceptedForGate, a.Controls.PromptTokens)
	cPrefill, cPrefillOK := phasePrefillTPS(candidateForGate, c.Controls.PromptTokens)
	var prefillDrop float64
	if aPrefillOK && aPrefill > 0 && cPrefillOK {
		prefillDrop = (aPrefill - cPrefill) / aPrefill * 100
	}
	aDecode, aDecodeOK := phaseDecodeTPS(acceptedForGate, a.Controls.DecodeTokens)
	cDecode, cDecodeOK := phaseDecodeTPS(candidateForGate, c.Controls.DecodeTokens)
	var decodeDrop float64
	if aDecodeOK && aDecode > 0 && cDecodeOK {
		decodeDrop = (aDecode - cDecode) / aDecode * 100
	}
	checks := []GateCheck{
		gateCheck("engine", c.Execution.Engine == p.RequiredEngine, fmt.Sprintf("got %s; require %s", c.Execution.Engine, p.RequiredEngine)),
		gateCheck("forward_path", c.Execution.ForwardPath == p.RequiredForwardPath, fmt.Sprintf("got %s; require %s", c.Execution.ForwardPath, p.RequiredForwardPath)),
		gateCheck("fallback", c.Execution.FallbackCount == 0, fmt.Sprintf("count=%d", c.Execution.FallbackCount)),
		gateCheck("memory", c.Memory.PeakBytes <= p.MaximumPeakBytes, fmt.Sprintf("peak=%d ceiling=%d", c.Memory.PeakBytes, p.MaximumPeakBytes)),
		gateCheck("quality", qualityPass(c.Quality, p), fmt.Sprintf("%s=%g floor=%g", c.Quality.Name, c.Quality.Score, p.MinimumQualityScore)),
		gateCheck("throughput_floor", cm >= p.MinimumThroughput, fmt.Sprintf("mean=%g floor=%g", cm, p.MinimumThroughput)),
		gateCheck("filtered_median_throughput_floor", !cMedOK || cMed >= p.MinimumThroughput, fmt.Sprintf("median=%g floor=%g", cMed, p.MinimumThroughput)),
	}
	if p.MinimumPrefillTokensPerSecond > 0 {
		checks = append(checks, gateCheck("prefill_throughput_floor", cPrefillOK && cPrefill >= p.MinimumPrefillTokensPerSecond, fmt.Sprintf("prefill_median=%g floor=%g", cPrefill, p.MinimumPrefillTokensPerSecond)))
	}
	if p.MinimumDecodeTokensPerSecond > 0 {
		checks = append(checks, gateCheck("decode_throughput_floor", cDecodeOK && cDecode >= p.MinimumDecodeTokensPerSecond, fmt.Sprintf("decode_median=%g floor=%g", cDecode, p.MinimumDecodeTokensPerSecond)))
	}
	ambStatus, ambDetail := systemBaselineGateState(a, c, p.RequireSystemBaseline, p.AllowSampledSystemBaseline)
	if p.RequireSystemBaseline {
		checks = append(checks, GateCheck{Name: "system_baseline", Status: ambStatus, Detail: ambDetail})
	}
	class, independentHard, throughputFloorFailed := GatePass, false, false
	for _, x := range checks {
		if x.Status != "fail" {
			continue
		}
		if x.Name == "throughput_floor" || x.Name == "filtered_median_throughput_floor" || x.Name == "prefill_throughput_floor" || x.Name == "decode_throughput_floor" {
			throughputFloorFailed = true
		} else {
			independentHard = true
		}
	}
	prefillRegDrop := p.RegressionDropPercent
	if p.PrefillRegressionDropPercent > 0 {
		prefillRegDrop = p.PrefillRegressionDropPercent
	}
	decodeRegDrop := p.RegressionDropPercent
	if p.DecodeRegressionDropPercent > 0 {
		decodeRegDrop = p.DecodeRegressionDropPercent
	}
	if independentHard {
		class = GateRegression
	} else if ambStatus == "investigate" {
		class = GateInvestigate
	} else if throughputFloorFailed || drop >= p.RegressionDropPercent || (aMedOK && cMedOK && medianDrop >= p.RegressionDropPercent) || (aPrefillOK && cPrefillOK && prefillDrop >= prefillRegDrop) || (aDecodeOK && cDecodeOK && decodeDrop >= decodeRegDrop) {
		class = GateRegression
	} else if an > p.MaximumNoisePercent || cn > p.MaximumNoisePercent || drop >= p.InvestigateDropPercent || (aMedOK && cMedOK && medianDrop >= p.InvestigateDropPercent) || (aPrefillOK && cPrefillOK && prefillDrop >= p.InvestigateDropPercent) || (aDecodeOK && cDecodeOK && decodeDrop >= p.InvestigateDropPercent) {
		class = GateInvestigate
	}
	suspects := changedModules(a.ModuleVersions, c.ModuleVersions)
	v := GateVerdict{
		Schema:                        GateVerdictSchema,
		EnvelopeID:                    p.EnvelopeID,
		CriterionDigest:               a.Comparison.CriterionDigest,
		Classification:                class,
		AcceptedRevision:              a.Revision,
		CandidateRevision:             c.Revision,
		AcceptedMeanTokensPerS:        am,
		CandidateMeanTokensPerS:       cm,
		ThroughputDeltaPercent:        -drop,
		AcceptedMedianTokensPerS:      aMed,
		CandidateMedianTokensPerS:     cMed,
		MedianThroughputDeltaPercent:  -medianDrop,
		AcceptedPrefillTokensPerS:     aPrefill,
		CandidatePrefillTokensPerS:    cPrefill,
		PrefillThroughputDeltaPercent: -prefillDrop,
		AcceptedDecodeTokensPerS:      aDecode,
		CandidateDecodeTokensPerS:     cDecode,
		DecodeThroughputDeltaPercent:  -decodeDrop,
		AcceptedNoisePercent:          an,
		CandidateNoisePercent:         cn,
		AcceptedSamples:               acceptedSamples,
		CandidateSamples:              candidateSamples,
		Checks:                        checks,
	}
	if class != GatePass && (ambStatus != "investigate" || class == GateRegression) {
		v.SuspectModules = suspects
		v.Bisect = &BisectPacket{BisectPacketSchema, p.EnvelopeID, a.Revision, c.Revision, suspects, []string{fmt.Sprintf("dos arbitrate --lane native-performance --paths %s", suspectPaths(suspects)), "fak native-performance --gate gate-request.json"}, "first revision classified regression under the exact envelope, quality, identity, memory, and throughput policy"}
	}
	return v, nil
}

func withoutSystemBaselineEvidence(receipt ExperimentReceipt) ExperimentReceipt {
	receipt.SystemBaselines = nil
	receipt.Repetitions = append([]Repetition(nil), receipt.Repetitions...)
	for i := range receipt.Repetitions {
		receipt.Repetitions[i].SystemBaselineDigest = ""
	}
	return receipt
}

func systemBaselineGateState(a, c ExperimentReceipt, required, allowSampled bool) (string, string) {
	if !required {
		return "pass", "legacy policy does not require per-repetition system baselines"
	}
	seenDigests := map[string]string{}
	for _, side := range []struct {
		name    string
		receipt ExperimentReceipt
	}{{"last_accepted", a}, {"candidate", c}} {
		if len(side.receipt.AmbientEvidence) > 0 {
			return "investigate", fmt.Sprintf("%s mixes legacy ambient evidence with system baseline attestations", side.name)
		}
		if side.receipt.Schema != ReceiptSchemaV2 && side.receipt.Schema != ReceiptSchemaV3 {
			return "investigate", fmt.Sprintf("%s uses legacy receipt schema without ambient evidence contract", side.name)
		}
		if len(side.receipt.SystemBaselines) != len(side.receipt.Repetitions) {
			return "investigate", fmt.Sprintf("%s has %d system baselines for %d repetitions", side.name, len(side.receipt.SystemBaselines), len(side.receipt.Repetitions))
		}
		for i, attestation := range side.receipt.SystemBaselines {
			if err := attestation.Validate(); err != nil || attestation.Verdict == systembaseline.VerdictInvalid {
				return "investigate", fmt.Sprintf("%s repetition %d has invalid system baseline", side.name, i)
			}
			if len(attestation.TopNonSUT) > 0 {
				return "investigate", fmt.Sprintf("%s repetition %d contains high-cardinality process identities", side.name, i)
			}
			if side.receipt.Repetitions[i].SystemBaselineDigest != attestation.Digest {
				return "investigate", fmt.Sprintf("%s repetition %d has invalid or reused system baseline binding", side.name, i)
			}
			if prior, reused := seenDigests[attestation.Digest]; reused {
				return "investigate", fmt.Sprintf("%s repetition %d reuses system baseline evidence from %s", side.name, i, prior)
			}
			seenDigests[attestation.Digest] = fmt.Sprintf("%s repetition %d", side.name, i)
			if attestation.Coverage.DescendantAttribution == "sampled_pid_ppid_tree" && !allowSampled {
				return "investigate", fmt.Sprintf("%s repetition %d uses sampled descendant attribution without policy opt-in", side.name, i)
			}
			if attestation.Coverage.DescendantAttribution == "" {
				return "investigate", fmt.Sprintf("%s repetition %d has unknown descendant attribution", side.name, i)
			}
			if attestation.Baseline.Samples < 2 || attestation.Baseline.DurationNS <= 0 || !attestation.BaselineHost.CPUPercent.Available || attestation.Verdict != systembaseline.VerdictClean || !attestation.Host.CPUPercent.Available || !attestation.Attribution.SUTCPUPercentOfHost.Available || !attestation.Attribution.NonSUTCPUPercentOfHost.Available {
				return "investigate", fmt.Sprintf("%s repetition %d has contaminated or required-unknown system baseline", side.name, i)
			}
		}
	}
	return "pass", "every repetition has a clean system baseline with host/SUT/non-SUT CPU attribution"
}
func validateGatePolicy(p GatePolicy) error {
	_, envelope, err := findLeverEnvelope(ActiveGraph(), p.ChangedLeverID)
	if err != nil || envelope.ID != p.EnvelopeID {
		return fmt.Errorf("gate policy lever must belong to its exact envelope")
	}
	if (p.Schema != GatePolicySchemaV1 && p.Schema != GatePolicySchemaV2) || p.EnvelopeID == "" || p.ChangedLeverID == "" || p.AcceptedRevision == "" || p.MinimumRepetitions < 2 || p.MaximumNoisePercent < 0 || p.InvestigateDropPercent < 0 || p.RegressionDropPercent <= p.InvestigateDropPercent || p.MinimumThroughput <= 0 || p.MaximumPeakBytes == 0 || p.QualityMetric == "" || math.IsNaN(p.MinimumQualityScore) || math.IsInf(p.MinimumQualityScore, 0) || p.MinimumQualityScore <= 0 || p.RequiredEngine != "fak-native" || p.RequiredForwardPath == "" {
		return fmt.Errorf("invalid envelope-scoped gate policy")
	}
	if p.Schema == GatePolicySchemaV1 && (p.RequireSystemBaseline || p.AllowSampledSystemBaseline) {
		return fmt.Errorf("v1 gate policy cannot require system baseline evidence")
	}
	if p.MinimumCleanRepetitions < 0 || p.MinimumCleanRepetitions > p.MinimumRepetitions {
		return fmt.Errorf("minimum clean repetitions must be between zero and minimum repetitions")
	}
	if p.MinimumCleanRepetitions > 0 && !p.RequireAmbientEvidence {
		return fmt.Errorf("minimum clean repetitions require ambient evidence")
	}
	if p.RequireAmbientEvidence && p.RequireSystemBaseline {
		return fmt.Errorf("gate policy cannot require both legacy ambient evidence and system baseline evidence")
	}
	if p.AllowSampledSystemBaseline && !p.RequireSystemBaseline {
		return fmt.Errorf("sampled system baseline opt-in requires system baseline evidence")
	}
	return nil
}
func gateCheck(n string, ok bool, d string) GateCheck {
	s := "pass"
	if !ok {
		s = "fail"
	}
	return GateCheck{n, s, d}
}
func qualityPass(q QualityMetric, p GatePolicy) bool {
	if q.Name != p.QualityMetric || q.HigherIsBetter != p.QualityHigherIsBetter || math.IsNaN(q.Score) || math.IsInf(q.Score, 0) {
		return false
	}
	if p.QualityHigherIsBetter {
		return q.Score >= p.MinimumQualityScore
	}
	return q.Score <= p.MinimumQualityScore
}
func noisePercent(rs []Repetition) float64 {
	m := meanTPS(rs)
	if m == 0 {
		return math.Inf(1)
	}
	var s float64
	for _, r := range rs {
		d := r.TokensPerSecond - m
		s += d * d
	}
	return math.Sqrt(s/float64(len(rs))) / m * 100
}
func changedModules(a, b []ModuleRevision) []SuspectModule {
	before := map[string]string{}
	for _, m := range a {
		before[m.Module] = m.Revision
	}
	var out []SuspectModule
	for _, m := range b {
		if old, ok := before[m.Module]; ok && old != m.Revision {
			out = append(out, SuspectModule{m.Module, old, m.Revision})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Module < out[j].Module })
	return out
}
func suspectPaths(s []SuspectModule) string {
	if len(s) == 0 {
		return "internal/nativeperf"
	}
	p := make([]string, len(s))
	for i, m := range s {
		p[i] = m.Module
	}
	return strings.Join(p, ",")
}

func filteredMedianTPS(rs []Repetition) (float64, bool) {
	vals := make([]float64, 0, len(rs))
	for _, r := range rs {
		vals = append(vals, r.TokensPerSecond)
	}
	return filteredMedian(vals)
}

func phasePrefillTPS(rs []Repetition, promptTokens int) (float64, bool) {
	if promptTokens <= 0 {
		return 0, false
	}
	vals := make([]float64, 0, len(rs))
	for _, r := range rs {
		if r.PrefillMilliseconds > 0 {
			vals = append(vals, float64(promptTokens)/(r.PrefillMilliseconds/1000.0))
		}
	}
	return filteredMedian(vals)
}

func phaseDecodeTPS(rs []Repetition, decodeTokens int) (float64, bool) {
	if decodeTokens <= 0 {
		return 0, false
	}
	vals := make([]float64, 0, len(rs))
	for _, r := range rs {
		if r.DecodeMilliseconds > 0 {
			vals = append(vals, float64(decodeTokens)/(r.DecodeMilliseconds/1000.0))
		}
	}
	return filteredMedian(vals)
}

// filteredMedian computes the median after discarding non-finite/non-positive
// samples and, when at least 5 samples remain, Tukey IQR outliers.
func filteredMedian(raw []float64) (float64, bool) {
	valid := make([]float64, 0, len(raw))
	for _, v := range raw {
		if !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0 {
			valid = append(valid, v)
		}
	}
	if len(valid) == 0 {
		return 0, false
	}
	sort.Float64s(valid)
	filtered := valid
	if len(valid) >= 5 {
		q1 := valid[len(valid)/4]
		q3 := valid[(3*len(valid))/4]
		iqr := q3 - q1
		lo := q1 - 1.5*iqr
		hi := q3 + 1.5*iqr
		inliers := make([]float64, 0, len(valid))
		for _, v := range valid {
			if v >= lo && v <= hi {
				inliers = append(inliers, v)
			}
		}
		if len(inliers) > 0 {
			filtered = inliers
		}
	}
	n := len(filtered)
	if n%2 == 1 {
		return filtered[n/2], true
	}
	return (filtered[n/2-1] + filtered[n/2]) / 2, true
}
