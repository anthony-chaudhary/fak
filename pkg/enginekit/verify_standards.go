package enginekit

import (
	"fmt"
	"math"
	"strings"
)

// MetricBand classifies a verification measurement against engine parity thresholds.
type MetricBand string

const (
	BandPass    MetricBand = "pass"
	BandTight   MetricBand = "tight"
	BandCaution MetricBand = "caution"
	BandPoor    MetricBand = "poor"
	BandFail    MetricBand = "fail"
)

// MetricAssessment is a self-interpreting evaluation of one verification metric.
type MetricAssessment struct {
	Metric    string     `json:"metric"`
	Value     float64    `json:"value"`
	Formatted string     `json:"formatted"`
	Unit      string     `json:"unit"`
	Band      MetricBand `json:"band"`
	Standard  string     `json:"standard"`
	Summary   string     `json:"summary"`
}

// MetricStandardDoc documents the unit, direction, thresholds, and pitfalls of a metric.
type MetricStandardDoc struct {
	Metric      string `json:"metric"`
	Unit        string `json:"unit"`
	Direction   string `json:"direction"`
	LosslessBar string `json:"lossless_bar"`
	QuantBar    string `json:"quant_bar"`
	WarningBar  string `json:"warning_bar"`
	CommonTrap  string `json:"common_trap"`
}

// AssessKLDivergence evaluates KL(ref||cand) in nats using scientific notation.
func AssessKLDivergence(klNats float64) MetricAssessment {
	const std = "KL(ref||cand): <=1.00e-04 nats pass (lossless), <=1.00e-03 tight, <=1.00e-02 caution, <5.00e-02 poor, >=5.00e-02 fail"
	if math.IsNaN(klNats) || math.IsInf(klNats, 0) || klNats < 0 {
		return MetricAssessment{
			Metric:    "kl_divergence",
			Value:     klNats,
			Formatted: fmt.Sprintf("%.2e nats", klNats),
			Unit:      "nats",
			Band:      BandFail,
			Standard:  std,
			Summary:   "KL(ref||cand) in nats is invalid (NaN, Inf, or negative); fails closed.",
		}
	}
	var band MetricBand
	switch {
	case klNats <= 1e-4:
		band = BandPass
	case klNats <= 1e-3:
		band = BandTight
	case klNats <= 1e-2:
		band = BandCaution
	case klNats < 5e-2:
		band = BandPoor
	default:
		band = BandFail
	}
	formatted := fmt.Sprintf("%.2e nats", klNats)
	return MetricAssessment{
		Metric:    "kl_divergence",
		Value:     klNats,
		Formatted: formatted,
		Unit:      "nats",
		Band:      band,
		Standard:  std,
		Summary:   fmt.Sprintf("KL(ref||cand) = %s (%s); scientific notation avoids miscounting leading zeros (0.0004 = 4.00e-04 vs 0.004 = 4.00e-03).", formatted, band),
	}
}

// AssessGreedyParity evaluates per-token greedy argmax agreement against a reference engine.
func AssessGreedyParity(matchRatio float64) MetricAssessment {
	const std = "greedy parity: >=0.9999 pass, >=0.99 tight, >=0.97 caution, >=0.90 poor, <0.90 fail"
	if math.IsNaN(matchRatio) || math.IsInf(matchRatio, 0) || matchRatio < 0 || matchRatio > 1 {
		return MetricAssessment{
			Metric:    "greedy_parity",
			Value:     matchRatio,
			Formatted: fmt.Sprintf("%.4f", matchRatio),
			Unit:      "ratio",
			Band:      BandFail,
			Standard:  std,
			Summary:   "Greedy parity ratio is out of [0,1] or non-finite; fails closed.",
		}
	}
	var band MetricBand
	switch {
	case matchRatio >= 0.9999:
		band = BandPass
	case matchRatio >= 0.99:
		band = BandTight
	case matchRatio >= 0.97:
		band = BandCaution
	case matchRatio >= 0.90:
		band = BandPoor
	default:
		band = BandFail
	}
	divergeStr := "inf tokens"
	if matchRatio < 1.0 {
		divergeStr = fmt.Sprintf("%.1f tokens", 1.0/(1.0-matchRatio))
	}
	exact64 := math.Pow(matchRatio, 64) * 100.0
	formatted := fmt.Sprintf("%.4f (%.2f%%; diverge every ~%s, 64-tok exact %.2f%%)", matchRatio, matchRatio*100.0, divergeStr, exact64)
	var summary string
	if band == BandPoor || band == BandFail {
		summary = fmt.Sprintf("Greedy parity %s is %s: despite sounding like a passing school grade, in autoregressive decode %.2f%% per-token match diverges every ~%s (only %.2f%% 64-token exact sequences).", formatted, band, matchRatio*100.0, divergeStr, exact64)
	} else {
		summary = fmt.Sprintf("Greedy parity %s is %s (expected diverge cadence ~%s, 64-tok exact %.2f%%).", formatted, band, divergeStr, exact64)
	}
	return MetricAssessment{
		Metric:    "greedy_parity",
		Value:     matchRatio,
		Formatted: formatted,
		Unit:      "ratio",
		Band:      band,
		Standard:  std,
		Summary:   summary,
	}
}

func effectiveTopK(k int) int {
	if k <= 0 {
		return 5
	}
	return k
}

// AssessTopKOverlap evaluates top-k candidate token set overlap per decode step.
func AssessTopKOverlap(overlapRatio float64, k int) MetricAssessment {
	k = effectiveTopK(k)
	std := fmt.Sprintf("top-%d overlap: >=0.99 pass, >=0.97 tight, >=0.95 caution, >=0.85 poor, <0.85 fail", k)
	if math.IsNaN(overlapRatio) || math.IsInf(overlapRatio, 0) || overlapRatio < 0 || overlapRatio > 1 {
		return MetricAssessment{
			Metric:    "topk_overlap",
			Value:     overlapRatio,
			Formatted: fmt.Sprintf("%.4f (top-%d)", overlapRatio, k),
			Unit:      "ratio",
			Band:      BandFail,
			Standard:  std,
			Summary:   fmt.Sprintf("Top-%d overlap ratio is out of [0,1] or non-finite; fails closed.", k),
		}
	}
	var band MetricBand
	switch {
	case overlapRatio >= 0.99:
		band = BandPass
	case overlapRatio >= 0.97:
		band = BandTight
	case overlapRatio >= 0.95:
		band = BandCaution
	case overlapRatio >= 0.85:
		band = BandPoor
	default:
		band = BandFail
	}
	dropped := (1.0 - overlapRatio) * float64(k)
	formatted := fmt.Sprintf("%.4f (top-%d, avg %.2f/%d dropped/step)", overlapRatio, k, dropped, k)
	return MetricAssessment{
		Metric:    "topk_overlap",
		Value:     overlapRatio,
		Formatted: formatted,
		Unit:      "ratio",
		Band:      band,
		Standard:  std,
		Summary:   fmt.Sprintf("Top-%d overlap %s (%s); drops %.2f of %d candidate slots per step on average.", k, formatted, band, dropped, k),
	}
}

func cosineNinesLabel(cos float64) string {
	switch {
	case cos >= 1.0:
		return "exact (6+ nines)"
	case cos >= 0.999999:
		return "6+ nines"
	case cos >= 0.99999:
		return "5 nines"
	case cos >= 0.9999:
		return "4 nines"
	case cos >= 0.999:
		return "3 nines"
	case cos >= 0.99:
		return "2 nines"
	case cos >= 0.9:
		return "1 nine"
	default:
		return "0 nines"
	}
}

// AssessCosineSimilarity evaluates logit or activation cosine similarity using nines and 1-cos.
func AssessCosineSimilarity(cos float64) MetricAssessment {
	const std = "cosine similarity: >=0.99999 (5 nines) pass, >=0.9999 (4 nines) tight, >=0.999 (3 nines) caution, >=0.99 (2 nines) poor, <0.99 fail"
	if math.IsNaN(cos) || math.IsInf(cos, 0) || cos < -1 || cos > 1 {
		return MetricAssessment{
			Metric:    "cosine_similarity",
			Value:     cos,
			Formatted: fmt.Sprintf("%.6f", cos),
			Unit:      "cosine",
			Band:      BandFail,
			Standard:  std,
			Summary:   "Cosine similarity is out of [-1,1] or non-finite; fails closed.",
		}
	}
	var band MetricBand
	switch {
	case cos >= 0.99999:
		band = BandPass
	case cos >= 0.9999:
		band = BandTight
	case cos >= 0.999:
		band = BandCaution
	case cos >= 0.99:
		band = BandPoor
	default:
		band = BandFail
	}
	gap := 1.0 - cos
	nines := cosineNinesLabel(cos)
	formatted := fmt.Sprintf("%.6f (%s, 1-cos=%.2e)", cos, nines, gap)
	return MetricAssessment{
		Metric:    "cosine_similarity",
		Value:     cos,
		Formatted: formatted,
		Unit:      "cosine",
		Band:      band,
		Standard:  std,
		Summary:   fmt.Sprintf("Cosine similarity %s (%s); 0.999 is only 3 nines (1-cos=%.2e), which can hide logit shifts.", formatted, band, gap),
	}
}

// AssessMaxAbsDiff evaluates maximum elementwise absolute tensor difference.
func AssessMaxAbsDiff(diff float64) MetricAssessment {
	const std = "max_abs_diff: <=1.00e-05 pass, <=1.00e-03 tight, <=1.00e-02 caution, <1.00e-01 poor, >=1.00e-01 fail"
	if math.IsNaN(diff) || math.IsInf(diff, 0) || diff < 0 {
		return MetricAssessment{
			Metric:    "max_abs_diff",
			Value:     diff,
			Formatted: fmt.Sprintf("%.2e", diff),
			Unit:      "abs",
			Band:      BandFail,
			Standard:  std,
			Summary:   "Max absolute difference is invalid (NaN, Inf, or negative); fails closed.",
		}
	}
	var band MetricBand
	switch {
	case diff <= 1e-5:
		band = BandPass
	case diff <= 1e-3:
		band = BandTight
	case diff <= 1e-2:
		band = BandCaution
	case diff < 1e-1:
		band = BandPoor
	default:
		band = BandFail
	}
	formatted := fmt.Sprintf("%.2e", diff)
	return MetricAssessment{
		Metric:    "max_abs_diff",
		Value:     diff,
		Formatted: formatted,
		Unit:      "abs",
		Band:      band,
		Standard:  std,
		Summary:   fmt.Sprintf("Max absolute diff = %s (%s).", formatted, band),
	}
}

// AssessRelativeL2 evaluates relative L2 norm error ||cand-ref||_2 / ||ref||_2.
func AssessRelativeL2(relL2 float64) MetricAssessment {
	const std = "relative_l2: <=1.00e-04 pass, <=1.00e-02 tight, <=5.00e-02 caution, <1.00e-01 poor, >=1.00e-01 fail"
	if math.IsNaN(relL2) || math.IsInf(relL2, 0) || relL2 < 0 {
		return MetricAssessment{
			Metric:    "relative_l2",
			Value:     relL2,
			Formatted: fmt.Sprintf("%.2e", relL2),
			Unit:      "ratio",
			Band:      BandFail,
			Standard:  std,
			Summary:   "Relative L2 error is invalid (NaN, Inf, or negative); fails closed.",
		}
	}
	var band MetricBand
	switch {
	case relL2 <= 1e-4:
		band = BandPass
	case relL2 <= 1e-2:
		band = BandTight
	case relL2 <= 5e-2:
		band = BandCaution
	case relL2 < 1e-1:
		band = BandPoor
	default:
		band = BandFail
	}
	formatted := fmt.Sprintf("%.2e", relL2)
	return MetricAssessment{
		Metric:    "relative_l2",
		Value:     relL2,
		Formatted: formatted,
		Unit:      "ratio",
		Band:      band,
		Standard:  std,
		Summary:   fmt.Sprintf("Relative L2 error = %s (%s).", formatted, band),
	}
}

// AssessSpecAcceptRate evaluates lossless speculative-decoding draft acceptance rate.
func AssessSpecAcceptRate(rate float64) MetricAssessment {
	const std = "spec_accept_rate (lossless draft acceptance): >=0.75 pass, >=0.55 tight, >=0.35 caution, <0.35 poor"
	if math.IsNaN(rate) || math.IsInf(rate, 0) || rate < 0 || rate > 1 {
		return MetricAssessment{
			Metric:    "spec_accept_rate",
			Value:     rate,
			Formatted: fmt.Sprintf("%.4f", rate),
			Unit:      "ratio",
			Band:      BandFail,
			Standard:  std,
			Summary:   "Speculative draft acceptance rate is out of [0,1] or non-finite; fails closed.",
		}
	}
	var band MetricBand
	switch {
	case rate >= 0.75:
		band = BandPass
	case rate >= 0.55:
		band = BandTight
	case rate >= 0.35:
		band = BandCaution
	default:
		band = BandPoor
	}
	formatted := fmt.Sprintf("%.1f%% (%.4f)", rate*100.0, rate)
	return MetricAssessment{
		Metric:    "spec_accept_rate",
		Value:     rate,
		Formatted: formatted,
		Unit:      "ratio",
		Band:      band,
		Standard:  std,
		Summary:   fmt.Sprintf("Lossless draft acceptance = %s (%s): target verifier rejects/corrects mismatches, so 60%%-85%% is healthy speedup, NOT a quality loss.", formatted, band),
	}
}

// VerificationStandards returns reference standards and common traps for all parity metrics.
func VerificationStandards() []MetricStandardDoc {
	return []MetricStandardDoc{
		{
			Metric:      "kl_divergence",
			Unit:        "nats",
			Direction:   "lower_is_better",
			LosslessBar: "<=1.00e-04 nats (pass); <=1.00e-03 nats (tight)",
			QuantBar:    "<=1.00e-02 nats (caution)",
			WarningBar:  "<5.00e-02 nats (poor); >=5.00e-02 nats (fail)",
			CommonTrap:  "Miscounting leading zeros in decimals (0.0004 = 4.00e-04 vs 0.004 = 4.00e-03) or omitting KL(ref||cand) direction and nats unit.",
		},
		{
			Metric:      "greedy_parity",
			Unit:        "ratio",
			Direction:   "higher_is_better",
			LosslessBar: ">=0.9999 (pass); >=0.99 (tight)",
			QuantBar:    ">=0.97 (caution)",
			WarningBar:  ">=0.90 (poor); <0.90 (fail)",
			CommonTrap:  "Reading 0.92 (92%) like a high school A- grade; in autoregressive decode it diverges every ~12.5 tokens (<1% 64-token exact match).",
		},
		{
			Metric:      "topk_overlap",
			Unit:        "ratio",
			Direction:   "higher_is_better",
			LosslessBar: ">=0.99 (pass); >=0.97 (tight)",
			QuantBar:    ">=0.95 (caution)",
			WarningBar:  ">=0.85 (poor); <0.85 (fail)",
			CommonTrap:  "Ignoring k or treating 0.92 overlap as near-perfect when (1-0.92)*k drops 0.40 top-5 slots per decode step.",
		},
		{
			Metric:      "cosine_similarity",
			Unit:        "cosine",
			Direction:   "higher_is_better",
			LosslessBar: ">=0.99999 (5 nines, pass); >=0.9999 (4 nines, tight)",
			QuantBar:    ">=0.999 (3 nines, caution)",
			WarningBar:  ">=0.99 (2 nines, poor); <0.99 (fail)",
			CommonTrap:  "Confusing 0.999 (3 nines, 1-cos=1.00e-03) with 0.99999 (5 nines, 1-cos=1.00e-05); high-dim vectors stay >0.99 even under large logit shifts.",
		},
		{
			Metric:      "max_abs_diff",
			Unit:        "abs",
			Direction:   "lower_is_better",
			LosslessBar: "<=1.00e-05 (pass); <=1.00e-03 (tight)",
			QuantBar:    "<=1.00e-02 (caution)",
			WarningBar:  "<1.00e-01 (poor); >=1.00e-01 (fail)",
			CommonTrap:  "Using synthetic sentinel 1.0 for hash/digest mismatch as if it were a numerical tensor delta.",
		},
		{
			Metric:      "relative_l2",
			Unit:        "ratio",
			Direction:   "lower_is_better",
			LosslessBar: "<=1.00e-04 (pass); <=1.00e-02 (tight)",
			QuantBar:    "<=5.00e-02 (caution)",
			WarningBar:  "<1.00e-01 (poor); >=1.00e-01 (fail)",
			CommonTrap:  "Ignoring scale sensitivity when ||ref||_2 is small or conflating L2 error with token-distribution KL.",
		},
		{
			Metric:      "spec_accept_rate",
			Unit:        "ratio",
			Direction:   "higher_is_better",
			LosslessBar: ">=0.75 (pass, lossless speedup); >=0.55 (tight)",
			QuantBar:    ">=0.35 (caution, reduced speedup)",
			WarningBar:  "<0.35 (poor speedup); target verifier preserves exact distribution",
			CommonTrap:  "Mistaking 60%-85% speculative draft acceptance for a 15%-40% quality regression; rejected draft tokens are corrected losslessly by the target verifier.",
		},
	}
}

// FamiliarMentalModel maps common web/API developer concepts to Engine Kit equivalents.
func FamiliarMentalModel() map[string]string {
	return map[string]string{
		"create_vite_scaffold":      "fak engine init / enginekit.New(...) builder scaffold with typed planes, presets, and engine.lock.json",
		"vite_or_fastapi_dev":       "Runner.Serve / NewHTTPHandler(runner) serving /v1/chat/completions plus /v1/engine/* control routes",
		"react_fast_refresh_hmr":    "Runner.HotReload & Rollback: compile, parity-probe, and atomically swap decoding/kv/scheduler components without dropping state",
		"vite_error_overlay":        "SelfcheckReport, ParityReport.Assessments, and EvalGate auto-rollback receipts surfacing exact failures before commit",
		"fastapi_openapi_json":      "GET /v1/engine/schema (EngineSchema): machine-readable endpoints, planes, components, MCP tools, and verification standards",
		"fastapi_swagger_docs":      "POST /v1/engine/mcp & GET /v1/engine/events: interactive JSON-RPC 2.0 tool control plane and live SSE event stream",
		"react_hooks_or_middleware": "enginekit.Hooks (AdmitCyber, Schedule, DecodeStep, DecodeStream, ControlTick) composing policy, batching, decode, and control",
		"package_lock_json":         "engine.lock.json (Lockfile + SpecDigest): pinned contract version, spec digest, ownership map, and reproducible build/run metadata",
	}
}

func shortDigest(d string) string {
	d = strings.TrimSpace(d)
	if len(d) <= 18 {
		return d
	}
	return d[:18] + "..."
}
