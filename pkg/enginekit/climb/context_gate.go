package climb

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

type PatternID string

const (
	P01_DOMINATED_QUANT_CLIMB             PatternID = "P01_DOMINATED_QUANT_CLIMB"
	P02_RANDOM_FORMAT_SPRAWL              PatternID = "P02_RANDOM_FORMAT_SPRAWL"
	P03_COLD_LOOP_WHEN_HOT_EXISTS         PatternID = "P03_COLD_LOOP_WHEN_HOT_EXISTS"
	P04_ROOF_SATURATED_MICRO_CLIMB        PatternID = "P04_ROOF_SATURATED_MICRO_CLIMB"
	P05_SUB_THRESHOLD_BOTTLENECK_SHARE    PatternID = "P05_SUB_THRESHOLD_BOTTLENECK_SHARE"
	P06_REGIME_MISMATCH_OPTIMIZATION      PatternID = "P06_REGIME_MISMATCH_OPTIMIZATION"
	P07_LOCAL_TUNE_OVER_STRUCTURAL_UNLOCK PatternID = "P07_LOCAL_TUNE_OVER_STRUCTURAL_UNLOCK"
	P08_SUPERSEDED_MODEL_OR_DRAFT_CLIMB   PatternID = "P08_SUPERSEDED_MODEL_OR_DRAFT_CLIMB"
	P09_UNGROUNDED_PROXY_OR_NOISE_FLOOR   PatternID = "P09_UNGROUNDED_PROXY_OR_NOISE_FLOOR"
	P10_UNCHECKED_PRIOR_ART_RETRY         PatternID = "P10_UNCHECKED_PRIOR_ART_RETRY"
)

type PreflightVerdict string

const (
	VerdictProceed PreflightVerdict = "PROCEED"
	VerdictJump    PreflightVerdict = "JUMP"
	VerdictBlock   PreflightVerdict = "BLOCK"
)

type PatternInfo struct {
	ID      PatternID        `json:"id"`
	Verdict PreflightVerdict `json:"verdict"`
	Title   string           `json:"title"`
	Rule    string           `json:"rule"`
	Action  string           `json:"action"`
}

type ContextSpec struct {
	Hardware                string   `json:"hardware,omitempty"`
	ModelArch               string   `json:"model_arch,omitempty"`
	TargetQuant             string   `json:"target_quant,omitempty"`
	BestKnownQuant          string   `json:"best_known_quant,omitempty"`
	SupportedQuants         []string `json:"supported_quants,omitempty"`
	BatchRegime             string   `json:"batch_regime,omitempty"`
	Phase                   string   `json:"phase,omitempty"`
	Lever                   string   `json:"lever,omitempty"`
	AmdahlSharePct          float64  `json:"amdahl_share_pct,omitempty"`
	MinSharePct             float64  `json:"min_share_pct,omitempty"`
	PctOfFloor              float64  `json:"pct_of_floor,omitempty"`
	TokenFloorRatio         float64  `json:"token_floor_ratio,omitempty"`
	HotReloadAvailable      bool     `json:"hot_reload_available,omitempty"`
	UsingHotReload          bool     `json:"using_hot_reload,omitempty"`
	StructuralUnlockPending string   `json:"structural_unlock_pending,omitempty"`
	ModelSuperseded         bool     `json:"model_superseded,omitempty"`
	NativeMTPAvailable      bool     `json:"native_mtp_available,omitempty"`
	UsingNativeMTP          bool     `json:"using_native_mtp,omitempty"`
	ProxyOnlyMetric         bool     `json:"proxy_only_metric,omitempty"`
	ExpectedGainPct         float64  `json:"expected_gain_pct,omitempty"`
	BaselineNoisePct        float64  `json:"baseline_noise_pct,omitempty"`
	Domain                  string   `json:"domain,omitempty"`
	PriorArtChecked         bool     `json:"prior_art_checked,omitempty"`
	RetryingKilledLever     bool     `json:"retrying_killed_lever,omitempty"`
	FailureClass            string   `json:"failure_class,omitempty"`
	UnrequestedVariant      bool     `json:"unrequested_variant,omitempty"`
	DemandSource            string   `json:"demand_source,omitempty"`
	Exception               string   `json:"exception,omitempty"`
}

type PatternFinding struct {
	Pattern           PatternID        `json:"pattern"`
	Verdict           PreflightVerdict `json:"verdict"`
	Message           string           `json:"message"`
	RecommendedAction string           `json:"recommended_action"`
	Excused           bool             `json:"excused,omitempty"`
}

type PreflightReport struct {
	Verdict         PreflightVerdict `json:"verdict"`
	BestKnownQuant  string           `json:"best_known_quant,omitempty"`
	Summary         string           `json:"summary"`
	CheckedPatterns []PatternID      `json:"checked_patterns"`
	Findings        []PatternFinding `json:"findings,omitempty"`
}

var allPatternInfos = []PatternInfo{
	{
		ID:      P01_DOMINATED_QUANT_CLIMB,
		Verdict: VerdictJump,
		Title:   "Dominated Quant Climb",
		Rule:    "Do not tune a lower-ranked quant when a strictly better supported quant exists for the hardware and batch regime.",
		Action:  "Jump directly to the highest-ranked supported quant unless an explicit exception applies.",
	},
	{
		ID:      P02_RANDOM_FORMAT_SPRAWL,
		Verdict: VerdictBlock,
		Title:   "Random Format Sprawl",
		Rule:    "Do not optimize unrequested or demand-free format variants without an explicit exception.",
		Action:  "Attach a verified demand source or drop the unrequested format variant.",
	},
	{
		ID:      P03_COLD_LOOP_WHEN_HOT_EXISTS,
		Verdict: VerdictJump,
		Title:   "Cold Loop When Hot Exists",
		Rule:    "Do not run cold reload/restart cycles when a hot-reload path is available.",
		Action:  "Switch to the hot-reload measurement loop before climbing.",
	},
	{
		ID:      P04_ROOF_SATURATED_MICRO_CLIMB,
		Verdict: VerdictBlock,
		Title:   "Roof-Saturated Micro-Climb",
		Rule:    "Do not micro-tune a target already at >=80% of physical floor or <=1.25x token floor.",
		Action:  "Pivot to an unsaturated bottleneck or structural unlock.",
	},
	{
		ID:      P05_SUB_THRESHOLD_BOTTLENECK_SHARE,
		Verdict: VerdictBlock,
		Title:   "Sub-Threshold Bottleneck Share",
		Rule:    "Do not optimize a component whose Amdahl share is below the minimum threshold (default 5%, floor 2%).",
		Action:  "Target a component with >= MinSharePct of end-to-end latency.",
	},
	{
		ID:      P06_REGIME_MISMATCH_OPTIMIZATION,
		Verdict: VerdictJump,
		Title:   "Regime Mismatch Optimization",
		Rule:    "Do not optimize a lever mismatched to the active batch regime or execution phase.",
		Action:  "Align quant and kernel lever with the target batch regime and phase.",
	},
	{
		ID:      P07_LOCAL_TUNE_OVER_STRUCTURAL_UNLOCK,
		Verdict: VerdictJump,
		Title:   "Local Tune Over Structural Unlock",
		Rule:    "Do not run local parameter sweeps while a known structural unlock is pending.",
		Action:  "Land the pending structural unlock first, then re-baseline.",
	},
	{
		ID:      P08_SUPERSEDED_MODEL_OR_DRAFT_CLIMB,
		Verdict: VerdictBlock,
		Title:   "Superseded Model or Draft Climb",
		Rule:    "Do not climb on a superseded model without an exception, or on external draft speculation when native MTP is available.",
		Action:  "Upgrade to the current model or enable native MTP.",
	},
	{
		ID:      P09_UNGROUNDED_PROXY_OR_NOISE_FLOOR,
		Verdict: VerdictBlock,
		Title:   "Ungrounded Proxy or Noise Floor",
		Rule:    "Do not climb on proxy-only metrics or expected gains below 1.5x the baseline noise floor.",
		Action:  "Use an end-to-end grounded metric with expected gain >= 1.5x baseline noise.",
	},
	{
		ID:      P10_UNCHECKED_PRIOR_ART_RETRY,
		Verdict: VerdictBlock,
		Title:   "Unchecked Prior Art or Blind Retry",
		Rule:    "Kernel/perf climbs require prior-art check; retrying a killed lever requires a valid failure class.",
		Action:  "Check SOTA prior art or classify the prior failure before retrying.",
	},
}

func AllPatterns() []PatternInfo {
	out := make([]PatternInfo, len(allPatternInfos))
	copy(out, allPatternInfos)
	return out
}

func normalizeHardware(hw string) string {
	s := strings.ToLower(strings.TrimSpace(hw))
	s = strings.ReplaceAll(s, "-", "_")
	s = strings.ReplaceAll(s, " ", "_")
	switch s {
	case "sm_120", "sm120", "blackwell", "rtx5080", "rtx5090", "rtx6000_blackwell":
		return "sm_120"
	case "hopper", "h100", "h200":
		return "hopper"
	case "ada", "rtx4090":
		return "ada"
	case "zen5", "avx512":
		return "zen5"
	case "apple_silicon", "metal":
		return "apple_silicon"
	default:
		return "unknown"
	}
}

func normalizeBatchRegime(regime string) string {
	switch strings.ToLower(strings.TrimSpace(regime)) {
	case "serving":
		return "serving"
	case "small":
		return "small"
	default:
		return "single"
	}
}

func normalizeQuant(q string) string {
	s := strings.ToUpper(strings.TrimSpace(q))
	s = strings.ReplaceAll(s, "-", "_")
	return s
}

func quantPreferenceList(hw, batchRegime string) []string {
	normHW := normalizeHardware(hw)
	normRegime := normalizeBatchRegime(batchRegime)

	switch normHW {
	case "sm_120":
		if normRegime == "serving" {
			return []string{"W8A8_FP8", "NVFP4", "MXFP4", "FP8", "Q4_K_M", "Q8_0", "BF16", "FP16"}
		}
		return []string{"NVFP4", "MXFP4", "Q4_K_M", "Q4_0", "FP8", "Q8_0", "BF16", "FP16"}
	case "hopper":
		if normRegime == "serving" {
			return []string{"W8A8_FP8", "FP8", "Q4_K_M", "Q8_0", "BF16", "FP16"}
		}
		return []string{"Q4_K_M", "Q4_0", "FP8", "Q8_0", "BF16", "FP16"}
	case "ada":
		return []string{"Q4_K_M", "Q4_0", "FP8", "Q8_0", "BF16", "FP16"}
	case "zen5", "apple_silicon":
		return []string{"Q4_0_4_8", "Q4_K_M", "Q4_0", "Q8_0", "BF16", "FP16"}
	default:
		return []string{"Q4_K_M", "Q4_0", "FP8", "Q8_0", "BF16", "FP16"}
	}
}

func BestQuantFor(hw, batchRegime string, supported []string) string {
	if len(supported) == 0 {
		return ""
	}
	supportedSet := make(map[string]struct{}, len(supported))
	for _, s := range supported {
		norm := normalizeQuant(s)
		if norm != "" {
			supportedSet[norm] = struct{}{}
		}
	}
	for _, q := range quantPreferenceList(hw, batchRegime) {
		if _, ok := supportedSet[q]; ok {
			return q
		}
	}
	return ""
}

func quantRank(hw, batchRegime, quant string) int {
	norm := normalizeQuant(quant)
	for i, q := range quantPreferenceList(hw, batchRegime) {
		if q == norm {
			return i
		}
	}
	return -1
}

func isValidQuantException(ex string) bool {
	switch strings.ToLower(strings.TrimSpace(ex)) {
	case "regression", "parity_reference", "hardware_constraint", "upstream_artifact_only":
		return true
	default:
		return false
	}
}

func isValidFailureClass(fc string) bool {
	switch strings.ToLower(strings.TrimSpace(fc)) {
	case "implementation_bug", "wrong_regime", "ceiling_hit", "quality_regression", "measurement_noise":
		return true
	default:
		return false
	}
}

func isWeightOnlyQuant(q string) bool {
	switch normalizeQuant(q) {
	case "Q4_K_M", "Q4_0", "Q8_0", "NVFP4", "MXFP4":
		return true
	default:
		return false
	}
}

func containsQuant(supported []string, target string) bool {
	normTarget := normalizeQuant(target)
	for _, s := range supported {
		if normalizeQuant(s) == normTarget {
			return true
		}
	}
	return false
}

func EvaluateContext(spec ContextSpec) PreflightReport {
	checked := make([]PatternID, len(allPatternInfos))
	for i, info := range allPatternInfos {
		checked[i] = info.ID
	}

	targetQuant := normalizeQuant(spec.TargetQuant)
	bestQuant := normalizeQuant(spec.BestKnownQuant)
	if bestQuant == "" {
		bestQuant = BestQuantFor(spec.Hardware, spec.BatchRegime, spec.SupportedQuants)
	}
	if bestQuant == "" && targetQuant != "" && len(spec.SupportedQuants) == 0 {
		prefs := quantPreferenceList(spec.Hardware, spec.BatchRegime)
		if len(prefs) > 0 && (normalizeHardware(spec.Hardware) != "unknown" || quantRank(spec.Hardware, spec.BatchRegime, targetQuant) > 0) {
			bestQuant = prefs[0]
		}
	}

	var findings []PatternFinding

	if targetQuant != "" && bestQuant != "" && !strings.EqualFold(targetQuant, bestQuant) {
		dominated := spec.BestKnownQuant != ""
		if !dominated {
			targetRank := quantRank(spec.Hardware, spec.BatchRegime, targetQuant)
			bestRank := quantRank(spec.Hardware, spec.BatchRegime, bestQuant)
			if bestRank >= 0 && (targetRank < 0 || targetRank > bestRank) {
				dominated = true
			}
		}
		if dominated {
			findings = append(findings, PatternFinding{
				Pattern:           P01_DOMINATED_QUANT_CLIMB,
				Verdict:           VerdictJump,
				Message:           fmt.Sprintf("target quant %s is dominated by %s for %s (%s)", targetQuant, bestQuant, normalizeHardware(spec.Hardware), normalizeBatchRegime(spec.BatchRegime)),
				RecommendedAction: fmt.Sprintf("Jump to %s", bestQuant),
				Excused:           isValidQuantException(spec.Exception),
			})
		}
	}

	if spec.UnrequestedVariant || (strings.TrimSpace(spec.DemandSource) == "" && targetQuant != "" && bestQuant != "" && !strings.EqualFold(targetQuant, bestQuant) && strings.TrimSpace(spec.Exception) == "") {
		findings = append(findings, PatternFinding{
			Pattern:           P02_RANDOM_FORMAT_SPRAWL,
			Verdict:           VerdictBlock,
			Message:           "unrequested format variant or missing demand source for non-optimal quant",
			RecommendedAction: "Provide a verified demand_source or switch to the best known quant",
		})
	}

	if spec.HotReloadAvailable && !spec.UsingHotReload {
		findings = append(findings, PatternFinding{
			Pattern:           P03_COLD_LOOP_WHEN_HOT_EXISTS,
			Verdict:           VerdictJump,
			Message:           "cold reload loop used when hot-reload path is available",
			RecommendedAction: "Enable hot-reload loop before continuing",
		})
	}

	if spec.PctOfFloor >= 80 || (spec.TokenFloorRatio > 0 && spec.TokenFloorRatio <= 1.25) {
		findings = append(findings, PatternFinding{
			Pattern:           P04_ROOF_SATURATED_MICRO_CLIMB,
			Verdict:           VerdictBlock,
			Message:           fmt.Sprintf("target is roof-saturated (pct_of_floor=%.1f, token_floor_ratio=%.2f)", spec.PctOfFloor, spec.TokenFloorRatio),
			RecommendedAction: "Pivot to an unsaturated bottleneck or structural unlock",
		})
	}

	minShare := spec.MinSharePct
	if minShare <= 0 {
		minShare = 5.0
	} else if minShare < 2.0 {
		minShare = 2.0
	}
	if spec.AmdahlSharePct > 0 && spec.AmdahlSharePct < minShare {
		findings = append(findings, PatternFinding{
			Pattern:           P05_SUB_THRESHOLD_BOTTLENECK_SHARE,
			Verdict:           VerdictBlock,
			Message:           fmt.Sprintf("Amdahl share %.2f%% is below minimum threshold %.2f%%", spec.AmdahlSharePct, minShare),
			RecommendedAction: "Select a bottleneck with higher end-to-end Amdahl share",
		})
	}

	regime := normalizeBatchRegime(spec.BatchRegime)
	phase := strings.ToLower(strings.TrimSpace(spec.Phase))
	lever := strings.ToLower(strings.TrimSpace(spec.Lever))
	servingMismatch := regime == "serving" && isWeightOnlyQuant(targetQuant) && (containsQuant(spec.SupportedQuants, "W8A8_FP8") || strings.EqualFold(bestQuant, "W8A8_FP8"))
	phaseMismatch := phase == "prefill" && strings.Contains(lever, "decode")
	singleMismatch := regime == "single" && (strings.Contains(lever, "fp8_compute") || strings.Contains(lever, "w8a8"))
	if servingMismatch || phaseMismatch || singleMismatch {
		findings = append(findings, PatternFinding{
			Pattern:           P06_REGIME_MISMATCH_OPTIMIZATION,
			Verdict:           VerdictJump,
			Message:           fmt.Sprintf("lever/quant (%s/%s) mismatches regime=%s phase=%s", spec.Lever, targetQuant, regime, phase),
			RecommendedAction: "Align quant and lever to the active batch regime and phase",
		})
	}

	if strings.TrimSpace(spec.StructuralUnlockPending) != "" {
		findings = append(findings, PatternFinding{
			Pattern:           P07_LOCAL_TUNE_OVER_STRUCTURAL_UNLOCK,
			Verdict:           VerdictJump,
			Message:           fmt.Sprintf("structural unlock pending: %s", spec.StructuralUnlockPending),
			RecommendedAction: fmt.Sprintf("Complete structural unlock (%s) before local tuning", spec.StructuralUnlockPending),
		})
	}

	supersededBlocked := spec.ModelSuperseded && !isValidQuantException(spec.Exception)
	mtpMissing := spec.NativeMTPAvailable && !spec.UsingNativeMTP
	if supersededBlocked || mtpMissing {
		p8Verdict := VerdictJump
		msg := "native MTP is available but not enabled"
		action := "Enable native MTP before tuning external draft speculation"
		if supersededBlocked {
			p8Verdict = VerdictBlock
			msg = "target model is superseded without a valid exception"
			action = "Switch to the current model or provide a valid exception"
		}
		findings = append(findings, PatternFinding{
			Pattern:           P08_SUPERSEDED_MODEL_OR_DRAFT_CLIMB,
			Verdict:           p8Verdict,
			Message:           msg,
			RecommendedAction: action,
		})
	}

	if spec.ProxyOnlyMetric || (spec.ExpectedGainPct > 0 && spec.BaselineNoisePct > 0 && spec.ExpectedGainPct < 1.5*spec.BaselineNoisePct) {
		findings = append(findings, PatternFinding{
			Pattern:           P09_UNGROUNDED_PROXY_OR_NOISE_FLOOR,
			Verdict:           VerdictBlock,
			Message:           fmt.Sprintf("ungrounded metric (proxy_only=%v, expected_gain=%.2f%%, noise=%.2f%%)", spec.ProxyOnlyMetric, spec.ExpectedGainPct, spec.BaselineNoisePct),
			RecommendedAction: "Measure an end-to-end metric with expected gain >= 1.5x baseline noise",
		})
	}

	domain := strings.ToLower(strings.TrimSpace(spec.Domain))
	needsPriorArt := (domain == "kernel" || domain == "perf") && !spec.PriorArtChecked
	badRetry := spec.RetryingKilledLever && !isValidFailureClass(spec.FailureClass)
	if needsPriorArt || badRetry {
		findings = append(findings, PatternFinding{
			Pattern:           P10_UNCHECKED_PRIOR_ART_RETRY,
			Verdict:           VerdictBlock,
			Message:           "prior art unchecked for kernel/perf domain or retrying killed lever without valid failure class",
			RecommendedAction: "Verify SOTA prior art and record a valid failure_class before retrying",
		})
	}

	verdict := VerdictProceed
	var activePatterns []string
	for _, f := range findings {
		if f.Excused {
			continue
		}
		activePatterns = append(activePatterns, string(f.Pattern))
		if f.Verdict == VerdictBlock {
			verdict = VerdictBlock
		} else if f.Verdict == VerdictJump && verdict != VerdictBlock {
			verdict = VerdictJump
		}
	}

	summary := "all context preflight checks passed"
	if len(activePatterns) > 0 {
		summary = fmt.Sprintf("%s: %s", verdict, strings.Join(activePatterns, ", "))
	}

	return PreflightReport{
		Verdict:         verdict,
		BestKnownQuant:  bestQuant,
		Summary:         summary,
		CheckedPatterns: checked,
		Findings:        findings,
	}
}

func setHardwareIfBetter(dst *string, val string) {
	val = strings.TrimSpace(val)
	if val == "" {
		return
	}
	if *dst == "" || (normalizeHardware(*dst) == "unknown" && normalizeHardware(val) != "unknown") {
		*dst = val
	}
}

func applyContextConfig(spec *ContextSpec, cfg map[string]string) {
	if len(cfg) == 0 {
		return
	}
	get := func(keys ...string) string {
		for _, k := range keys {
			if v := strings.TrimSpace(cfg[k]); v != "" {
				return v
			}
		}
		return ""
	}
	setHardwareIfBetter(&spec.Hardware, get("hw", "hardware", "arch"))
	if spec.ModelArch == "" {
		spec.ModelArch = get("model_arch")
	}
	if spec.TargetQuant == "" {
		spec.TargetQuant = get("quant", "target_quant")
	}
	if spec.BestKnownQuant == "" {
		spec.BestKnownQuant = get("best_quant", "best_known_quant")
	}
	if len(spec.SupportedQuants) == 0 {
		if raw := get("supported_quants"); raw != "" {
			for _, part := range strings.Split(raw, ",") {
				if p := strings.TrimSpace(part); p != "" {
					spec.SupportedQuants = append(spec.SupportedQuants, p)
				}
			}
		}
	}
	if spec.BatchRegime == "" {
		spec.BatchRegime = get("batch_regime")
	}
	if spec.Phase == "" {
		spec.Phase = get("phase")
	}
	if spec.Lever == "" {
		spec.Lever = get("lever")
	}
	if raw := get("pct_of_floor"); raw != "" {
		if v, err := strconv.ParseFloat(raw, 64); err == nil && v > spec.PctOfFloor {
			spec.PctOfFloor = v
		}
	}
	if raw := get("token_floor_ratio"); raw != "" {
		if v, err := strconv.ParseFloat(raw, 64); err == nil && v > 0 && (spec.TokenFloorRatio == 0 || v < spec.TokenFloorRatio) {
			spec.TokenFloorRatio = v
		}
	}
	if raw := get("share_pct", "amdahl_share_pct"); raw != "" {
		if v, err := strconv.ParseFloat(raw, 64); err == nil && v > 0 && (spec.AmdahlSharePct == 0 || v < spec.AmdahlSharePct) {
			spec.AmdahlSharePct = v
		}
	}
	if raw := get("min_share_pct"); raw != "" {
		if v, err := strconv.ParseFloat(raw, 64); err == nil && v > 0 && spec.MinSharePct == 0 {
			spec.MinSharePct = v
		}
	}
	if spec.DemandSource == "" {
		spec.DemandSource = get("demand_source")
	}
	if spec.Exception == "" {
		spec.Exception = get("exception", "context_exception")
	}
}

func inferContextSpecFromRungs(rungs []Rung) ContextSpec {
	var spec ContextSpec
	for _, rung := range rungs {
		setHardwareIfBetter(&spec.Hardware, rung.Arch)
		applyContextConfig(&spec, rung.Config)
	}
	return spec
}

func inferContextSpecFromHotReload(r *enginekit.Runner, cfg HotReloadClimbConfig) ContextSpec {
	spec := ContextSpec{
		HotReloadAvailable: true,
		UsingHotReload:     true,
	}
	if r != nil {
		engSpec := r.Engine().Spec()
		setHardwareIfBetter(&spec.Hardware, engSpec.Hardware.Device)
		if spec.ModelArch == "" {
			spec.ModelArch = strings.TrimSpace(engSpec.Model.Family)
		}
		if spec.TargetQuant == "" {
			spec.TargetQuant = strings.TrimSpace(engSpec.Model.Quantization)
		}
	}
	for _, cand := range cfg.Candidates {
		setHardwareIfBetter(&spec.Hardware, cand.Arch)
		applyContextConfig(&spec, cand.Config)
	}
	return spec
}
