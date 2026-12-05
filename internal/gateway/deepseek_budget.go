package gateway

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// DeepSeekBudgetProvenance is the closed label vocabulary above.
type DeepSeekBudgetProvenance string

const (
	// ProvenanceSourceDocumented — published by DeepSeek / the HF card.
	ProvenanceSourceDocumented DeepSeekBudgetProvenance = "SOURCE_DOCUMENTED"
	// ProvenancePaperClaimed — a relative ratio DeepSeek's paper asserts vs V3.2.
	ProvenancePaperClaimed DeepSeekBudgetProvenance = "PAPER_CLAIMED"
	// ProvenanceModeled — derived by this calculator under a stated assumption.
	ProvenanceModeled DeepSeekBudgetProvenance = "MODELED"
	// ProvenanceWitnessed — measured under fak's own path. Never emitted here.
	ProvenanceWitnessed DeepSeekBudgetProvenance = "WITNESSED"
)

// validBudgetProvenance is the closed set a row may carry; anything else is a bug.
var validBudgetProvenance = map[DeepSeekBudgetProvenance]bool{
	ProvenanceSourceDocumented: true,
	ProvenancePaperClaimed:     true,
	ProvenanceModeled:          true,
	ProvenanceWitnessed:        true,
}

func DeepSeekBudgetProvenanceValid(label DeepSeekBudgetProvenance) bool {
	return validBudgetProvenance[label]
}

// DeepSeek V4 configured constants, sourced as the #3015 grounding records them.
const (
	// DeepSeekV4ProTotalParams / ...ActiveParams — V4 Pro is 1.6T total / 49B active.
	DeepSeekV4ProTotalParams  = 1.6e12
	DeepSeekV4ProActiveParams = 49e9
	// DeepSeekV4FlashTotalParams / ...ActiveParams — V4 Flash is 284B total / 13B active.
	DeepSeekV4FlashTotalParams  = 284e9
	DeepSeekV4FlashActiveParams = 13e9
	// DeepSeekV4MaxContextTokens — both V4 tiers are 1M-context models.
	DeepSeekV4MaxContextTokens = 1_000_000

	// Paper-claimed relative reductions at 1M context vs DeepSeek-V3.2.
	DeepSeekV4ProKVRatioVsV32     = 0.10 // V4 Pro uses 10% of V3.2 KV cache.
	DeepSeekV4ProFLOPRatioVsV32   = 0.27 // V4 Pro uses 27% of V3.2 single-token FLOPs.
	DeepSeekV4FlashKVRatioVsV32   = 0.07 // V4 Flash uses 7% of V3.2 KV cache.
	DeepSeekV4FlashFLOPRatioVsV32 = 0.10 // V4 Flash uses 10% of V3.2 single-token FLOPs.

	bytesPerParamFP4 = 0.5
	bytesPerParamFP8 = 1.0

	DeepSeekBudgetSourceV4Paper   = "https://arxiv.org/html/2606.19348v1"
	DeepSeekBudgetSourceV4ProCard = "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro"
)

const deepSeekBudgetNote = "DeepSeek's relative KV/FLOP ratios (PAPER_CLAIMED) are DeepSeek's own vs-V3.2 figures, " +
	"NOT a fak benchmark. No row is WITNESSED until measured under fak's gateway path (#3013/#3014). " +
	"Absolute long-context KV is only estimated (MODELED) when a witnessed V3.2 per-token KV baseline is supplied."

// DeepSeekModelSpec is one V4 tier's configured constants with their provenance.
type DeepSeekModelSpec struct {
	Model            string  `json:"model"`
	TotalParams      float64 `json:"total_params"`
	ActiveParams     float64 `json:"active_params"`
	MaxContextTokens int     `json:"max_context_tokens"`
	// KVCacheRatioVsV32 / FLOPRatioVsV32 are the paper's 1M-context relative reductions.
	KVCacheRatioVsV32 float64                  `json:"kv_cache_ratio_vs_v32"`
	FLOPRatioVsV32    float64                  `json:"flop_ratio_vs_v32"`
	Provenance        DeepSeekBudgetProvenance `json:"provenance"`
	RatioProvenance   DeepSeekBudgetProvenance `json:"ratio_provenance"`
	Sources           []string                 `json:"sources"`
}

func deepSeekBudgetSpecFor(model string) (DeepSeekModelSpec, bool) {
	switch strings.ToLower(strings.TrimSpace(model)) {
	case "deepseek-v4-pro":
		return DeepSeekModelSpec{
			Model:             "deepseek-v4-pro",
			TotalParams:       DeepSeekV4ProTotalParams,
			ActiveParams:      DeepSeekV4ProActiveParams,
			MaxContextTokens:  DeepSeekV4MaxContextTokens,
			KVCacheRatioVsV32: DeepSeekV4ProKVRatioVsV32,
			FLOPRatioVsV32:    DeepSeekV4ProFLOPRatioVsV32,
			Provenance:        ProvenanceSourceDocumented,
			RatioProvenance:   ProvenancePaperClaimed,
			Sources:           []string{DeepSeekBudgetSourceV4Paper, DeepSeekBudgetSourceV4ProCard},
		}, true
	case "deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner":
		return DeepSeekModelSpec{
			Model:             "deepseek-v4-flash",
			TotalParams:       DeepSeekV4FlashTotalParams,
			ActiveParams:      DeepSeekV4FlashActiveParams,
			MaxContextTokens:  DeepSeekV4MaxContextTokens,
			KVCacheRatioVsV32: DeepSeekV4FlashKVRatioVsV32,
			FLOPRatioVsV32:    DeepSeekV4FlashFLOPRatioVsV32,
			Provenance:        ProvenanceSourceDocumented,
			RatioProvenance:   ProvenancePaperClaimed,
			Sources:           []string{DeepSeekBudgetSourceV4Paper},
		}, true
	}
	return DeepSeekModelSpec{}, false
}

type BudgetInputs struct {
	V32KVBytesPerToken float64
	Contexts           []int
}

var defaultBudgetContexts = []int{4096, 32768, 131072, 524288, DeepSeekV4MaxContextTokens}

type WeightStorageBudget struct {
	FloorBytes   float64                  `json:"floor_bytes"`   // all-FP4 lower bound
	CeilingBytes float64                  `json:"ceiling_bytes"` // all-FP8 upper bound
	Provenance   DeepSeekBudgetProvenance `json:"provenance"`
	Note         string                   `json:"note"`
}

type ComputeBudget struct {
	ActiveParamFLOPsPerToken float64                  `json:"active_param_flops_per_token"` // 2N proxy over active params
	Provenance               DeepSeekBudgetProvenance `json:"provenance"`
	PaperFLOPRatioVsV32      float64                  `json:"paper_flop_ratio_vs_v32"`
	PaperRatioProvenance     DeepSeekBudgetProvenance `json:"paper_ratio_provenance"`
	Note                     string                   `json:"note"`
}

type ContextBudgetRow struct {
	ContextTokens     int                      `json:"context_tokens"`
	KVRatioVsV32      float64                  `json:"kv_ratio_vs_v32"`
	AbsoluteKVBytes   float64                  `json:"absolute_kv_bytes"`
	KVBaselineWitness bool                     `json:"kv_baseline_witness"`
	Provenance        DeepSeekBudgetProvenance `json:"provenance"`
	Note              string                   `json:"note"`
}

type NativeSupportClaim struct {
	Model            string   `json:"model"`
	Claim            string   `json:"claim"`
	Granted          bool     `json:"granted"`
	Reason           string   `json:"reason"`
	MissingWitnesses []string `json:"missing_witnesses"`
}

// DeepSeekBudgetReport is the full per-model deterministic budget.
type DeepSeekBudgetReport struct {
	Model         string              `json:"model"`
	Note          string              `json:"note"`
	Spec          DeepSeekModelSpec   `json:"spec"`
	WeightStorage WeightStorageBudget `json:"weight_storage"`
	Compute       ComputeBudget       `json:"compute"`
	Contexts      []ContextBudgetRow  `json:"contexts"`
	NativeSupport NativeSupportClaim  `json:"native_support"`
}

func DeepSeekBudget(model string, in BudgetInputs) (DeepSeekBudgetReport, bool) {
	spec, ok := deepSeekBudgetSpecFor(model)
	if !ok {
		return DeepSeekBudgetReport{}, false
	}

	weights := WeightStorageBudget{
		FloorBytes:   spec.TotalParams * bytesPerParamFP4,
		CeilingBytes: spec.TotalParams * bytesPerParamFP8,
		Provenance:   ProvenanceModeled,
		Note: "resident weight size bounded by documented FP4 (MoE experts) and FP8 (dense) " +
			"precision widths; exact mixed split not published, so a point estimate is refused.",
	}

	compute := ComputeBudget{
		ActiveParamFLOPsPerToken: 2 * spec.ActiveParams,
		Provenance:               ProvenanceModeled,
		PaperFLOPRatioVsV32:      spec.FLOPRatioVsV32,
		PaperRatioProvenance:     ProvenancePaperClaimed,
		Note: "2N forward-pass proxy over activated parameters (attention-over-context term omitted); " +
			"the paper's relative FLOP reduction is kept separate and never multiplied into a fak number.",
	}

	contexts := in.Contexts
	if len(contexts) == 0 {
		contexts = defaultBudgetContexts
	}
	rows := make([]ContextBudgetRow, 0, len(contexts))
	for _, tokens := range contexts {
		if tokens <= 0 || tokens > spec.MaxContextTokens {
			continue
		}
		row := ContextBudgetRow{
			ContextTokens: tokens,
			KVRatioVsV32:  spec.KVCacheRatioVsV32,
			Provenance:    ProvenancePaperClaimed,
			Note:          "KV ratio-only: no absolute KV without a witnessed V3.2 baseline.",
		}
		if in.V32KVBytesPerToken > 0 {
			row.AbsoluteKVBytes = spec.KVCacheRatioVsV32 * in.V32KVBytesPerToken * float64(tokens)
			row.Provenance = ProvenanceModeled
			row.Note = "absolute KV = paper KV ratio × supplied V3.2 per-token baseline × context tokens (MODELED)."
		}
		rows = append(rows, row)
	}
	// Deterministic order: ascending context length.
	sort.Slice(rows, func(i, j int) bool { return rows[i].ContextTokens < rows[j].ContextTokens })

	report := DeepSeekBudgetReport{
		Model:         spec.Model,
		Note:          deepSeekBudgetNote,
		Spec:          spec,
		WeightStorage: weights,
		Compute:       compute,
		Contexts:      rows,
	}
	report.NativeSupport = report.claimNativeSupport()
	return report, true
}

func (r DeepSeekBudgetReport) claimNativeSupport() NativeSupportClaim {
	var missing []string
	if !r.hasWitnessedRow() {
		// Resident-memory witness: any absolute-memory row proven under fak.
		missing = append(missing, "resident-memory witness (measured KV/weights under fak)")
	}
	missing = append(missing,
		"cache-layout witness (observed hybrid KV / state-cache behavior)",
		"throughput witness (measured TTFT/TPOT at the target context)")
	granted := len(missing) == 0
	reason := "REFUSED: every load-bearing figure is MODELED or PAPER_CLAIMED; a native-support claim needs measured witnesses."
	if granted {
		reason = "granted: memory, cache-layout, and throughput witnesses all present."
	}
	return NativeSupportClaim{
		Model:            r.Model,
		Claim:            "1M native support",
		Granted:          granted,
		Reason:           reason,
		MissingWitnesses: missing,
	}
}

func (r DeepSeekBudgetReport) hasWitnessedRow() bool {
	for _, row := range r.Rows() {
		if row.Provenance == ProvenanceWitnessed {
			return true
		}
	}
	return false
}

type BudgetProvenanceRow struct {
	Name       string
	Provenance DeepSeekBudgetProvenance
}

func (r DeepSeekBudgetReport) Rows() []BudgetProvenanceRow {
	rows := []BudgetProvenanceRow{
		{Name: "spec.params", Provenance: r.Spec.Provenance},
		{Name: "spec.ratios", Provenance: r.Spec.RatioProvenance},
		{Name: "weight_storage", Provenance: r.WeightStorage.Provenance},
		{Name: "compute.active_param_proxy", Provenance: r.Compute.Provenance},
		{Name: "compute.paper_flop_ratio", Provenance: r.Compute.PaperRatioProvenance},
	}
	for _, c := range r.Contexts {
		rows = append(rows, BudgetProvenanceRow{
			Name:       fmt.Sprintf("context.%d", c.ContextTokens),
			Provenance: c.Provenance,
		})
	}
	return rows
}

// RenderJSON emits the report as indented JSON.
func (r DeepSeekBudgetReport) RenderJSON() ([]byte, error) {
	return json.MarshalIndent(r, "", "  ")
}

func (r DeepSeekBudgetReport) RenderMarkdown() string {
	var b strings.Builder
	fmt.Fprintf(&b, "# DeepSeek %s — long-context budget (MODELED)\n\n", r.Model)
	fmt.Fprintf(&b, "> %s\n\n", r.Note)
	fmt.Fprintf(&b, "## Spec (%s)\n\n", r.Spec.Provenance)
	fmt.Fprintf(&b, "- total params: %.0f\n", r.Spec.TotalParams)
	fmt.Fprintf(&b, "- active params: %.0f\n", r.Spec.ActiveParams)
	fmt.Fprintf(&b, "- max context: %d tokens\n", r.Spec.MaxContextTokens)
	fmt.Fprintf(&b, "- KV ratio vs V3.2: %.2f, FLOP ratio vs V3.2: %.2f (%s)\n",
		r.Spec.KVCacheRatioVsV32, r.Spec.FLOPRatioVsV32, r.Spec.RatioProvenance)
	fmt.Fprintf(&b, "- sources: %s\n\n", strings.Join(r.Spec.Sources, ", "))

	fmt.Fprintf(&b, "## Weight storage (%s)\n\n", r.WeightStorage.Provenance)
	fmt.Fprintf(&b, "- floor (all-FP4): %.3g bytes\n", r.WeightStorage.FloorBytes)
	fmt.Fprintf(&b, "- ceiling (all-FP8): %.3g bytes\n", r.WeightStorage.CeilingBytes)
	fmt.Fprintf(&b, "- note: %s\n\n", r.WeightStorage.Note)

	fmt.Fprintf(&b, "## Compute (%s)\n\n", r.Compute.Provenance)
	fmt.Fprintf(&b, "- active-param FLOPs/token (2N proxy): %.3g\n", r.Compute.ActiveParamFLOPsPerToken)
	fmt.Fprintf(&b, "- paper FLOP ratio vs V3.2: %.2f (%s)\n", r.Compute.PaperFLOPRatioVsV32, r.Compute.PaperRatioProvenance)
	fmt.Fprintf(&b, "- note: %s\n\n", r.Compute.Note)

	fmt.Fprintf(&b, "## Context KV budget\n\n")
	fmt.Fprintf(&b, "| context tokens | KV ratio vs V3.2 | absolute KV bytes | provenance |\n")
	fmt.Fprintf(&b, "|---:|---:|---:|:--|\n")
	for _, c := range r.Contexts {
		fmt.Fprintf(&b, "| %d | %.2f | %.3g | %s |\n", c.ContextTokens, c.KVRatioVsV32, c.AbsoluteKVBytes, c.Provenance)
	}
	fmt.Fprintf(&b, "\n## Native-support claim\n\n")
	verdict := "REFUSED"
	if r.NativeSupport.Granted {
		verdict = "GRANTED"
	}
	fmt.Fprintf(&b, "- %s claim: **%s** — %s\n", r.NativeSupport.Claim, verdict, r.NativeSupport.Reason)
	if len(r.NativeSupport.MissingWitnesses) > 0 {
		fmt.Fprintf(&b, "- missing witnesses:\n")
		for _, m := range r.NativeSupport.MissingWitnesses {
			fmt.Fprintf(&b, "  - %s\n", m)
		}
	}
	return b.String()
}
