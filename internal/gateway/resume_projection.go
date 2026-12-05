package gateway

import (
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/resume"
)

type ResumeProjectionResidual struct {
	Posture        resume.Posture  `json:"posture"`
	Recommended    resume.Strategy `json:"recommended"`
	Reason         string          `json:"reason"`
	ResidentTokens int             `json:"resident_tokens"`

	ProjectedColdWriteShare float64 `json:"projected_cold_write_share"`
	ProjectedPromptCostUSD  float64 `json:"projected_prompt_cost_usd"`

	ObservedInputTokens         int     `json:"observed_input_tokens"`
	ObservedCacheReadTokens     int     `json:"observed_cache_read_tokens"`
	ObservedCacheCreationTokens int     `json:"observed_cache_creation_tokens"`
	ObservedColdWriteShare      float64 `json:"observed_cold_write_share"`
	ObservedPromptCostUSD       float64 `json:"observed_prompt_cost_usd"`

	PromptCostDeltaUSD     float64 `json:"prompt_cost_delta_usd"`
	ColdWriteShareResidual float64 `json:"cold_write_share_residual"`
}

func computeResumeProjectionResidual(in resume.Input, observed CacheUsage) ResumeProjectionResidual {
	rep := resume.Plan(in)

	projectedPrompt := rep.Strategies[0].ColdReprefillUSD
	if rep.Posture == resume.PostureWarm {
		projectedPrompt = float64(rep.ResidentTokens) * perToken(in.Pricing.InputPerMTokUSD) * CacheReadMultiplier
	}

	pricing := CachePricing{InputPerMTokUSD: in.Pricing.InputPerMTokUSD, OutputPerMTokUSD: in.Pricing.OutputPerMTokUSD}
	observedPrompt := CacheUsage{
		InputTokens:         observed.InputTokens,
		CacheReadTokens:     observed.CacheReadTokens,
		CacheCreationTokens: observed.CacheCreationTokens,
		OutputTokens:        0,
		WriteTTL:            observed.WriteTTL,
	}
	observedCost := pricing.CostUSD(observedPrompt)

	observedTotal := observed.InputTokens + observed.CacheReadTokens + observed.CacheCreationTokens
	observedShare := 0.0
	if observedTotal > 0 {
		observedShare = float64(observed.CacheCreationTokens) / float64(observedTotal)
	}

	return ResumeProjectionResidual{
		Posture:                     rep.Posture,
		Recommended:                 rep.Recommended,
		Reason:                      rep.Reason,
		ResidentTokens:              rep.ResidentTokens,
		ProjectedColdWriteShare:     resume.ColdWriteShare,
		ProjectedPromptCostUSD:      projectedPrompt,
		ObservedInputTokens:         observed.InputTokens,
		ObservedCacheReadTokens:     observed.CacheReadTokens,
		ObservedCacheCreationTokens: observed.CacheCreationTokens,
		ObservedColdWriteShare:      observedShare,
		ObservedPromptCostUSD:       observedCost,
		PromptCostDeltaUSD:          observedCost - projectedPrompt,
		ColdWriteShareResidual:      observedShare - resume.ColdWriteShare,
	}
}

func (s *Server) observeResumeProjection(trace string, in resume.Input, observed CacheUsage) ResumeProjectionResidual {
	if s == nil {
		return ResumeProjectionResidual{}
	}
	r := computeResumeProjectionResidual(in, observed)
	s.resumeProj.record(r)
	s.logResumeProjection(trace, r)
	return r
}

func (s *Server) logResumeProjection(trace string, r ResumeProjectionResidual) {
	if s == nil || s.logf == nil {
		return
	}
	b, err := json.Marshal(map[string]any{
		"event":                      "gateway_resume_projection",
		"trace_id":                   trace,
		"posture":                    string(r.Posture),
		"recommended":                string(r.Recommended), // the plan recommendation (ask 1)
		"reason":                     r.Reason,
		"resident_tokens":            r.ResidentTokens,
		"projected_prompt_cost_usd":  r.ProjectedPromptCostUSD, // fak's calibrated model
		"observed_prompt_cost_usd":   r.ObservedPromptCostUSD,  // the provider's relayed bill
		"prompt_cost_delta_usd":      r.PromptCostDeltaUSD,     // observed − projected (ask 2/3)
		"projected_cold_write_share": r.ProjectedColdWriteShare,
		"observed_cold_write_share":  r.ObservedColdWriteShare,
		"cold_write_share_residual":  r.ColdWriteShareResidual,
	})
	if err != nil {
		return
	}
	s.logf("%s", b)
}

type resumeProjMetrics struct {
	mu             sync.Mutex
	postures       map[string]uint64 // resume.Posture -> boundaries projected that way
	strategies     map[string]uint64 // resume.Strategy -> boundaries recommended that way
	boundaries     uint64            // total resume boundaries observed (host hook fires)
	lastCostDelta  float64           // most recent boundary's OBSERVED−PROJECTED prompt-cache cost (USD)
	lastShareResid float64           // most recent boundary's OBSERVED−calibrated cold-write-share residual
}

func (m *resumeProjMetrics) record(r ResumeProjectionResidual) {
	if m == nil {
		return
	}
	m.mu.Lock()
	if m.postures == nil {
		m.postures = map[string]uint64{}
	}
	if m.strategies == nil {
		m.strategies = map[string]uint64{}
	}
	m.postures[string(r.Posture)]++
	m.strategies[string(r.Recommended)]++
	m.boundaries++
	m.lastCostDelta = r.PromptCostDeltaUSD
	m.lastShareResid = r.ColdWriteShareResidual
	m.mu.Unlock()
}

// resumeProjSnapshot is a lock-free copy of the resume residual accumulators for rendering.
type resumeProjSnapshot struct {
	postures       map[string]uint64
	strategies     map[string]uint64
	boundaries     uint64
	lastCostDelta  float64
	lastShareResid float64
}

func (m *resumeProjMetrics) snapshot() resumeProjSnapshot {
	out := resumeProjSnapshot{postures: map[string]uint64{}, strategies: map[string]uint64{}}
	if m == nil {
		return out
	}
	m.mu.Lock()
	for k, v := range m.postures {
		out.postures[k] = v
	}
	for k, v := range m.strategies {
		out.strategies[k] = v
	}
	out.boundaries = m.boundaries
	out.lastCostDelta = m.lastCostDelta
	out.lastShareResid = m.lastShareResid
	m.mu.Unlock()
	return out
}

func (m *resumeProjMetrics) writeMetrics(b *strings.Builder) {
	snap := m.snapshot()

	writeCounter(b, "fak_gateway_resume_projection_boundaries_total",
		"WITNESSED (fak hook, observe-only): live resume boundaries the host fired the resume residual hook on. Default-off: 0 until the opt-in hook is enabled. Nothing acts on a resume here.", int64(snap.boundaries))

	writeHelpType(b, "fak_gateway_resume_projection_posture_total",
		"WITNESSED (fak resume.Plan, observe-only): live resume boundaries by PROJECTED cache posture (cold|warm|unknown) — the cold/warm call resume.Plan made from idle-vs-TTL. Emitted at 0 so the panel exists pre-first-boundary.", "counter")
	for _, p := range []string{string(resume.PostureCold), string(resume.PostureWarm), string(resume.PostureUnknown)} {
		fmt.Fprintf(b, "fak_gateway_resume_projection_posture_total{posture=%q} %d\n", p, snap.postures[p])
	}

	writeHelpType(b, "fak_gateway_resume_projection_recommendation_total",
		"WITNESSED (fak resume.Plan, observe-only): live resume boundaries by RECOMMENDED re-entry strategy (resume_full|cut|reset). SHADOW: the recommendation is surfaced, never auto-applied — the host owns whether to act. Emitted at 0 so the panel exists pre-first-boundary.", "counter")
	for _, st := range []string{string(resume.StrategyResumeFull), string(resume.StrategyCut), string(resume.StrategyReset)} {
		fmt.Fprintf(b, "fak_gateway_resume_projection_recommendation_total{strategy=%q} %d\n", st, snap.strategies[st])
	}

	writeHelpType(b, "fak_gateway_resume_projection_cost_delta_usd",
		"The most recent resume boundary's prompt-cache cost RESIDUAL: the provider's first-post-resume bill (OBSERVED, provider-relayed cache_read/cache_creation priced at this model's base input) MINUS fak's PROJECTED cold re-prefill cost (resume.Plan, fak-authored). ~0 means the calibrated projection tracked the live bill; positive means the live resume cost MORE than projected. Output excluded so this is purely the prompt-cache effect.", "gauge")
	fmt.Fprintf(b, "fak_gateway_resume_projection_cost_delta_usd %s\n", promFloat(snap.lastCostDelta))

	writeHelpType(b, "fak_gateway_resume_projection_cold_write_share_residual",
		"The most recent resume boundary's cold-write-share RESIDUAL: the OBSERVED live cold-write share (cache_creation / prompt, provider-relayed) MINUS fak's calibrated ColdWriteShare (#955). ~0 confirms the calibrated constant holds on live traffic; a persistent drift is the signal to refit it.", "gauge")
	fmt.Fprintf(b, "fak_gateway_resume_projection_cold_write_share_residual %s\n", promFloat(snap.lastShareResid))
}
