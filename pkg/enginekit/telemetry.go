package enginekit

import (
	"maps"
	"sort"
	"strings"
)

const maxTelemetrySamples = 256

type TurnSample struct {
	Seq          int     `json:"seq"`
	SessionID    string  `json:"session_id"`
	TenantID     string  `json:"tenant_id,omitempty"`
	Workload     string  `json:"workload"`
	PromptChars  int     `json:"prompt_chars"`
	Tokens       int     `json:"tokens"`
	TauMsPerTok  float64 `json:"tau_ms_per_tok"`
	TTFTMs       float64 `json:"ttft_ms"`
	KVPressure   float64 `json:"kv_pressure"`
	Allowed      bool    `json:"allowed"`
	Admitted     bool    `json:"admitted"`
	PolicyDigest string  `json:"policy_digest,omitempty"`
}

type TrafficObservation struct {
	TotalTurns        int            `json:"total_turns"`
	AdmittedTurns     int            `json:"admitted_turns"`
	DeniedTurns       int            `json:"denied_turns"`
	RejectedTurns     int            `json:"rejected_turns"`
	TotalTokens       int            `json:"total_tokens"`
	AvgTauMsPerTok    float64        `json:"avg_tau_ms_per_tok"`
	P95TauMsPerTok    float64        `json:"p95_tau_ms_per_tok"`
	AvgTTFTMs         float64        `json:"avg_ttft_ms"`
	P95TTFTMs         float64        `json:"p95_ttft_ms"`
	AvgKVPressure     float64        `json:"avg_kv_pressure"`
	PromptClassCounts map[string]int `json:"prompt_class_counts"`
	TenantCounts      map[string]int `json:"tenant_counts"`
	Recent            []TurnSample   `json:"recent,omitempty"`
}

func (r *Runner) Observe() TrafficObservation {
	r.mu.Lock()
	defer r.mu.Unlock()

	obs := TrafficObservation{
		TotalTurns:        r.totalTurns,
		AdmittedTurns:     r.admittedTurns,
		DeniedTurns:       r.deniedTurns,
		RejectedTurns:     r.rejectedTurns,
		TotalTokens:       r.totalTokens,
		PromptClassCounts: map[string]int{},
		TenantCounts:      map[string]int{},
	}
	if len(r.samples) == 0 {
		return obs
	}

	obs.Recent = make([]TurnSample, len(r.samples))
	copy(obs.Recent, r.samples)

	taus := make([]float64, 0, len(r.samples))
	ttfts := make([]float64, 0, len(r.samples))
	var sumTau, sumTTFT, sumKV float64
	var admittedSamples int

	for _, s := range r.samples {
		if s.Workload != "" {
			obs.PromptClassCounts[s.Workload]++
		}
		if s.TenantID != "" {
			obs.TenantCounts[s.TenantID]++
		}
		if s.Allowed && s.Admitted {
			admittedSamples++
			taus = append(taus, s.TauMsPerTok)
			ttfts = append(ttfts, s.TTFTMs)
			sumTau += s.TauMsPerTok
			sumTTFT += s.TTFTMs
			sumKV += s.KVPressure
		}
	}

	if admittedSamples > 0 {
		obs.AvgTauMsPerTok = sumTau / float64(admittedSamples)
		obs.AvgTTFTMs = sumTTFT / float64(admittedSamples)
		obs.AvgKVPressure = sumKV / float64(admittedSamples)
		obs.P95TauMsPerTok = percentile95(taus)
		obs.P95TTFTMs = percentile95(ttfts)
	}
	return obs
}

func (r *Runner) recordTurnSample(req TurnRequest, dec DecodeResult, allowed, admitted bool, policyDigest string) {
	r.mu.Lock()
	defer r.mu.Unlock()

	r.totalTurns++
	if !allowed {
		r.deniedTurns++
	} else if !admitted {
		r.rejectedTurns++
	} else {
		r.admittedTurns++
		r.totalTokens += dec.Tokens
		r.lastKVPressure = dec.KVPressure
	}

	r.sampleSeq++
	sample := TurnSample{
		Seq:          r.sampleSeq,
		SessionID:    req.SessionID,
		TenantID:     req.TenantID,
		Workload:     classifyWorkload(req),
		PromptChars:  len(req.Prompt),
		Tokens:       dec.Tokens,
		TauMsPerTok:  dec.TauMsPerTok,
		TTFTMs:       dec.TTFTMs,
		KVPressure:   dec.KVPressure,
		Allowed:      allowed,
		Admitted:     admitted,
		PolicyDigest: policyDigest,
	}
	if len(r.samples) >= maxTelemetrySamples {
		copy(r.samples, r.samples[1:])
		r.samples[len(r.samples)-1] = sample
	} else {
		r.samples = append(r.samples, sample)
	}
}

func classifyWorkload(req TurnRequest) string {
	if req.Metadata != nil {
		if w := strings.TrimSpace(req.Metadata["workload"]); w != "" {
			return w
		}
	}
	n := len(req.Prompt)
	switch {
	case n < 128:
		return "short"
	case n < 1024:
		return "medium"
	default:
		return "long"
	}
}

func percentile95(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	sorted := make([]float64, len(vals))
	copy(sorted, vals)
	sort.Float64s(sorted)
	idx := (95*(len(sorted)-1) + 99) / 100
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func cloneStringMap(m map[string]string) map[string]string {
	if len(m) == 0 {
		return nil
	}
	return maps.Clone(m)
}
