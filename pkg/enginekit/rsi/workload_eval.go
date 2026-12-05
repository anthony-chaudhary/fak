package rsi

import (
	"context"
	"fmt"
	"net/http"
	"sort"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

type WorkloadProbe struct {
	SessionID string
	TenantID  string
	Workload  string
	Prompt    string
	MaxTokens int
}

type TrafficWorkloadEvaluator struct {
	Probes    []WorkloadProbe
	ScoreFunc func(obj Objective, obs enginekit.TrafficObservation, interactiveTTFT []float64) float64
}

func DefaultMixedTrafficProbes() []WorkloadProbe {
	return []WorkloadProbe{
		{SessionID: "bg-1", TenantID: "batch-tenant", Workload: "background", Prompt: "summarize long batch archive document 1", MaxTokens: 64},
		{SessionID: "int-1", TenantID: "user-tenant", Workload: "interactive", Prompt: "fix nil pointer", MaxTokens: 16},
		{SessionID: "bg-2", TenantID: "batch-tenant", Workload: "background", Prompt: "summarize long batch archive document 2", MaxTokens: 64},
		{SessionID: "int-2", TenantID: "user-tenant", Workload: "interactive", Prompt: "explain error", MaxTokens: 16},
		{SessionID: "int-3", TenantID: "user-tenant", Workload: "interactive", Prompt: "write unit test", MaxTokens: 16},
	}
}

func (e *TrafficWorkloadEvaluator) Evaluate(ctx context.Context, client *Client, obj Objective) (EvalResult, error) {
	probes := e.Probes
	if len(probes) == 0 {
		probes = DefaultMixedTrafficProbes()
	}

	beforeSnap, err := client.GetTelemetry(ctx)
	if err != nil {
		return EvalResult{}, err
	}
	startSeq := 0
	if n := len(beforeSnap.Telemetry.Recent); n > 0 {
		startSeq = beforeSnap.Telemetry.Recent[n-1].Seq
	}

	var deniedOrError int
	for i, p := range probes {
		sess := p.SessionID
		if sess == "" {
			sess = fmt.Sprintf("probe-%d", i)
		}
		status, err := client.ChatCompletion(ctx, p.Prompt, p.MaxTokens, p.Workload, p.TenantID, sess)
		if err != nil || status >= http.StatusInternalServerError || status == http.StatusForbidden {
			deniedOrError++
		}
	}

	afterSnap, err := client.GetTelemetry(ctx)
	if err != nil {
		return EvalResult{}, err
	}
	obs := afterSnap.Telemetry

	var interactiveTTFT []float64
	var roundSamples []enginekit.TurnSample
	for _, s := range obs.Recent {
		if s.Seq > startSeq {
			roundSamples = append(roundSamples, s)
			if s.Workload == "interactive" && s.Allowed && s.Admitted {
				interactiveTTFT = append(interactiveTTFT, s.TTFTMs)
			}
		}
	}

	admittedCount := 0
	var maxKV float64
	for _, s := range roundSamples {
		if s.Allowed && s.Admitted {
			admittedCount++
			if s.KVPressure > maxKV {
				maxKV = s.KVPressure
			}
		}
	}
	admitRate := 1.0
	if len(roundSamples) > 0 {
		admitRate = float64(admittedCount) / float64(len(roundSamples))
	}
	errorRate := float64(deniedOrError) / float64(len(probes))

	p95Interactive := p95(interactiveTTFT)
	if p95Interactive == 0 {
		p95Interactive = obs.P95TTFTMs
	}

	var score float64
	if e.ScoreFunc != nil {
		score = e.ScoreFunc(obj, obs, interactiveTTFT)
	} else {
		switch obj.TargetMetric {
		case "avg_tau_ms_per_tok":
			score = obs.AvgTauMsPerTok
		case "p95_ttft_ms":
			score = obs.P95TTFTMs
		default:
			score = p95Interactive
		}
	}

	var failures []string
	if obj.Invariants.MaxP95TTFTMs > 0 && p95Interactive > obj.Invariants.MaxP95TTFTMs {
		failures = append(failures, fmt.Sprintf("interactive_p95_ttft=%.2f > max=%.2f", p95Interactive, obj.Invariants.MaxP95TTFTMs))
	}
	if obj.Invariants.MinAdmitRate > 0 && admitRate < obj.Invariants.MinAdmitRate {
		failures = append(failures, fmt.Sprintf("admit_rate=%.2f < min=%.2f", admitRate, obj.Invariants.MinAdmitRate))
	}
	if obj.Invariants.MaxKVPressure > 0 && maxKV > obj.Invariants.MaxKVPressure {
		failures = append(failures, fmt.Sprintf("kv_pressure=%.2f > max=%.2f", maxKV, obj.Invariants.MaxKVPressure))
	}
	if obj.Invariants.MaxErrorRate > 0 && errorRate > obj.Invariants.MaxErrorRate {
		failures = append(failures, fmt.Sprintf("error_rate=%.2f > max=%.2f", errorRate, obj.Invariants.MaxErrorRate))
	}

	return EvalResult{
		Score: score,
		Metrics: map[string]float64{
			"interactive_p95_ttft_ms": p95Interactive,
			"overall_p95_ttft_ms":     obs.P95TTFTMs,
			"avg_tau_ms_per_tok":      obs.AvgTauMsPerTok,
			"admit_rate":              admitRate,
			"max_kv_pressure":         maxKV,
		},
		Observation:  obs,
		GateFailures: failures,
	}, nil
}

func p95(vals []float64) float64 {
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
