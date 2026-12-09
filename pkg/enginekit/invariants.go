package enginekit

import (
	"context"
	"fmt"
	"math"
)

// EvalSnapshot captures measured engine quality, capacity, and latency metrics.
type EvalSnapshot struct {
	GreedyParity     float64        `json:"greedy_parity"`
	KLDivergenceNats *float64       `json:"kl_divergence_nats,omitempty"`
	TopKOverlap      *float64       `json:"topk_overlap,omitempty"`
	CosineMin        *float64       `json:"cosine_min,omitempty"`
	ContextWindow    int            `json:"context_window"`
	Concurrency      int            `json:"concurrency"`
	VRAMGB           float64        `json:"vram_gb"`
	TTFTMs           float64        `json:"ttft_ms"`
	TPOTMs           float64        `json:"tpot_ms"`
	DecodeTokPerSec  float64        `json:"decode_tok_per_sec"`
	Metadata         map[string]any `json:"metadata,omitempty"`
}

// EvalResult records the outcome of evaluating a single EvalGate.
type EvalResult struct {
	Gate       string            `json:"gate"`
	Passed     bool              `json:"passed"`
	Reason     string            `json:"reason,omitempty"`
	Measured   float64           `json:"measured"`
	Threshold  float64           `json:"threshold"`
	Assessment *MetricAssessment `json:"assessment,omitempty"`
}

// EvalGate evaluates an EvalSnapshot against an engine invariant.
type EvalGate interface {
	Name() string
	Evaluate(context.Context, EvalSnapshot) EvalResult
}

// Invariant is a serializable descriptor for an engine hill-climb invariant.
type Invariant struct {
	Name   string         `json:"name"`
	Kind   string         `json:"kind"`
	Params map[string]any `json:"params,omitempty"`
}

// ParityGate enforces a minimum greedy decoding parity against a reference.
type ParityGate struct {
	MinGreedyParity float64
}

func (g ParityGate) Name() string {
	return "parity"
}

func (g ParityGate) Evaluate(_ context.Context, snap EvalSnapshot) EvalResult {
	passed := !math.IsNaN(snap.GreedyParity) && snap.GreedyParity >= g.MinGreedyParity
	assessment := AssessGreedyParity(snap.GreedyParity)
	res := EvalResult{
		Gate:       g.Name(),
		Passed:     passed,
		Measured:   snap.GreedyParity,
		Threshold:  g.MinGreedyParity,
		Assessment: &assessment,
	}
	if !passed {
		res.Reason = fmt.Sprintf("greedy parity %.4f < min %.4f", snap.GreedyParity, g.MinGreedyParity)
	}
	return res
}

// KLDivergenceGate enforces a maximum KL(ref||cand) divergence in nats, failing closed when missing.
type KLDivergenceGate struct {
	MaxKLNats float64
}

func (g KLDivergenceGate) Name() string {
	return "kl_divergence"
}

func (g KLDivergenceGate) Evaluate(_ context.Context, snap EvalSnapshot) EvalResult {
	if snap.KLDivergenceNats == nil {
		assessment := MetricAssessment{
			Metric:    "kl_divergence",
			Formatted: "missing",
			Unit:      "nats",
			Band:      BandFail,
			Standard:  fmt.Sprintf("KL(ref||cand) <= %.2e nats", g.MaxKLNats),
			Summary:   "KL(ref||cand) measurement is missing (nil); gate fails closed.",
		}
		return EvalResult{
			Gate:       g.Name(),
			Passed:     false,
			Reason:     "kl_divergence_nats is missing (nil)",
			Threshold:  g.MaxKLNats,
			Assessment: &assessment,
		}
	}
	kl := *snap.KLDivergenceNats
	assessment := AssessKLDivergence(kl)
	validThresh := !math.IsNaN(g.MaxKLNats) && !math.IsInf(g.MaxKLNats, 0) && g.MaxKLNats >= 0
	validKL := !math.IsNaN(kl) && !math.IsInf(kl, 0) && kl >= 0
	passed := validThresh && validKL && kl <= g.MaxKLNats
	res := EvalResult{
		Gate:       g.Name(),
		Passed:     passed,
		Measured:   kl,
		Threshold:  g.MaxKLNats,
		Assessment: &assessment,
	}
	if !passed {
		if !validKL || !validThresh {
			res.Reason = assessment.Summary
		} else {
			res.Reason = fmt.Sprintf("KL(ref||cand) %.2e nats > max %.2e nats", kl, g.MaxKLNats)
		}
	}
	return res
}

// TopKOverlapGate enforces a minimum top-k token overlap ratio, failing closed when missing.
type TopKOverlapGate struct {
	MinTopKOverlap float64
	TopK           int
}

func (g TopKOverlapGate) Name() string {
	return "topk_overlap"
}

func (g TopKOverlapGate) Evaluate(_ context.Context, snap EvalSnapshot) EvalResult {
	k := effectiveTopK(g.TopK)
	if snap.TopKOverlap == nil {
		assessment := MetricAssessment{
			Metric:    "topk_overlap",
			Formatted: fmt.Sprintf("missing (top-%d)", k),
			Unit:      "ratio",
			Band:      BandFail,
			Standard:  fmt.Sprintf("top-%d overlap >= %.4f", k, g.MinTopKOverlap),
			Summary:   fmt.Sprintf("Top-%d overlap measurement is missing (nil); gate fails closed.", k),
		}
		return EvalResult{
			Gate:       g.Name(),
			Passed:     false,
			Reason:     "topk_overlap is missing (nil)",
			Threshold:  g.MinTopKOverlap,
			Assessment: &assessment,
		}
	}
	ov := *snap.TopKOverlap
	assessment := AssessTopKOverlap(ov, k)
	validThresh := !math.IsNaN(g.MinTopKOverlap) && !math.IsInf(g.MinTopKOverlap, 0) && g.MinTopKOverlap >= 0 && g.MinTopKOverlap <= 1
	validOv := !math.IsNaN(ov) && !math.IsInf(ov, 0) && ov >= 0 && ov <= 1
	passed := validThresh && validOv && ov >= g.MinTopKOverlap
	res := EvalResult{
		Gate:       g.Name(),
		Passed:     passed,
		Measured:   ov,
		Threshold:  g.MinTopKOverlap,
		Assessment: &assessment,
	}
	if !passed {
		if !validOv || !validThresh {
			res.Reason = assessment.Summary
		} else {
			res.Reason = fmt.Sprintf("top-%d overlap %.4f < min %.4f", k, ov, g.MinTopKOverlap)
		}
	}
	return res
}

// ConcurrencyContextGate enforces minimum context window and concurrency levels.
type ConcurrencyContextGate struct {
	MinContextWindow int
	MinConcurrency   int
}

func (g ConcurrencyContextGate) Name() string {
	return "concurrency_context"
}

func (g ConcurrencyContextGate) Evaluate(_ context.Context, snap EvalSnapshot) EvalResult {
	if snap.ContextWindow < g.MinContextWindow {
		return EvalResult{
			Gate:      g.Name(),
			Passed:    false,
			Reason:    fmt.Sprintf("context window %d < min %d", snap.ContextWindow, g.MinContextWindow),
			Measured:  float64(snap.ContextWindow),
			Threshold: float64(g.MinContextWindow),
		}
	}
	if snap.Concurrency < g.MinConcurrency {
		return EvalResult{
			Gate:      g.Name(),
			Passed:    false,
			Reason:    fmt.Sprintf("concurrency %d < min %d", snap.Concurrency, g.MinConcurrency),
			Measured:  float64(snap.Concurrency),
			Threshold: float64(g.MinConcurrency),
		}
	}
	measured := float64(snap.Concurrency)
	threshold := float64(g.MinConcurrency)
	if g.MinConcurrency == 0 && g.MinContextWindow > 0 {
		measured = float64(snap.ContextWindow)
		threshold = float64(g.MinContextWindow)
	}
	return EvalResult{
		Gate:      g.Name(),
		Passed:    true,
		Measured:  measured,
		Threshold: threshold,
	}
}

// MemoryEnvelopeGate enforces a maximum VRAM footprint in gigabytes.
type MemoryEnvelopeGate struct {
	MaxVRAMGB float64
}

func (g MemoryEnvelopeGate) Name() string {
	return "memory_envelope"
}

func (g MemoryEnvelopeGate) Evaluate(_ context.Context, snap EvalSnapshot) EvalResult {
	passed := g.MaxVRAMGB <= 0 || snap.VRAMGB <= g.MaxVRAMGB
	res := EvalResult{
		Gate:      g.Name(),
		Passed:    passed,
		Measured:  snap.VRAMGB,
		Threshold: g.MaxVRAMGB,
	}
	if !passed {
		res.Reason = fmt.Sprintf("vram %.2f GB > max %.2f GB", snap.VRAMGB, g.MaxVRAMGB)
	}
	return res
}

// LatencySLOGate enforces maximum TTFT and TPOT latency thresholds in milliseconds.
type LatencySLOGate struct {
	MaxTTFTMs float64
	MaxTPOTMs float64
}

func (g LatencySLOGate) Name() string {
	return "latency_slo"
}

func (g LatencySLOGate) Evaluate(_ context.Context, snap EvalSnapshot) EvalResult {
	if g.MaxTTFTMs > 0 && snap.TTFTMs > g.MaxTTFTMs {
		return EvalResult{
			Gate:      g.Name(),
			Passed:    false,
			Reason:    fmt.Sprintf("ttft %.2f ms > max %.2f ms", snap.TTFTMs, g.MaxTTFTMs),
			Measured:  snap.TTFTMs,
			Threshold: g.MaxTTFTMs,
		}
	}
	if g.MaxTPOTMs > 0 && snap.TPOTMs > g.MaxTPOTMs {
		return EvalResult{
			Gate:      g.Name(),
			Passed:    false,
			Reason:    fmt.Sprintf("tpot %.2f ms > max %.2f ms", snap.TPOTMs, g.MaxTPOTMs),
			Measured:  snap.TPOTMs,
			Threshold: g.MaxTPOTMs,
		}
	}
	measured := snap.TTFTMs
	threshold := g.MaxTTFTMs
	if g.MaxTTFTMs <= 0 && g.MaxTPOTMs > 0 {
		measured = snap.TPOTMs
		threshold = g.MaxTPOTMs
	}
	return EvalResult{
		Gate:      g.Name(),
		Passed:    true,
		Measured:  measured,
		Threshold: threshold,
	}
}

// CustomEvalGate wraps a caller-supplied evaluation function as an EvalGate.
type CustomEvalGate struct {
	GateName string
	Fn       func(context.Context, EvalSnapshot) EvalResult
}

func (g CustomEvalGate) Name() string {
	if g.GateName != "" {
		return g.GateName
	}
	return "custom"
}

func (g CustomEvalGate) Evaluate(ctx context.Context, snap EvalSnapshot) EvalResult {
	if g.Fn == nil {
		return EvalResult{
			Gate:   g.Name(),
			Passed: false,
			Reason: "custom eval gate function is nil",
		}
	}
	res := g.Fn(ctx, snap)
	if res.Gate == "" {
		res.Gate = g.Name()
	}
	return res
}

// EvaluateGates runs all non-nil EvalGates against snap and returns whether all passed.
func EvaluateGates(ctx context.Context, snap EvalSnapshot, gates []EvalGate) (bool, []EvalResult) {
	results := make([]EvalResult, 0, len(gates))
	allPassed := true
	for _, g := range gates {
		if g == nil {
			continue
		}
		res := g.Evaluate(ctx, snap)
		if !res.Passed {
			allPassed = false
		}
		results = append(results, res)
	}
	return allPassed, results
}
