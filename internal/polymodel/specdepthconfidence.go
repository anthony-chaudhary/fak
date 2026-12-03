package polymodel

import (
	"math"
	"slices"
)

// SpecDepthConfidenceGate chooses a bounded speculative prefix from calibrated,
// per-position acceptance predictions. It is deliberately a controller seam:
// callers still perform draft/verify/accept with the existing deterministic
// decoder, and a disabled or untrusted gate returns the caller's scalar depth.
type SpecDepthConfidenceGate struct {
	// Enabled is explicit so the zero value cannot change decode behavior.
	Enabled bool
	// MinCumulativeAcceptance is the minimum conservative probability that every
	// token in the selected prefix is accepted. It must be in (0, 1].
	MinCumulativeAcceptance float64
}

// SpecDepthConfidenceDecision records whether confidence, rather than the
// existing scalar/economic governor, selected DraftDepth.
type SpecDepthConfidenceDecision struct {
	DraftDepth     int
	UsedConfidence bool
	Reason         string
}

// DraftDepth returns the longest prefix within maxVerifyBudget whose cumulative
// conservative acceptance probability remains at least the configured threshold.
//
// calibrationErrorBound serves two purposes: every empirical AcceptanceProfile
// rate must be within that absolute distance of its corresponding prediction,
// and the same bound is subtracted from each prediction before multiplying the
// prefix probability. Missing, sparse, malformed, or miscalibrated observations
// fall back rather than silently shortening a draft. fallbackDepth is expected
// to be the result of the existing scalar/economic governor.
func (g SpecDepthConfidenceGate) DraftDepth(
	predicted []float64,
	observed []AcceptancePosition,
	calibrationErrorBound float64,
	maxVerifyBudget int,
	fallbackDepth int,
) SpecDepthConfidenceDecision {
	fallback := func(reason string) SpecDepthConfidenceDecision {
		return SpecDepthConfidenceDecision{DraftDepth: fallbackDepth, Reason: reason}
	}

	if !g.Enabled {
		return fallback("disabled")
	}
	if fallbackDepth < 0 || maxVerifyBudget <= 0 {
		return fallback("invalid budget or fallback depth")
	}
	if !finiteProbability(g.MinCumulativeAcceptance) || g.MinCumulativeAcceptance == 0 {
		return fallback("invalid cumulative acceptance threshold")
	}
	if math.IsNaN(calibrationErrorBound) || math.IsInf(calibrationErrorBound, 0) || calibrationErrorBound < 0 || calibrationErrorBound > 1 {
		return fallback("invalid calibration error bound")
	}

	if fallbackDepth == 0 {
		return fallback("scalar governor disabled drafting")
	}
	limit := min(len(predicted), maxVerifyBudget, fallbackDepth)
	if limit == 0 || len(observed) < limit {
		return fallback("insufficient confidence or calibration observations")
	}

	// Validate the complete budgeted vector before selecting a prefix. A bad
	// suffix must not be hidden merely because an earlier position crossed the
	// threshold: malformed model output makes the whole confidence receipt
	// untrusted, so the scalar governor remains authoritative.
	for position := 0; position < limit; position++ {
		prediction := predicted[position]
		if !finiteProbability(prediction) || prediction == 0 {
			return fallback("invalid predicted acceptance")
		}

		sample := observed[position]
		if sample.Position != position || sample.Proposed <= 0 || sample.Accepted < 0 || sample.Accepted > sample.Proposed || sample.Rate == nil {
			return fallback("invalid acceptance profile")
		}
		rate := *sample.Rate
		empiricalRate := float64(sample.Accepted) / float64(sample.Proposed)
		if !finiteProbability(rate) || math.Abs(rate-empiricalRate) > 1e-12 {
			return fallback("acceptance rate does not match counters")
		}
		if math.Abs(prediction-empiricalRate) > calibrationErrorBound {
			return fallback("confidence is not calibrated")
		}
	}

	cumulative := 1.0
	depth := 0
	for position := 0; position < limit; position++ {
		conservative := predicted[position] - calibrationErrorBound
		if conservative <= 0 {
			break
		}
		cumulative *= conservative
		if cumulative < g.MinCumulativeAcceptance {
			break
		}
		depth = position + 1
	}

	return SpecDepthConfidenceDecision{DraftDepth: depth, UsedConfidence: true, Reason: "calibrated confidence prefix"}
}

func finiteProbability(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0) && value >= 0 && value <= 1
}

const (
	defaultSamplerWindowSize = 9
	defaultSamplerMinSamples = 5
	defaultForwardWindowSize = 5000
	defaultForwardMinSamples = 10
)

// SamplerRuntimeEstimator maintains a bounded sliding-window median of sampler
// durations (in milliseconds) to guard against single-step outliers while
// remaining inert during cold start.
type SamplerRuntimeEstimator struct {
	windowSize int
	minSamples int
	samples    []float64
	next       int
	count      int
	medianMS   float64
}

// NewSamplerRuntimeEstimator constructs a sampler estimator with bounded window
// and cold-start minimum sample count. Non-positive arguments use defaults (9, 5).
func NewSamplerRuntimeEstimator(windowSize, minSamples int) *SamplerRuntimeEstimator {
	if windowSize <= 0 {
		windowSize = defaultSamplerWindowSize
	}
	if minSamples <= 0 {
		minSamples = defaultSamplerMinSamples
	}
	if minSamples > windowSize {
		minSamples = windowSize
	}
	return &SamplerRuntimeEstimator{
		windowSize: windowSize,
		minSamples: minSamples,
		samples:    make([]float64, windowSize),
	}
}

func (e *SamplerRuntimeEstimator) ensureInit() {
	if e.windowSize <= 0 {
		e.windowSize = defaultSamplerWindowSize
	}
	if e.minSamples <= 0 {
		e.minSamples = defaultSamplerMinSamples
	}
	if e.minSamples > e.windowSize {
		e.minSamples = e.windowSize
	}
	if len(e.samples) != e.windowSize {
		e.samples = make([]float64, e.windowSize)
	}
}

// Observe records a finite, non-negative sampler duration in milliseconds.
func (e *SamplerRuntimeEstimator) Observe(valueMS float64) {
	if e == nil || math.IsNaN(valueMS) || math.IsInf(valueMS, 0) || valueMS < 0 {
		return
	}
	e.ensureInit()
	e.samples[e.next] = valueMS
	e.next = (e.next + 1) % e.windowSize
	if e.count < e.windowSize {
		e.count++
	}
	e.medianMS = medianOfSlice(e.samples[:e.count])
}

// Median returns the sliding-window median once the cold-start sample floor is met.
func (e *SamplerRuntimeEstimator) Median() (float64, bool) {
	if e == nil {
		return 0, false
	}
	e.ensureInit()
	if e.count < e.minSamples {
		return 0, false
	}
	return e.medianMS, true
}

type forwardSample struct {
	graphSize int
	residual  float64
}

// ForwardRuntimeEstimator maintains a bounded sliding window of normalized
// forward residuals ((forwardMS - baselineMS) / graphSize), computing a
// per-graph median-of-medians slope with cold-start and nonpositive guards.
type ForwardRuntimeEstimator struct {
	windowSize     int
	minSamples     int
	window         []forwardSample
	samplesByGraph map[int][]float64
}

// NewForwardRuntimeEstimator constructs a forward residual estimator with
// bounded window and per-graph cold-start floor. Non-positive arguments use
// defaults (5000, 10).
func NewForwardRuntimeEstimator(windowSize, minSamples int) *ForwardRuntimeEstimator {
	if windowSize <= 0 {
		windowSize = defaultForwardWindowSize
	}
	if minSamples <= 0 {
		minSamples = defaultForwardMinSamples
	}
	if minSamples > windowSize {
		minSamples = windowSize
	}
	return &ForwardRuntimeEstimator{
		windowSize:     windowSize,
		minSamples:     minSamples,
		samplesByGraph: make(map[int][]float64),
	}
}

func (e *ForwardRuntimeEstimator) ensureInit() {
	if e.windowSize <= 0 {
		e.windowSize = defaultForwardWindowSize
	}
	if e.minSamples <= 0 {
		e.minSamples = defaultForwardMinSamples
	}
	if e.minSamples > e.windowSize {
		e.minSamples = e.windowSize
	}
	if e.samplesByGraph == nil {
		e.samplesByGraph = make(map[int][]float64)
	}
}

// Observe records a normalized forward residual for a positive graph size.
func (e *ForwardRuntimeEstimator) Observe(graphSize int, normalizedResidual float64) {
	if e == nil || graphSize <= 0 || math.IsNaN(normalizedResidual) || math.IsInf(normalizedResidual, 0) {
		return
	}
	e.ensureInit()
	if len(e.window) == e.windowSize {
		oldest := e.window[0]
		copy(e.window, e.window[1:])
		e.window[len(e.window)-1] = forwardSample{graphSize: graphSize, residual: normalizedResidual}
		e.removeGraphSample(oldest.graphSize, oldest.residual)
	} else {
		e.window = append(e.window, forwardSample{graphSize: graphSize, residual: normalizedResidual})
	}
	e.insertGraphSample(graphSize, normalizedResidual)
}

// Slope returns the non-negative median-of-medians forward slope across graphs
// that have met the cold-start sample floor, or 0 during cold start.
func (e *ForwardRuntimeEstimator) Slope() float64 {
	if e == nil {
		return 0
	}
	e.ensureInit()
	var medians []float64
	for _, sorted := range e.samplesByGraph {
		if len(sorted) >= e.minSamples {
			medians = append(medians, medianOfSorted(sorted))
		}
	}
	if len(medians) == 0 {
		return 0
	}
	slope := medianOfSlice(medians)
	if slope < 0 || math.IsNaN(slope) || math.IsInf(slope, 0) {
		return 0
	}
	return slope
}

func (e *ForwardRuntimeEstimator) insertGraphSample(graphSize int, value float64) {
	sorted := e.samplesByGraph[graphSize]
	idx, _ := slices.BinarySearch(sorted, value)
	sorted = slices.Insert(sorted, idx, value)
	e.samplesByGraph[graphSize] = sorted
}

func (e *ForwardRuntimeEstimator) removeGraphSample(graphSize int, value float64) {
	sorted := e.samplesByGraph[graphSize]
	idx, found := slices.BinarySearch(sorted, value)
	if !found {
		return
	}
	sorted = slices.Delete(sorted, idx, idx+1)
	if len(sorted) == 0 {
		delete(e.samplesByGraph, graphSize)
		return
	}
	e.samplesByGraph[graphSize] = sorted
}

// DecodePerfPoint pairs a CUDA/execution graph batch size with its baseline
// forward latency in milliseconds.
type DecodePerfPoint struct {
	GraphSize  int
	BaselineMS float64
}

// SpecDepthRuntimeCurve adjusts a baseline decode performance curve with
// observed median sampler latency and per-graph median-of-medians forward
// residuals.
type SpecDepthRuntimeCurve struct {
	curve           []DecodePerfPoint
	forward         *ForwardRuntimeEstimator
	samplerBySeqs   map[int]*SamplerRuntimeEstimator
	samplerFallback *SamplerRuntimeEstimator
}

// NewSpecDepthRuntimeCurve builds a runtime-corrected curve from strictly
// positive baseline points. Invalid or nonpositive points are dropped.
func NewSpecDepthRuntimeCurve(points []DecodePerfPoint) *SpecDepthRuntimeCurve {
	clean := make([]DecodePerfPoint, 0, len(points))
	for _, p := range points {
		if p.GraphSize <= 0 || math.IsNaN(p.BaselineMS) || math.IsInf(p.BaselineMS, 0) || p.BaselineMS <= 0 {
			continue
		}
		clean = append(clean, p)
	}
	slices.SortFunc(clean, func(a, b DecodePerfPoint) int {
		return a.GraphSize - b.GraphSize
	})
	// Deduplicate identical graph sizes, keeping the latest positive entry.
	dedup := clean[:0]
	for _, p := range clean {
		if n := len(dedup); n > 0 && dedup[n-1].GraphSize == p.GraphSize {
			dedup[n-1] = p
		} else {
			dedup = append(dedup, p)
		}
	}
	return &SpecDepthRuntimeCurve{
		curve:           dedup,
		forward:         NewForwardRuntimeEstimator(0, 0),
		samplerBySeqs:   make(map[int]*SamplerRuntimeEstimator),
		samplerFallback: NewSamplerRuntimeEstimator(0, 0),
	}
}

// ObserveRuntime updates the forward residual and sampler estimators from an
// observed decode step. Nonpositive sizes or non-finite timings are ignored.
func (c *SpecDepthRuntimeCurve) ObserveRuntime(numSeqs, graphSize int, forwardMS, samplerMS float64) {
	if c == nil || len(c.curve) == 0 || numSeqs <= 0 || graphSize <= 0 {
		return
	}
	if math.IsNaN(forwardMS) || math.IsInf(forwardMS, 0) || forwardMS <= 0 {
		return
	}
	pt, ok := c.lookupGraph(graphSize)
	if !ok {
		pt = c.curve[len(c.curve)-1]
	}
	c.forward.Observe(graphSize, (forwardMS-pt.BaselineMS)/float64(graphSize))

	if !math.IsNaN(samplerMS) && !math.IsInf(samplerMS, 0) && samplerMS >= 0 {
		est, exists := c.samplerBySeqs[numSeqs]
		if !exists {
			est = NewSamplerRuntimeEstimator(0, 0)
			c.samplerBySeqs[numSeqs] = est
		}
		est.Observe(samplerMS)
		c.samplerFallback.Observe(samplerMS)
	}
}

// EstimateStepTimeMS returns the estimated step latency in milliseconds for a
// batch of batchTokens across numSeqs sequences, or false if the curve has no
// covering graph or produces a nonpositive estimate.
func (c *SpecDepthRuntimeCurve) EstimateStepTimeMS(numSeqs, batchTokens int) (float64, bool) {
	if c == nil || len(c.curve) == 0 || numSeqs <= 0 || batchTokens <= 0 {
		return 0, false
	}
	pt, ok := c.lookupGraph(batchTokens)
	if !ok {
		return 0, false
	}
	samplerMS := 0.0
	if est, exists := c.samplerBySeqs[numSeqs]; exists {
		if m, ready := est.Median(); ready {
			samplerMS = m
		}
	}
	if samplerMS == 0 {
		if m, ready := c.samplerFallback.Median(); ready {
			samplerMS = m
		}
	}
	slopeMS := c.forward.Slope()
	timeMS := pt.BaselineMS + slopeMS*float64(pt.GraphSize) + samplerMS
	if timeMS <= 0 || math.IsNaN(timeMS) || math.IsInf(timeMS, 0) {
		return 0, false
	}
	return timeMS, true
}

// SelectDraftDepth picks the draft depth in [0, maxDepth] that maximizes
// expected tokens per millisecond using the runtime-corrected step curve and
// per-position acceptance probabilities. Falls back to maxDepth when the curve
// is empty or cannot cover numSeqs.
func (c *SpecDepthRuntimeCurve) SelectDraftDepth(numSeqs, maxDepth int, predicted []float64) int {
	if maxDepth <= 0 {
		return 0
	}
	if c == nil || len(c.curve) == 0 || numSeqs <= 0 {
		return maxDepth
	}
	limit := min(maxDepth, len(predicted))
	bestDepth := 0
	bestThroughput := 0.0
	expectedPerSeq := 1.0
	for depth := 0; depth <= limit; depth++ {
		if depth > 0 {
			p := predicted[depth-1]
			if !finiteProbability(p) {
				break
			}
			expectedPerSeq += p
		}
		batchTokens := numSeqs * (1 + depth)
		timeMS, ok := c.EstimateStepTimeMS(numSeqs, batchTokens)
		if !ok {
			continue
		}
		throughput := (float64(numSeqs) * expectedPerSeq) / timeMS
		if throughput > bestThroughput {
			bestThroughput = throughput
			bestDepth = depth
		}
	}
	if bestThroughput == 0 {
		return maxDepth
	}
	return bestDepth
}

func (c *SpecDepthRuntimeCurve) lookupGraph(tokens int) (DecodePerfPoint, bool) {
	idx, _ := slices.BinarySearchFunc(c.curve, tokens, func(p DecodePerfPoint, target int) int {
		return p.GraphSize - target
	})
	if idx >= len(c.curve) {
		return DecodePerfPoint{}, false
	}
	return c.curve[idx], true
}

func medianOfSlice(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := make([]float64, len(vals))
	copy(cp, vals)
	slices.Sort(cp)
	return medianOfSorted(cp)
}

func medianOfSorted(sorted []float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	mid := n / 2
	if n%2 == 0 {
		return (sorted[mid-1] + sorted[mid]) * 0.5
	}
	return sorted[mid]
}
