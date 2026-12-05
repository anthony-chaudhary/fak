package model

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

var (
	ErrV41DSparkVarlenNoProfile           = errors.New("model: dspark varlen policy has no decode performance profile")
	ErrV41DSparkVarlenInvalidRequest      = errors.New("model: dspark varlen request violates the counter or rate-length invariant")
	ErrV41DSparkVarlenBatchExceedsProfile = errors.New("model: dspark varlen batch exceeds every profiled graph size")
)

type V41DSparkPerfPoint struct {
	GraphSize  int
	BaselineMS float64
}

type V41DSparkVarlenRequest struct {
	// DraftCount is the number of draft tokens the request produced this step.
	DraftCount   int
	HasDraftInfo bool
	ScheduleCnt  int
	ProcessCnt   int
	AcceptRates  []float64
	// PrevAcceptRates holds the round immediately older than AcceptRates.
	PrevAcceptRates []float64
}

const (
	v41DSparkSamplerWindowSize = 9
	v41DSparkSamplerMinSamples = 5
	v41DSparkSlopeWindowSize   = 5000
	v41DSparkSlopeMinPerGraph  = 10
)

type V41DSparkSamplerTimeEstimator struct {
	samples [v41DSparkSamplerWindowSize]float64
	next    int
	size    int
}

// Update folds one observed sampler time into the window.
func (e *V41DSparkSamplerTimeEstimator) Update(valueMS float64) {
	e.samples[e.next] = valueMS
	e.next = (e.next + 1) % len(e.samples)
	if e.size < len(e.samples) {
		e.size++
	}
}

// Get reports the window median and whether it rests on enough samples.
func (e *V41DSparkSamplerTimeEstimator) Get() (float64, bool) {
	if e.size < v41DSparkSamplerMinSamples {
		return 0, false
	}
	return v41DSparkMedian(e.samples[:e.size]), true
}

type V41DSparkForwardSlopeEstimator struct {
	window []v41DSparkSlopeSample
}

type v41DSparkSlopeSample struct {
	graphSize int
	residual  float64 // (forward_ms - baseline_ms) / graph_size
}

// Update records one observed forward-step residual for its graph size.
func (e *V41DSparkForwardSlopeEstimator) Update(graphSize int, residualMS float64) {
	e.window = append(e.window, v41DSparkSlopeSample{graphSize: graphSize, residual: residualMS})
	if overflow := len(e.window) - v41DSparkSlopeWindowSize; overflow > 0 {
		e.window = e.window[overflow:]
	}
}

func (e *V41DSparkForwardSlopeEstimator) Get() float64 {
	if len(e.window) == 0 {
		return 0
	}
	byGraph := make(map[int][]float64, len(e.window))
	for _, s := range e.window {
		byGraph[s.graphSize] = append(byGraph[s.graphSize], s.residual)
	}
	medians := make([]float64, 0, len(byGraph))
	for _, values := range byGraph {
		if len(values) >= v41DSparkSlopeMinPerGraph {
			medians = append(medians, v41DSparkMedian(values))
		}
	}
	if len(medians) == 0 {
		return 0
	}
	return v41DSparkMedian(medians)
}

func v41DSparkMedian(values []float64) float64 {
	sorted := append([]float64(nil), values...)
	sort.Float64s(sorted)
	mid := len(sorted) / 2
	if len(sorted)%2 == 0 {
		return (sorted[mid-1] + sorted[mid]) * 0.5
	}
	return sorted[mid]
}

type V41DSparkVarlenPolicy struct {
	curve           []V41DSparkPerfPoint
	slope           V41DSparkForwardSlopeEstimator
	samplerBySeqs   map[int]*V41DSparkSamplerTimeEstimator
	samplerFallback *V41DSparkSamplerTimeEstimator
}

func NewV41DSparkVarlenPolicy(curve []V41DSparkPerfPoint) (*V41DSparkVarlenPolicy, error) {
	p := &V41DSparkVarlenPolicy{
		samplerBySeqs:   map[int]*V41DSparkSamplerTimeEstimator{},
		samplerFallback: &V41DSparkSamplerTimeEstimator{},
	}
	if err := p.SetDecodePerfCurve(curve); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *V41DSparkVarlenPolicy) SetDecodePerfCurve(curve []V41DSparkPerfPoint) error {
	clean := make([]V41DSparkPerfPoint, len(curve))
	copy(clean, curve)
	for i, pt := range clean {
		if pt.GraphSize <= 0 || math.IsNaN(pt.BaselineMS) || math.IsInf(pt.BaselineMS, 0) {
			return fmt.Errorf("%w: point %d has graph_size=%d baseline_ms=%v", ErrV41DSparkVarlenInvalidRequest, i, pt.GraphSize, pt.BaselineMS)
		}
		if i > 0 && clean[i].GraphSize <= clean[i-1].GraphSize {
			return fmt.Errorf("%w: point %d graph_size=%d not strictly increasing", ErrV41DSparkVarlenInvalidRequest, i, clean[i].GraphSize)
		}
	}
	p.curve = clean
	return nil
}

func (p *V41DSparkVarlenPolicy) UpdateRuntime(numSeqs, graphSize int, forwardMS, samplerMS float64) error {
	if numSeqs < 0 || graphSize <= 0 || math.IsNaN(forwardMS) || math.IsInf(forwardMS, 0) || math.IsNaN(samplerMS) || math.IsInf(samplerMS, 0) {
		return fmt.Errorf("%w: num_seqs=%d graph_size=%d forward_ms=%v sampler_ms=%v", ErrV41DSparkVarlenInvalidRequest, numSeqs, graphSize, forwardMS, samplerMS)
	}
	idx := sort.Search(len(p.curve), func(i int) bool { return p.curve[i].GraphSize >= graphSize })
	if idx == len(p.curve) {
		return fmt.Errorf("%w: graph_size=%d beyond profile", ErrV41DSparkVarlenBatchExceedsProfile, graphSize)
	}
	baseline := p.curve[idx].BaselineMS
	residual := (forwardMS - baseline) / float64(graphSize)
	if math.IsNaN(residual) || math.IsInf(residual, 0) {
		return fmt.Errorf("%w: non-finite derived forward residual", ErrV41DSparkVarlenInvalidRequest)
	}
	p.slope.Update(graphSize, residual)
	est := p.samplerBySeqs[numSeqs]
	if est == nil {
		est = &V41DSparkSamplerTimeEstimator{}
		p.samplerBySeqs[numSeqs] = est
	}
	est.Update(samplerMS)
	p.samplerFallback.Update(samplerMS)
	return nil
}

func (p *V41DSparkVarlenPolicy) Schedule(reqs []V41DSparkVarlenRequest) ([]int, error) {
	numSeqs := len(reqs)
	totalDrafts := 0
	for i, r := range reqs {
		if err := v41DSparkValidateRequest(r); err != nil {
			return nil, fmt.Errorf("request %d: %w", i, err)
		}
		if r.DraftCount > int(^uint(0)>>1)-numSeqs-totalDrafts {
			return nil, fmt.Errorf("request %d: %w: total verification tokens overflow int", i, ErrV41DSparkVarlenInvalidRequest)
		}
		totalDrafts += r.DraftCount
	}
	if numSeqs == 0 {
		return nil, nil
	}
	if len(p.curve) == 0 {
		seqlens := make([]int, numSeqs)
		for i, r := range reqs {
			seqlens[i] = 1 + r.DraftCount
		}
		return seqlens, nil
	}

	type slot struct {
		rate float64
		seq  int
	}
	push := func(queue *[]slot, rates []float64, nd, seq int, hasDraft bool) {
		if rates == nil {
			pad := 0.0
			if hasDraft {
				pad = 1.0
			}
			for j := 0; j < nd; j++ {
				*queue = append(*queue, slot{rate: pad, seq: seq})
			}
			return
		}
		for j := 0; j < nd; j++ {
			*queue = append(*queue, slot{rate: rates[j], seq: seq})
		}
	}

	bszQueue := make([]slot, 0, totalDrafts)
	seqsQueue := make([]slot, 0, totalDrafts)
	for i, r := range reqs {
		paired := r.ProcessCnt == r.ScheduleCnt
		hasDraft := r.HasDraftInfo || !paired
		// Total work always reads the N-2 round: prev when paired, newest otherwise.
		bszRates := r.PrevAcceptRates
		if !paired {
			bszRates = r.AcceptRates
		}
		push(&bszQueue, bszRates, r.DraftCount, i, hasDraft)
		// Distribution always reads the newest available round.
		push(&seqsQueue, r.AcceptRates, r.DraftCount, i, hasDraft)
	}
	descRate := func(q []slot) {
		sort.SliceStable(q, func(a, b int) bool {
			if q[a].rate != q[b].rate {
				return q[a].rate > q[b].rate
			}
			return q[a].seq < q[b].seq
		})
	}
	descRate(bszQueue)
	descRate(seqsQueue)

	samplerMS := 0.0
	used := false
	if est, ok := p.samplerBySeqs[numSeqs]; ok {
		if v, ready := est.Get(); ready {
			samplerMS, used = v, true
		}
	}
	if !used {
		if v, ready := p.samplerFallback.Get(); ready {
			samplerMS = v
		}
	}
	slopeMS := p.slope.Get()
	if slopeMS < 0 {
		slopeMS = 0
	}

	bestThroughput := 0.0
	bestBsz := 0
	curExpected := float64(numSeqs)
	curBsz := numSeqs
	curIdx := 0
	updateBest := func() {
		for curIdx < len(p.curve) && curBsz > p.curve[curIdx].GraphSize {
			curIdx++
		}
		if curIdx == len(p.curve) {
			return
		}
		pt := p.curve[curIdx]
		timeMS := pt.BaselineMS + slopeMS*float64(pt.GraphSize) + samplerMS
		throughput := curExpected / timeMS
		if throughput > bestThroughput {
			bestThroughput = throughput
			bestBsz = curBsz
		}
	}
	updateBest() // all golden tokens
	for _, s := range bszQueue {
		curExpected += s.rate
		curBsz++
		updateBest()
	}
	if bestBsz < numSeqs {
		return nil, fmt.Errorf("%w: num_seqs=%d", ErrV41DSparkVarlenBatchExceedsProfile, numSeqs)
	}

	seqlens := make([]int, numSeqs)
	for i := range seqlens {
		seqlens[i] = 1
	}
	for i := 0; i < bestBsz-numSeqs; i++ {
		seqlens[seqsQueue[i].seq]++
	}
	return seqlens, nil
}

func v41DSparkValidateRequest(r V41DSparkVarlenRequest) error {
	if r.DraftCount < 0 || r.ScheduleCnt < 0 || r.ProcessCnt < 0 ||
		r.ProcessCnt > r.ScheduleCnt || r.ScheduleCnt-r.ProcessCnt > 1 {
		return fmt.Errorf("%w: draft=%d schedule=%d process=%d", ErrV41DSparkVarlenInvalidRequest, r.DraftCount, r.ScheduleCnt, r.ProcessCnt)
	}
	checkRates := func(name string, rates []float64) error {
		if rates == nil {
			return nil
		}
		if len(rates) != r.DraftCount {
			return fmt.Errorf("%w: %s length %d != draft count %d", ErrV41DSparkVarlenInvalidRequest, name, len(rates), r.DraftCount)
		}
		for _, v := range rates {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("%w: %s holds a non-finite rate", ErrV41DSparkVarlenInvalidRequest, name)
			}
		}
		return nil
	}
	if err := checkRates("accept_rates", r.AcceptRates); err != nil {
		return err
	}
	return checkRates("prev_accept_rates", r.PrevAcceptRates)
}
