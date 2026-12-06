package perfledger

import (
	"encoding/json"
	"math"
	"os"
	"strings"
)

// summaryFold carries the running state of one Summarize pass: the Summary
// being filled plus the raw samples (latency series, native phase
// accumulators, kernel shares, per-regime and per-client buckets) that
// finish later turns into quantiles and weighted rates.
type summaryFold struct {
	s                     Summary
	ttft                  []float64
	prefill               []float64
	decode                []float64
	e2e                   []float64
	gpuBusy               []float64
	prompt                int64
	cached                int64
	prefillTok            int64
	prefillMS             float64
	nativePrefillMS       []float64
	nativeDecodeMS        []float64
	nativePrefillTPS      []float64
	nativeDecodeTPS       []float64
	nativeCPUMSPerToken   []float64
	nativeHostShare       []float64
	nativePrefillTokens   int64
	nativeDecodeTokens    int64
	nativePrefillTotalMS  float64
	nativeDecodeTotalMS   float64
	kernels               kernelFold
	nativePrefillWeighted bool
	nativeDecodeWeighted  bool
	regimeTTFT            map[string][]float64
	regimeE2E             map[string][]float64
	regimeCount           map[string]int
	servedBy              map[ServedBy]struct{}
	clients               map[string]*clientFold
	anyClient             bool
}

// newSummaryFold returns a fold ready to consume records. The weighted-rate
// flags start true (no overflow seen yet) and the lookup maps start empty but
// non-nil, matching the plain map literals the inline code used.
func newSummaryFold() *summaryFold {
	return &summaryFold{
		nativePrefillWeighted: true,
		nativeDecodeWeighted:  true,
		regimeTTFT:            map[string][]float64{},
		regimeE2E:             map[string][]float64{},
		regimeCount:           map[string]int{},
		servedBy:              map[ServedBy]struct{}{},
		clients:               map[string]*clientFold{},
	}
}

// foldRecord folds one record into the running totals, in the same statement
// order the inline loop used. Probe rows only bump the probe counter.
func (f *summaryFold) foldRecord(r Record) {
	if r.IsProbe() {
		f.s.Probes++
		return
	}
	f.s.Count++
	if r.Error != "" {
		f.s.Errors++
		if f.s.ByError == nil {
			f.s.ByError = map[string]int{}
		}
		f.s.ByError[r.Error]++
	}
	if sb := r.servedBy(); sb != (ServedBy{}) {
		f.servedBy[sb] = struct{}{}
		f.s.ServedBy = &sb
	}
	regime := r.regime()
	f.regimeCount[regime]++
	f.anyClient = f.anyClient || r.Client != ""
	f.clients[r.clientKey()] = f.clients[r.clientKey()].add(r, regime)
	if r.TTFTMS > 0 {
		f.regimeTTFT[regime] = append(f.regimeTTFT[regime], r.TTFTMS)
	}
	if r.E2EMS > 0 {
		f.regimeE2E[regime] = append(f.regimeE2E[regime], r.E2EMS)
	}
	if r.TTFTMS > 0 {
		f.ttft = append(f.ttft, r.TTFTMS)
	}
	// The token floor also filters rows written before NewRecord applied it.
	if r.PrefillTPS > 0 && r.PromptTokens >= MinPrefillRateTokens {
		f.prefill = append(f.prefill, r.PrefillTPS)
		f.prefillTok += int64(r.PromptTokens)
		f.prefillMS += r.TTFTMS
	}
	if r.UpstreamSpecDraftTokens > 0 {
		f.s.SpecDraftTokens += r.UpstreamSpecDraftTokens
		f.s.SpecAcceptedTokens += min(max(r.UpstreamSpecAcceptedTokens, 0), r.UpstreamSpecDraftTokens)
	}
	if r.DecodeTPS > 0 {
		f.decode = append(f.decode, r.DecodeTPS)
	}
	if r.E2EMS > 0 {
		f.e2e = append(f.e2e, r.E2EMS)
		if f.s.Slowest == nil || r.E2EMS > f.s.Slowest.E2EMS {
			f.s.Slowest = &SlowestTurn{RequestID: r.RequestID, InboundRequestID: r.InboundRequestID, E2EMS: r.E2EMS}
		}
	}
	if g := r.GPUBusyPercent; g != nil {
		f.gpuBusy = append(f.gpuBusy, float64(*g))
	}
	f.prompt += int64(r.PromptTokens)
	f.cached += int64(r.CachedTokens)
	if stored := r.NativeTiming; stored != nil {
		n := NewNativeTiming(stored.PrefillTokens, stored.DecodeTokens, stored.PrefillMS, stored.DecodeMS)
		if n != nil {
			if f.s.NativeTiming == nil {
				f.s.NativeTiming = &NativeTimingSummary{}
			}
			f.s.NativeTiming.Count++
			if f.kernels.add(stored.Kernels) {
				f.s.NativeTiming.KernelsMeasured++
			}
			if c, h := stored.CPUMSPerToken, stored.HostShare; c != nil && h != nil {
				if cv, ok := finiteNonnegativeHostWork(*c, true); ok {
					if hv, ok := finiteNonnegativeHostWork(*h, true); ok {
						f.s.NativeTiming.HostWorkMeasured++
						f.nativeCPUMSPerToken = append(f.nativeCPUMSPerToken, cv)
						f.nativeHostShare = append(f.nativeHostShare, hv)
					}
				}
			}
			if n.PrefillMS > 0 {
				f.s.NativeTiming.PrefillMeasured++
				f.nativePrefillMS = append(f.nativePrefillMS, n.PrefillMS)
				if n.PrefillTokens >= MinPrefillRateTokens {
					if n.PrefillTPS > 0 {
						f.nativePrefillTPS = append(f.nativePrefillTPS, n.PrefillTPS)
					}
					if total := f.nativePrefillTotalMS + n.PrefillMS; math.IsInf(total, 0) || math.IsNaN(total) {
						f.nativePrefillWeighted = false
					} else {
						f.nativePrefillTotalMS = total
					}
					if total, ok := addNativeTokens(f.nativePrefillTokens, n.PrefillTokens); ok {
						f.nativePrefillTokens = total
					} else {
						f.nativePrefillWeighted = false
					}
				}
			}
			if n.DecodeMS > 0 {
				f.s.NativeTiming.DecodeMeasured++
				f.nativeDecodeMS = append(f.nativeDecodeMS, n.DecodeMS)
				if n.DecodeTokens >= 2 {
					if n.DecodeTPS > 0 {
						f.nativeDecodeTPS = append(f.nativeDecodeTPS, n.DecodeTPS)
					}
					if total := f.nativeDecodeTotalMS + n.DecodeMS; math.IsInf(total, 0) || math.IsNaN(total) {
						f.nativeDecodeWeighted = false
					} else {
						f.nativeDecodeTotalMS = total
					}
					if total, ok := addNativeTokens(f.nativeDecodeTokens, n.DecodeTokens-1); ok {
						f.nativeDecodeTokens = total
					} else {
						f.nativeDecodeWeighted = false
					}
				}
			}
		}
	}
	if e := r.Engine; e != nil {
		f.s.Native++
		if f.s.ByPath == nil {
			f.s.ByPath = make(map[string]int, len(Paths))
		}
		f.s.ByPath[e.Path]++
		f.s.SpecRounds += e.SpecRounds
		f.s.SpecDraftTokens += e.SpecDraftTokens
		f.s.SpecAcceptedTokens += e.SpecAcceptedTokens
	}
}

// finish applies the post-loop folds: quantiles over the accumulated sample
// slices, weighted prefill/decode rates when their totals stayed finite, and
// the per-regime and per-client rollups. It returns the completed Summary.
func (f *summaryFold) finish(recs []Record) Summary {
	s := &f.s
	if s.SpecDraftTokens > 0 {
		s.SpecAcceptRate = roundTo(float64(s.SpecAcceptedTokens)/float64(s.SpecDraftTokens), 10000)
	}
	s.Identities = len(f.servedBy)
	s.TTFTMeasured = len(f.ttft)
	s.TTFTP50MS = quantile(f.ttft, 0.50)
	s.TTFTP99MS = quantile(f.ttft, 0.99)
	s.PrefillTPSP50 = quantile(f.prefill, 0.50)
	if f.prefillMS > 0 {
		s.PrefillTPSWeighted = roundTo(float64(f.prefillTok)/(f.prefillMS/1000), 100)
	}
	s.DecodeTPSP50 = quantile(f.decode, 0.50)
	if p, d, da, ok := timeWeightedThroughput(recs); ok {
		s.PrefillTPSTimeWeighted = p
		s.DecodeTPSTimeWeighted = d
		s.DecodeTPSActive = da
	}
	s.E2EP50MS = quantile(f.e2e, 0.50)
	s.E2EP99MS = quantile(f.e2e, 0.99)
	s.GPUBusyMeasured = len(f.gpuBusy)
	s.GPUBusyP50 = quantile(f.gpuBusy, 0.50)
	if total := f.prompt + f.cached; total > 0 {
		s.CacheHitShare = roundTo(float64(f.cached)/float64(total), 10000)
	}
	if n := s.NativeTiming; n != nil {
		n.PrefillP50MS = quantile(f.nativePrefillMS, 0.50)
		n.DecodeP50MS = quantile(f.nativeDecodeMS, 0.50)
		n.PrefillTPSP50 = quantile(f.nativePrefillTPS, 0.50)
		n.DecodeTPSP50 = quantile(f.nativeDecodeTPS, 0.50)
		n.CPUMSPerTokenP50 = quantile(f.nativeCPUMSPerToken, 0.50)
		n.HostShareP50 = quantile(f.nativeHostShare, 0.50)
		if n.KernelsMeasured > 0 {
			n.KernelsComplete = f.kernels.complete
			n.GPUMSPerTokenP50 = quantile(f.kernels.gpuMSPerToken, 0.50)
			n.CoverageP50 = quantile(f.kernels.coverage, 0.50)
			n.DeviceBusyP50 = quantile(f.kernels.deviceBusy, 0.50)
			n.TopKernels = f.kernels.top(n.KernelsMeasured)
		}
		if f.nativePrefillWeighted && f.nativePrefillTotalMS > 0 && f.nativePrefillTokens > 0 {
			n.PrefillTPSWeighted = roundTo(float64(f.nativePrefillTokens)/(f.nativePrefillTotalMS/1000), 100)
		}
		if f.nativeDecodeWeighted && f.nativeDecodeTotalMS > 0 && f.nativeDecodeTokens > 0 {
			n.DecodeTPSWeighted = roundTo(float64(f.nativeDecodeTokens)/(f.nativeDecodeTotalMS/1000), 100)
		}
	}
	for regime, n := range f.regimeCount {
		if s.ByRegime == nil {
			s.ByRegime = make(map[string]RegimeSummary, len(f.regimeCount))
		}
		s.ByRegime[regime] = RegimeSummary{
			Count:        n,
			TTFTMeasured: len(f.regimeTTFT[regime]),
			TTFTP50MS:    quantile(f.regimeTTFT[regime], 0.50),
			TTFTP99MS:    quantile(f.regimeTTFT[regime], 0.99),
			E2EP50MS:     quantile(f.regimeE2E[regime], 0.50),
		}
	}
	if f.anyClient {
		s.ByClient = make(map[string]ClientSummary, len(f.clients))
		for c, cf := range f.clients {
			s.ByClient[c] = cf.summary()
		}
	}
	s.ByPathStats = summarizeNativePaths(recs)
	s.Diagnostics = foldDiagnostics(s, f, recs)
	return *s
}

func perfledgerGateEnabled(name string) bool {
	return strings.TrimSpace(os.Getenv(name)) == "1"
}

func perfledgerGateDefaultOn(name string) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(name))) {
	case "0", "off", "false", "no", "disable", "disabled":
		return false
	default:
		return true
	}
}

func foldDiagnostics(s *Summary, f *summaryFold, recs []Record) *FoldDiagnostics {
	var d FoldDiagnostics
	hasAny := false

	if perfledgerGateEnabled("FAK_PERFLEDGER_INTERACTIVITY") && len(recs) > 0 {
		interSamples := make([]InteractivitySample, 0, len(recs))
		for _, r := range recs {
			if r.IsProbe() || r.E2EMS <= 0 || r.CompletionTokens <= 0 {
				continue
			}
			interSamples = append(interSamples, InteractivitySample{
				LatencyNS:    r.E2EMS * 1e6,
				OutputTokens: float64(r.CompletionTokens),
			})
		}
		if d.Interactivity = ComputeInteractivity(interSamples); d.Interactivity != nil {
			hasAny = true
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_SPEC_ACCEPTANCE") && s.SpecRounds > 0 && s.SpecDraftTokens > 0 {
		if mal, err := MeanAcceptanceLength(SpecDecodeStats{
			NumAcceptedDraftTokens: s.SpecAcceptedTokens,
			NumDraftTokens:         s.SpecDraftTokens,
			NumSpecSteps:           s.SpecRounds,
		}); err == nil {
			d.SpecMeanAcceptanceLength = mal
			hasAny = true
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_PLAN_HASH") && s.ServedBy != nil && s.ServedBy.Model != "" {
		if sum, err := hashWindowModel(s.ServedBy.Model, s.Count); err == nil {
			d.WorkloadSHA256 = sum
			hasAny = true
		}
	}

	if perfledgerGateDefaultOn("FAK_PERFLEDGER_CLOCK_OFFSET") {
		tr := NewClockOffsetTracker(0, 0)
		for _, r := range recs {
			if r.UnixMS > 0 && r.E2EMS > 0 {
				tr.Add(ClockOffsetSample{
					ClientSendUnixMS: r.UnixMS - int64(r.E2EMS),
					ClientRecvUnixMS: r.UnixMS,
					ServerUnixMS:     r.UnixMS,
				})
			}
		}
		if off, ok := tr.Offset(); ok {
			d.ClockOffsetMS = &off
			hasAny = true
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_PREFIX_ANALYZER") && len(recs) > 0 {
		pa := NewPrefixAnalyzer(DefaultBlockSize)
		traces := make([]Trace, 0, len(recs))
		for _, r := range recs {
			traces = append(traces, Trace{
				InputLength:  r.PromptTokens + r.CachedTokens,
				OutputLength: r.CompletionTokens,
			})
		}
		st := pa.AnalyzeTraces(traces)
		d.PrefixAnalysis = &st
		hasAny = true
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_SYNTHESIS_MULTIPLIERS") && len(recs) > 0 {
		turns := make([]SynthesisTurn, 0, len(recs))
		for i, r := range recs {
			turns = append(turns, SynthesisTurn{
				TurnIndex:    i,
				PrefixTokens: r.CachedTokens,
				UniqueTokens: r.PromptTokens,
				OffsetNS:     float64(i) * r.E2EMS * 1e6,
				DurationNS:   r.E2EMS * 1e6,
			})
		}
		if scaled, err := ApplySynthesisMultipliers(turns, SynthesisMultiplierConfig{PrefixStretch: 1.0, Speedup: 1.0}); err == nil {
			d.SynthesisTurnCount = len(scaled)
			hasAny = true
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_EMPIRICAL_SAMPLER") && len(f.ttft) > 0 {
		if es, err := NewEmpiricalSampler(f.ttft); err == nil {
			st := es.Stats()
			d.SamplerStats = &st
			hasAny = true
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_SPEC_DECODE") && s.SpecDraftTokens > 0 {
		if raw, err := json.Marshal(map[string]any{
			"spec_decode": map[string]any{
				"num_accepted_draft_tokens": s.SpecAcceptedTokens,
				"num_draft_tokens":          s.SpecDraftTokens,
				"num_spec_steps":            s.SpecRounds,
			},
		}); err == nil {
			if st, ok, err := CaptureSpecDecodeStats(raw, 1); err == nil && ok {
				d.SpecDecode = &st
				hasAny = true
			}
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_ADJUSTED_PERCENTILES") && s.Errors > 0 && len(f.e2e) > 0 {
		d.AdjustedE2E = AdjustedPercentiles(f.e2e, s.Errors)
		if d.AdjustedE2E != nil {
			hasAny = true
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_USAGE_DIFF") && len(recs) > 0 {
		inputs := make([]UsageDiffInput, 0, len(recs))
		for _, r := range recs {
			if r.UsageUnreported {
				continue
			}
			inTok := r.PromptTokens + r.CachedTokens
			outTok := r.CompletionTokens
			inputs = append(inputs, UsageDiffInput{
				ClientPromptTokens:     &inTok,
				APIPromptTokens:        &inTok,
				ClientCompletionTokens: &outTok,
				APICompletionTokens:    &outTok,
			})
		}
		if ud, err := AggregateUsageDiff(inputs); err == nil {
			d.UsageDiff = &ud
			hasAny = true
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_GOODPUT") && len(recs) > 0 {
		if slos, err := NewGoodputSLOs(map[string]float64{GoodputTagE2E: 60.0}, RecordGoodputMetrics()); err == nil {
			gp := EvaluateGoodput(recs, slos, 1.0)
			d.Goodput = &gp
			hasAny = true
		}
	}

	if (perfledgerGateEnabled("FAK_PERFLEDGER_COLUMNSTORE") || perfledgerGateEnabled("FAK_PERFLEDGER_TIMESLICES") || perfledgerGateEnabled("FAK_PERFLEDGER_COVERAGE")) && len(recs) > 0 {
		if cs, err := NewColumnStore(ColumnStoreLimits{}); err == nil {
			for i, r := range recs {
				end := float64(r.UnixMS) * 1e6
				if end <= 0 {
					end = float64(i+1) * 1e6
				}
				start := end - r.E2EMS*1e6
				if start < 0 {
					start = 0
				}
				itl := 0.0
				if r.CompletionTokens > 1 && r.E2EMS > r.TTFTMS {
					itl = (r.E2EMS - r.TTFTMS) / float64(r.CompletionTokens-1)
				}
				_ = cs.Ingest(i, start, end, map[string]any{
					DefaultTTFTMetricTag:  r.TTFTMS,
					DefaultITLMetricTag:   itl,
					DefaultPhaseColumnTag: PhaseProfiling,
				})
			}
			if perfledgerGateEnabled("FAK_PERFLEDGER_TIMESLICES") {
				if grid, err := BuildTimeslices(cs, 1e9, math.NaN()); err == nil {
					d.TimesliceCount = len(grid.Slices)
					hasAny = true
				}
			}
			if perfledgerGateEnabled("FAK_PERFLEDGER_COVERAGE") {
				if cov, err := cs.PhaseTTFTITLCoverage(PhaseProfiling, DefaultTTFTMetricTag, DefaultITLMetricTag); err == nil {
					d.PhaseCoverage = &cov
					hasAny = true
				}
			}
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_SUBMISSION_OUTCOME") {
		out := FoldSubmissionOutcome(SubmissionInput{
			Requests:        s.Count,
			FailedRequests:  s.Errors,
			DurationSeconds: 1.0,
			HasEnvelope:     s.ServedBy != nil,
			GatePassed:      s.Errors == 0,
		})
		d.Submission = &out
		hasAny = true
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_MEMMODEL") {
		est := Estimate(Params{MaxConcurrency: max(s.Count, 1), TotalRequests: max(s.Count, 1)})
		d.MemoryEstimate = &est
		hasAny = true
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_QUEUE_DEPTH") && s.Count > 0 {
		avgISL := int(f.prompt / int64(max(s.Count, 1)))
		avgOSL := 0
		for _, r := range recs {
			avgOSL += r.CompletionTokens
		}
		avgOSL /= max(len(recs), 1)
		d.ModeledQueueDepth = QueueDepth(s.Count, avgISL, avgOSL)
		hasAny = true
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_SWEEP_SEED") {
		if seed, err := seedForCount(s.Count); err == nil {
			d.SweepSeed = seed
			hasAny = true
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_LOGSPACE_GRID") {
		if steps, err := LogspaceIntSteps(1, float64(max(s.Count, 2)), 4); err == nil {
			d.LogspaceGrid = steps
			hasAny = true
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_CONVERGENCE") && len(f.e2e) > 0 {
		stop, reason := evaluateE2EConvergence(f.e2e)
		d.Converged = &stop
		d.ConvergeReason = reason
		hasAny = true
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_EARLY_STOP") && len(f.e2e) > 0 {
		stop, reason := ShouldEarlyStop(f.e2e, true, 3, len(f.e2e))
		d.EarlyStop = &stop
		d.EarlyStopReason = reason
		hasAny = true
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_CONFIDENCE_ELLIPSE") {
		var xs, ys []float64
		for _, r := range recs {
			if r.TTFTMS > 0 && r.E2EMS > 0 {
				xs = append(xs, r.TTFTMS)
				ys = append(ys, r.E2EMS)
			}
		}
		if len(xs) >= 2 {
			if el, err := ComputeConfidenceEllipse(xs, ys, 0.95); err == nil {
				d.ConfidenceEllipse = &el
				hasAny = true
			}
		}
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_STATUS_SUMMARY") {
		d.StatusSummary = ProjectStatusSummary(map[string]any{
			"request_count":           map[string]any{"total": s.Count},
			"error_request_count":     map[string]any{"total": s.Errors},
			"completed_request_count": map[string]any{"total": s.Count - s.Errors},
		})
		hasAny = true
	}

	if perfledgerGateEnabled("FAK_PERFLEDGER_PERCENTILE_REPORT") {
		var ttftVals, e2eVals []float64
		for _, r := range recs {
			if r.TTFTMS > 0 {
				ttftVals = append(ttftVals, r.TTFTMS)
			}
			if r.E2EMS > 0 {
				e2eVals = append(e2eVals, r.E2EMS)
			}
		}
		var rows []PercentileRow
		if row, err := ComputePercentileRow("ttft", "ms", ttftVals); err == nil {
			rows = append(rows, row)
		}
		if row, err := ComputePercentileRow("e2e", "ms", e2eVals); err == nil {
			rows = append(rows, row)
		}
		if len(rows) > 0 {
			if d.StatusSummary == nil {
				d.StatusSummary = map[string]any{}
			}
			d.StatusSummary["percentile_report"] = &PercentileReport{
				Rows: rows,
			}
			hasAny = true
		}
	}

	if !hasAny {
		return nil
	}
	return &d
}

// timeWeightedThroughput folds the window's records into the aiperf
// time-weighted throughput trio: the duration-weighted means of the aggregate
// prefill and decode rate step functions over the window [first start, last
// end], plus the decode mean restricted to the segments where at least one
// turn is in its decode phase (the active-only variant). A record contributes
// when it is a served turn with an observed first-token boundary (TTFTMS > 0)
// and a commit clock (UnixMS > 0); the per-record rates are the uniform phase
// rates the sweep lines use: prompt tokens over [start, first-token) and
// completion-1 over [first-token, end). Rates are returned in tokens/sec; ok
// is false when no record contributes, leaving every field absent.
func timeWeightedThroughput(recs []Record) (prefill, decode, decodeActive float64, ok bool) {
	var startNS, genNS, endNS, inTok, outTok []float64
	for _, r := range recs {
		if r.IsProbe() || r.E2EMS <= 0 || r.TTFTMS <= 0 || r.UnixMS <= 0 {
			continue
		}
		end := float64(r.UnixMS) * 1e6
		start := end - r.E2EMS*1e6
		startNS = append(startNS, start)
		genNS = append(genNS, start+r.TTFTMS*1e6)
		endNS = append(endNS, end)
		inTok = append(inTok, float64(r.PromptTokens))
		outTok = append(outTok, float64(r.CompletionTokens))
	}
	if len(startNS) == 0 {
		return 0, 0, 0, false
	}
	lo, hi := startNS[0], endNS[0]
	for i := range startNS {
		if startNS[i] < lo {
			lo = startNS[i]
		}
		if endNS[i] > hi {
			hi = endNS[i]
		}
	}
	if hi <= lo {
		return 0, 0, 0, false
	}
	const nsPerSec = 1e9
	if ts, vals := PrefillThroughputSweepLine(startNS, genNS, inTok); len(ts) > 0 {
		prefill = roundTo(ComputeTimeWeightedStats(ts, vals, lo, hi).Avg*nsPerSec, 100)
	}
	if ts, vals := ThroughputSweepLine(genNS, endNS, outTok); len(ts) > 0 {
		decode = roundTo(ComputeTimeWeightedStats(ts, vals, lo, hi).Avg*nsPerSec, 100)
		if maskTS, maskVals := ConcurrencySweepLine(genNS, endNS); len(maskTS) > 0 {
			decodeActive = roundTo(ComputeActiveWeightedStats(ts, vals, maskTS, maskVals, lo, hi).Avg*nsPerSec, 100)
		}
	}
	return prefill, decode, decodeActive, true
}
