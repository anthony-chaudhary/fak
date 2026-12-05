package gateway

import (
	"math"
	"sort"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/internal/metrics"
)

func (m *gatewayMetrics) observeUpstreamError(err error) {
	if m == nil {
		return
	}
	kind := upstreamErrorKind(err)
	if kind == "" {
		return
	}
	m.upstreamErrMu.Lock()
	if m.upstreamErrors == nil {
		m.upstreamErrors = map[string]uint64{}
	}
	m.upstreamErrors[kind]++
	m.upstreamErrMu.Unlock()
}

func (m *gatewayMetrics) observeUpstreamRetry(wait time.Duration) {
	if m == nil {
		return
	}
	atomic.AddUint64(&m.upstreamRetries, 1)
	if wait > 0 {
		atomic.AddUint64(&m.upstreamRetryWaitNS, uint64(wait))
	}
}

func (m *gatewayMetrics) observeFakVerbCall() {
	if m == nil {
		return
	}
	atomic.AddUint64(&m.fakVerbCalls, 1)
}

func (m *gatewayMetrics) fakVerbCallsSnapshot() uint64 {
	if m == nil {
		return 0
	}
	return atomic.LoadUint64(&m.fakVerbCalls)
}

func (m *gatewayMetrics) observeSoftProgressStall(stall agent.SoftProgressStall) {
	if m == nil {
		return
	}
	atomic.AddUint64(&m.softProgressStalls, 1)
	if stall.ElapsedSinceProgress > 0 {
		atomic.StoreUint64(&m.softProgressStallElapsedNS, uint64(stall.ElapsedSinceProgress))
	}
	atomic.StoreUint64(&m.softProgressStallAttempt, uint64(stall.RetryAttempt))
}

func (m *gatewayMetrics) observeUpstreamAuthRefresh(outcome string) {
	if m == nil {
		return
	}
	if outcome != "recovered" && outcome != "exhausted" {
		return
	}
	m.upstreamErrMu.Lock()
	if m.upstreamAuthRefreshes == nil {
		m.upstreamAuthRefreshes = map[string]uint64{}
	}
	m.upstreamAuthRefreshes[outcome]++
	m.upstreamErrMu.Unlock()
}

func (m *gatewayMetrics) observeUpstreamForbiddenRetry(outcome string) {
	if m == nil {
		return
	}
	if outcome != "recovered" && outcome != "exhausted" {
		return
	}
	m.upstreamErrMu.Lock()
	if m.upstreamForbiddenRetries == nil {
		m.upstreamForbiddenRetries = map[string]uint64{}
	}
	m.upstreamForbiddenRetries[outcome]++
	m.upstreamErrMu.Unlock()
}

func (m *gatewayMetrics) observeUpstreamAccountFailover(outcome string) {
	if m == nil {
		return
	}
	switch outcome {
	case "recovered", "exhausted", "rehomed_seat", "rehome_seat_unavailable":
	default:
		return
	}
	m.upstreamErrMu.Lock()
	if m.upstreamAccountFailovers == nil {
		m.upstreamAccountFailovers = map[string]uint64{}
	}
	m.upstreamAccountFailovers[outcome]++
	m.upstreamErrMu.Unlock()
}

func (m *gatewayMetrics) recordForbiddenDetail(body string) {
	if m == nil {
		return
	}
	scrubbed := scrubForbiddenDetail(body)
	if scrubbed == "" {
		return
	}
	m.upstreamErrMu.Lock()
	m.lastForbiddenDetail = scrubbed
	m.upstreamErrMu.Unlock()
}

func (m *gatewayMetrics) observeInKernelOOM(err error) bool {
	if m == nil || err == nil {
		return false
	}
	class, bytes, site, ok := inKernelOOMObservation(err)
	if !ok {
		return false
	}
	m.oomMu.Lock()
	if m.inKernelOOM == nil {
		m.inKernelOOM = map[string]*inKernelOOMClassStats{}
	}
	st := m.inKernelOOM[class]
	if st == nil {
		st = &inKernelOOMClassStats{}
		m.inKernelOOM[class] = st
	}
	st.count++
	st.failedBytes += bytes
	st.lastFailedBytes = bytes
	st.lastSite = site
	m.oomMu.Unlock()
	return true
}

func (m *gatewayMetrics) observeCompaction(out agent.CompactOutcome, off bool) {
	if m == nil {
		return
	}
	m.compactMu.Lock()
	defer m.compactMu.Unlock()
	switch {
	case off:
		m.compactAttempts["off"]++
	case out.Reason == agent.CompactReasonNone:
		m.compactAttempts["fired"]++
		m.compactDropped += uint64(out.Dropped)
		m.compactShed += uint64(out.ShedTokens)
		if out.SolvencyForced {
			m.compactSolvencyForced++
		}
	default:
		m.compactAttempts["bailed"]++
		m.compactBailReasons[out.Reason]++
		if out.SuffixTokens > 0 {
			m.compactLastSuffixTokens = uint64(out.SuffixTokens)
			if uint64(out.SuffixTokens) > m.compactPeakSuffixTokens {
				m.compactPeakSuffixTokens = uint64(out.SuffixTokens)
			}
		}
		if out.AnchorStarved {
			m.compactAnchorStarved++
		}
	}
}

func (m *gatewayMetrics) recordCompactionThrash() {
	if m == nil {
		return
	}
	m.compactMu.Lock()
	m.compactThrashSessions++
	m.compactMu.Unlock()
}

func compactBailPartition(bailReasons map[string]uint64) (nonCandidateBails, candidateBails uint64) {
	for reason, n := range bailReasons {
		if agent.CompactBailPreEligible(reason) {
			nonCandidateBails += n
			continue
		}
		candidateBails += n
	}
	return nonCandidateBails, candidateBails
}

func compactCandidateBailRate(fires, candidateBails uint64) float64 {
	total := fires + candidateBails
	if total == 0 {
		return 0
	}
	return float64(candidateBails) / float64(total)
}

func (m *gatewayMetrics) observeCtxViewRewrite(out agent.CompactOutcome) {
	if m == nil || out.Reason != agent.CompactReasonNone {
		return
	}
	m.ctxViewMu.Lock()
	m.ctxViewEvents++
	m.ctxViewDropped += uint64(clampNonNeg(out.Dropped))
	m.ctxViewShed += uint64(clampNonNeg(out.ShedTokens))
	m.ctxViewMu.Unlock()
}

func (m *gatewayMetrics) observeCacheTTLUpgrade(reason string) {
	if m == nil {
		return
	}
	outcome := reason
	if outcome == "" {
		outcome = "upgraded"
	}
	m.compactMu.Lock()
	if m.ttlUpgrades == nil {
		m.ttlUpgrades = map[string]uint64{}
	}
	m.ttlUpgrades[outcome]++
	m.compactMu.Unlock()
}

func (m *gatewayMetrics) observePlacement(out agent.BreakpointOutcome) {
	if m == nil {
		return
	}
	outcome := out.Reason
	if outcome == "" {
		outcome = "placed"
	}
	m.compactMu.Lock()
	if m.placementAttempts == nil {
		m.placementAttempts = map[string]uint64{}
	}
	m.placementAttempts[outcome]++
	if m.anchorMon == nil {
		m.anchorMon = metrics.NewAnchorRefusalMonitor(metrics.AnchorRefusalThresholds{})
	}
	m.anchorMon.Observe(outcome)
	m.compactMu.Unlock()
}

func (m *gatewayMetrics) anchorRefusalReport() *metrics.AnchorRefusalReport {
	if m == nil {
		return nil
	}
	m.compactMu.Lock()
	defer m.compactMu.Unlock()
	if m.anchorMon == nil {
		return nil
	}
	r := m.anchorMon.Report()
	if r.Turns == 0 {
		return nil
	}
	return &r
}

func (m *gatewayMetrics) observeUncachedTrim(out agent.ElideOutcome) {
	if m == nil || out.Reason != agent.ElideReasonNone || out.ShedBytes <= 0 {
		return
	}
	tokens := estimatedTokensFromBytes(out.ShedBytes)
	if tokens == 0 {
		return
	}
	m.compactMu.Lock()
	m.uncachedTrimResults += uint64(out.Elided)
	m.uncachedTrimShed += tokens
	m.compactShed += tokens
	m.compactMu.Unlock()
}

func (m *gatewayMetrics) recordCompactionCacheRead(cacheRead int) {
	if m == nil {
		return
	}
	m.compactMu.Lock()
	m.compactCacheReads += uint64(cacheRead)
	m.compactLastCacheRd = float64(cacheRead)
	m.compactMu.Unlock()
}

func (m *gatewayMetrics) observeInboundToolPrune(n int) {
	if m == nil || n <= 0 {
		return
	}
	m.toolPruneMu.Lock()
	m.toolPruneTurns++
	m.toolPruneCount += uint64(n)
	m.toolPruneMu.Unlock()
}

func (m *gatewayMetrics) observeToolDefer(cold int, fired bool, names ...string) {
	if m == nil || !fired || cold <= 0 {
		return
	}
	m.deferMu.Lock()
	m.deferFiredTurns++
	m.deferColdCount += uint64(cold)
	for _, n := range names {
		if n == "" {
			continue
		}
		if m.deferColdNames == nil {
			m.deferColdNames = map[string]struct{}{}
		}
		m.deferColdNames[n] = struct{}{}
	}
	m.deferMu.Unlock()
}

func (m *gatewayMetrics) observeToolDeferStandDown(reason string) {
	if m == nil {
		return
	}
	if reason == "" {
		reason = "unknown"
	}
	m.deferMu.Lock()
	m.deferStandDownTurns++
	if m.deferStandDownReasons == nil {
		m.deferStandDownReasons = map[string]uint64{}
	}
	m.deferStandDownReasons[reason]++
	m.deferMu.Unlock()
}

func (m *gatewayMetrics) toolDeferStandDownSnapshot() (turns uint64, reasons map[string]uint64) {
	if m == nil {
		return 0, nil
	}
	m.deferMu.Lock()
	defer m.deferMu.Unlock()
	if len(m.deferStandDownReasons) == 0 {
		return m.deferStandDownTurns, nil
	}
	out := make(map[string]uint64, len(m.deferStandDownReasons))
	for r, n := range m.deferStandDownReasons {
		out[r] = n
	}
	return m.deferStandDownTurns, out
}

// toolDeferSnapshot reads the deferral accumulators (turns, cold-def count).
func (m *gatewayMetrics) toolDeferSnapshot() (turns, cold uint64) {
	if m == nil {
		return 0, 0
	}
	m.deferMu.Lock()
	defer m.deferMu.Unlock()
	return m.deferFiredTurns, m.deferColdCount
}

// observeToolDeferProposal records one deferred tool the model went on to call.
func (m *gatewayMetrics) observeToolDeferProposal() {
	if m == nil {
		return
	}
	m.deferMu.Lock()
	m.deferColdProposed++
	m.deferMu.Unlock()
}

func (m *gatewayMetrics) toolDeferProposedSnapshot() uint64 {
	if m == nil {
		return 0
	}
	m.deferMu.Lock()
	defer m.deferMu.Unlock()
	return m.deferColdProposed
}

func (m *gatewayMetrics) toolDeferNamesSnapshot() []string {
	if m == nil {
		return nil
	}
	m.deferMu.Lock()
	defer m.deferMu.Unlock()
	if len(m.deferColdNames) == 0 {
		return nil
	}
	out := make([]string, 0, len(m.deferColdNames))
	for n := range m.deferColdNames {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

func (m *gatewayMetrics) observeInboundPrunedToolProposal(n int) {
	if m == nil || n <= 0 {
		return
	}
	m.toolPruneMu.Lock()
	m.toolPrunedPropose += uint64(n)
	m.toolPruneMu.Unlock()
}

func (m *gatewayMetrics) inboundToolPruneSnapshot() (turns, count uint64) {
	if m == nil {
		return 0, 0
	}
	m.toolPruneMu.Lock()
	defer m.toolPruneMu.Unlock()
	return m.toolPruneTurns, m.toolPruneCount
}

func (m *gatewayMetrics) inboundPrunedToolProposalSnapshot() uint64 {
	if m == nil {
		return 0
	}
	m.toolPruneMu.Lock()
	defer m.toolPruneMu.Unlock()
	return m.toolPrunedPropose
}

func (m *gatewayMetrics) observeToolRefSanitize(out agent.ToolRefOutcome) {
	if m == nil || out.Reason != agent.ToolRefReasonNone || out.Converted <= 0 {
		return
	}
	m.toolRefMu.Lock()
	m.toolRefTurns++
	m.toolRefConverted += uint64(out.Converted)
	m.toolRefMu.Unlock()
}

func (m *gatewayMetrics) toolRefSanitizeSnapshot() (turns, converted uint64) {
	if m == nil {
		return 0, 0
	}
	m.toolRefMu.Lock()
	defer m.toolRefMu.Unlock()
	return m.toolRefTurns, m.toolRefConverted
}

func (m *gatewayMetrics) observeEmptyContentRepair(out agent.EmptyContentOutcome) {
	if m == nil || out.Reason != agent.EmptyContentReasonNone || out.Repaired <= 0 {
		return
	}
	m.emptyContentMu.Lock()
	m.emptyContentTurns++
	m.emptyContentRepaired += uint64(out.Repaired)
	m.emptyContentMu.Unlock()
}

// emptyContentRepairSnapshot reads the WITNESSED empty-content-gate accumulators under their lock.
func (m *gatewayMetrics) emptyContentRepairSnapshot() (turns, repaired uint64) {
	if m == nil {
		return 0, 0
	}
	m.emptyContentMu.Lock()
	defer m.emptyContentMu.Unlock()
	return m.emptyContentTurns, m.emptyContentRepaired
}

func (m *gatewayMetrics) recordResetShadow(d ResetDecision) {
	if m == nil {
		return
	}
	m.resetShadowMu.Lock()
	if m.resetShadowReasons == nil {
		m.resetShadowReasons = map[string]uint64{}
	}
	m.resetShadowReasons[string(d.Reason)]++
	if d.ShouldReset {
		m.resetShadowRecommend++
	}
	m.resetShadowLastScore = d.Score
	m.resetShadowMu.Unlock()
}

func (m *gatewayMetrics) recordAdjudicationOutcome(signal adjudicationOutcomeSignal, fingerprint string) {
	if m == nil {
		return
	}
	m.denyAllMu.Lock()
	switch signal {
	case adjudicationOutcomeDenyAll:
		m.denyAllStops++
		m.denyAllConsecutive++
		if fingerprint != "" && fingerprint == m.denyAllFingerprint {
			m.denyAllSameConsecutive++
		} else {
			m.denyAllSameConsecutive = 1
		}
		m.denyAllFingerprint = fingerprint
		m.toolFeedbackConsecutive = 0
	case adjudicationOutcomeToolFeedback:
		m.toolFeedbackTurns++
		m.toolFeedbackConsecutive++
		m.denyAllConsecutive = 0
		m.denyAllSameConsecutive = 0
		m.denyAllFingerprint = ""
	default:
		m.denyAllConsecutive = 0
		m.denyAllSameConsecutive = 0
		m.denyAllFingerprint = ""
		m.toolFeedbackConsecutive = 0
	}
	m.denyAllMu.Unlock()
}

func (m *gatewayMetrics) recordServedInline(n int) {
	if m == nil || n <= 0 {
		return
	}
	atomic.AddUint64(&m.servedInline, uint64(n))
}

// servedInlineSnapshot reads the cumulative served-inline count. Pure read.
func (m *gatewayMetrics) servedInlineSnapshot() uint64 {
	if m == nil {
		return 0
	}
	return atomic.LoadUint64(&m.servedInline)
}

func (m *gatewayMetrics) recordCacheBreak(cause metrics.CacheBreakCause, costTokens int64) {
	if m == nil {
		return
	}
	m.cacheBreakMu.Lock()
	m.cacheBreakEvents = append(m.cacheBreakEvents, metrics.WitnessCacheBreak(cause, costTokens))
	m.cacheBreakMu.Unlock()
}

func (m *gatewayMetrics) cacheBreakReport() metrics.CacheBreakReport {
	if m == nil {
		return metrics.CacheBreakReport{}
	}
	m.cacheBreakMu.Lock()
	events := append([]metrics.CacheBreakEvent(nil), m.cacheBreakEvents...)
	m.cacheBreakMu.Unlock()
	return metrics.FoldCacheBreaks(events)
}

func (m *gatewayMetrics) denyAllSnapshot() (stops, consecutive uint64) {
	if m == nil {
		return 0, 0
	}
	m.denyAllMu.Lock()
	defer m.denyAllMu.Unlock()
	return m.denyAllStops, m.denyAllConsecutive
}

func (m *gatewayMetrics) denyAllSameSnapshot() uint64 {
	if m == nil {
		return 0
	}
	m.denyAllMu.Lock()
	defer m.denyAllMu.Unlock()
	return m.denyAllSameConsecutive
}

func (m *gatewayMetrics) toolFeedbackSnapshot() (turns, consecutive uint64) {
	if m == nil {
		return 0, 0
	}
	m.denyAllMu.Lock()
	defer m.denyAllMu.Unlock()
	return m.toolFeedbackTurns, m.toolFeedbackConsecutive
}

func (m *gatewayMetrics) observeInference(promptTok, complTok, cachedTok, cacheCreateTok int, finishReason string, dur time.Duration) {
	m.observeInferenceTimed(promptTok, complTok, cachedTok, cacheCreateTok, finishReason, dur, 0)
}

func (m *gatewayMetrics) observeInferenceUsageServed(loc servingLocality, reqModel string, usage agent.Usage, finishReason string, dur time.Duration) {
	m.observeInferenceServedTimed(loc, reqModel,
		usage.UncachedPromptTokens(),
		usage.CompletionTokens,
		usage.CachedPromptTokens(),
		usage.CacheCreationInputTokens,
		finishReason,
		dur,
		0,
	)
}

func (m *gatewayMetrics) observeCompletionServed(loc servingLocality, comp *agent.Completion, dur time.Duration) {
	m.observeCompletionServedStream(loc, comp, dur, 0)
}

func (m *gatewayMetrics) observeCompletionServedStream(loc servingLocality, comp *agent.Completion, dur, streamTTFT time.Duration) {
	m.observeCompletionServedStreamFrom(perfSource{}, loc, comp, dur, streamTTFT)
}

func (m *gatewayMetrics) observeCompletionServedStreamFrom(src perfSource, loc servingLocality, comp *agent.Completion, dur, streamTTFT time.Duration) {
	if comp == nil {
		return
	}
	usage := comp.Usage
	ttft := completionTTFT(comp.Timings, dur)
	if ttft <= 0 && streamTTFT > 0 && streamTTFT <= dur {
		ttft = streamTTFT
	}
	m.observeNativeExecution(comp)
	detail := perfDetailFromCompletion(comp)
	detail.src = src
	m.observeInferenceTimedDetail(loc,
		usage.UncachedPromptTokens(),
		usage.CompletionTokens,
		usage.CachedPromptTokens(),
		usage.CacheCreationInputTokens,
		comp.FinishReason,
		dur,
		ttft,
		detail,
	)
	m.attributeServedTurn(loc, usage.UncachedPromptTokens(), usage.CompletionTokens)
}

func (m *gatewayMetrics) observeNativeExecution(comp *agent.Completion) {
	if m == nil || comp == nil || comp.NativeDecode == nil || comp.Timings == nil {
		return
	}
	path := comp.NativeDecode.Path
	switch path {
	case agent.NativeDecodePathSerial, agent.NativeDecodePathBatched, agent.NativeDecodePathSpeculative:
	default:
		return
	}
	t := comp.Timings
	if t.PromptN < 0 || t.PredictedN < 0 || t.CacheN < 0 ||
		!finiteNonnegativeMilliseconds(t.PromptMS) || !finiteNonnegativeMilliseconds(t.PredictedMS) {
		return
	}
	m.inferenceMu.Lock()
	stats := m.nativeExecutions[path]
	stats.requests++
	stats.prefillSeconds += t.PromptMS / 1000
	stats.decodeSeconds += t.PredictedMS / 1000
	stats.promptTokens += uint64(t.PromptN)
	stats.generatedTokens += uint64(t.PredictedN)
	stats.cachedTokens += uint64(t.CacheN)
	if m.nativeExecutions == nil {
		m.nativeExecutions = map[string]nativeExecutionStats{}
	}
	m.nativeExecutions[path] = stats
	m.inferenceMu.Unlock()
}

func finiteNonnegativeMilliseconds(v float64) bool {
	return v >= 0 && !math.IsNaN(v) && !math.IsInf(v, 0)
}

func completionTTFT(t *agent.Timings, dur time.Duration) time.Duration {
	if t == nil || dur <= 0 || (t.PromptMS <= 0 && t.PredictedMS <= 0) {
		return 0
	}
	ttft := dur - time.Duration(t.PredictedMS*float64(time.Millisecond))
	if ttft <= 0 {
		return time.Duration(t.PromptMS * float64(time.Millisecond))
	}
	return ttft
}

func (m *gatewayMetrics) observeInferenceServed(loc servingLocality, promptTok, complTok, cachedTok, cacheCreateTok int, finishReason string, dur time.Duration) {
	m.observeInferenceServedTimed(loc, "", promptTok, complTok, cachedTok, cacheCreateTok, finishReason, dur, 0)
}

func (m *gatewayMetrics) observeInferenceServedTimed(loc servingLocality, reqModel string, promptTok, complTok, cachedTok, cacheCreateTok int, finishReason string, dur, ttft time.Duration) {
	m.observeInferenceServedTimedFrom(perfSource{}, loc, reqModel, promptTok, complTok, cachedTok, cacheCreateTok, finishReason, dur, ttft)
}

func (m *gatewayMetrics) observeInferenceServedTimedFrom(src perfSource, loc servingLocality, reqModel string, promptTok, complTok, cachedTok, cacheCreateTok int, finishReason string, dur, ttft time.Duration) {
	m.observeInferenceTimedDetail(loc, promptTok, complTok, cachedTok, cacheCreateTok, finishReason, dur, ttft, perfDetail{model: reqModel, src: src})
	m.attributeServedTurn(loc, promptTok, complTok)
}

func (m *gatewayMetrics) observeInferenceServedStreamDetail(src perfSource, loc servingLocality, detail perfDetail, promptTok, complTok, cachedTok, cacheCreateTok int, finishReason string, dur, ttft time.Duration) {
	detail.src = src
	m.observeInferenceTimedDetail(loc, promptTok, complTok, cachedTok, cacheCreateTok, finishReason, dur, ttft, detail)
	m.attributeServedTurn(loc, promptTok, complTok)
}

func (m *gatewayMetrics) attributeServedTurn(loc servingLocality, promptTok, complTok int) {
	if m == nil || loc == localityUnknown {
		return
	}
	if promptTok < 0 {
		promptTok = 0
	}
	if complTok < 0 {
		complTok = 0
	}
	m.inferenceMu.Lock()
	switch loc {
	case localitySelfHosted:
		m.inferSelfHostedTurns++
		m.inferSelfHostedPromptTokens += uint64(promptTok)
		m.inferSelfHostedComplTokens += uint64(complTok)
	case localityVendor:
		m.inferVendorTurns++
		m.inferVendorPromptTokens += uint64(promptTok)
		m.inferVendorComplTokens += uint64(complTok)
	}
	m.inferenceMu.Unlock()
}

func prefilledPromptTokens(promptTok, cachedTok int) int {
	if promptTok <= 0 {
		return 0
	}
	if cachedTok < 0 {
		cachedTok = 0
	}
	if cachedTok > promptTok {
		cachedTok = promptTok
	}
	return promptTok - cachedTok
}

func (m *gatewayMetrics) observeInferenceTimed(promptTok, complTok, cachedTok, cacheCreateTok int, finishReason string, dur, ttft time.Duration) {
	m.observeInferenceTimedAt(localityUnknown, promptTok, complTok, cachedTok, cacheCreateTok, finishReason, dur, ttft)
}

func (m *gatewayMetrics) observeInferenceTimedAt(loc servingLocality, promptTok, complTok, cachedTok, cacheCreateTok int, finishReason string, dur, ttft time.Duration) {
	m.observeInferenceTimedDetail(loc, promptTok, complTok, cachedTok, cacheCreateTok, finishReason, dur, ttft, perfDetail{})
}

func (m *gatewayMetrics) observeInferenceTimedDetail(loc servingLocality, promptTok, complTok, cachedTok, cacheCreateTok int, finishReason string, dur, ttft time.Duration, detail perfDetail) {
	if m == nil {
		return
	}
	if finishReason == "" {
		finishReason = "unknown"
	}
	m.recordPerf(loc, promptTok, complTok, cachedTok, finishReason, dur, ttft, detail)
	m.inferenceMu.Lock()
	var rh *regimeLatencyHists
	if detail.src.synthetic {
		m.inferSyntheticTurns++
	} else {
		rh = m.regimeHistsLocked(cacheobs.RegimeForTokens(cachedTok, promptTok))
	}
	if m.inferReqs == nil {
		m.inferReqs = map[string]uint64{}
	}
	if m.inferE2EHist == nil { // a directly-constructed metrics (no newGatewayMetrics)
		m.inferTTFTHist = newLatencyCounter()
		m.inferTPOTHist = newLatencyCounter()
		m.inferE2EHist = newLatencyCounter()
	}
	m.inferReqs[finishReason]++
	m.observeInferenceTokenCountsLocked(promptTok, complTok)
	if promptTok > 0 {
		m.inferPromptTokens += uint64(promptTok)
	}
	if complTok > 0 {
		m.inferComplTokens += uint64(complTok)
	}
	if cachedTok > 0 {
		m.inferCachedTokens += uint64(cachedTok)
		m.inferCachedHits++ // this turn got a provider prompt-cache READ
	}
	if cacheCreateTok > 0 {
		m.inferCacheCreationTokens += uint64(cacheCreateTok) // this turn WROTE the provider cache
	}
	m.observeByClientLocked(detail.src, promptTok, cachedTok)
	if dur > 0 {
		m.inferDecodeSecs += dur.Seconds()
	}
	if rh != nil {
		m.inferE2EHist.observe(dur.Seconds())
		rh.e2e.observe(dur.Seconds())
	}
	if ttft > 0 && dur > 0 {
		pre := ttft
		if pre > dur {
			pre = dur
		}
		m.inferPrefillSecs += pre.Seconds()
		m.inferTTFTTurns++
		// ttft distribution: only the streamed turns whose prefill boundary is observable.
		if rh != nil {
			m.inferTTFTHist.observe(pre.Seconds())
			rh.ttft.observe(pre.Seconds())
		}
		if n := prefilledPromptTokens(promptTok, cachedTok); n > 0 {
			m.inferPrefillPromptTokens += uint64(n)
		}
		decodeSecs := (dur - pre).Seconds()
		m.inferMeasuredDecodeSecs += decodeSecs
		if complTok > 0 {
			m.inferMeasuredComplTokens += uint64(complTok)
			if rh != nil {
				m.inferTPOTHist.observe(decodeSecs / float64(complTok))
				rh.tpot.observe(decodeSecs / float64(complTok))
			}
		}
	}
	m.inferenceMu.Unlock()
	readTok := max(cachedTok, 0)
	uncachedTok := saturatingTokenSum(promptTok, cacheCreateTok)
	if readTok == 0 && detail.kvCacheN > 0 {
		readTok = min(detail.kvCacheN, max(promptTok, 0))
		uncachedTok = saturatingTokenSum(promptTok-readTok, cacheCreateTok)
	}
	residentPromptTok := saturatingTokenSum(uncachedTok, readTok)
	m.observeDeadlineTiming(residentPromptTok, residentPromptTok-uncachedTok, complTok, dur, ttft)
}

// saturatingTokenSum adds the positive token counts, saturating at MaxInt.
func saturatingTokenSum(counts ...int) int {
	sum := 0
	for _, tokens := range counts {
		if tokens <= 0 {
			continue
		}
		if sum > math.MaxInt-tokens {
			return math.MaxInt
		}
		sum += tokens
	}
	return sum
}

// regimeLatencyHists is one cache regime's TTFT / TPOT / e2e histograms (#5630).
type regimeLatencyHists struct {
	ttft, tpot, e2e *latencyCounter
}

func (m *gatewayMetrics) regimeHistsLocked(regime string) *regimeLatencyHists {
	if m.inferRegimeHists == nil {
		m.inferRegimeHists = make(map[string]*regimeLatencyHists, len(cacheobs.Regimes))
	}
	h := m.inferRegimeHists[regime]
	if h == nil {
		h = &regimeLatencyHists{ttft: newLatencyCounter(), tpot: newLatencyCounter(), e2e: newLatencyCounter()}
		m.inferRegimeHists[regime] = h
	}
	return h
}

func cacheCreationSpanLabel(cacheCreateTok int, upgraded, messagePrefix bool) string {
	if cacheCreateTok <= 0 {
		return "none"
	}
	if !upgraded {
		return "head_5m"
	}
	if messagePrefix {
		return "message_prefix_1h"
	}
	return "head_1h"
}

func (m *gatewayMetrics) recordCacheCreationTierSplit(cacheCreateTok int, upgraded, messagePrefix bool) {
	if m == nil || cacheCreateTok <= 0 {
		return
	}
	m.inferenceMu.Lock()
	defer m.inferenceMu.Unlock()
	n := uint64(cacheCreateTok)
	m.inferCacheCreationTokensTierObserved += n
	if !upgraded {
		return
	}
	m.inferCacheCreationTokensUpgraded += n
	if messagePrefix {
		m.inferCacheCreationTokensMessagePrefix += n
	} else {
		m.inferCacheCreationTokensHeadOnly += n
	}
}

func (s *Server) observePlannerRequestMemory() {
	if s == nil || s.metrics == nil || s.planner == nil {
		return
	}
	reporter, ok := s.planner.(agent.RequestMemoryReporter)
	if !ok {
		return
	}
	s.metrics.observeRequestMemory(reporter.RequestMemoryStats())
}

func (m *gatewayMetrics) observeRequestMemory(st agent.RequestMemoryStats) {
	if m == nil || !st.Observed {
		return
	}
	backend := defaultBackendLabel(st.Backend)
	planRows := requestMemoryPlanByClassScopeDType(st.MemoryPlan)
	fitRows := requestMemoryFitRows(st.MemoryPlan, st.Capacities, st.HeadroomRatio)

	m.reqMemoryMu.Lock()
	if m.reqMemoryObserved == nil {
		m.reqMemoryObserved = map[string]uint64{}
	}
	if m.reqMemoryPlan == nil {
		m.reqMemoryPlan = map[requestMemoryMetricKey]*requestMemoryMetricStats{}
	}
	if m.reqMemoryTokens == nil {
		m.reqMemoryTokens = map[requestMemoryTokenKey]*requestMemoryTokenStats{}
	}
	if m.reqMemoryFit == nil {
		m.reqMemoryFit = map[requestMemoryFitKey]*requestMemoryFitStats{}
	}
	m.reqMemoryObserved[backend]++
	for _, row := range planRows {
		k := requestMemoryMetricKey{backend: backend, class: row.Class, scope: row.Scope, dtype: row.DType}
		st := m.reqMemoryPlan[k]
		if st == nil {
			st = &requestMemoryMetricStats{}
			m.reqMemoryPlan[k] = st
		}
		st.observations++
		st.totalBytes = addPositiveInt64ToUint64(st.totalBytes, row.Bytes)
		if row.Bytes > st.highWaterBytes {
			st.highWaterBytes = row.Bytes
		}
	}
	m.observeRequestMemoryTokenLocked(backend, "prompt", st.PromptTokens)
	m.observeRequestMemoryTokenLocked(backend, "max_new", st.MaxNewTokens)
	m.observeRequestMemoryTokenLocked(backend, "planned", st.PlannedTokens)
	for _, row := range fitRows {
		k := requestMemoryFitKey{backend: backend, scope: row.Scope}
		st := m.reqMemoryFit[k]
		if st == nil {
			st = &requestMemoryFitStats{}
			m.reqMemoryFit[k] = st
		}
		st.observations++
		if row.WantBytes > st.wantHighWater {
			st.wantHighWater = row.WantBytes
		}
		if row.CapacityKnown && (!st.marginKnown || row.MarginBytes < st.marginLowWater) {
			st.marginKnown = true
			st.marginLowWater = row.MarginBytes
		}
	}
	m.reqMemoryMu.Unlock()
}

func (m *gatewayMetrics) observeRequestMemoryTokenLocked(backend, kind string, value int) {
	if value < 0 {
		return
	}
	k := requestMemoryTokenKey{backend: backend, kind: kind}
	st := m.reqMemoryTokens[k]
	if st == nil {
		st = &requestMemoryTokenStats{}
		m.reqMemoryTokens[k] = st
	}
	st.observations++
	st.total = addPositiveIntToUint64(st.total, value)
	if value > st.highWater {
		st.highWater = value
	}
}

func (c *latencyCounter) observe(seconds float64) {
	c.count++
	c.sum += seconds
	for i, le := range gatewayLatencyBuckets {
		if seconds <= le {
			c.buckets[i]++
		}
	}
}

// observeToolFilter records one tools/list projection after it is actually served.
func (m *gatewayMetrics) observeToolFilter(status MCPToolFilterStatus) {
	if m == nil || status.Mode != "active" || status.SavedBytes <= 0 || status.ToolsBefore <= status.ToolsAfter {
		return
	}
	m.toolFilterMu.Lock()
	defer m.toolFilterMu.Unlock()
	m.toolFilterEvents++
	m.toolFilterTools += uint64(status.ToolsBefore - status.ToolsAfter)
	m.toolFilterBytes += uint64(status.SavedBytes)
	m.toolFilterTokens += uint64((status.SavedBytes + estBytesPerToken - 1) / estBytesPerToken)
}

func (m *gatewayMetrics) toolFilterSnapshot() (events, tools, bytes, tokens uint64) {
	if m == nil {
		return 0, 0, 0, 0
	}
	m.toolFilterMu.Lock()
	defer m.toolFilterMu.Unlock()
	return m.toolFilterEvents, m.toolFilterTools, m.toolFilterBytes, m.toolFilterTokens
}

func (m *gatewayMetrics) observeStaleElide(reason string, elided, shedBytes, shedTokens int) {
	if m == nil {
		return
	}
	m.staleElideMu.Lock()
	defer m.staleElideMu.Unlock()
	if reason == agent.StaleReasonNone && elided > 0 && shedBytes > 0 {
		m.staleElideTurns++
		m.staleElideReads += uint64(elided)
		m.staleElideBytes += uint64(shedBytes)
		m.staleElideTokens += uint64(max(shedTokens, 0))
		return
	}
	if reason == "" {
		reason = "identity"
	}
	if m.staleElideBails == nil {
		m.staleElideBails = make(map[string]uint64)
	}
	m.staleElideBails[reason]++
}

func (m *gatewayMetrics) staleElideSnapshot() (turns, reads, bytes, tokens uint64, bails map[string]uint64) {
	if m == nil {
		return 0, 0, 0, 0, nil
	}
	m.staleElideMu.Lock()
	defer m.staleElideMu.Unlock()
	bails = make(map[string]uint64, len(m.staleElideBails))
	for reason, count := range m.staleElideBails {
		bails[reason] = count
	}
	return m.staleElideTurns, m.staleElideReads, m.staleElideBytes, m.staleElideTokens, bails
}
