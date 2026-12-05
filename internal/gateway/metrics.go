package gateway

import (
	"errors"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compactcohere"
	"github.com/anthony-chaudhary/fak/internal/metrics"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
	"github.com/anthony-chaudhary/fak/internal/perfledger"
	"github.com/anthony-chaudhary/fak/internal/vcacheobserve"
	"github.com/anthony-chaudhary/fak/pkg/deadlineadmit"
)

var gatewayLatencyBuckets = []float64{
	0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1,
	0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 900, 1800,
}

type gatewayMetrics struct {
	nativePhases *nativeperf.ReceiptMetrics
	// requestOutcomes is a bounded, lossy memory-only terminal view.
	requestOutcomes    requestOutcomeStore
	featureActivations featureActivationMetrics
	start              time.Time
	inflight           int64
	featureProof       *FeatureProofCollector

	deadlineOnce          sync.Once
	deadlineEst           *deadlineadmit.Estimator
	warmPrefixOnce        sync.Once
	warmPrefix            *warmPrefixLedger
	deadlineResidencyOnce sync.Once
	deadlineResidency     *deadlineResidencyMemory

	mu         sync.Mutex
	http       map[httpMetricKey]*latencyCounter
	operations map[operationMetricKey]*latencyCounter

	inflightMu  sync.Mutex
	inflightReq map[uint64]inflightEntry
	inflightSeq uint64
	progressReg ProgressRegistry

	inferenceMu                           sync.Mutex
	inferReqs                             map[string]uint64 // finish_reason -> turns served
	inferPromptTokens                     uint64
	inferComplTokens                      uint64
	inferCachedTokens                     uint64
	inferCachedHits                       uint64 // served turns whose prompt got a provider cache READ (>0 cached tokens)
	inferSyntheticTurns                   uint64
	inferPromptTokensByClient             map[string]uint64
	inferCachedTokensByClient             map[string]uint64
	inferSelfHostedTurns                  uint64
	inferSelfHostedPromptTokens           uint64
	inferSelfHostedComplTokens            uint64
	inferVendorTurns                      uint64
	inferVendorPromptTokens               uint64
	inferVendorComplTokens                uint64
	inferCacheCreationTokens              uint64
	inferCacheCreationTokensUpgraded      uint64
	inferCacheCreationTokensTierObserved  uint64
	inferCacheCreationTokensHeadOnly      uint64
	inferCacheCreationTokensMessagePrefix uint64
	inferDecodeSecs                       float64
	inferPrefillSecs                      float64
	inferTTFTTurns                        uint64
	inferPrefillPromptTokens              uint64
	inferMeasuredDecodeSecs               float64
	inferMeasuredComplTokens              uint64
	inferTTFTHist                         *latencyCounter
	inferTPOTHist                         *latencyCounter
	inferE2EHist                          *latencyCounter
	inferInputTokenHist                   *tokenHistogram
	inferOutputTokenHist                  *tokenHistogram
	inferRegimeHists                      map[string]*regimeLatencyHists
	nativeExecutions                      map[string]nativeExecutionStats

	reqMemoryMu       sync.Mutex
	reqMemoryObserved map[string]uint64 // backend -> turns with an observed request plan
	reqMemoryPlan     map[requestMemoryMetricKey]*requestMemoryMetricStats
	reqMemoryTokens   map[requestMemoryTokenKey]*requestMemoryTokenStats
	reqMemoryFit      map[requestMemoryFitKey]*requestMemoryFitStats

	compactMu               sync.Mutex
	compactAttempts         map[string]uint64 // WITNESSED: outcome -> count: fired | bailed | off
	compactBailReasons      map[string]uint64 // WITNESSED: CompactReason* -> count (why a bail happened)
	compactDropped          uint64            // WITNESSED: whole messages stubbed out across all fires
	compactRestored         uint64            // WITNESSED: dropped messages restored via fak_context_restore
	compactShed             uint64            // WITNESSED: estimated tokens fak removed from the body across all fires
	compactCacheReads       uint64            // OBSERVED: sum of provider-reported cache_read on compacted turns
	compactLastCacheRd      float64           // OBSERVED: provider-reported cache_read on the MOST RECENT compacted turn
	compactAnchorStarved    uint64            // WITNESSED: under_budget bails whose protected prefix ALREADY exceeded the budget — the cache_control anchor swallowed the conversation so the lever structurally cannot fire (#1407). A subset of bailReasons[under_budget]; the signal that idle is NOT a benign short session.
	compactLastSuffixTokens uint64
	compactPeakSuffixTokens uint64
	compactThrashSessions   uint64
	compactSolvencyForced   uint64            // WITNESSED: fires the burst economics REFUSED that the context-solvency floor forced anyway (agent.CompactOutcome.SolvencyForced). A subset of attempts[fired]; these are deliberately unprofitable bursts bought to keep the session inside its window, so they must never be read as cache wins.
	uncachedTrimResults     uint64            // WITNESSED: oversized old tool_result bodies shrunk by the uncached-tail trim.
	uncachedTrimShed        uint64            // WITNESSED: estimated tokens removed by uncached-tail trim, folded into compactShed for fak attribution.
	ttlUpgrades             map[string]uint64 // WITNESSED: managed-cache 1h TTL upgrade attempts by outcome ("upgraded" | agent.TTLUpgradeReason*). Recorded only while the lever (--managed-cache / CacheTTL1H) is on, so a zero panel with the lever active means every head was ineligible — visible, not silent.
	placementAttempts       map[string]uint64 // WITNESSED: offensive cache-breakpoint placement attempts by outcome ("placed" | agent.BreakpointReason*). "placed" is the fak-authored slice — a breakpoint spliced onto a caller that sent none, so the provider cache_read it earns is fak-unlocked; "already_set" is the Claude-Code shape fak leaves alone (the client's cache, not fak's).
	anchorMon               *metrics.AnchorRefusalMonitor

	ctxViewMu      sync.Mutex
	ctxViewEvents  uint64
	ctxViewDropped uint64
	ctxViewShed    uint64

	toolPruneMu       sync.Mutex
	toolPruneTurns    uint64 // WITNESSED: turns where >=1 unreachable tool def was pruned from tools[]
	toolPruneCount    uint64 // WITNESSED: total tool defs removed across all prune turns
	toolPrunedPropose uint64 // WITNESSED: pruned tool names later proposed, deduped once per trace/tool

	deferMu               sync.Mutex
	deferFiredTurns       uint64 // WITNESSED: turns where the cold tool tail was deferred
	deferColdCount        uint64 // WITNESSED: total cold defs marked defer_loading across those turns
	deferColdNames        map[string]struct{}
	deferColdProposed     uint64
	deferStandDownTurns   uint64
	deferStandDownReasons map[string]uint64

	// Aggregate-only native tool-filter receipts; never descriptors, names, or schemas.
	toolFilterMu     sync.Mutex
	toolFilterEvents uint64
	toolFilterTools  uint64
	toolFilterBytes  uint64
	toolFilterTokens uint64

	// Aggregate-only stale-read elision receipts; never paths or content.
	staleElideMu     sync.Mutex
	staleElideTurns  uint64
	staleElideReads  uint64
	staleElideBytes  uint64
	staleElideTokens uint64
	staleElideBails  map[string]uint64

	toolRefMu        sync.Mutex
	toolRefTurns     uint64 // WITNESSED: turns where >=1 tool_reference block was converted to text
	toolRefConverted uint64 // WITNESSED: total tool_reference blocks converted across all sanitize turns

	emptyContentMu       sync.Mutex
	emptyContentTurns    uint64 // WITNESSED: turns where >=1 empty tool_result.content array was repaired
	emptyContentRepaired uint64 // WITNESSED: total empty content arrays backfilled across all repair turns

	resetShadowMu        sync.Mutex
	resetShadowReasons   map[string]uint64 // ResetReason -> compacted turns scored that way
	resetShadowRecommend uint64            // compacted turns whose SHADOW verdict was ShouldReset (acted on: none)
	resetShadowLastScore float64           // the most recent turn's 0..1 reset-pressure score

	harnessCoherence *harnessCoherenceMetrics

	routing *routingMetrics

	servingMu        sync.Mutex
	servingEmitters  []ServingMetricsEmitter
	harnessProvider  func() string
	logvaultProvider func() string

	oomMu       sync.Mutex
	inKernelOOM map[string]*inKernelOOMClassStats

	upstreamErrMu  sync.Mutex
	upstreamErrors map[string]uint64

	upstreamRetries uint64

	upstreamRetryWaitNS uint64

	upstreamAuthRefreshes map[string]uint64

	upstreamForbiddenRetries map[string]uint64

	softProgressStalls uint64

	softProgressStallElapsedNS uint64
	softProgressStallAttempt   uint64

	upstreamAccountFailovers map[string]uint64

	lastForbiddenDetail string

	servedInline uint64

	// toolCallIDs holds the tool-call id invariant counters (metrics_toolcall_id.go).
	toolCallIDs toolCallIDMetrics

	cacheBreakMu     sync.Mutex
	cacheBreakEvents []metrics.CacheBreakEvent

	vcacheMu           sync.Mutex
	vcacheTurns        []vcacheobserve.Turn
	vcacheTurnsDropped bool
	vcacheGovernor     *vcacheGovernorDecisionJournal
	vcacheWarmth       *vcacheWarmthDemotionJournal

	usageMu             sync.Mutex
	usageRecords        []UsageRecord
	usageOrdinals       map[string]uint64
	usageRecordsDropped bool

	perfMu             sync.Mutex
	perfRecords        []perfledger.Record
	perfRecordsDropped bool
	perfSink           atomic.Pointer[perfledger.Writer]
	phaseSink          atomic.Pointer[phaseLedgerWriter]
	perfServedBy       atomic.Pointer[perfledger.ServedBy]
	// requestPhases is the fak-request-phases/1 ring (request_phase_receipt.go).
	requestPhases    requestPhaseRing
	httpWriteTimeout atomic.Int64

	denyAllMu               sync.Mutex
	denyAllStops            uint64 // cumulative deny-all turns this session
	policyCanaryRollbacks   atomic.Uint64
	denyAllConsecutive      uint64 // consecutive deny-all turns ending the most recent served turn (reset by any non-deny-all turn)
	denyAllSameConsecutive  uint64 // consecutive deny-all turns proposing the IDENTICAL refused action (same tool+reason); re-seeded to 1 whenever the fingerprint changes, reset to 0 by any non-deny-all turn. The same-issue signal the guard Stop hook keys its give-up on — a varied session pins this at 1 and is never stopped.
	denyAllFingerprint      string // the fingerprint (denyAllFingerprint) of the most recent deny-all turn; the equality test that advances vs re-seeds denyAllSameConsecutive
	toolFeedbackTurns       uint64 // cumulative retryable tool-feedback turns (all proposed calls rejected as model-fixable feedback)
	toolFeedbackConsecutive uint64 // consecutive retryable tool-feedback turns ending the most recent served turn

	fakVerbCalls uint64

	scopeRefusalsMu sync.Mutex
	scopeRefusals   map[scopeRefusalKey]uint64

	toolCallParseMu sync.Mutex
	toolCallParse   map[toolCallParseKey]uint64
}

type scopeRefusalKey struct {
	scope      string
	routeClass string
}

func (m *gatewayMetrics) observeScopeRefusal(scope, routeClass string) {
	if scope == "" || routeClass == "" {
		return
	}
	m.scopeRefusalsMu.Lock()
	defer m.scopeRefusalsMu.Unlock()
	if m.scopeRefusals == nil {
		m.scopeRefusals = map[scopeRefusalKey]uint64{}
	}
	m.scopeRefusals[scopeRefusalKey{scope: scope, routeClass: routeClass}]++
}

func (m *gatewayMetrics) scopeRefusalSnapshot() map[scopeRefusalKey]uint64 {
	m.scopeRefusalsMu.Lock()
	defer m.scopeRefusalsMu.Unlock()
	snap := make(map[scopeRefusalKey]uint64, len(m.scopeRefusals))
	for k, v := range m.scopeRefusals {
		snap[k] = v
	}
	return snap
}

type toolCallParseKey struct {
	outcome string
	dialect string
	reason  string
}

// The closed outcome vocabulary of fak_gateway_toolcall_parse_total.
const (
	toolCallParseOutcomeFailClosed = "fail_closed"
	toolCallParseOutcomeLifted     = "lifted"
	toolCallParseOutcomeStructured = "structured"
)

func (m *gatewayMetrics) observeToolCallParse(outcome, dialect, reason string) {
	if m == nil || outcome == "" {
		return
	}
	m.toolCallParseMu.Lock()
	defer m.toolCallParseMu.Unlock()
	if m.toolCallParse == nil {
		m.toolCallParse = map[toolCallParseKey]uint64{}
	}
	m.toolCallParse[toolCallParseKey{outcome: outcome, dialect: dialect, reason: reason}]++
}

func (m *gatewayMetrics) toolCallParseSnapshot() map[toolCallParseKey]uint64 {
	if m == nil {
		return map[toolCallParseKey]uint64{}
	}
	m.toolCallParseMu.Lock()
	defer m.toolCallParseMu.Unlock()
	snap := make(map[toolCallParseKey]uint64, len(m.toolCallParse))
	for k, v := range m.toolCallParse {
		snap[k] = v
	}
	return snap
}

type inflightEntry struct {
	route       string
	start       time.Time
	prefProg    uint64
	decProg     uint64
	touched     int64
	prefTouched int64
	decTouched  int64
}

type httpMetricKey struct {
	route  string
	method string
	status string
}

type operationMetricKey struct {
	operation      string
	verdict        string
	reason         string
	refusalSubtype string
	disposition    string
	by             string // which adjudicator decided (forensics) — answers WHO refused, not just that it was refused
}

type requestMemoryMetricKey struct {
	backend string
	class   string
	scope   string
	dtype   string
}

type requestMemoryTokenKey struct {
	backend string
	kind    string
}

type requestMemoryFitKey struct {
	backend string
	scope   string
}

type inKernelOOMClassStats struct {
	count           uint64
	failedBytes     uint64
	lastFailedBytes uint64
	lastSite        string
}

type requestMemoryMetricStats struct {
	observations   uint64
	totalBytes     uint64
	highWaterBytes int64
}

type requestMemoryTokenStats struct {
	observations uint64
	total        uint64
	highWater    int
}

type requestMemoryFitStats struct {
	observations   uint64
	wantHighWater  int64
	marginLowWater int64
	marginKnown    bool
}

type latencyCounter struct {
	count   uint64
	sum     float64
	buckets []uint64
}

type nativeExecutionStats struct {
	requests        uint64
	prefillSeconds  float64
	decodeSeconds   float64
	promptTokens    uint64
	generatedTokens uint64
	cachedTokens    uint64
}

func newGatewayMetrics(now time.Time) *gatewayMetrics {
	proof, _ := NewFeatureProofCollector(DefaultFeatureProofCapacity)
	return &gatewayMetrics{
		featureProof:             proof,
		start:                    now,
		http:                     map[httpMetricKey]*latencyCounter{},
		operations:               map[operationMetricKey]*latencyCounter{},
		inflightReq:              map[uint64]inflightEntry{},
		compactAttempts:          map[string]uint64{},
		compactBailReasons:       map[string]uint64{},
		ttlUpgrades:              map[string]uint64{},
		placementAttempts:        map[string]uint64{},
		anchorMon:                metrics.NewAnchorRefusalMonitor(metrics.AnchorRefusalThresholds{}),
		reqMemoryObserved:        map[string]uint64{},
		reqMemoryPlan:            map[requestMemoryMetricKey]*requestMemoryMetricStats{},
		reqMemoryTokens:          map[requestMemoryTokenKey]*requestMemoryTokenStats{},
		reqMemoryFit:             map[requestMemoryFitKey]*requestMemoryFitStats{},
		inKernelOOM:              map[string]*inKernelOOMClassStats{},
		upstreamErrors:           map[string]uint64{},
		upstreamAuthRefreshes:    map[string]uint64{},
		upstreamForbiddenRetries: map[string]uint64{},
		upstreamAccountFailovers: map[string]uint64{},
		harnessCoherence:         newHarnessCoherenceMetrics(compactcohere.DefaultProviderCacheTTL),
		routing:                  newRoutingMetrics(),
		vcacheGovernor:           newVCacheGovernorDecisionJournal(),
		vcacheWarmth:             newVCacheWarmthDemotionJournal(),
		inferTTFTHist:            newLatencyCounter(),
		inferTPOTHist:            newLatencyCounter(),
		inferE2EHist:             newLatencyCounter(),
		inferInputTokenHist:      newTokenHistogram(defaultTokenHistogramMax),
		inferOutputTokenHist:     newTokenHistogram(defaultTokenHistogramMax),
		nativeExecutions:         map[string]nativeExecutionStats{},
	}
}

func (m *gatewayMetrics) nativeExecutionSnapshot() map[string]nativeExecutionStats {
	if m == nil {
		return nil
	}
	m.inferenceMu.Lock()
	defer m.inferenceMu.Unlock()
	out := make(map[string]nativeExecutionStats, len(m.nativeExecutions))
	for path, stats := range m.nativeExecutions {
		out[path] = stats
	}
	return out
}

func upstreamErrorKind(err error) string {
	if err == nil {
		return ""
	}
	var stalled *agent.UpstreamStalledError
	if errors.As(err, &stalled) {
		return "stalled"
	}
	var oom *agent.InKernelOOMError
	var capErr *agent.InKernelCapacityError
	if errors.As(err, &oom) || errors.As(err, &capErr) {
		return "oom"
	}
	var ue *agent.UpstreamUnreachableError
	if errors.As(err, &ue) {
		return "unreachable"
	}
	var ir *agent.UpstreamIdleResetError
	if errors.As(err, &ir) {
		return "idle_reset"
	}
	var se *agent.UpstreamStatusError
	if errors.As(err, &se) {
		switch se.Status {
		case http.StatusTooManyRequests:
			return "rate_limited"
		case http.StatusUnauthorized:
			return "auth"
		case http.StatusForbidden:
			return "forbidden"
		case 529: // Anthropic "Overloaded" — a PROVIDER-capacity storm, distinct on /metrics
			return "overloaded"
		}
		if se.Status >= 400 && se.Status < 500 {
			return "status_4xx"
		}
		return "status_5xx"
	}
	var bfo *model.BackendForwardOperationError
	if errors.As(err, &bfo) {
		return "device_stage"
	}
	if transientTransportError(err) {
		return "transport"
	}
	return "other"
}

func inKernelOOMObservation(err error) (class string, bytes uint64, site string, ok bool) {
	var oom *agent.InKernelOOMError
	if errors.As(err, &oom) {
		if oom.Bytes > 0 {
			bytes = uint64(oom.Bytes)
		}
		return oomClassLabel(string(oom.Class)), bytes, strings.TrimSpace(oom.Site), true
	}
	var capErr *agent.InKernelCapacityError
	if errors.As(err, &capErr) {
		if capErr.Want > 0 {
			bytes = uint64(capErr.Want)
		}
		return oomClassLabel(string(capErr.Class)), bytes, strings.TrimSpace(capErr.Site), true
	}
	return "", 0, "", false
}

func oomClassLabel(class string) string {
	class = strings.TrimSpace(class)
	if class == "" {
		return "unknown"
	}
	return class
}

const cacheTTLUpgradePlacedAndUpgraded = "placed_and_upgraded"

func estimatedTokensFromBytes(n int) uint64 {
	if n <= 0 {
		return 0
	}
	return uint64(n / 4)
}

type adjudicationOutcomeSignal int

const (
	adjudicationOutcomeReset adjudicationOutcomeSignal = iota
	adjudicationOutcomeDenyAll
	adjudicationOutcomeToolFeedback
)

var sessionRunStates = []string{"running", "throttled", "paused", "draining", "stopped"}

var sessionEnvelopeRefusalReasonOrder = []string{
	"TIME_BUDGET_EXHAUSTED",
	"BUDGET_SPEND_EXHAUSTED",
	"THROUGHPUT_BELOW_FLOOR",
}

var sessionEnvelopeRefusalReasons = map[string]bool{
	"TIME_BUDGET_EXHAUSTED":  true,
	"BUDGET_SPEND_EXHAUSTED": true,
	"THROUGHPUT_BELOW_FLOOR": true,
}

func (m *gatewayMetrics) recordCompactionRestore(count int) {
	if m == nil || count <= 0 {
		return
	}
	m.compactMu.Lock()
	m.compactRestored += uint64(count)
	m.compactMu.Unlock()
}

func (s *Server) recordCompactionRestore(count int) {
	if s != nil && s.metrics != nil {
		s.metrics.recordCompactionRestore(count)
	}
}

func defaultBackendLabel(backend string) string {
	backend = strings.TrimSpace(backend)
	if backend == "" {
		return "unknown"
	}
	return backend
}

func addPositiveSignedToUint64[T ~int | ~int64](total uint64, value T) uint64 {
	if value <= 0 {
		return total
	}
	v := uint64(value)
	if ^uint64(0)-total < v {
		return ^uint64(0)
	}
	return total + v
}

func addPositiveInt64ToUint64(total uint64, value int64) uint64 {
	return addPositiveSignedToUint64(total, value)
}

func addPositiveIntToUint64(total uint64, value int) uint64 {
	return addPositiveSignedToUint64(total, value)
}

func newLatencyCounter() *latencyCounter {
	return &latencyCounter{buckets: make([]uint64, len(gatewayLatencyBuckets))}
}
