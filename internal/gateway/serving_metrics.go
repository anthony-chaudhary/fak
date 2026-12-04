package gateway

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/internal/metrics"

	"github.com/anthony-chaudhary/fak/internal/strmatch"
)

// ServingMetricsEmitter returns rows in the normalized fak_serving_* schema.
// Implementations are deliberately pull-only from the renderer's point of view:
// scrape emitters can refresh from a vLLM/SGLang endpoint on their own cadence, while
// native emitters can be fed by the step loop as it runs.
type ServingMetricsEmitter interface {
	SnapshotServingMetrics() []ServingMetricRow
}

// ServingMetricLabels identify the worker that authored a serving signal. The
// worker and engine labels are required by issue #43; model is kept beside them
// because vLLM/SGLang expose per-model rows and dashboards commonly aggregate on it.
type ServingMetricLabels struct {
	Worker string
	Engine string
	Model  string
}

// ServingGauge is a Prometheus gauge value plus presence bit. A zero value may be
// a real sample, so Set distinguishes "0 was observed" from "not provided".
type ServingGauge struct {
	Value float64
	Set   bool
}

// ServingGaugeValue builds a present gauge.
func ServingGaugeValue(v float64) ServingGauge {
	return ServingGauge{Value: v, Set: true}
}

// ServingBucket is one histogram bucket. LE is the Prometheus "le" label value.
type ServingBucket struct {
	LE    string
	Value float64
}

// ServingHistogram carries a Prometheus histogram in normalized form. Bucket values
// are cumulative, matching Prometheus text exposition.
type ServingHistogram struct {
	Buckets []ServingBucket
	Sum     ServingGauge
	Count   ServingGauge
}

// Present reports whether the histogram has any samples to render.
func (h ServingHistogram) Present() bool {
	return len(h.Buckets) > 0 || h.Sum.Set || h.Count.Set
}

// ServingMetricRow is one worker's normalized serving telemetry row.
type ServingMetricRow struct {
	Labels             ServingMetricLabels
	TTFT               ServingHistogram
	TPOT               ServingHistogram
	ITL                ServingHistogram
	Goodput            ServingGauge
	Running            ServingGauge
	Waiting            ServingGauge
	KVUtilization      ServingGauge
	PrefixCacheHitRate ServingGauge
	// Token counters retain independently witnessed presence, including zero. Native
	// process-global cacheobs totals are not relabeled as worker/model counters here.
	// Adapted from vLLM v1 metrics/loggers.py and stats.py at
	// Copyright contributors to the vLLM project.
	PrefixCacheQueries ServingGauge
	PrefixCacheHits    ServingGauge
}

func (r ServingMetricRow) present() bool {
	return r.TTFT.Present() || r.TPOT.Present() || r.ITL.Present() ||
		r.Goodput.Set || r.Running.Set || r.Waiting.Set ||
		r.KVUtilization.Set || r.hasPrefixTelemetry()
}

func (r ServingMetricRow) hasPrefixTelemetry() bool {
	return r.PrefixCacheHitRate.Set || r.PrefixCacheQueries.Set || r.PrefixCacheHits.Set
}

// SetServingMetricsEmitters replaces the extra serving-metric emitters rendered
// onto /metrics. Passing none detaches every scrape/native external emitter.
func (s *Server) SetServingMetricsEmitters(emitters ...ServingMetricsEmitter) {
	if s == nil || s.metrics == nil {
		return
	}
	s.metrics.setServingMetricsEmitters(emitters...)
}

// withMetricsLocked runs fn against the Server's metrics registry under the serving
// lock, or does nothing when there is no registry to touch. It is the nil-safe
// install-a-host-injected-provider preamble every Set*MetricsProvider setter shares:
// those setters differ only in WHICH provider slot they fill, so the "safe on a nil
// Server, and the write is serialized against a concurrent scrape" contract is stated
// once here rather than re-derived per family.
func (s *Server) withMetricsLocked(fn func(*gatewayMetrics)) {
	if s == nil || s.metrics == nil {
		return
	}
	s.metrics.servingMu.Lock()
	fn(s.metrics)
	s.metrics.servingMu.Unlock()
}

// writeProvidedFamily appends one host-injected Prometheus family, read from its slot
// under the serving lock. slot names which provider to render. The provider's output is
// written VERBATIM — each provider owns its own schema and emits its own HELP/TYPE
// headers — so an empty string (a provider with nothing to report) adds nothing rather
// than an empty family block, and an unset provider adds nothing at all. Safe on a nil
// registry, which is the default `fak serve` shape.
func (m *gatewayMetrics) writeProvidedFamily(b *strings.Builder, slot func(*gatewayMetrics) func() string) {
	if m == nil {
		return
	}
	m.servingMu.Lock()
	fn := slot(m)
	m.servingMu.Unlock()
	if fn == nil {
		return
	}
	if text := fn(); text != "" {
		b.WriteString(text)
	}
}

func (m *gatewayMetrics) setServingMetricsEmitters(emitters ...ServingMetricsEmitter) {
	if m == nil {
		return
	}
	copied := append([]ServingMetricsEmitter(nil), emitters...)
	m.servingMu.Lock()
	m.servingEmitters = copied
	m.servingMu.Unlock()
}

func (m *gatewayMetrics) servingEmitterRows() []ServingMetricRow {
	if m == nil {
		return nil
	}
	m.servingMu.Lock()
	emitters := append([]ServingMetricsEmitter(nil), m.servingEmitters...)
	m.servingMu.Unlock()
	var rows []ServingMetricRow
	for _, emitter := range emitters {
		if emitter == nil {
			continue
		}
		for _, row := range emitter.SnapshotServingMetrics() {
			if row.present() {
				rows = append(rows, row)
			}
		}
	}
	return rows
}

func (s *Server) writeServingMetricsWithStats(b *strings.Builder, inf inferenceSnapshot, kvStats agent.KVMemoryStats, kvOK bool) {
	// fak_engine_*: the native continuous-batching cycle, step by step. It renders
	// beside the vLLM-shaped serving family it explains, independent of whether
	// that family has rows yet.
	s.writeEngineStepMetrics(b)
	if s == nil || b == nil || s.metrics == nil {
		return
	}
	var rows []ServingMetricRow
	if row, ok := s.nativeServingMetricRow(inf, kvStats, kvOK); ok {
		rows = append(rows, row)
	}
	rows = append(rows, s.metrics.servingEmitterRows()...)
	rows = mergeServingMetricRows(rows)
	if len(rows) == 0 {
		return
	}

	writeServingHistogramFamily(b, "fak_serving_time_to_first_token_seconds",
		"Time to first token, normalized onto the fak serving schema. Name aligns with vLLM time_to_first_token_seconds; labels identify worker, engine, and model.",
		rows, func(r ServingMetricRow) ServingHistogram { return r.TTFT })
	writeServingHistogramFamily(b, "fak_serving_time_per_output_token_seconds",
		"Time per output token, normalized onto the fak serving schema. Name aligns with vLLM time_per_output_token_seconds; labels identify worker, engine, and model.",
		rows, func(r ServingMetricRow) ServingHistogram { return r.TPOT })
	writeServingHistogramFamily(b, "fak_serving_inter_token_latency_seconds",
		"Inter-token latency, normalized onto the fak serving schema for engines that publish ITL separately from TPOT.",
		rows, func(r ServingMetricRow) ServingHistogram { return r.ITL })
	writeServingGaugeFamily(b, "fak_serving_goodput_requests_per_second",
		"Serving goodput in successful requests per second for the worker. Scrape emitters may derive this from upstream success-counter deltas; native emitters feed the same schema directly.",
		rows, func(r ServingMetricRow) ServingGauge { return r.Goodput })
	writeServingGaugeFamily(b, "fak_serving_num_requests_running",
		"Requests currently running on the serving worker. Name aligns with vLLM num_requests_running.",
		rows, func(r ServingMetricRow) ServingGauge { return r.Running })
	writeServingGaugeFamily(b, "fak_serving_num_requests_waiting",
		"Requests waiting in the serving worker queue. Name aligns with vLLM num_requests_waiting.",
		rows, func(r ServingMetricRow) ServingGauge { return r.Waiting })
	writeServingGaugeFamily(b, "fak_serving_kv_cache_usage_perc",
		"KV-cache utilization for the serving worker. Name aligns with vLLM kv_cache_usage_perc.",
		rows, func(r ServingMetricRow) ServingGauge { return r.KVUtilization })
	writeServingGaugeFamily(b, "fak_serving_prefix_cache_hit_rate",
		"Prefix-cache hit rate for the serving worker. Scrape emitters derive this from vLLM prefix_cache_hits / prefix_cache_queries counters when a direct hit-rate gauge is absent.",
		rows, func(r ServingMetricRow) ServingGauge { return r.PrefixCacheHitRate })
	writeServingCounterFamily(b, "fak_serving_prefix_cache_queries_total",
		"Observed prefix-cache queried tokens, not request events. Omitted without a token counter witness.",
		rows, func(r ServingMetricRow) ServingGauge { return r.PrefixCacheQueries })
	writeServingCounterFamily(b, "fak_serving_prefix_cache_hits_total",
		"Observed prefix-cache hit tokens, not request events. Omitted without a token counter witness.",
		rows, func(r ServingMetricRow) ServingGauge { return r.PrefixCacheHits })
	if envEnabled("FAK_GATEWAY_SERVING_QUANTILES") {
		writeServingTTFTQuantiles(b, rows)
	}
}

func servingHistogramQuantile(h ServingHistogram, q float64) (float64, bool) {
	if len(h.Buckets) == 0 {
		return 0, false
	}
	buckets := make([]HistogramBucket, 0, len(h.Buckets))
	for _, b := range h.Buckets {
		bound := math.Inf(1)
		if b.LE != "+Inf" && b.LE != "+inf" {
			v, err := strconv.ParseFloat(b.LE, 64)
			if err != nil {
				continue
			}
			bound = v
		}
		buckets = append(buckets, HistogramBucket{Bound: bound, Count: b.Value})
	}
	return HistQuantile(buckets, q)
}

func writeServingTTFTQuantiles(b *strings.Builder, rows []ServingMetricRow) {
	var emitted bool
	for _, row := range rows {
		for _, spec := range []struct {
			label string
			q     float64
		}{{"0.5", 0.5}, {"0.99", 0.99}} {
			v, ok := servingHistogramQuantile(row.TTFT, spec.q)
			if !ok {
				continue
			}
			if !emitted {
				writeHelpType(b, "fak_serving_time_to_first_token_quantile_seconds", "Estimated TTFT quantiles from normalized serving histograms.", "gauge")
				emitted = true
			}
			fmt.Fprintf(b, "fak_serving_time_to_first_token_quantile_seconds{%s,quantile=\"%s\"} %s\n", servingLabels(row.Labels), spec.label, promFloat(v))
		}
	}
}

func (s *Server) nativeServingMetricRow(inf inferenceSnapshot, kvStats agent.KVMemoryStats, kvOK bool) (ServingMetricRow, bool) {
	row := ServingMetricRow{
		Labels: ServingMetricLabels{
			Worker: "local",
			Engine: s.engineID,
			Model:  s.model,
		},
	}
	var ok bool
	if inf.ttftHist.count > 0 {
		row.TTFT = servingHistogramFromLatencySnapshot(inf.ttftHist)
		ok = true
	}
	if inf.tpotHist.count > 0 {
		row.TPOT = servingHistogramFromLatencySnapshot(inf.tpotHist)
		row.ITL = row.TPOT
		ok = true
	}
	turns := inferenceTurnCount(inf)
	if inf.decodeSecs > 0 && turns > 0 {
		row.Goodput = ServingGaugeValue(float64(turns) / inf.decodeSecs)
		ok = true
	}

	s.admissionMu.RLock()
	admission := s.admissionCtl
	s.admissionMu.RUnlock()
	if admission != nil {
		st := admission.Stats()
		row.Running = ServingGaugeValue(float64(st.Running))
		row.Waiting = ServingGaugeValue(float64(st.Waiting))
		ok = true
	}

	if kvOK {
		if util, okUtil := nativeKVUtilization(kvStats); okUtil {
			row.KVUtilization = ServingGaugeValue(util)
			ok = true
		}
	}
	if ok {
		if kv := cacheobs.Default.Snapshot(); kv.Turns > 0 {
			row.PrefixCacheHitRate = ServingGaugeValue(kv.ReuseRatio)
		}
	}
	return row, ok && row.present()
}

func nativeKVUtilization(st agent.KVMemoryStats) (float64, bool) {
	if !st.CapacityKnown {
		return 0, false
	}
	denom := st.FitBudgetBytes
	if denom <= 0 {
		denom = st.CapacityTotalBytes
	}
	if denom <= 0 {
		return 0, false
	}
	util := float64(st.ResidentBytes) / float64(denom)
	if util < 0 {
		util = 0
	}
	return util, true
}

func inferenceTurnCount(inf inferenceSnapshot) uint64 {
	var turns uint64
	for _, n := range inf.reqs {
		turns += n
	}
	return turns
}

func mergeServingMetricRows(rows []ServingMetricRow) []ServingMetricRow {
	type keyed struct {
		key string
		row ServingMetricRow
	}
	merged := make(map[string]*ServingMetricRow)
	order := make([]keyed, 0, len(rows))
	for _, row := range rows {
		row.Labels = normalizeServingLabels(row.Labels)
		if !row.present() {
			continue
		}
		key := servingLabelKey(row.Labels)
		dst := merged[key]
		if dst == nil {
			cp := row
			merged[key] = &cp
			order = append(order, keyed{key: key, row: cp})
			continue
		}
		mergeServingMetricRow(dst, row)
	}
	out := make([]ServingMetricRow, 0, len(order))
	for _, item := range order {
		out = append(out, *merged[item.key])
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := servingLabelKey(out[i].Labels), servingLabelKey(out[j].Labels)
		return a < b
	})
	return out
}

func mergeServingMetricRow(dst *ServingMetricRow, src ServingMetricRow) {
	if src.TTFT.Present() {
		dst.TTFT = src.TTFT
	}
	if src.TPOT.Present() {
		dst.TPOT = src.TPOT
	}
	if src.ITL.Present() {
		dst.ITL = src.ITL
	}
	if src.Goodput.Set {
		dst.Goodput = src.Goodput
	}
	if src.Running.Set {
		dst.Running = src.Running
	}
	if src.Waiting.Set {
		dst.Waiting = src.Waiting
	}
	if src.KVUtilization.Set {
		dst.KVUtilization = src.KVUtilization
	}
	// Keep all prefix signals from one source; never manufacture a counter pair
	// (or retain a stale ratio) by combining two emitters' partial observations.
	if src.hasPrefixTelemetry() {
		dst.PrefixCacheHitRate = src.PrefixCacheHitRate
		dst.PrefixCacheQueries = src.PrefixCacheQueries
		dst.PrefixCacheHits = src.PrefixCacheHits
	}
}

func writeServingHistogramFamily(b *strings.Builder, name, help string, rows []ServingMetricRow, pick func(ServingMetricRow) ServingHistogram) {
	writeHelpType(b, name, help, "histogram")
	for _, row := range rows {
		h := pick(row)
		if !h.Present() {
			continue
		}
		labels := servingLabels(row.Labels)
		for _, bucket := range sortedServingBuckets(h.Buckets) {
			fmt.Fprintf(b, "%s_bucket{%s,le=\"%s\"} %s\n", name, labels, promQuote(bucket.LE), promFloat(bucket.Value))
		}
		if h.Sum.Set {
			fmt.Fprintf(b, "%s_sum{%s} %s\n", name, labels, promFloat(h.Sum.Value))
		}
		if h.Count.Set {
			fmt.Fprintf(b, "%s_count{%s} %s\n", name, labels, promFloat(h.Count.Value))
		}
	}
}

func writeServingGaugeFamily(b *strings.Builder, name, help string, rows []ServingMetricRow, pick func(ServingMetricRow) ServingGauge) {
	writeHelpType(b, name, help, "gauge")
	for _, row := range rows {
		g := pick(row)
		if !g.Set {
			continue
		}
		fmt.Fprintf(b, "%s{%s} %s\n", name, servingLabels(row.Labels), promFloat(g.Value))
	}
}

func writeServingCounterFamily(b *strings.Builder, name, help string, rows []ServingMetricRow, pick func(ServingMetricRow) ServingGauge) {
	writeHelpType(b, name, help, "counter")
	for _, row := range rows {
		value := pick(row)
		if value.Set {
			fmt.Fprintf(b, "%s{%s} %s\n", name, servingLabels(row.Labels), promFloat(value.Value))
		}
	}
}

func servingHistogramFromLatencySnapshot(s latencySnapshot) ServingHistogram {
	var h ServingHistogram
	for i, le := range gatewayLatencyBuckets {
		var v uint64
		if i < len(s.buckets) {
			v = s.buckets[i]
		}
		h.Buckets = append(h.Buckets, ServingBucket{LE: promFloat(le), Value: float64(v)})
	}
	h.Buckets = append(h.Buckets, ServingBucket{LE: "+Inf", Value: float64(s.count)})
	h.Sum = ServingGaugeValue(s.sum)
	h.Count = ServingGaugeValue(float64(s.count))
	return h
}

func (h *ServingHistogram) observeSeconds(seconds float64) {
	if seconds < 0 {
		return
	}
	for _, le := range gatewayLatencyBuckets {
		v := 0.0
		if seconds <= le {
			v = 1
		}
		h.addBucket(promFloat(le), v)
	}
	h.addBucket("+Inf", 1)
	h.addSum(seconds)
	h.addCount(1)
}

func (h *ServingHistogram) addBucket(le string, v float64) {
	for i := range h.Buckets {
		if h.Buckets[i].LE == le {
			h.Buckets[i].Value += v
			return
		}
	}
	h.Buckets = append(h.Buckets, ServingBucket{LE: le, Value: v})
}

func (h *ServingHistogram) addSum(v float64) {
	h.Sum = ServingGaugeValue(h.Sum.Value + v)
}

func (h *ServingHistogram) addCount(v float64) {
	h.Count = ServingGaugeValue(h.Count.Value + v)
}

func sortedServingBuckets(in []ServingBucket) []ServingBucket {
	out := append([]ServingBucket(nil), in...)
	sort.Slice(out, func(i, j int) bool {
		if out[i].LE == "+Inf" {
			return false
		}
		if out[j].LE == "+Inf" {
			return true
		}
		fi, errI := strconv.ParseFloat(out[i].LE, 64)
		fj, errJ := strconv.ParseFloat(out[j].LE, 64)
		if errI == nil && errJ == nil && fi != fj {
			return fi < fj
		}
		return out[i].LE < out[j].LE
	})
	return out
}

func servingLabels(labels ServingMetricLabels) string {
	labels = normalizeServingLabels(labels)
	return fmt.Sprintf("worker=\"%s\",engine=\"%s\",model=\"%s\"",
		promQuote(labels.Worker), promQuote(labels.Engine), promQuote(labels.Model))
}

func normalizeServingLabels(labels ServingMetricLabels) ServingMetricLabels {
	labels.Worker = servingLabelOr(labels.Worker, "unknown")
	labels.Engine = servingLabelOr(labels.Engine, "unknown")
	labels.Model = servingLabelOr(labels.Model, "unknown")
	return labels
}

func servingLabelOr(v, fallback string) string {
	if v = strings.TrimSpace(v); v != "" {
		return v
	}
	return fallback
}

func servingLabelKey(labels ServingMetricLabels) string {
	labels = normalizeServingLabels(labels)
	return labels.Worker + "\x00" + labels.Engine + "\x00" + labels.Model
}

// ServingScrapeEmitter relabels a ridden vLLM/SGLang Prometheus scrape into the
// fak_serving_* schema. It does not fork engine internals: callers point it at the
// worker's existing /metrics endpoint, then attach the emitter to the gateway.
type ServingScrapeEmitter struct {
	labels ServingMetricLabels

	mu              sync.Mutex
	rows            []ServingMetricRow
	previousSuccess map[string]servingScrapeSuccess
	resolved        map[string]ServerMetricResolution
}

var defaultServingMetricsHTTPClient = &http.Client{Timeout: 10 * time.Second}

func NewServingScrapeEmitter(labels ServingMetricLabels) *ServingScrapeEmitter {
	return &ServingScrapeEmitter{
		labels:          labels,
		previousSuccess: map[string]servingScrapeSuccess{},
	}
}

func (e *ServingScrapeEmitter) Scrape(ctx context.Context, endpoint string) error {
	return e.ScrapeWithClient(ctx, defaultServingMetricsHTTPClient, endpoint)
}

func (e *ServingScrapeEmitter) ScrapeWithClient(ctx context.Context, client *http.Client, endpoint string) error {
	resolved, _, err := DiscoverMetricsEndpoint([]DiscoveryRung{
		{Name: "explicit", Find: func() (string, bool) { return endpoint, endpoint != "" }},
		{Name: "env", Find: func() (string, bool) {
			v := strings.TrimSpace(os.Getenv("FAK_GATEWAY_METRICS_ENDPOINT"))
			return v, v != ""
		}},
	})
	if err != nil {
		return err
	}
	endpoint = resolved
	if client == nil {
		client = defaultServingMetricsHTTPClient
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("gateway: serving metrics scrape %s returned HTTP %d", endpoint, resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxTranscriptBody))
	if err != nil {
		return err
	}
	return e.IngestPrometheusAt(string(body), time.Now())
}

func (e *ServingScrapeEmitter) IngestPrometheus(text string) error {
	return e.IngestPrometheusAt(text, time.Now())
}

func (e *ServingScrapeEmitter) IngestPrometheusAt(text string, at time.Time) error {
	if e == nil {
		return nil
	}
	rows := map[string]*ServingMetricRow{}
	counters := map[string]*servingScrapeCounters{}
	scraped := map[string]ServerMetricSample{}
	sc := bufio.NewScanner(strings.NewReader(text))
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		sample, ok := parsePromSample(sc.Text())
		if !ok {
			continue
		}
		if strings.HasSuffix(sample.name, "_total") {
			scraped[strings.TrimSuffix(sample.name, "_total")] = ServerMetricSample{Kind: ServerMetricCounter, Value: sample.value}
		} else {
			scraped[sample.name] = ServerMetricSample{Kind: ServerMetricGauge, Value: sample.value}
		}
		labels := servingLabelsForPromSample(e.labels, sample.labels)
		key := servingLabelKey(labels)
		row := rows[key]
		if row == nil {
			rows[key] = &ServingMetricRow{Labels: labels}
			row = rows[key]
		}
		counter := counters[key]
		if counter == nil {
			counters[key] = &servingScrapeCounters{}
			counter = counters[key]
		}
		applyServingPromSample(row, sample, counter)
	}
	if err := sc.Err(); err != nil {
		return err
	}
	for key, counter := range counters {
		row := rows[key]
		if counter.havePrefixQueries && !counter.invalidPrefixQueries {
			row.PrefixCacheQueries = ServingGaugeValue(counter.prefixQueries)
		}
		if counter.havePrefixHits && !counter.invalidPrefixHits {
			row.PrefixCacheHits = ServingGaugeValue(counter.prefixHits)
		}
		// A direct gauge may describe a different observation window. Preserve it;
		// derive a lifetime token ratio only when BOTH counters were observed.
		if !row.PrefixCacheHitRate.Set && row.PrefixCacheQueries.Set && row.PrefixCacheHits.Set && counter.prefixQueries > 0 {
			row.PrefixCacheHitRate = ServingGaugeValue(counter.prefixHits / counter.prefixQueries)
		}
	}

	resolved := ResolveServerMetrics(scraped)

	e.mu.Lock()
	defer e.mu.Unlock()
	e.resolved = resolved
	if e.previousSuccess == nil {
		e.previousSuccess = map[string]servingScrapeSuccess{}
	}
	for key, counter := range counters {
		if !counter.haveSuccess {
			continue
		}
		if previous, ok := e.previousSuccess[key]; ok && at.After(previous.at) && counter.successTotal >= previous.total {
			rows[key].Goodput = ServingGaugeValue((counter.successTotal - previous.total) / at.Sub(previous.at).Seconds())
		}
		e.previousSuccess[key] = servingScrapeSuccess{total: counter.successTotal, at: at}
	}
	e.rows = coalesceModelessServingRows(servingRowsFromMap(rows))
	return nil
}

func (e *ServingScrapeEmitter) SnapshotServingMetrics() []ServingMetricRow {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	rows := make([]ServingMetricRow, 0, len(e.rows))
	for _, row := range e.rows {
		if row.present() {
			rows = append(rows, row)
		}
	}
	return rows
}

func (e *ServingScrapeEmitter) ResolvedMetrics() map[string]ServerMetricResolution {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make(map[string]ServerMetricResolution, len(e.resolved))
	for k, v := range e.resolved {
		out[k] = v
	}
	return out
}

// NativeServingMetricsEmitter is the native step-loop seam for the same schema.
// The continuous-batching loop can feed these hooks directly when it owns exact
// TTFT/TPOT/queue/KV-util observations.
type NativeServingMetricsEmitter struct {
	mu  sync.Mutex
	row ServingMetricRow
}

func NewNativeServingMetricsEmitter(labels ServingMetricLabels) *NativeServingMetricsEmitter {
	return &NativeServingMetricsEmitter{row: ServingMetricRow{Labels: labels}}
}

func (e *NativeServingMetricsEmitter) ObserveTTFT(d time.Duration) {
	if e == nil || d < 0 {
		return
	}
	e.mu.Lock()
	e.row.TTFT.observeSeconds(d.Seconds())
	e.mu.Unlock()
}

func (e *NativeServingMetricsEmitter) ObserveTPOT(d time.Duration) {
	if e == nil || d < 0 {
		return
	}
	e.mu.Lock()
	e.row.TPOT.observeSeconds(d.Seconds())
	e.row.ITL.observeSeconds(d.Seconds())
	e.mu.Unlock()
}

func (e *NativeServingMetricsEmitter) ObserveITL(d time.Duration) {
	if e == nil || d < 0 {
		return
	}
	e.mu.Lock()
	e.row.ITL.observeSeconds(d.Seconds())
	e.mu.Unlock()
}

func (e *NativeServingMetricsEmitter) SetGoodputRequestsPerSecond(v float64) {
	if e == nil {
		return
	}
	e.mu.Lock()
	e.row.Goodput = ServingGaugeValue(v)
	e.mu.Unlock()
}

func (e *NativeServingMetricsEmitter) SetQueue(running, waiting int) {
	if e == nil {
		return
	}
	e.mu.Lock()
	e.row.Running = ServingGaugeValue(float64(running))
	e.row.Waiting = ServingGaugeValue(float64(waiting))
	e.mu.Unlock()
}

func (e *NativeServingMetricsEmitter) SetKVUtilization(v float64) {
	if e == nil {
		return
	}
	e.mu.Lock()
	e.row.KVUtilization = ServingGaugeValue(v)
	e.mu.Unlock()
}

func (e *NativeServingMetricsEmitter) SetPrefixCacheHitRate(v float64) {
	if e == nil {
		return
	}
	e.mu.Lock()
	e.row.PrefixCacheHitRate = ServingGaugeValue(v)
	e.mu.Unlock()
}

func (e *NativeServingMetricsEmitter) SnapshotServingMetrics() []ServingMetricRow {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if !e.row.present() {
		return nil
	}
	return []ServingMetricRow{e.row}
}

type promSample struct {
	name   string
	labels map[string]string
	value  float64
}

type servingScrapeCounters struct {
	successTotal         float64
	haveSuccess          bool
	prefixHits           float64
	prefixQueries        float64
	havePrefixHits       bool
	havePrefixQueries    bool
	invalidPrefixHits    bool
	invalidPrefixQueries bool
}

type servingScrapeSuccess struct {
	total float64
	at    time.Time
}

func servingLabelsForPromSample(defaults ServingMetricLabels, labels map[string]string) ServingMetricLabels {
	out := defaults
	if out.Worker == "" {
		out.Worker = strmatch.FirstNonBlank(labels["worker"], labels["worker_id"], labels["instance"])
	}
	if out.Engine == "" {
		out.Engine = strmatch.FirstNonBlank(labels["engine"], labels["engine_name"])
	}
	if out.Model == "" {
		out.Model = strmatch.FirstNonBlank(labels["model_name"], labels["model"], labels["served_model_name"])
	}
	return out
}

func servingRowsFromMap(rows map[string]*ServingMetricRow) []ServingMetricRow {
	out := make([]ServingMetricRow, 0, len(rows))
	for _, row := range rows {
		if row != nil && row.present() {
			out = append(out, *row)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		return servingLabelKey(out[i].Labels) < servingLabelKey(out[j].Labels)
	})
	return out
}

func coalesceModelessServingRows(rows []ServingMetricRow) []ServingMetricRow {
	type workerEngine struct {
		worker string
		engine string
	}
	target := map[workerEngine]int{}
	count := map[workerEngine]int{}
	for i, row := range rows {
		labels := normalizeServingLabels(row.Labels)
		if labels.Model == "unknown" {
			continue
		}
		key := workerEngine{worker: labels.Worker, engine: labels.Engine}
		target[key] = i
		count[key]++
	}

	drop := make([]bool, len(rows))
	for i, row := range rows {
		labels := normalizeServingLabels(row.Labels)
		if labels.Model != "unknown" {
			continue
		}
		key := workerEngine{worker: labels.Worker, engine: labels.Engine}
		if count[key] != 1 {
			continue
		}
		fillServingMetricRowGaps(&rows[target[key]], row)
		drop[i] = true
	}

	out := rows[:0]
	for i, row := range rows {
		if !drop[i] {
			out = append(out, row)
		}
	}
	return out
}

func fillServingMetricRowGaps(dst *ServingMetricRow, src ServingMetricRow) {
	if !dst.TTFT.Present() && src.TTFT.Present() {
		dst.TTFT = src.TTFT
	}
	if !dst.TPOT.Present() && src.TPOT.Present() {
		dst.TPOT = src.TPOT
	}
	if !dst.ITL.Present() && src.ITL.Present() {
		dst.ITL = src.ITL
	}
	if !dst.Goodput.Set && src.Goodput.Set {
		dst.Goodput = src.Goodput
	}
	if !dst.Running.Set && src.Running.Set {
		dst.Running = src.Running
	}
	if !dst.Waiting.Set && src.Waiting.Set {
		dst.Waiting = src.Waiting
	}
	if !dst.KVUtilization.Set && src.KVUtilization.Set {
		dst.KVUtilization = src.KVUtilization
	}
	if !dst.hasPrefixTelemetry() && src.hasPrefixTelemetry() {
		dst.PrefixCacheHitRate = src.PrefixCacheHitRate
		dst.PrefixCacheQueries = src.PrefixCacheQueries
		dst.PrefixCacheHits = src.PrefixCacheHits
	}
}

func parsePromSample(line string) (promSample, bool) {
	line = strings.TrimSpace(line)
	if line == "" || strings.HasPrefix(line, "#") {
		return promSample{}, false
	}
	nameEnd := strings.IndexAny(line, "{ \t")
	if nameEnd < 0 {
		return promSample{}, false
	}
	s := promSample{name: line[:nameEnd], labels: map[string]string{}}
	rest := strings.TrimSpace(line[nameEnd:])
	if strings.HasPrefix(rest, "{") {
		close := findPromLabelClose(rest)
		if close < 0 {
			return promSample{}, false
		}
		labels, ok := metrics.ParsePromLabels(rest[1:close])
		if !ok {
			return promSample{}, false
		}
		s.labels = labels
		rest = strings.TrimSpace(rest[close+1:])
	}
	fields := strings.Fields(rest)
	if len(fields) == 0 {
		return promSample{}, false
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return promSample{}, false
	}
	s.value = v
	return s, true
}

func findPromLabelClose(s string) int {
	escaped := false
	quoted := false
	for i, r := range s {
		if i == 0 {
			continue
		}
		switch {
		case escaped:
			escaped = false
		case r == '\\':
			escaped = true
		case r == '"':
			quoted = !quoted
		case r == '}' && !quoted:
			return i
		}
	}
	return -1
}

func applyServingPromSample(row *ServingMetricRow, sample promSample, counters *servingScrapeCounters) {
	base, suffix := promMetricBase(sample.name)
	if suffix == "_count" && strings.HasSuffix(base, "func_latency_seconds") && sample.labels["name"] == "generate_request" {
		counters.successTotal += sample.value
		counters.haveSuccess = true
		return
	}
	switch servingPromMetricKind(base) {
	case "ttft":
		applyPromHistogramSample(&row.TTFT, suffix, sample)
	case "tpot":
		applyPromHistogramSample(&row.TPOT, suffix, sample)
	case "itl":
		applyPromHistogramSample(&row.ITL, suffix, sample)
	case "running":
		row.Running = ServingGaugeValue(sample.value)
	case "waiting":
		row.Waiting = ServingGaugeValue(sample.value)
	case "kv_util":
		row.KVUtilization = ServingGaugeValue(sample.value)
	case "prefix_hit":
		row.PrefixCacheHitRate = ServingGaugeValue(sample.value)
	case "goodput":
		row.Goodput = ServingGaugeValue(sample.value)
	case "success_total":
		counters.successTotal += sample.value
		counters.haveSuccess = true
	case "prefix_hits":
		if sample.value < 0 || math.IsNaN(sample.value) || math.IsInf(sample.value, 0) || math.IsInf(counters.prefixHits+sample.value, 0) {
			counters.invalidPrefixHits = true
		} else {
			counters.prefixHits += sample.value
			counters.havePrefixHits = true
		}
	case "prefix_queries":
		if sample.value < 0 || math.IsNaN(sample.value) || math.IsInf(sample.value, 0) || math.IsInf(counters.prefixQueries+sample.value, 0) {
			counters.invalidPrefixQueries = true
		} else {
			counters.prefixQueries += sample.value
			counters.havePrefixQueries = true
		}
	}
}

func applyPromHistogramSample(h *ServingHistogram, suffix string, sample promSample) {
	switch suffix {
	case "_bucket":
		le := sample.labels["le"]
		if le != "" {
			h.addBucket(le, sample.value)
		}
	case "_sum":
		h.addSum(sample.value)
	case "_count":
		h.addCount(sample.value)
	}
}

func promMetricBase(name string) (base, suffix string) {
	for _, suffix := range []string{"_bucket", "_sum", "_count"} {
		if strings.HasSuffix(name, suffix) {
			return strings.TrimSuffix(name, suffix), suffix
		}
	}
	return name, ""
}

func servingPromMetricKind(base string) string {
	// External/connector counters describe different cache tiers. A suffix match
	// would add those populations into the local pair emitted by vLLM v1.
	metric := base[strings.LastIndex(base, ":")+1:]
	switch {
	case strings.HasSuffix(base, "time_to_first_token_seconds"):
		return "ttft"
	case strings.HasSuffix(base, "time_per_output_token_seconds"):
		return "tpot"
	case strings.HasSuffix(base, "inter_token_latency_seconds") || strings.HasSuffix(base, "itl_seconds"):
		return "itl"
	case strings.HasSuffix(base, "num_requests_running") ||
		strings.HasSuffix(base, "num_running_reqs") ||
		strings.HasSuffix(base, "num_running_requests"):
		return "running"
	case strings.HasSuffix(base, "num_requests_waiting") ||
		strings.HasSuffix(base, "num_queue_reqs") ||
		strings.HasSuffix(base, "num_waiting_reqs") ||
		strings.HasSuffix(base, "num_queued_requests"):
		return "waiting"
	case strings.HasSuffix(base, "gpu_cache_usage_perc") ||
		strings.HasSuffix(base, "kv_cache_usage_perc") ||
		strings.HasSuffix(base, "kv_cache_utilization") ||
		strings.HasSuffix(base, "token_usage"):
		return "kv_util"
	case strings.HasSuffix(base, "gpu_prefix_cache_hit_rate") ||
		strings.HasSuffix(base, "prefix_cache_hit_rate") ||
		strings.HasSuffix(base, "cache_hit_rate"):
		return "prefix_hit"
	case strings.HasSuffix(base, "goodput_requests_per_second") ||
		strings.HasSuffix(base, "request_goodput_requests_per_second"):
		return "goodput"
	case strings.HasSuffix(base, "request_success_total") ||
		strings.HasSuffix(base, "requests_success_total"):
		return "success_total"
	case metric == "prefix_cache_hits" || metric == "prefix_cache_hits_total" || metric == "fak_serving_prefix_cache_hits_total":
		return "prefix_hits"
	case metric == "prefix_cache_queries" || metric == "prefix_cache_queries_total" || metric == "fak_serving_prefix_cache_queries_total":
		return "prefix_queries"
	}
	return ""
}
