package gateway

import (
	"fmt"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func (s *Server) kvMemoryStatsOnce() (agent.KVMemoryStats, bool) {
	if s == nil || s.planner == nil {
		return agent.KVMemoryStats{}, false
	}
	reporter, ok := s.planner.(agent.KVMemoryReporter)
	if !ok {
		return agent.KVMemoryStats{}, false
	}
	s.kvStatsMu.Lock()
	if s.kvStatsValid && time.Since(s.kvStatsAt) < kvStatsCacheTTL {
		st := s.kvStatsCache
		s.kvStatsMu.Unlock()
		return st, true
	}
	s.kvStatsMu.Unlock()
	st := reporter.KVMemoryStats()
	s.kvStatsMu.Lock()
	s.kvStatsCache = st
	s.kvStatsAt = time.Now()
	s.kvStatsValid = true
	s.kvStatsMu.Unlock()
	return st, true
}

func (s *Server) writeKVMemoryMetricsWithStats(b *strings.Builder, st agent.KVMemoryStats, ok bool) {
	if s == nil || !ok {
		return
	}
	class := strings.TrimSpace(st.MemoryClass)
	if class == "" {
		class = "kv_cache"
	}
	scope := strings.TrimSpace(st.Scope)
	if scope == "" {
		scope = "host"
	}
	backend := defaultBackendLabel(st.Backend)
	labels := fmt.Sprintf("class=\"%s\",scope=\"%s\",backend=\"%s\"", promQuote(class), promQuote(scope), promQuote(backend))
	dtype := modelLoadDType(st.DType)
	enabled := 0
	if st.Enabled {
		enabled = 1
	}
	writeHelpType(b, "fak_gateway_kv_memory_enabled", "Whether a local reusable KV prefix cache is active for this planner. Proxy/mock planners emit no resident-KV series.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_enabled{%s} %d\n", labels, enabled)
	writeHelpType(b, "fak_gateway_kv_memory_dtype_info", "Storage dtype for local KV-cache rows under this planner/backend. Current HAL KV rows are f32; proxy/mock planners emit no resident-KV series.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_dtype_info{%s,dtype=\"%s\"} 1\n", labels, promQuote(dtype))
	writeHelpType(b, "fak_gateway_kv_memory_bytes_per_token", "Estimated bytes for one resident KV position under this model layout (classed as kv_cache).", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_bytes_per_token{%s} %d\n", labels, st.BytesPerToken)
	if st.HeadroomRatio > 0 {
		writeHelpType(b, "fak_gateway_kv_memory_headroom_ratio", "Fraction of reported capacity reserved when calculating resident KV-cache fit budget.", "gauge")
		fmt.Fprintf(b, "fak_gateway_kv_memory_headroom_ratio{%s} %s\n", labels, promFloat(st.HeadroomRatio))
	}
	known := 0
	if st.CapacityKnown {
		known = 1
	}
	writeHelpType(b, "fak_gateway_kv_memory_capacity_known", "Whether the planner reported capacity for the resident KV-cache memory scope.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_capacity_known{%s} %d\n", labels, known)
	freeKnown := 0
	if st.CapacityKnown && st.CapacityFreeKnown {
		freeKnown = 1
	}
	writeHelpType(b, "fak_gateway_kv_memory_capacity_free_known", "Whether the planner reported current free bytes for the resident KV-cache memory scope.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_capacity_free_known{%s} %d\n", labels, freeKnown)
	if st.CapacityKnown {
		writeHelpType(b, "fak_gateway_kv_memory_capacity_bytes", "Reported capacity bytes for the resident KV-cache memory scope. The free row is omitted when current free bytes are unknown.", "gauge")
		fmt.Fprintf(b, "fak_gateway_kv_memory_capacity_bytes{%s,kind=\"total\"} %d\n", labels, st.CapacityTotalBytes)
		if st.CapacityFreeKnown {
			fmt.Fprintf(b, "fak_gateway_kv_memory_capacity_bytes{%s,kind=\"free\"} %d\n", labels, st.CapacityFreeBytes)
		}
	}
	writeHelpType(b, "fak_gateway_kv_memory_fit_bytes", "Headroom-adjusted fit summary for resident KV-cache memory. kind=want is current resident bytes; kind=budget and kind=margin are omitted when capacity is unknown.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_fit_bytes{%s,kind=\"want\"} %d\n", labels, st.ResidentBytes)
	if st.CapacityKnown {
		fmt.Fprintf(b, "fak_gateway_kv_memory_fit_bytes{%s,kind=\"budget\"} %d\n", labels, st.FitBudgetBytes)
		fmt.Fprintf(b, "fak_gateway_kv_memory_fit_bytes{%s,kind=\"margin\"} %d\n", labels, st.FitMarginBytes)
	}
	if !st.Enabled {
		return
	}
	writeHelpType(b, "fak_gateway_kv_memory_resident_tokens", "True resident KV prefix positions held by the local prefix cache. This can exceed the LRU edge-token budget on deep radix chains.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_resident_tokens{%s} %d\n", labels, st.ResidentTokens)
	writeHelpType(b, "fak_gateway_kv_memory_resident_bytes", "Estimated resident local KV-cache bytes, derived from resident prefix positions and model KV geometry.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_resident_bytes{%s} %d\n", labels, st.ResidentBytes)
	writeHelpType(b, "fak_gateway_kv_memory_lru_tokens", "Radix KV edge-token count enforced by the LRU budget. This is not the same as true resident prefix positions.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_lru_tokens{%s} %d\n", labels, st.LRUTokens)
	writeHelpType(b, "fak_gateway_kv_memory_budget_tokens", "Configured radix KV LRU edge-token budget (0 means unbounded).", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_budget_tokens{%s} %d\n", labels, st.BudgetTokens)
	writeHelpType(b, "fak_gateway_kv_memory_max_depth_tokens", "Longest cached KV prefix depth in tokens.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_max_depth_tokens{%s} %d\n", labels, st.MaxDepthTokens)
	writeHelpType(b, "fak_gateway_kv_memory_nodes", "Radix KV prefix-cache nodes currently resident.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_nodes{%s} %d\n", labels, st.Nodes)
	writeHelpType(b, "fak_gateway_kv_memory_leaves", "Radix KV prefix-cache leaves currently resident.", "gauge")
	fmt.Fprintf(b, "fak_gateway_kv_memory_leaves{%s} %d\n", labels, st.Leaves)
	writeHelpType(b, "fak_gateway_kv_memory_evictions_total", "Radix KV prefix-cache evictions by cause: lru pressure or policy/quarantine.", "counter")
	fmt.Fprintf(b, "fak_gateway_kv_memory_evictions_total{%s,kind=\"lru\"} %d\n", labels, st.Evictions)
	fmt.Fprintf(b, "fak_gateway_kv_memory_evictions_total{%s,kind=\"policy\"} %d\n", labels, st.PolicyEvictions)
	writeHelpType(b, "fak_gateway_kv_memory_splits_total", "Radix KV prefix-cache edge splits performed to expose reusable mid-edge prefixes.", "counter")
	fmt.Fprintf(b, "fak_gateway_kv_memory_splits_total{%s} %d\n", labels, st.Splits)
	if st.L2HostCapacityBytes > 0 || st.L3Enabled || st.LocalL3Enabled {
		tierLabels := fmt.Sprintf("backend=\"%s\"", promQuote(backend))
		writeHelpType(b, "fak_gateway_kv_prefix_tier_resident_bytes", "Physical complete-prefix payload bytes owned by the native in-kernel cache, split by source tier and memory scope. Provider/proxy counters never enter this family.", "gauge")
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_resident_bytes{%s,tier=\"device_l1\",scope=\"device\"} %d\n", tierLabels, st.L1DeviceResidentBytes)
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_resident_bytes{%s,tier=\"device_l1\",scope=\"host_metadata\"} %d\n", tierLabels, st.L1HostResidentBytes)
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_resident_bytes{%s,tier=\"host_dram_l2\",scope=\"host\"} %d\n", tierLabels, st.L2HostResidentBytes)
		if st.LocalL3Enabled {
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_resident_bytes{%s,tier=\"local_ssd_l3\",scope=\"local_ssd\"} %d\n", tierLabels, st.LocalL3ReferencedBytes)
		}
		if st.L3Enabled {
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_resident_bytes{%s,tier=\"remote_http_l3\",scope=\"remote_referenced\"} %d\n", tierLabels, st.L3ReferencedBytes)
		}
		if st.L2HostCapacityBytes > 0 || st.LocalL3Enabled {
			writeHelpType(b, "fak_gateway_kv_prefix_tier_capacity_bytes", "Configured physical capacity for a native complete-prefix tier.", "gauge")
			if st.L2HostCapacityBytes > 0 {
				fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_capacity_bytes{%s,tier=\"host_dram_l2\"} %d\n", tierLabels, st.L2HostCapacityBytes)
			}
			if st.LocalL3Enabled {
				fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_capacity_bytes{%s,tier=\"local_ssd_l3\"} %d\n", tierLabels, st.LocalL3BudgetBytes)
			}
		}
		writeHelpType(b, "fak_gateway_kv_prefix_tier_lookups_total", "Native complete-prefix lookup outcomes by physical source tier, consulted in device L1, host DRAM L2, local SSD L3, remote HTTP L3 order.", "counter")
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"device_l1\",outcome=\"hit\"} %d\n", tierLabels, st.L1Hits)
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"device_l1\",outcome=\"miss\"} %d\n", tierLabels, st.L1Misses)
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"device_l1\",outcome=\"fault\"} %d\n", tierLabels, st.L1Faults)
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"host_dram_l2\",outcome=\"hit\"} %d\n", tierLabels, st.L2Hits)
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"host_dram_l2\",outcome=\"miss\"} %d\n", tierLabels, st.L2Misses)
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"host_dram_l2\",outcome=\"fault\"} %d\n", tierLabels, st.L2Faults)
		if st.LocalL3Enabled {
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"local_ssd_l3\",outcome=\"hit\"} %d\n", tierLabels, st.LocalL3Hits)
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"local_ssd_l3\",outcome=\"miss\"} %d\n", tierLabels, st.LocalL3Misses)
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"local_ssd_l3\",outcome=\"fault\"} %d\n", tierLabels, st.LocalL3Faults)
		}
		if st.L3Enabled {
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"remote_http_l3\",outcome=\"hit\"} %d\n", tierLabels, st.L3Hits)
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"remote_http_l3\",outcome=\"miss\"} %d\n", tierLabels, st.L3Misses)
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_lookups_total{%s,tier=\"remote_http_l3\",outcome=\"fault\"} %d\n", tierLabels, st.L3Faults)
		}
		writeHelpType(b, "fak_gateway_kv_prefix_tier_hit_tokens_total", "Prefix tokens restored from each native physical source tier.", "counter")
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_hit_tokens_total{%s,tier=\"device_l1\"} %d\n", tierLabels, st.L1HitTokens)
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_hit_tokens_total{%s,tier=\"host_dram_l2\"} %d\n", tierLabels, st.L2HitTokens)
		if st.LocalL3Enabled {
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_hit_tokens_total{%s,tier=\"local_ssd_l3\"} %d\n", tierLabels, st.LocalL3HitTokens)
		}
		if st.L3Enabled {
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_hit_tokens_total{%s,tier=\"remote_http_l3\"} %d\n", tierLabels, st.L3HitTokens)
		}
		writeHelpType(b, "fak_gateway_kv_prefix_tier_transfer_bytes_total", "Payload bytes transferred while staging or restoring native complete-prefix snapshots, split by physical tier and direction.", "counter")
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_bytes_total{%s,tier=\"host_dram_l2\",direction=\"stage\"} %d\n", tierLabels, st.L2StageBytes)
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_bytes_total{%s,tier=\"host_dram_l2\",direction=\"restore\"} %d\n", tierLabels, st.L2RestoreBytes)
		if st.LocalL3Enabled {
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_bytes_total{%s,tier=\"local_ssd_l3\",direction=\"stage\"} %d\n", tierLabels, st.LocalL3StageBytes)
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_bytes_total{%s,tier=\"local_ssd_l3\",direction=\"restore\"} %d\n", tierLabels, st.LocalL3RestoreBytes)
		}
		if st.L3Enabled {
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_bytes_total{%s,tier=\"remote_http_l3\",direction=\"stage\"} %d\n", tierLabels, st.L3StageBytes)
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_bytes_total{%s,tier=\"remote_http_l3\",direction=\"restore\"} %d\n", tierLabels, st.L3RestoreBytes)
			writeHelpType(b, "fak_gateway_kv_prefix_tier_transfer_latency_seconds_total", "Cumulative native complete-prefix remote transfer latency by direction, including failed attempts.", "counter")
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_latency_seconds_total{%s,tier=\"remote_http_l3\",direction=\"stage\"} %s\n", tierLabels, promFloat(float64(st.L3StageNanos)/float64(time.Second)))
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_latency_seconds_total{%s,tier=\"remote_http_l3\",direction=\"restore\"} %s\n", tierLabels, promFloat(float64(st.L3RestoreNanos)/float64(time.Second)))
			writeHelpType(b, "fak_gateway_kv_prefix_tier_transfer_faults_total", "Native complete-prefix transfer faults by physical tier and direction.", "counter")
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_faults_total{%s,tier=\"remote_http_l3\",direction=\"stage\"} %d\n", tierLabels, st.L3StageFaults)
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_transfer_faults_total{%s,tier=\"remote_http_l3\",direction=\"restore\"} %d\n", tierLabels, st.L3RestoreFaults)
		}
		writeHelpType(b, "fak_gateway_kv_prefix_tier_evictions_total", "Complete prefix images evicted from bounded native cache tiers.", "counter")
		fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_evictions_total{%s,tier=\"host_dram_l2\"} %d\n", tierLabels, st.L2Evictions)
		if st.LocalL3Enabled {
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_evictions_total{%s,tier=\"local_ssd_l3\"} %d\n", tierLabels, st.LocalL3Evictions)
			retentionSec := 0.0
			if s.metrics != nil && !s.metrics.start.IsZero() && st.LocalL3BudgetBytes > 0 && st.LocalL3StageBytes > 0 {
				if elapsed := time.Since(s.metrics.start).Seconds(); elapsed > 0 {
					writeRateBps := float64(st.LocalL3StageBytes) / elapsed
					retentionSec = float64(st.LocalL3BudgetBytes) / writeRateBps
				}
			}
			writeHelpType(b, "fak_gateway_kv_prefix_tier_retention_seconds", "Derived prefix retention horizon (tier capacity divided by observed stage write rate in bytes/sec).", "gauge")
			fmt.Fprintf(b, "fak_gateway_kv_prefix_tier_retention_seconds{%s,tier=\"local_ssd_l3\"} %s\n", tierLabels, promFloat(retentionSec))
		}
	}
}

func (m *gatewayMetrics) writeInKernelOOMMetrics(b *strings.Builder) {
	rows := m.inKernelOOMSnapshotData()
	writeHelpType(b, "fak_gateway_in_kernel_oom_total", "LOCAL in-kernel device OOMs and capacity precheck refusals, bucketed by memory class. These are WITNESSED fak-owned resource faults, distinct from provider-side errors.", "counter")
	for _, row := range rows {
		fmt.Fprintf(b, "fak_gateway_in_kernel_oom_total{class=\"%s\"} %d\n", promQuote(row.class), row.count)
	}
	writeHelpType(b, "fak_gateway_in_kernel_oom_failed_bytes_total", "Cumulative bytes requested by local in-kernel allocation OOMs and capacity refusals, bucketed by memory class.", "counter")
	for _, row := range rows {
		fmt.Fprintf(b, "fak_gateway_in_kernel_oom_failed_bytes_total{class=\"%s\"} %d\n", promQuote(row.class), row.failedBytes)
	}
	writeHelpType(b, "fak_gateway_in_kernel_oom_last_failed_bytes", "Most recent failed allocation or refused plan size for each memory class (0 until that class has faulted).", "gauge")
	for _, row := range rows {
		fmt.Fprintf(b, "fak_gateway_in_kernel_oom_last_failed_bytes{class=\"%s\"} %d\n", promQuote(row.class), row.lastFailedBytes)
	}
}

func (m *gatewayMetrics) writeUpstreamErrorMetrics(b *strings.Builder) {
	m.upstreamErrMu.Lock()
	snap := make(map[string]uint64, len(m.upstreamErrors))
	for k, v := range m.upstreamErrors {
		snap[k] = v
	}
	authSnap := make(map[string]uint64, len(m.upstreamAuthRefreshes))
	for k, v := range m.upstreamAuthRefreshes {
		authSnap[k] = v
	}
	fbSnap := make(map[string]uint64, len(m.upstreamForbiddenRetries))
	for k, v := range m.upstreamForbiddenRetries {
		fbSnap[k] = v
	}
	afSnap := make(map[string]uint64, len(m.upstreamAccountFailovers))
	for k, v := range m.upstreamAccountFailovers {
		afSnap[k] = v
	}
	m.upstreamErrMu.Unlock()
	writeHelpType(b, "fak_gateway_upstream_errors_total", "Upstream/planner turn failures, OBSERVED from the provider and relayed by fak (not a fak fault), by kind (stalled, unreachable, oom, rate_limited, auth, forbidden, status_4xx, status_5xx, other).", "counter")
	kinds := make([]string, 0, len(snap))
	for k := range snap {
		kinds = append(kinds, k)
	}
	sort.Strings(kinds)
	for _, kind := range kinds {
		fmt.Fprintf(b, "fak_gateway_upstream_errors_total{kind=\"%s\"} %d\n", promQuote(kind), snap[kind])
	}
	writeCounter(b, "fak_gateway_upstream_retries_total", "Upstream retry attempts — fak's exponential backoff in response to OBSERVED, provider-reported 429/5xx from the planner — since process start.", int64(atomic.LoadUint64(&m.upstreamRetries)))
	writeCounter(b, "fak_gateway_soft_progress_stalls_total", "Soft no-progress diagnostics (#10638) — a stream went silent past the soft window and a content-free elapsed-since-progress/retry-attempt receipt was captured WITHOUT ending the turn — since process start.", int64(atomic.LoadUint64(&m.softProgressStalls)))
	writeHelpType(b, "fak_gateway_upstream_retry_wait_seconds_total", "Wall-clock the backoff loop SLEPT between upstream retry attempts (fak-authored waits in response to OBSERVED, provider-reported 429/5xx) since process start — the time cost of the retries fak absorbed on the session's behalf.", "counter")
	fmt.Fprintf(b, "fak_gateway_upstream_retry_wait_seconds_total %s\n", promFloat(time.Duration(atomic.LoadUint64(&m.upstreamRetryWaitNS)).Seconds()))
	writeHelpType(b, "fak_gateway_upstream_auth_refresh_total", "401 token-rotation self-heals on the rotating Claude subscription path, by outcome: recovered (a fresh OAuth token was adopted mid-session and the call re-sent in place) or exhausted (no fresher token landed within the grace window, so the 401 surfaced).", "counter")
	for _, outcome := range []string{"recovered", "exhausted"} {
		fmt.Fprintf(b, "fak_gateway_upstream_auth_refresh_total{outcome=\"%s\"} %d\n", outcome, authSnap[outcome])
	}
	writeHelpType(b, "fak_gateway_upstream_forbidden_retry_total", "403 transient-permission recoveries, by outcome: recovered (a retry within the bounded window returned 200, so a transient abuse/capacity gate cleared and the session healed in place) or exhausted (the window/attempts elapsed still 403ing, so a permanent entitlement denial surfaced). OBSERVED from the provider, absorbed by fak.", "counter")
	for _, outcome := range []string{"recovered", "exhausted"} {
		fmt.Fprintf(b, "fak_gateway_upstream_forbidden_retry_total{outcome=\"%s\"} %d\n", outcome, fbSnap[outcome])
	}
	writeHelpType(b, "fak_gateway_upstream_account_failover_total", "Account-failover-arm outcomes over the sibling-seat swap, by outcome: an org/region/billing-walled 403/402 reports recovered (a permitted sibling account was adopted and the walled turn completed in place, healing a session re-login could not) or exhausted (no permitted sibling existed, so the account-scoped denial surfaced); a 429 ACCOUNT CAP (session/weekly/usage, whose reset can be hours away) reports rehomed_seat (the session swapped to a free sibling seat and completed the turn now instead of sleeping toward the cap reset) or rehome_seat_unavailable (every sibling seat was capped/walled, so the cap-aware backoff rode it out). OBSERVED denial from the provider; the failover/rehome action is WITNESSED (fak authored it).", "counter")
	for _, outcome := range []string{"recovered", "exhausted", "rehomed_seat", "rehome_seat_unavailable"} {
		fmt.Fprintf(b, "fak_gateway_upstream_account_failover_total{outcome=\"%s\"} %d\n", outcome, afSnap[outcome])
	}
	writeCounter(b, "fak_gateway_served_inline_total", "Read-only tool calls the vDSO served LOCALLY on a served turn (vDSO live in the hot path): a re-proposed read whose fresh cached answer fak folded into the assistant turn and dropped before the client could re-run it — each one a saved engine round-trip. WITNESSED (fak authored the serve), distinct from the kernel fak_kernel_vdso_hits_total which only the explicit k.Syscall path bumps.", int64(m.servedInlineSnapshot()))
	m.writeToolCallIDMetrics(b)
}

func (m *gatewayMetrics) writeInferenceMetrics(b *strings.Builder) inferenceSnapshot {
	snap := m.inferenceSnapshotData()

	writeHelpType(b, "fak_gateway_inference_requests_total", "Model completion turns served by the gateway planner, by finish reason.", "counter")
	reasons := make([]string, 0, len(snap.reqs))
	for r := range snap.reqs {
		reasons = append(reasons, r)
	}
	sort.Strings(reasons)
	for _, r := range reasons {
		fmt.Fprintf(b, "fak_gateway_inference_requests_total{finish_reason=\"%s\"} %d\n", promQuote(r), snap.reqs[r])
	}

	writeCounter(b, "fak_gateway_inference_prompt_tokens_total", "Prompt (input) tokens summed across served model turns.", int64(snap.promptTok))
	writeCounter(b, "fak_gateway_inference_completion_tokens_total", "Completion (generated) tokens summed across served model turns.", int64(snap.complTok))
	writeHelpType(b, "fak_gateway_inference_input_tokens", "Positive uncached prompt-token counts per accounted model turn, normalized like fak_gateway_inference_prompt_tokens_total. Includes synthetic turns; omitted or nonpositive counts are excluded.", "histogram")
	writeTokenHistogram(b, "fak_gateway_inference_input_tokens", "", snap.inputTokenHist)
	writeHelpType(b, "fak_gateway_inference_output_tokens", "Positive completion-token counts per accounted model turn, matching fak_gateway_inference_completion_tokens_total. Includes synthetic turns; omitted or nonpositive counts are excluded.", "histogram")
	writeTokenHistogram(b, "fak_gateway_inference_output_tokens", "", snap.outputTokenHist)
	writeCounter(b, "fak_gateway_inference_cached_prompt_tokens_total", "Prompt (input) tokens the upstream PROVIDER served from its own prompt cache (cache_read) across served turns, normalized across Anthropic/OpenAI/Gemini. This is provider-side reuse — distinct from the local fak_vdso_*/fak_cache_* caches — and reads 0 on the in-kernel path (no provider).", int64(snap.cachedTok))
	writeInferenceByClientMetrics(b, snap)

	providerLocalTrust := 0
	if providerCacheEvidence(snap.cachedTok).CanServe() {
		providerLocalTrust = 1
	}
	writeHelpType(b, "fak_gateway_provider_cache_local_trust", "Whether the upstream PROVIDER's prompt-cache reuse counts as LOCAL TRUST (#432 acceptance 3). Structurally 0: provider cache is performance evidence (cost/latency) only — derived live from the cachemeta provider_prefix materialization gate, not a prose promise. A 1 would mean the trust/performance separation regressed.", "gauge")
	fmt.Fprintf(b, "fak_gateway_provider_cache_local_trust %d\n", providerLocalTrust)

	var inferTurns uint64
	for _, n := range snap.reqs {
		inferTurns += n
	}
	writeCounter(b, "fak_gateway_inference_cached_prompt_hits_total", "Served model turns whose prompt got a provider prompt-cache READ (cached tokens > 0). The hit COUNT behind the cached-prompt-tokens total above.", int64(snap.cachedHits))
	writeHelpType(b, "fak_gateway_inference_cached_prompt_hit_ratio", "Fraction of served model turns that hit the provider prompt cache (cached_prompt_hits / turns; 0 until the first turn). The provider-cache analogue of fak_gateway_vdso_hit_ratio.", "gauge")
	cacheHitRatio := 0.0
	if inferTurns > 0 {
		cacheHitRatio = float64(snap.cachedHits) / float64(inferTurns)
	}
	fmt.Fprintf(b, "fak_gateway_inference_cached_prompt_hit_ratio %s\n", promFloat(cacheHitRatio))

	writeHelpType(b, "fak_gateway_inference_duration_seconds_total", "Cumulative wall-clock spent inside the planner generating completions (prefill+decode on the in-kernel path; round-trip on a proxy).", "counter")
	fmt.Fprintf(b, "fak_gateway_inference_duration_seconds_total %s\n", promFloat(snap.decodeSecs))

	writeHelpType(b, "fak_gateway_inference_output_tokens_per_second", "Mean output tokens/sec across served turns (completion tokens / total inference wall-clock; 0 until the first turn).", "gauge")
	tps := 0.0
	if snap.decodeSecs > 0 {
		tps = float64(snap.complTok) / snap.decodeSecs
	}
	fmt.Fprintf(b, "fak_gateway_inference_output_tokens_per_second %s\n", promFloat(tps))

	writeHelpType(b, "fak_gateway_inference_ttft_turns_total", "Served turns whose time-to-first-token (prefill boundary) was observable — the streaming passthrough path only. The denominator behind the prefill seconds/rate below; buffered turns are excluded.", "counter")
	fmt.Fprintf(b, "fak_gateway_inference_ttft_turns_total %d\n", snap.ttftTurns)
	writeHelpType(b, "fak_gateway_inference_prefill_seconds_total", "Cumulative time-to-first-token wall-clock (prompt ingest + first token) across turns that measured it. Decode wall-clock is fak_gateway_inference_duration_seconds_total minus this over the same turns.", "counter")
	fmt.Fprintf(b, "fak_gateway_inference_prefill_seconds_total %s\n", promFloat(snap.prefillSecs))
	writeHelpType(b, "fak_gateway_inference_prefill_tokens_per_second", "Prefill throughput: prompt (input) tokens ingested per second of TTFT wall-clock, over the turns that measured TTFT (prefill_prompt_tokens / prefill_seconds; 0 until the first measured turn). This is the cold-prefill rate that dominates a slow first request.", "gauge")
	prefillTPS := 0.0
	if snap.prefillSecs > 0 {
		prefillTPS = float64(snap.prefillPromptTok) / snap.prefillSecs
	}
	fmt.Fprintf(b, "fak_gateway_inference_prefill_tokens_per_second %s\n", promFloat(prefillTPS))
	writeHelpType(b, "fak_gateway_inference_decode_tokens_per_second", "Decode throughput: completion (generated) tokens per second of DECODE wall-clock (total inference time minus prefill) over the turns that measured TTFT (0 until the first measured turn). The steady-state generation speed, undiluted by cold prefill — contrast fak_gateway_inference_output_tokens_per_second, which blends both.", "gauge")
	decodeTPS := 0.0
	if snap.measuredDecodeSecs > 0 {
		decodeTPS = float64(snap.measuredComplTok) / snap.measuredDecodeSecs
	}
	fmt.Fprintf(b, "fak_gateway_inference_decode_tokens_per_second %s\n", promFloat(decodeTPS))

	q8Kernel, q8Fused := model.Q8DecodeKernel()
	writeHelpType(b, "fak_gateway_inference_q8_decode_kernel_info", "Static Q8_0 decode inner-kernel tier resolved for this host (#3176 Q1). kernel is avx512/avx2/scalar on amd64, neon-amort/neon/scalar on arm64, scalar on a no-SIMD build; fused=true only where the fused fast decode GEMV (qMatRowsRangeFast) is the active path (amd64 + AVX-512). Value is always 1 — read the labels. Answers 'is the SIMD decode lane engaged, or did it fall back to the reference path?' at the /metrics surface.", "gauge")
	fmt.Fprintf(b, "fak_gateway_inference_q8_decode_kernel_info{kernel=\"%s\",fused=\"%t\"} 1\n", promQuote(q8Kernel), q8Fused)
	writeHelpType(b, "fak_gateway_inference_q8_decode_workers", "Effective Q8 batch-1 decode-worker count (#3176 Q2): the parallel decode streams the in-kernel GEMV dispatches after the many-core cap (40e0afd). On a 256-thread box the default budget reads a modest capped value here — not 256 (the oversubscription collapse) nor 1 (single-thread) — so an operator can SEE decode parallelizes across a sane stream count. Reflects FAK_WORKERS/FAK_BUDGET/-budget when set.", "gauge")
	fmt.Fprintf(b, "fak_gateway_inference_q8_decode_workers %d\n", model.Q8DecodeWorkers())

	writeHelpType(b, "fak_gateway_inference_ttft_seconds", "Time-to-first-token (prefill: prompt ingest + first token) distribution, over the streamed turns whose prefill boundary was observable. The percentile view behind fak_gateway_inference_prefill_seconds_total's mean. fak analogue of vLLM time_to_first_token_seconds.", "histogram")
	writeHistogram(b, "fak_gateway_inference_ttft_seconds", "", snap.ttftHist)
	writeHelpType(b, "fak_gateway_inference_tpot_seconds", "Per-output-token (inter-token) latency distribution = decode wall-clock / generated tokens, per measured turn. The percentile view behind fak_gateway_inference_decode_tokens_per_second. fak analogue of vLLM inter_token_latency_seconds.", "histogram")
	writeHistogram(b, "fak_gateway_inference_tpot_seconds", "", snap.tpotHist)
	writeHelpType(b, "fak_gateway_inference_e2e_seconds", "Whole model-turn wall-clock distribution, over every served turn (buffered or streamed) except sender-marked synthetic turns (fak_gateway_inference_synthetic_turns_total). fak analogue of vLLM e2e_request_latency_seconds.", "histogram")
	writeHistogram(b, "fak_gateway_inference_e2e_seconds", "", snap.e2eHist)
	writeRegimeLatencyHistograms(b, snap.regimeHists)
	writeCounter(b, "fak_gateway_inference_synthetic_turns_total", "Served turns the sender marked synthetic (X-Fak-Probe header or a fak-router-canary User-Agent: readiness canaries, health probes). Their tokens count in the inference token totals, but they are kept out of the ttft/tpot/e2e histograms and their by-regime cuts, so those distributions describe real traffic.", int64(snap.syntheticTurns))
	return snap
}

func writeRegimeLatencyHistograms(b *strings.Builder, rows map[string]regimeLatencySnapshot) {
	if len(rows) == 0 {
		return
	}
	families := []struct {
		name, help string
		pick       func(regimeLatencySnapshot) latencySnapshot
	}{
		{"fak_gateway_inference_ttft_by_regime_seconds", "fak_gateway_inference_ttft_seconds cut by the turn's prompt-cache regime (cached / (cached + uncached) prompt tokens: frozen >= 0.90, partial 0.10-0.90, cold < 0.10, unknown = no prompt tokens observed). Same regime vocabulary as fak_gateway_kv_prefix_turns_by_regime_total; regime rows sum to the unlabeled family. Bounded at 4 regimes. Answers what a warm prefix buys in TTFT: compare histogram_quantile over regime=\"frozen\" vs regime=\"cold\".", func(r regimeLatencySnapshot) latencySnapshot { return r.ttft }},
		{"fak_gateway_inference_tpot_by_regime_seconds", "fak_gateway_inference_tpot_seconds cut by the turn's prompt-cache regime (see fak_gateway_inference_ttft_by_regime_seconds). Regime rows sum to the unlabeled family. Bounded at 4 regimes.", func(r regimeLatencySnapshot) latencySnapshot { return r.tpot }},
		{"fak_gateway_inference_e2e_by_regime_seconds", "fak_gateway_inference_e2e_seconds cut by the turn's prompt-cache regime (see fak_gateway_inference_ttft_by_regime_seconds). Regime rows sum to the unlabeled family. Bounded at 4 regimes.", func(r regimeLatencySnapshot) latencySnapshot { return r.e2e }},
	}
	for _, fam := range families {
		writeHelpType(b, fam.name, fam.help, "histogram")
		for _, regime := range cacheobs.Regimes {
			row, ok := rows[regime]
			if !ok {
				continue
			}
			writeHistogram(b, fam.name, `regime="`+regime+`"`, fam.pick(row))
		}
	}
}

func writeFleetValueMetrics(b *strings.Builder, c kernel.Counters, servedInline uint64, agentSeconds float64) {
	writeHelpType(b, "fak_gateway_turns_saved_total", "Agent turns the kernel saved the served fleet, by mechanism: vdso_dedup = a duplicate read served from the fast path with no engine round-trip; grammar_repair = a malformed tool call repaired in-syscall instead of costing the baseline a retry turn. The comparable 'turns saved' headline (LIVE-RESULTS.md) is this measured against a no-kernel baseline arm; this is the live cumulative count of each mechanism firing.", "counter")
	fmt.Fprintf(b, "fak_gateway_turns_saved_total{mechanism=\"vdso_dedup\"} %d\n", c.VDSOHits+int64(servedInline))
	fmt.Fprintf(b, "fak_gateway_turns_saved_total{mechanism=\"grammar_repair\"} %d\n", c.Transforms)

	writeCounter(b, "fak_gateway_context_pollutions_blocked_total", "Untrusted/poisoned tool-result payloads the context-MMU paged out before they reached the model's context window — each a context-window pollution (and on a weak model a derailment) prevented. The live 'context saved' KPI.", c.Quarantines)

	writeHelpType(b, "fak_gateway_context_pollution_rate", "Quarantines per kernel submission, computed live over this process's submissions (the A/B report's context_pollution_rate; 0 when nothing has been submitted).", "gauge")
	pollRate := 0.0
	if c.Submits > 0 {
		pollRate = float64(c.Quarantines) / float64(c.Submits)
	}
	fmt.Fprintf(b, "fak_gateway_context_pollution_rate %s\n", promFloat(pollRate))

	writeHelpType(b, "fak_gateway_agent_seconds_total", "Cumulative wall-clock the gateway spent doing agent work: model generation (inference) plus kernel operation adjudication/dispatch (syscall, adjudicate, admit). The denominator for a live tokens/turns-per-agent-second view.", "counter")
	fmt.Fprintf(b, "fak_gateway_agent_seconds_total %s\n", promFloat(agentSeconds))
}

func (s *Server) writeToolPageMetrics(b *strings.Builder) {
	var residentBytes, dedupHits int64
	if s != nil && s.toolPages != nil {
		residentBytes = s.toolPages.ResidentBytes()
		dedupHits = s.toolPages.DedupHits()
	}
	writeHelpType(b, "fak_gateway_tool_schema_resident_bytes", "WITNESSED (fak authored): tool-schema bytes currently RESIDENT in the ctxmmu tool-page catalog (#2440). An evicted schema contributes 0 — its bytes live re-faultably in the CAS, not the transcript — so this gauge is the live residency of the deterministic per-turn resident set, never the cumulative catalog size.", "gauge")
	fmt.Fprintf(b, "fak_gateway_tool_schema_resident_bytes %d\n", residentBytes)
	writeCounter(b, "fak_gateway_tool_page_dedup_hits_total", "WITNESSED (fak authored): tool-schema Register calls that deduped to an existing content-hashed page (#2440). Keyed by content hash, never by name, so it climbs each turn a tool schema is re-advertised unchanged — the witness that the ctxmmu owning the tool catalog stopped the per-turn schema re-injection churn instead of re-inflating identical bytes.", dedupHits)
}

func writeLlamaSoftSlotMetrics(b *strings.Builder) {
	counts := agent.LlamaSoftSlotCounts()
	writeHelpType(b, "fak_gateway_llama_soft_slot_total",
		"WITNESSED (fak authored): soft per-conversation llama-server slot decisions by outcome ("+
			strings.Join(agent.LlamaSoftSlotOutcomes(), "|")+"). sticky = the conversation's own slot was idle and pinned; waited = the conversation's own slot was busy under --llama-soft-slot-policy wait and kept pinned; assigned = pinned to the least recently used idle slot; busy = no idle slot, id_slot omitted; unavailable = /slots unreadable.", "counter")
	for _, o := range agent.LlamaSoftSlotOutcomes() {
		fmt.Fprintf(b, "fak_gateway_llama_soft_slot_total{outcome=%q} %d\n", o, counts[o])
	}
}
