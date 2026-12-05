package model

import (
	"math/bits"
	"runtime"
	"sync"
	"weak"
)

// V41ExpertPhase is the forward phase the attribution attributes faults to.
type V41ExpertPhase int

type V41PhaseFieldCoverage struct {
	Status             string `json:"status"`
	Reason             string `json:"reason,omitempty"`
	Boundary           string `json:"boundary,omitempty"`
	Overlap            string `json:"overlap,omitempty"`
	Outcome            string `json:"outcome,omitempty"`
	MeasuredSamples    int    `json:"measured_samples"`
	UnavailableSamples int    `json:"unavailable_samples"`
}

type V41ExpertPhaseCoverage struct {
	HostExpertCombinedTime   V41PhaseFieldCoverage `json:"host_expert_combined_time"`
	HostMaterialization      V41PhaseFieldCoverage `json:"host_materialization"`
	FaultTime                V41PhaseFieldCoverage `json:"fault_time"`
	DequantTime              V41PhaseFieldCoverage `json:"dequant_time"`
	ContractionTime          V41PhaseFieldCoverage `json:"contraction_time"`
	DeviceDispatchTime       V41PhaseFieldCoverage `json:"device_dispatch_time"`
	DeviceActivationTime     V41PhaseFieldCoverage `json:"device_activation_time"`
	Scope                    string                `json:"scope"`
	RequestIsolation         string                `json:"request_isolation"`
	RequestIsolationReason   string                `json:"request_isolation_reason"`
	Dependency               string                `json:"dependency"`
	RingPageInSemantics      string                `json:"ring_page_in_semantics"`
	DeviceBypassContractions int                   `json:"device_bypass_contractions"`
}

const (
	V41PhaseUnknown V41ExpertPhase = iota
	// V41PhasePrefill is the multi-token prompt pass (one token per id).
	V41PhasePrefill
	// V41PhaseDecode is the single-token generate step (one token per call).
	V41PhaseDecode
)

func (p V41ExpertPhase) String() string {
	switch p {
	case V41PhasePrefill:
		return "prefill"
	case V41PhaseDecode:
		return "decode"
	default:
		return "unknown"
	}
}

type v41ExpertFaultPhaseLedger struct {
	HostExpertCombinedCalls   int                    `json:"host_expert_combined_calls"`
	HostExpertCombinedNanos   int64                  `json:"host_expert_combined_nanos"`
	Coverage                  V41ExpertPhaseCoverage `json:"coverage"`
	AttentionContractionCalls int                    `json:"attention_contraction_calls"`
	AttentionContractionNanos int64                  `json:"attention_contraction_nanos"`

	MHCProjectionDeviceCalls           int   `json:"mhc_projection_device_calls"`
	MHCProjectionHostCalls             int   `json:"mhc_projection_host_calls"`
	MHCProjectionDeviceRows            int   `json:"mhc_projection_device_rows"`
	MHCProjectionHostRows              int   `json:"mhc_projection_host_rows"`
	MHCProjectionMatMulCalls           int   `json:"mhc_projection_matmul_calls"`
	MHCProjectionActivationUploadBytes int64 `json:"mhc_projection_activation_upload_bytes"`
	MHCProjectionReadbackBytes         int64 `json:"mhc_projection_readback_bytes"`
	MHCProjectionNanos                 int64 `json:"mhc_projection_nanos"`
	MHCProjectionHostWeightF32Bytes    int64 `json:"mhc_projection_host_weight_f32_bytes"`

	EngramProjectionDeviceCalls           int   `json:"engram_projection_device_calls"`
	EngramProjectionHostCalls             int   `json:"engram_projection_host_calls"`
	EngramProjectionDeviceRows            int   `json:"engram_projection_device_rows"`
	EngramProjectionHostRows              int   `json:"engram_projection_host_rows"`
	EngramProjectionMatMulCalls           int   `json:"engram_projection_matmul_calls"`
	EngramProjectionActivationUploadBytes int64 `json:"engram_projection_activation_upload_bytes"`
	EngramProjectionReadbackBytes         int64 `json:"engram_projection_readback_bytes"`
	EngramProjectionNanos                 int64 `json:"engram_projection_nanos"`
	EngramProjectionHostWeightF32Bytes    int64 `json:"engram_projection_host_weight_f32_bytes"`

	GroupedOutputDeviceCalls           int   `json:"grouped_output_device_calls"`
	GroupedOutputHostCalls             int   `json:"grouped_output_host_calls"`
	GroupedOutputDeviceRows            int   `json:"grouped_output_device_rows"`
	GroupedOutputHostRows              int   `json:"grouped_output_host_rows"`
	GroupedOutputMatMulCalls           int   `json:"grouped_output_matmul_calls"`
	GroupedOutputActivationUploadBytes int64 `json:"grouped_output_activation_upload_bytes"`
	GroupedOutputReadbackBytes         int64 `json:"grouped_output_readback_bytes"`
	GroupedOutputNanos                 int64 `json:"grouped_output_nanos"`
	GroupedOutputHostWeightF32Bytes    int64 `json:"grouped_output_host_weight_f32_bytes"`

	IndexerProjectionDeviceCalls              int   `json:"indexer_projection_device_calls"`
	IndexerProjectionHostCalls                int   `json:"indexer_projection_host_calls"`
	IndexerProjectionDeviceRows               int   `json:"indexer_projection_device_rows"`
	IndexerProjectionHostRows                 int   `json:"indexer_projection_host_rows"`
	IndexerProjectionActivationUploadBytes    int64 `json:"indexer_projection_activation_upload_bytes"`
	IndexerProjectionReadbackBytes            int64 `json:"indexer_projection_readback_bytes"`
	IndexerProjectionNanos                    int64 `json:"indexer_projection_nanos"`
	IndexerScoringCalls                       int   `json:"indexer_scoring_calls"`
	IndexerScoringNanos                       int64 `json:"indexer_scoring_nanos"`
	CompressorProjectionDeviceCalls           int   `json:"compressor_projection_device_calls"`
	CompressorProjectionHostCalls             int   `json:"compressor_projection_host_calls"`
	CompressorProjectionDeviceRows            int   `json:"compressor_projection_device_rows"`
	CompressorProjectionHostRows              int   `json:"compressor_projection_host_rows"`
	CompressorProjectionActivationUploadBytes int64 `json:"compressor_projection_activation_upload_bytes"`
	CompressorProjectionReadbackBytes         int64 `json:"compressor_projection_readback_bytes"`
	CompressorProjectionNanos                 int64 `json:"compressor_projection_nanos"`

	DenseProjectionDeviceCalls           int     `json:"dense_projection_device_calls"`
	DenseProjectionHostCalls             int     `json:"dense_projection_host_calls"`
	DenseProjectionDeviceRows            int     `json:"dense_projection_device_rows"`
	DenseProjectionHostRows              int     `json:"dense_projection_host_rows"`
	DenseProjectionActivationUploadBytes int64   `json:"dense_projection_activation_upload_bytes"`
	DenseProjectionReadbackBytes         int64   `json:"dense_projection_readback_bytes"`
	DenseProjectionNanos                 int64   `json:"dense_projection_nanos"`
	HeadProjectionDeviceCalls            int     `json:"head_projection_device_calls"`
	HeadProjectionHostCalls              int     `json:"head_projection_host_calls"`
	HeadProjectionDeviceRows             int     `json:"head_projection_device_rows"`
	HeadProjectionHostRows               int     `json:"head_projection_host_rows"`
	HeadProjectionActivationUploadBytes  int64   `json:"head_projection_activation_upload_bytes"`
	HeadProjectionReadbackBytes          int64   `json:"head_projection_readback_bytes"`
	HeadProjectionNanos                  int64   `json:"head_projection_nanos"`
	ExpertActivationDeviceCalls          int     `json:"expert_activation_device_calls"`
	ExpertActivationHostCalls            int     `json:"expert_activation_host_calls"`
	ExpertActivationReadbackBytes        int64   `json:"expert_activation_readback_bytes"`
	ExpertActivationNanos                int64   `json:"expert_activation_nanos"`
	IncrementalEngramInjections          int     `json:"incremental_engram_injections"`
	IncrementalEngramRows                int     `json:"incremental_engram_rows"`
	IncrementalEngramHashTokens          int     `json:"incremental_engram_hash_tokens"`
	IncrementalEngramNanos               int64   `json:"incremental_engram_nanos"`
	IncrementalDeviceGateUpCalls         int     `json:"incremental_device_gate_up_calls"`
	IncrementalDeviceDownCalls           int     `json:"incremental_device_down_calls"`
	IncrementalDeviceDispatchNanos       int64   `json:"incremental_device_dispatch_nanos"`
	RoutedLayerDispatches                int     `json:"routed_layer_dispatches"`
	RoutedLayers                         int     `json:"routed_layers"`
	RoutedIDLayers                       int     `json:"routed_id_layers"`
	CPUMissLayers                        int     `json:"cpu_miss_layers"`
	CPUMissExperts                       int     `json:"cpu_miss_experts"`
	CPUMissStreamed                      int     `json:"cpu_miss_streamed"`
	CPUMissNanos                         int64   `json:"cpu_miss_nanos"`
	CPUMissJoinWaitNanos                 int64   `json:"cpu_miss_join_wait_nanos"`
	CPUMissExpertsPerToken               float64 `json:"cpu_miss_experts_per_token"`
	CPUMissNanosPerToken                 float64 `json:"cpu_miss_nanos_per_token"`
	Tokens                               int     `json:"tokens"`
	Faults                               int     `json:"faults"`
	FaultedBytes                         int64   `json:"faulted_bytes"`
	DequantBytes                         int64   `json:"dequant_bytes"`
	ResidentHits                         int     `json:"resident_hits"`
	Contractions                         int     `json:"contractions"`
	FaultDoorNanos                       int64   `json:"fault_nanos"`
	DequantNanos                         int64   `json:"dequant_nanos"`
	ContractionNanos                     int64   `json:"contraction_nanos"`
	FaultNanosPerToken                   float64 `json:"fault_nanos_per_token"`
	DequantNanosPerToken                 float64 `json:"dequant_nanos_per_token"`
	ContractionNanosPerToken             float64 `json:"contraction_nanos_per_token"`
	FaultsPerToken                       float64 `json:"faults_per_token"`
	FaultedBytesPerToken                 float64 `json:"faulted_bytes_per_token"`
	DequantBytesPerToken                 float64 `json:"dequant_bytes_per_token"`
	ResidentHitFraction                  float64 `json:"resident_hit_fraction"`
	ContractionBackend                   string  `json:"contraction_backend"`

	FaultNanosLog2Buckets [v41FaultLatencyBuckets]int `json:"fault_nanos_log2_buckets"`
}

type V41ExpertFaultAttributionPhase = v41ExpertFaultPhaseLedger

type V41ExpertFaultAttribution struct {
	Workload         V41WorkloadLifetime       `json:"workload"`
	WorkloadCoverage V41WorkloadCoverage       `json:"workload_coverage"`
	Prefill          v41ExpertFaultPhaseLedger `json:"prefill"`
	Decode           v41ExpertFaultPhaseLedger `json:"decode"`
}

type v41ExpertFaultLedger struct {
	mu       sync.Mutex
	phase    V41ExpertPhase
	pre      v41ExpertFaultPhaseLedger
	dec      v41ExpertFaultPhaseLedger
	workload V41WorkloadLifetime

	nowNanos func() int64
	backend  string
}

var v41ExpertFaultLedgers sync.Map

func (l *v41ExpertFaultLedger) setPhase(p V41ExpertPhase) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.phase = p
}

func (l *v41ExpertFaultLedger) noteTierFault(raw, dequant int64) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.Coverage.HostMaterialization.MeasuredSamples++
	led.Faults++
	led.FaultedBytes += raw
	led.DequantBytes += dequant
}

func (l *v41ExpertFaultLedger) noteResidentHit() {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.Coverage.HostMaterialization.MeasuredSamples++
	led.ResidentHits++
}

func (l *v41ExpertFaultLedger) noteToken(n int) {
	if l == nil || n <= 0 {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.Tokens += n
}

func (l *v41ExpertFaultLedger) ledgerLocked() *v41ExpertFaultPhaseLedger {
	if l.phase == V41PhasePrefill {
		return &l.pre
	}
	if l.phase == V41PhaseDecode {
		return &l.dec
	}
	return nil
}

func (l *v41ExpertFaultLedger) nowLocked() int64 {
	if l.nowNanos != nil {
		return l.nowNanos()
	}
	return defaultV41ExpertClockNanos()
}

func (l *v41ExpertFaultLedger) noteFaultDoor(nanos int64) {
	l.noteDuration(nanos, func(led *v41ExpertFaultPhaseLedger) {
		led.Coverage.FaultTime.MeasuredSamples++
		led.FaultDoorNanos += nanos
		led.FaultNanosLog2Buckets[v41FaultLatencyBucket(nanos)]++
	})
}

// v41FaultLatencyBuckets spans 1 ns to ~9 minutes in log2 steps.
const v41FaultLatencyBuckets = 40

func v41FaultLatencyBucket(nanos int64) int {
	b := bits.Len64(uint64(nanos)) - 1
	if b < 0 {
		return 0
	}
	if b >= v41FaultLatencyBuckets {
		return v41FaultLatencyBuckets - 1
	}
	return b
}

func (l *v41ExpertFaultLedger) noteDequant(nanos int64) {
	l.noteDuration(nanos, func(led *v41ExpertFaultPhaseLedger) {
		led.DequantNanos += nanos
		led.Coverage.DequantTime.MeasuredSamples++
	})
}

func (l *v41ExpertFaultLedger) noteContraction(nanos int64, measured ...bool) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.Contractions++
	if len(measured) > 0 && measured[0] && nanos >= 0 {
		led.Coverage.ContractionTime.MeasuredSamples++
	} else {
		led.Coverage.ContractionTime.UnavailableSamples++
	}
	if nanos > 0 {
		led.ContractionNanos += nanos
	}
	led.ContractionBackend = l.backendNameLocked()
}

func (l *v41ExpertFaultLedger) noteAttentionContraction(opened int64) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.AttentionContractionCalls++
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed > 0 {
			led.AttentionContractionNanos += elapsed
		}
	}
}

func (l *v41ExpertFaultLedger) noteDuration(nanos int64, add func(*v41ExpertFaultPhaseLedger)) {
	if l == nil || nanos < 0 {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	add(led)
}

func (l *v41ExpertFaultLedger) backendNameLocked() string {
	if l.backend == "" {
		return v41ContractionBackendHost
	}
	return l.backend
}

// setBackend records the contraction-backend identity the notes observe.
func (l *v41ExpertFaultLedger) setBackend(name string) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.backend = name
}

func (l *v41ExpertFaultLedger) snapshot() V41ExpertFaultAttribution {
	out := V41ExpertFaultAttribution{}
	if l == nil {
		return out
	}
	if !l.mu.TryLock() {
		out.WorkloadCoverage = V41WorkloadCoverageDefault()
		out.WorkloadCoverage.Scope = "unavailable"
		out.WorkloadCoverage.Basis = "ledger_busy"
		c := V41ExpertPhaseCoverage{Scope: "unavailable", RequestIsolation: "unsupported", RequestIsolationReason: "ledger_busy", Dependency: "halo-request-observation-context-20261015"}
		busy := V41PhaseFieldCoverage{Status: "unavailable", Reason: "ledger_busy"}
		c.HostMaterialization, c.FaultTime, c.DequantTime = busy, busy, busy
		c.ContractionTime, c.DeviceDispatchTime, c.DeviceActivationTime = busy, busy, busy
		c.HostExpertCombinedTime = busy
		out.Prefill.Coverage, out.Decode.Coverage = c, c
		return out
	}
	defer l.mu.Unlock()
	out.Workload = l.workload
	out.Prefill = l.deriveLocked(l.pre)
	out.Decode = l.deriveLocked(l.dec)
	if out.Workload != (V41WorkloadLifetime{}) || out.Prefill != (V41ExpertFaultAttributionPhase{}) || out.Decode != (V41ExpertFaultAttributionPhase{}) {
		out.WorkloadCoverage = V41WorkloadCoverageDefault()
		if out.Workload.Overflow {
			out.WorkloadCoverage.Basis = "unavailable_counter_overflow"
		}
	}
	return out
}

func (l *v41ExpertFaultLedger) deriveLocked(led v41ExpertFaultPhaseLedger) v41ExpertFaultPhaseLedger {
	if led != (v41ExpertFaultPhaseLedger{}) {
		c := &led.Coverage
		c.Scope = "model_lifetime_serialized_forwards_only"
		c.RequestIsolation = "unsupported"
		c.RequestIsolationReason = "shared_model_phase_selector_can_misattribute_overlapping_forwards"
		c.Dependency = "halo-request-observation-context-20261015;fak#13869"
		c.RingPageInSemantics = "H2D_upload_bytes_not_OS_faults_physical_disk_reads_or_host_f32_dequant"
		v41DeriveFieldCoverage(&c.ContractionTime, "count_only_or_invalid_clock_pair")
		c.ContractionTime.Boundary = "host_observed_routed_contraction_excludes_weight_materialization"
		c.ContractionTime.Outcome = "successful_contractions"
		v41DeriveFieldCoverage(&c.HostExpertCombinedTime, "combined_host_expert_clock_pair_not_observed")
		c.HostExpertCombinedTime.Boundary = "host_first_row_envelope_including_cohort_gate_up_dequant_dots_activation_weighting_and_down_excluding_weight_faults_and_down_materialization"
		c.HostExpertCombinedTime.Outcome = "attempted_combined_host_expert_including_failed_attempts"
		c.HostExpertCombinedTime.Overlap = "disjoint_from_legacy_split_samples_do_not_partition_into_dequant_and_contraction"
		if led.HostExpertCombinedCalls == 0 {
			c.HostExpertCombinedTime.Status, c.HostExpertCombinedTime.Reason = "not_applicable", "row_streamed_host_expert_not_observed"
		} else if c.ContractionTime.UnavailableSamples > 0 {
			c.ContractionTime.Reason = "combined_host_expert_split_unavailable_or_invalid_clock_pair"
		}
		v41DeriveFieldCoverage(&c.DeviceDispatchTime, "no_completed_clock_pair")
		c.DeviceDispatchTime.Boundary = "host_observed_attempt_submission_through_return_or_failure_completion_not_guaranteed"
		c.DeviceDispatchTime.Overlap = "overlaps_device_activation_do_not_sum"
		c.DeviceDispatchTime.Outcome = "attempted_work_including_failed_attempts_not_success_qualified"
		v41DeriveFieldCoverage(&c.DeviceActivationTime, "no_completed_clock_pair")
		c.DeviceActivationTime.Boundary = "host_observed_activation_attempt_envelope_including_copy_validation_and_host_fallback"
		c.DeviceActivationTime.Overlap = "may_enclose_device_dispatch_and_copy_validation_do_not_sum"
		c.DeviceActivationTime.Outcome = "attempted_activation_including_failed_attempts_not_success_qualified"
		for _, timing := range []*V41PhaseFieldCoverage{&c.FaultTime, &c.DequantTime} {
			if missing := led.Faults - timing.MeasuredSamples; missing > 0 {
				timing.UnavailableSamples = missing
			}
			v41DeriveFieldCoverage(timing, "host_timing_producer_not_observed")
			if timing.MeasuredSamples == 0 && led.Faults == 0 && (c.DeviceBypassContractions > 0 || led.ResidentHits > 0) {
				timing.Status, timing.Reason = "not_applicable", "host_tier_materialization_not_used_by_observed_resolutions"
			}
			timing.Outcome = "attempted_materialization_including_failed_attempts"
		}
		c.FaultTime.Boundary = "host_checkpoint_fault_door_not_OS_fault_or_physical_disk_latency"
		c.DequantTime.Boundary = "host_f32_weight_materialization"
		if led.HostExpertCombinedCalls > 0 && c.DequantTime.UnavailableSamples > 0 {
			c.DequantTime.Reason = "combined_host_expert_split_unavailable_or_no_completed_clock_pair"
		}
		h := &c.HostMaterialization
		h.Boundary = "host_weight_resolution_only_not_OS_fault_or_physical_disk_measurement"
		switch {
		case h.MeasuredSamples > 0 && c.DeviceBypassContractions > 0:
			h.Status, h.Reason = "partial", "mixed_host_resolution_and_device_bypass"
		case h.MeasuredSamples > 0:
			h.Status, h.Reason = "measured", "host_resolution_producer_observed"
		case c.DeviceBypassContractions > 0:
			h.Status, h.Reason = "not_applicable", "device_contractions_bypass_host_materialization_producers"
		default:
			h.Status, h.Reason = "unavailable", "host_materialization_producer_not_observed"
		}
	}
	if led.Tokens > 0 {
		ft := float64(led.Tokens)
		led.FaultsPerToken = float64(led.Faults) / ft
		led.FaultedBytesPerToken = float64(led.FaultedBytes) / ft
		led.DequantBytesPerToken = float64(led.DequantBytes) / ft
		led.FaultNanosPerToken = float64(led.FaultDoorNanos) / ft
		led.DequantNanosPerToken = float64(led.DequantNanos) / ft
		led.ContractionNanosPerToken = float64(led.ContractionNanos) / ft
		led.CPUMissExpertsPerToken = float64(led.CPUMissExperts) / ft
		led.CPUMissNanosPerToken = float64(led.CPUMissNanos) / ft
	}
	if denom := led.ResidentHits + led.Faults; denom > 0 {
		led.ResidentHitFraction = float64(led.ResidentHits) / float64(denom)
	}
	if led.Contractions > 0 && led.ContractionBackend == "" {
		led.ContractionBackend = v41ContractionBackendHost
	}
	return led
}

func v41DeriveFieldCoverage(c *V41PhaseFieldCoverage, reason string) {
	switch {
	case c.MeasuredSamples > 0 && c.UnavailableSamples > 0:
		c.Status, c.Reason = "partial", reason
	case c.MeasuredSamples > 0:
		c.Status, c.Reason = "measured", ""
	default:
		c.Status, c.Reason = "unavailable", reason
	}
}

func v41ExpertFaultLedgerOf(m *Model, install bool) *v41ExpertFaultLedger {
	if m == nil {
		return nil
	}
	key := weak.Make(m)
	if l, ok := v41ExpertFaultLedgers.Load(key); ok || !install {
		ledger, _ := l.(*v41ExpertFaultLedger)
		return ledger
	}
	l, loaded := v41ExpertFaultLedgers.LoadOrStore(key, &v41ExpertFaultLedger{})
	if !loaded {
		runtime.AddCleanup(m, func(k weak.Pointer[Model]) { v41ExpertFaultLedgers.Delete(k) }, key)
	}
	return l.(*v41ExpertFaultLedger)
}

func (m *Model) v41SetExpertFaultPhase(p V41ExpertPhase) {
	l := v41ExpertFaultLedgerOf(m, true)
	l.setPhase(p)
}

func (m *Model) v41ExpertFaultPhase() V41ExpertPhase {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return V41PhaseUnknown
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.phase
}

func (m *Model) v41NoteExpertFaultToken(n int) {
	v41ExpertFaultLedgerOf(m, false).noteToken(n)
}

func (m *Model) v41NoteExpertTierFault(rawBytes, dequantBytes int64) {
	v41ExpertFaultLedgerOf(m, false).noteTierFault(rawBytes, dequantBytes)
}

func (m *Model) v41NoteExpertResidentHit() {
	v41ExpertFaultLedgerOf(m, false).noteResidentHit()
}

func (m *Model) V41ExpertFaultAttribution() V41ExpertFaultAttribution {
	return v41ExpertFaultLedgerOf(m, false).snapshot()
}

const v41ContractionBackendHost = "host"

func (m *Model) v41SetExpertTimeClock(now func() int64) {
	l := v41ExpertFaultLedgerOf(m, true)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.nowNanos = now
}

func (m *Model) v41NowNanos() int64 {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.nowLocked()
}

func (m *Model) v41SetContractionBackend(name string) {
	l := v41ExpertFaultLedgerOf(m, true)
	if l == nil {
		return
	}
	if name == "" {
		name = v41ContractionBackendHost
	}
	l.setBackend(name)
}

func (m *Model) v41NoteExpertFaultDoorNanos(nanos int64) {
	v41ExpertFaultLedgerOf(m, false).noteFaultDoor(nanos)
}

func (m *Model) v41NoteExpertDequantNanos(nanos int64) {
	v41ExpertFaultLedgerOf(m, false).noteDequant(nanos)
}

func (m *Model) v41NoteExpertContraction() {
	v41ExpertFaultLedgerOf(m, false).noteContraction(0)
}

func (m *Model) v41NoteExpertContractionNanos(nanos int64) {
	v41ExpertFaultLedgerOf(m, false).noteContraction(nanos, true)
}

func (m *Model) v41NoteDeviceExpertContraction() {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if led := l.ledgerLocked(); led != nil {
		led.Contractions++
		led.ContractionBackend = l.backendNameLocked()
		led.Coverage.ContractionTime.UnavailableSamples++
		led.Coverage.DeviceBypassContractions++
	}
}

func (m *Model) v41NoteAttentionContraction(opened int64) {
	v41ExpertFaultLedgerOf(m, false).noteAttentionContraction(opened)
}

func (m *Model) v41NoteRoutedLayerDispatches(id bool, dispatches int) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.RoutedLayers++
	if id {
		led.RoutedIDLayers++
	}
	led.RoutedLayerDispatches += dispatches
}

func (m *Model) v41NoteCPUMiss(experts, streamed int, cpuNanos, waitNanos int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.CPUMissLayers++
	led.CPUMissExperts += experts
	led.CPUMissStreamed += streamed
	led.CPUMissNanos += cpuNanos
	led.CPUMissJoinWaitNanos += waitNanos
}

func (m *Model) v41NoteIncrementalDeviceDispatch(gateUp bool, opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	if gateUp {
		led.IncrementalDeviceGateUpCalls++
	} else {
		led.IncrementalDeviceDownCalls++
	}
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed >= 0 {
			led.IncrementalDeviceDispatchNanos += elapsed
			led.Coverage.DeviceDispatchTime.MeasuredSamples++
		} else {
			led.Coverage.DeviceDispatchTime.UnavailableSamples++
		}
	}
}

func (m *Model) v41NoteIncrementalDeviceDispatchElapsed(opened int64) {
	if opened == 0 {
		return
	}
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if led := l.ledgerLocked(); led != nil {
		if elapsed := l.nowLocked() - opened; elapsed >= 0 {
			led.IncrementalDeviceDispatchNanos += elapsed
			led.Coverage.DeviceDispatchTime.MeasuredSamples++
		} else {
			led.Coverage.DeviceDispatchTime.UnavailableSamples++
		}
	}
}

func (m *Model) v41NoteIncrementalEngram(injections, rows, hashTokens int, nanos int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.IncrementalEngramInjections += injections
	led.IncrementalEngramRows += rows
	led.IncrementalEngramHashTokens += hashTokens
	if nanos > 0 {
		led.IncrementalEngramNanos += nanos
	}
}

func (m *Model) v41NoteExpertActivation(device, host int, readbackBytes int64, opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.ExpertActivationDeviceCalls += device
	led.ExpertActivationHostCalls += host
	led.ExpertActivationReadbackBytes += readbackBytes
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed >= 0 {
			led.ExpertActivationNanos += elapsed
			led.Coverage.DeviceActivationTime.MeasuredSamples++
		} else {
			led.Coverage.DeviceActivationTime.UnavailableSamples++
		}
	}
}

func (m *Model) v41NoteCompressorProjection(deviceCalls, hostCalls, deviceRows, hostRows int, upload, readback int64, opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.CompressorProjectionDeviceCalls += deviceCalls
	led.CompressorProjectionHostCalls += hostCalls
	led.CompressorProjectionDeviceRows += deviceRows
	led.CompressorProjectionHostRows += hostRows
	led.CompressorProjectionActivationUploadBytes += upload
	led.CompressorProjectionReadbackBytes += readback
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed > 0 {
			led.CompressorProjectionNanos += elapsed
		}
	}
}
func (m *Model) v41NoteIndexerProjection(deviceCalls, hostCalls, deviceRows, hostRows int, upload, readback int64, opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.IndexerProjectionDeviceCalls += deviceCalls
	led.IndexerProjectionHostCalls += hostCalls
	led.IndexerProjectionDeviceRows += deviceRows
	led.IndexerProjectionHostRows += hostRows
	led.IndexerProjectionActivationUploadBytes += upload
	led.IndexerProjectionReadbackBytes += readback
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed > 0 {
			led.IndexerProjectionNanos += elapsed
		}
	}
}

func (m *Model) v41NoteIndexerScoring(opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.IndexerScoringCalls++
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed > 0 {
			led.IndexerScoringNanos += elapsed
		}
	}
}

func (m *Model) v41NoteDenseProjection(deviceCalls, hostCalls, deviceRows, hostRows int, upload, readback int64, opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.DenseProjectionDeviceCalls += deviceCalls
	led.DenseProjectionHostCalls += hostCalls
	led.DenseProjectionDeviceRows += deviceRows
	led.DenseProjectionHostRows += hostRows
	led.DenseProjectionActivationUploadBytes += upload
	led.DenseProjectionReadbackBytes += readback
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed > 0 {
			led.DenseProjectionNanos += elapsed
		}
	}
}

func (m *Model) v41NoteHeadProjection(deviceCalls, hostCalls, deviceRows, hostRows int, upload, readback int64, opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.HeadProjectionDeviceCalls += deviceCalls
	led.HeadProjectionHostCalls += hostCalls
	led.HeadProjectionDeviceRows += deviceRows
	led.HeadProjectionHostRows += hostRows
	led.HeadProjectionActivationUploadBytes += upload
	led.HeadProjectionReadbackBytes += readback
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed > 0 {
			led.HeadProjectionNanos += elapsed
		}
	}
}

func (m *Model) v41NoteGroupedOutput(deviceCalls, hostCalls, deviceRows, hostRows, matmulCalls int, upload, readback, hostBytes, opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.GroupedOutputDeviceCalls += deviceCalls
	led.GroupedOutputHostCalls += hostCalls
	led.GroupedOutputDeviceRows += deviceRows
	led.GroupedOutputHostRows += hostRows
	led.GroupedOutputMatMulCalls += matmulCalls
	led.GroupedOutputActivationUploadBytes += upload
	led.GroupedOutputReadbackBytes += readback
	led.GroupedOutputHostWeightF32Bytes += hostBytes
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed > 0 {
			led.GroupedOutputNanos += elapsed
		}
	}
}

func (m *Model) v41NoteEngramProjection(deviceCalls, hostCalls, deviceRows, hostRows, matmulCalls int, upload, readback, hostBytes, opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.EngramProjectionDeviceCalls += deviceCalls
	led.EngramProjectionHostCalls += hostCalls
	led.EngramProjectionDeviceRows += deviceRows
	led.EngramProjectionHostRows += hostRows
	led.EngramProjectionMatMulCalls += matmulCalls
	led.EngramProjectionActivationUploadBytes += upload
	led.EngramProjectionReadbackBytes += readback
	led.EngramProjectionHostWeightF32Bytes += hostBytes
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed > 0 {
			led.EngramProjectionNanos += elapsed
		}
	}
}

func (m *Model) v41NoteMHCProjection(deviceCalls, hostCalls, deviceRows, hostRows, matmulCalls int, upload, readback, hostBytes, opened int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.MHCProjectionDeviceCalls += deviceCalls
	led.MHCProjectionHostCalls += hostCalls
	led.MHCProjectionDeviceRows += deviceRows
	led.MHCProjectionHostRows += hostRows
	led.MHCProjectionMatMulCalls += matmulCalls
	led.MHCProjectionActivationUploadBytes += upload
	led.MHCProjectionReadbackBytes += readback
	led.MHCProjectionHostWeightF32Bytes += hostBytes
	if opened != 0 {
		if elapsed := l.nowLocked() - opened; elapsed > 0 {
			led.MHCProjectionNanos += elapsed
		}
	}
}

func (m *Model) v41NoteExpertStreamedDequant(bytes int64) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil || bytes <= 0 {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if led := l.ledgerLocked(); led != nil {
		led.DequantBytes += bytes
	}
}

func (m *Model) v41NoteHostExpertCombined(opened int64, success bool) {
	l := v41ExpertFaultLedgerOf(m, false)
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	led := l.ledgerLocked()
	if led == nil {
		return
	}
	led.HostExpertCombinedCalls++
	c := &led.Coverage.HostExpertCombinedTime
	if elapsed := l.nowLocked() - opened; opened != 0 && elapsed >= 0 {
		led.HostExpertCombinedNanos += elapsed
		c.MeasuredSamples++
	} else {
		c.UnavailableSamples++
	}
	if success {
		led.Contractions++
		led.Coverage.ContractionTime.UnavailableSamples++
		led.ContractionBackend = l.backendNameLocked()
	}
}
