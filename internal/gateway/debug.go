package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/guardvars"
	"github.com/anthony-chaudhary/fak/internal/harnessres"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/resumemetrics"
	"github.com/anthony-chaudhary/fak/internal/runtimeobs"
)

type debugRetainedReleaseVars struct {
	StartedAt   time.Time `json:"started_at"`
	CompletedAt time.Time `json:"completed_at"`
	Summary     string    `json:"summary"`
	Comparison  string    `json:"comparison"`
}

type debugVarsResponse struct {
	RuntimeSnapshot  *debugRuntimeSnapshot          `json:"runtime_snapshot,omitempty"`
	RetainedRelease  *debugRetainedReleaseVars      `json:"retained_release,omitempty"`
	Gateway          debugGatewayVars               `json:"gateway"`
	Runtime          debugRuntimeVars               `json:"runtime"`
	Kernel           debugKernelVars                `json:"kernel"`
	Inference        debugInferenceVars             `json:"inference"`
	Upstream         debugUpstreamVars              `json:"upstream"`
	VCache           *debugVCacheVars               `json:"vcache,omitempty"`
	CacheAttribution *debugCacheAttributionVars     `json:"cache_attribution,omitempty"`
	ManagedCache     *debugManagedCacheVars         `json:"managed_cache,omitempty"`
	TokenSavings     debugTokenSavingsVars          `json:"token_savings"`
	ShrinkLevers     *debugShrinkLeverVars          `json:"shrink_levers,omitempty"`
	VCacheFamilies   *debugVCacheFamiliesVars       `json:"vcache_families,omitempty"`
	VCacheGovernor   []vcacheGovernorDecisionRecord `json:"vcache_governor_journal,omitempty"`
	VCacheGovQuality *vcacheGovernorQualityVars     `json:"vcache_governor_quality,omitempty"`
	VCacheWarmth     []vcacheWarmthDemotionRecord   `json:"vcache_warmth_demotions,omitempty"`
	ModelLoad        *debugModelLoadVars            `json:"model_load,omitempty"`
	Startup          debugStartupVars               `json:"startup"`
	KVMemory         *debugKVMemoryVars             `json:"kv_memory,omitempty"`
	RequestMemory    *debugRequestMemoryVars        `json:"request_memory,omitempty"`
	MemoryPlanDiff   *compute.MemoryPlanLedgerDiff  `json:"memory_plan_diff,omitempty"`
	MoEResidency     *debugMoEResidencyVars         `json:"moe_residency,omitempty"`
	RequestAdmission *debugRequestAdmissionVars     `json:"request_admission,omitempty"`
	Sessions         []debugSessionVars             `json:"sessions,omitempty"`
	Assumptions      []SessionAssumption            `json:"assumptions,omitempty"`
	ContextQueries   []ContextQueryAuditRecord      `json:"context_queries,omitempty"`
	Endpoints        *SessionEndpoints              `json:"endpoints,omitempty"`
	Adjudication     *AdjudicationSummary           `json:"adjudication,omitempty"`
	Harness          *SessionHarness                `json:"harness,omitempty"`
	Fleet            *SessionFleet                  `json:"fleet,omitempty"`
	StartupReport    string                         `json:"startup_report,omitempty"`
	Watchdog         *resumemetrics.Snapshot        `json:"watchdog,omitempty"`
	Metrics          debugMetricsVars               `json:"metrics"`
}

type debugInferenceVars struct {
	Turns                  uint64           `json:"turns"`
	PromptTokens           uint64           `json:"prompt_tokens"`
	CompletionTokens       uint64           `json:"completion_tokens"`
	DurationSeconds        float64          `json:"duration_seconds"`
	OutputTokensPerSecond  float64          `json:"output_tokens_per_second"`
	TTFTTurns              uint64           `json:"ttft_turns"`
	PrefillSeconds         float64          `json:"prefill_seconds"`
	MeanTTFTSeconds        float64          `json:"mean_ttft_seconds"`
	PrefillTokensPerSecond float64          `json:"prefill_tokens_per_second"`
	DecodeTokensPerSecond  float64          `json:"decode_tokens_per_second"`
	InflightMaxAgeSeconds  float64          `json:"inflight_max_age_seconds"`
	V41GroupedPaths        map[string]int64 `json:"v41_grouped_paths,omitempty"`
}

type debugUpstreamVars struct {
	ErrorsByKind             map[string]uint64 `json:"errors_by_kind"`
	Retries                  uint64            `json:"retries"`
	RetryWaitSeconds         float64           `json:"retry_wait_seconds"`
	AuthRefreshByOutcome     map[string]uint64 `json:"auth_refresh_by_outcome"`
	ForbiddenRetryByOutcome  map[string]uint64 `json:"forbidden_retry_by_outcome"`
	AccountFailoverByOutcome map[string]uint64 `json:"account_failover_by_outcome"`
	LastForbiddenDetail      string            `json:"last_forbidden_detail,omitempty"`
	ProviderExtraBodySet     bool              `json:"provider_extra_body_set"`
	ProviderExtraBodyKeys    []string          `json:"provider_extra_body_keys,omitempty"`
}

type debugGatewayVars struct {
	Up               bool    `json:"up"`
	Version          string  `json:"version"`
	Engine           string  `json:"engine"`
	Model            string  `json:"model"`
	VDSO             bool    `json:"vdso"`
	AuthRequired     bool    `json:"auth_required"`
	StartTimeUnix    int64   `json:"start_time_unix"`
	UptimeSeconds    float64 `json:"uptime_seconds"`
	InflightRequests int64   `json:"inflight_requests"`
}

type debugRuntimeVars struct {
	GoVersion    string             `json:"go_version"`
	GOOS         string             `json:"goos"`
	GOARCH       string             `json:"goarch"`
	NumCPU       int                `json:"num_cpu"`
	GOMAXPROCS   int                `json:"gomaxprocs"`
	NumGoroutine int                `json:"num_goroutine"`
	Memory       debugMemoryVars    `json:"memory"`
	GoRuntime    runtimeobs.Receipt `json:"go_runtime"`
}

var goRuntimeCollector = sync.OnceValue(func() *runtimeobs.Collector {
	return runtimeobs.New(runtimeobs.WithRSSReader(selfRSSReader(runtime.GOOS)))
})

func selfRSSReader(goos string) func() (uint64, bool) {
	switch goos {
	case "linux", "windows":
		return selfRSSBytes
	case "darwin":
		return harnessres.DarwinSelfRSSReader()
	}
	return nil
}

// selfRSSBytes reads this process's resident set through harnessres.
func selfRSSBytes() (uint64, bool) {
	pr, ok := harnessres.ReadProcessResource(os.Getpid())
	if !ok || !pr.HaveRSS {
		return 0, false
	}
	return pr.RSSBytes, true
}

type debugMemoryVars struct {
	AllocBytes      uint64 `json:"alloc_bytes"`
	TotalAllocBytes uint64 `json:"total_alloc_bytes"`
	SysBytes        uint64 `json:"sys_bytes"`
	HeapAllocBytes  uint64 `json:"heap_alloc_bytes"`
	HeapSysBytes    uint64 `json:"heap_sys_bytes"`
	HeapObjects     uint64 `json:"heap_objects"`
	StackInuseBytes uint64 `json:"stack_inuse_bytes"`
	NextGCBytes     uint64 `json:"next_gc_bytes"`
	LastGCUnixNano  uint64 `json:"last_gc_unix_nano"`
	NumGC           uint32 `json:"num_gc"`

	AllocBytesPerSec uint64 `json:"alloc_bytes_per_sec"`
	PeakHeapSysBytes uint64 `json:"peak_heap_sys_bytes"`
	// PeakAllocBytes is the high-water mark of live heap.
	PeakAllocBytes uint64 `json:"peak_alloc_bytes"`
}

// newDebugMemoryVars renders one MemStats sample plus the derived rate/peak fields.
func newDebugMemoryVars(mem *runtime.MemStats) debugMemoryVars {
	perSec, peakSys, peakAlloc := procMemory.observe(mem)
	return debugMemoryVars{
		AllocBytes:       mem.Alloc,
		TotalAllocBytes:  mem.TotalAlloc,
		SysBytes:         mem.Sys,
		HeapAllocBytes:   mem.HeapAlloc,
		HeapSysBytes:     mem.HeapSys,
		HeapObjects:      mem.HeapObjects,
		StackInuseBytes:  mem.StackInuse,
		NextGCBytes:      mem.NextGC,
		LastGCUnixNano:   mem.LastGC,
		NumGC:            mem.NumGC,
		AllocBytesPerSec: perSec,
		PeakHeapSysBytes: peakSys,
		PeakAllocBytes:   peakAlloc,
	}
}

type memoryWatermarks struct {
	bootUnixNano int64
	peakHeapSys  atomic.Uint64
	peakAlloc    atomic.Uint64
}

var procMemory = memoryWatermarks{bootUnixNano: time.Now().UnixNano()}

func (m *memoryWatermarks) observe(ms *runtime.MemStats) (perSec, peakSys, peakAlloc uint64) {
	for {
		old := m.peakHeapSys.Load()
		if ms.HeapSys <= old || m.peakHeapSys.CompareAndSwap(old, ms.HeapSys) {
			break
		}
	}
	for {
		old := m.peakAlloc.Load()
		if ms.Alloc <= old || m.peakAlloc.CompareAndSwap(old, ms.Alloc) {
			break
		}
	}
	if elapsed := time.Now().UnixNano() - m.bootUnixNano; elapsed > 0 {
		perSec = uint64(float64(ms.TotalAlloc) / (float64(elapsed) / 1e9))
	}
	return perSec, m.peakHeapSys.Load(), m.peakAlloc.Load()
}

type debugKernelVars struct {
	CUDAGraphReplays uint64  `json:"cuda_graph_replays"`
	Submits          int64   `json:"submits"`
	VDSOHits         int64   `json:"vdso_hits"`
	EngineCalls      int64   `json:"engine_calls"`
	Denies           int64   `json:"denies"`
	Transforms       int64   `json:"transforms"`
	Quarantines      int64   `json:"quarantines"`
	ResultDenies     int64   `json:"result_denies"`
	Admitted         int64   `json:"admitted"`
	VDSOHitRatio     float64 `json:"vdso_hit_ratio"`
}

var debugCUDAGraphReplays = compute.CUDAGraphReplays

// debugV41GroupedPaths is a package var so tests can stub the model counter source.
var debugV41GroupedPaths = model.V41GroupedPathSnapshot

type debugMetricsVars struct {
	HTTP                 []debugHTTPMetricVars           `json:"http"`
	Operations           []debugOperationMetricVars      `json:"operations"`
	Compaction           debugCompactionVars             `json:"compaction"`
	RequestMemory        []debugRequestMemoryMetricVars  `json:"request_memory,omitempty"`
	RequestMemoryFit     []debugRequestMemoryFitVars     `json:"request_memory_fit,omitempty"`
	RequestMemoryTokens  []debugRequestMemoryTokenVars   `json:"request_memory_tokens,omitempty"`
	InKernelOOM          []debugInKernelOOMVars          `json:"in_kernel_oom"`
	InKernelOOMRetries   []debugInKernelOOMRetryVars     `json:"in_kernel_oom_retries,omitempty"`
	InKernelPressureTrim []debugInKernelPressureTrimVars `json:"in_kernel_pressure_trims,omitempty"`
}

type debugModelLoadVars struct {
	LoadID              string                         `json:"load_id"`
	RecordedUnixMS      int64                          `json:"recorded_unix_ms"`
	Source              string                         `json:"source"`
	Mode                string                         `json:"mode"`
	TotalSeconds        float64                        `json:"total_seconds"`
	Bytes               int64                          `json:"bytes"`
	Tensors             int                            `json:"tensors"`
	Bottleneck          string                         `json:"bottleneck"`
	Phases              []debugModelLoadPhaseVars      `json:"phases"`
	MemoryPlan          []debugModelLoadMemoryPlanVars `json:"memory_plan,omitempty"`
	MemoryCapacities    []debugModelLoadCapacityVars   `json:"memory_capacities,omitempty"`
	MemoryFit           []debugMemoryFitVars           `json:"memory_fit,omitempty"`
	MemoryHeadroomRatio float64                        `json:"memory_headroom_ratio,omitempty"`
	FitConfirm          *ModelLoadFitConfirm           `json:"fit_confirm,omitempty"`
	PlanLedgerDiff      *compute.MemoryPlanLedgerDiff  `json:"plan_ledger_diff,omitempty"`
	LoadPaths           []debugModelLoadPathVars       `json:"load_paths,omitempty"`
	StartupResidency    *debugModelLoadResidencyVars   `json:"page_cache,omitempty"`
	Messages            []StartupMessage               `json:"messages,omitempty"`
}

type debugModelLoadResidencyVars struct {
	StartupCase   string `json:"startup_case"`
	ResidentBytes int64  `json:"resident_bytes"`
	FileBytes     int64  `json:"file_bytes"`
	Files         int    `json:"files"`
}

type debugModelLoadPathVars struct {
	QuantType       string `json:"quant_type"`
	Class           string `json:"class"`
	ResidentTensors int    `json:"resident_tensors"`
	ResidentBytes   int64  `json:"resident_bytes"`
	DequantTensors  int    `json:"dequant_tensors"`
	DequantBytes    int64  `json:"dequant_bytes"`
}

type debugStartupVars struct {
	Status             string                  `json:"status"`
	StartedAt          string                  `json:"started_at,omitempty"`
	ReadyAt            string                  `json:"ready_at,omitempty"`
	TimeToReadySeconds float64                 `json:"time_to_ready_seconds"`
	UnaccountedSeconds float64                 `json:"unaccounted_seconds"`
	Phases             []debugStartupPhaseVars `json:"phases,omitempty"`
	Messages           []StartupMessage        `json:"messages,omitempty"`
	ModelLoad          *debugModelLoadVars     `json:"model_load,omitempty"`
}

type debugStartupPhaseVars struct {
	Name       string  `json:"name"`
	Seconds    float64 `json:"seconds"`
	Provenance string  `json:"provenance"`
	Stage      string  `json:"stage"`
}

type debugModelLoadPhaseVars struct {
	Phase   string  `json:"phase"`
	Seconds float64 `json:"seconds"`
	Bytes   int64   `json:"bytes"`
	Tensors int     `json:"tensors"`
}

type debugModelLoadMemoryPlanVars struct {
	Class  string `json:"class"`
	Scope  string `json:"scope"`
	Bytes  int64  `json:"bytes"`
	Detail string `json:"detail,omitempty"`
	DType  string `json:"dtype,omitempty"`
}

type debugModelLoadCapacityVars struct {
	Scope      string `json:"scope"`
	TotalBytes int64  `json:"total_bytes"`
	FreeBytes  int64  `json:"free_bytes,omitempty"`
	Known      bool   `json:"known"`
	FreeKnown  bool   `json:"free_known"`
}

type debugMemoryFitVars struct {
	Scope         string `json:"scope"`
	WantBytes     int64  `json:"want_bytes"`
	BudgetBytes   int64  `json:"budget_bytes,omitempty"`
	MarginBytes   int64  `json:"margin_bytes,omitempty"`
	CapacityKnown bool   `json:"capacity_known"`
	FreeKnown     bool   `json:"free_known"`
}

type debugKVMemoryVars struct {
	Enabled                bool    `json:"enabled"`
	Backend                string  `json:"backend"`
	MemoryClass            string  `json:"memory_class"`
	Scope                  string  `json:"scope"`
	DType                  string  `json:"dtype,omitempty"`
	BytesPerToken          int64   `json:"bytes_per_token"`
	ResidentTokens         int     `json:"resident_tokens,omitempty"`
	ResidentBytes          int64   `json:"resident_bytes,omitempty"`
	CapacityKnown          bool    `json:"capacity_known"`
	CapacityFreeKnown      bool    `json:"capacity_free_known"`
	CapacityTotalBytes     int64   `json:"capacity_total_bytes,omitempty"`
	CapacityFreeBytes      int64   `json:"capacity_free_bytes,omitempty"`
	HeadroomRatio          float64 `json:"headroom_ratio,omitempty"`
	FitBudgetBytes         int64   `json:"fit_budget_bytes,omitempty"`
	FitMarginBytes         int64   `json:"fit_margin_bytes,omitempty"`
	BudgetTokens           int     `json:"budget_tokens,omitempty"`
	LRUTokens              int     `json:"lru_tokens,omitempty"`
	MaxDepthTokens         int     `json:"max_depth_tokens,omitempty"`
	Nodes                  int     `json:"nodes,omitempty"`
	Leaves                 int     `json:"leaves,omitempty"`
	Evictions              int     `json:"evictions,omitempty"`
	PolicyEvictions        int     `json:"policy_evictions,omitempty"`
	Splits                 int     `json:"splits,omitempty"`
	L1DeviceResidentBytes  int64   `json:"l1_device_resident_bytes,omitempty"`
	L1HostResidentBytes    int64   `json:"l1_host_resident_bytes,omitempty"`
	L2HostResidentBytes    int64   `json:"l2_host_resident_bytes,omitempty"`
	L2HostCapacityBytes    int64   `json:"l2_host_capacity_bytes,omitempty"`
	L1Hits                 int     `json:"l1_hits,omitempty"`
	L1Misses               int     `json:"l1_misses,omitempty"`
	L1Faults               int     `json:"l1_faults,omitempty"`
	L1HitTokens            int     `json:"l1_hit_tokens,omitempty"`
	L2Hits                 int     `json:"l2_hits,omitempty"`
	L2Misses               int     `json:"l2_misses,omitempty"`
	L2Faults               int     `json:"l2_faults,omitempty"`
	L2HitTokens            int     `json:"l2_hit_tokens,omitempty"`
	L2StageBytes           int64   `json:"l2_stage_bytes,omitempty"`
	L2RestoreBytes         int64   `json:"l2_restore_bytes,omitempty"`
	L2Evictions            int     `json:"l2_evictions,omitempty"`
	L3Enabled              bool    `json:"l3_enabled"`
	L3ReferencedBytes      int64   `json:"l3_referenced_bytes,omitempty"`
	L3Hits                 int     `json:"l3_hits,omitempty"`
	L3Misses               int     `json:"l3_misses,omitempty"`
	L3Faults               int     `json:"l3_faults,omitempty"`
	L3HitTokens            int     `json:"l3_hit_tokens,omitempty"`
	L3StageBytes           int64   `json:"l3_stage_bytes,omitempty"`
	L3RestoreBytes         int64   `json:"l3_restore_bytes,omitempty"`
	L3StageNanos           int64   `json:"l3_stage_nanos,omitempty"`
	L3RestoreNanos         int64   `json:"l3_restore_nanos,omitempty"`
	L3StageFaults          int     `json:"l3_stage_faults,omitempty"`
	L3RestoreFaults        int     `json:"l3_restore_faults,omitempty"`
	LocalL3Enabled         bool    `json:"local_l3_enabled"`
	LocalL3BudgetBytes     int64   `json:"local_l3_budget_bytes,omitempty"`
	LocalL3ReferencedBytes int64   `json:"local_l3_referenced_bytes,omitempty"`
	LocalL3Hits            int     `json:"local_l3_hits,omitempty"`
	LocalL3Misses          int     `json:"local_l3_misses,omitempty"`
	LocalL3Faults          int     `json:"local_l3_faults,omitempty"`
	LocalL3HitTokens       int     `json:"local_l3_hit_tokens,omitempty"`
	LocalL3StageBytes      int64   `json:"local_l3_stage_bytes,omitempty"`
	LocalL3RestoreBytes    int64   `json:"local_l3_restore_bytes,omitempty"`
	LocalL3Evictions       int     `json:"local_l3_evictions,omitempty"`
}

type debugMoEResidencyVars struct {
	Requests   int64                              `json:"requests"`
	Tokens     int64                              `json:"tokens"`
	Checkpoint *agent.CheckpointResidencySnapshot `json:"checkpoint,omitempty"`
	V41Phases  *agent.V41PhaseLifetimeSnapshot    `json:"v41_phases,omitempty"`

	Lookups     int64 `json:"lookups"`
	Hits        int64 `json:"hits"`
	PageIns     int64 `json:"page_ins"`
	Evictions   int64 `json:"evictions"`
	Refusals    int64 `json:"refusals"`
	PageInBytes int64 `json:"page_in_bytes"`

	BudgetBytes int64 `json:"budget_bytes,omitempty"`
	PeakBytes   int64 `json:"peak_bytes,omitempty"`

	HitRate             float64 `json:"hit_rate"`
	RefusalRate         float64 `json:"refusal_rate"`
	ExpertBytesPerToken float64 `json:"expert_bytes_per_token"`
	PeakBudgetUsed      float64 `json:"peak_budget_used,omitempty"`

	Experts              int     `json:"experts,omitempty"`
	ExpertsPerToken      int     `json:"experts_per_token,omitempty"`
	ActivatedFraction    float64 `json:"activated_fraction,omitempty"`
	PlacementBasis       string  `json:"placement_basis,omitempty"`
	PlacementDrift       float64 `json:"placement_drift,omitempty"`
	PlacementServedShare float64 `json:"placement_served_share,omitempty"`
	SharedRingAgents     int     `json:"shared_ring_agents,omitempty"`
	AgentsPerPageIn      float64 `json:"agents_per_page_in,omitempty"`

	ReconciliationFailures int64    `json:"reconciliation_failures"`
	FailedChecks           []string `json:"failed_checks,omitempty"`
}

type debugRequestMemoryVars struct {
	Backend       string                         `json:"backend"`
	PromptTokens  int                            `json:"prompt_tokens"`
	MaxNewTokens  int                            `json:"max_new_tokens"`
	PlannedTokens int                            `json:"planned_tokens"`
	HeadroomRatio float64                        `json:"headroom_ratio,omitempty"`
	MemoryPlan    []debugModelLoadMemoryPlanVars `json:"memory_plan,omitempty"`
	Capacities    []debugModelLoadCapacityVars   `json:"capacities,omitempty"`
	Fit           []debugMemoryFitVars           `json:"fit,omitempty"`
}

type debugRequestAdmissionVars struct {
	TraceID     string                      `json:"trace_id,omitempty"`
	Decision    *debugAdmissionDecisionVars `json:"decision,omitempty"`
	NativePhase *debugNativePhaseVars       `json:"native_phase,omitempty"`
}

type debugAdmissionDecisionVars struct {
	TraceID    string `json:"trace_id"`
	SessionID  string `json:"session_id,omitempty"`
	Tokens     int    `json:"tokens"`
	Priority   int    `json:"priority"`
	Verdict    string `json:"verdict"`
	Admitted   bool   `json:"admitted"`
	Budget     string `json:"budget,omitempty"`
	Reason     string `json:"reason,omitempty"`
	AtUnixNano int64  `json:"at_unix_nano,omitempty"`
}

type debugNativePhaseVars struct {
	Phase      string                            `json:"phase"`
	AtUnixNano int64                             `json:"at_unix_nano,omitempty"`
	ElapsedMs  int64                             `json:"elapsed_ms,omitempty"`
	Completed  bool                              `json:"completed"`
	FirstDraw  *agent.NativeFirstDrawObservation `json:"first_draw,omitempty"`
}

type debugCompactionVars struct {
	Attempts                    map[string]uint64 `json:"attempts"`
	BailReasons                 map[string]uint64 `json:"bail_reasons"`
	DroppedTurns                uint64            `json:"dropped_turns"`
	ShedTokens                  uint64            `json:"shed_tokens"`
	UncachedTrimResults         uint64            `json:"uncached_trim_results"`
	UncachedTrimShedTokens      uint64            `json:"uncached_trim_shed_tokens"`
	CacheReadTokens             uint64            `json:"cache_read_tokens"`
	LastPostFireCacheReadTokens float64           `json:"last_post_fire_cache_read_tokens"`
	AnchorStarved               uint64            `json:"anchor_starved"`
	SolvencyForced              uint64            `json:"solvency_forced"`
	Budget                      int               `json:"budget"`
	LastSuffixTokens            uint64            `json:"last_suffix_tokens"`
	PeakSuffixTokens            uint64            `json:"peak_suffix_tokens"`
}

type debugHTTPMetricVars struct {
	Route   string           `json:"route"`
	Method  string           `json:"method"`
	Status  string           `json:"status"`
	Latency debugLatencyVars `json:"latency"`
}

type debugOperationMetricVars struct {
	Operation   string           `json:"operation"`
	Verdict     string           `json:"verdict"`
	Reason      string           `json:"reason"`
	Disposition string           `json:"disposition"`
	By          string           `json:"by"` // which adjudicator decided (forensics)
	Latency     debugLatencyVars `json:"latency"`
}

type debugInKernelOOMVars struct {
	Class           string `json:"class"`
	Count           uint64 `json:"count"`
	FailedBytes     uint64 `json:"failed_bytes"`
	LastFailedBytes uint64 `json:"last_failed_bytes"`
	LastSite        string `json:"last_site,omitempty"`
}

type debugRequestMemoryMetricVars struct {
	Backend        string `json:"backend"`
	Class          string `json:"class"`
	Scope          string `json:"scope"`
	DType          string `json:"dtype"`
	Observations   uint64 `json:"observations"`
	TotalBytes     uint64 `json:"total_bytes"`
	HighWaterBytes int64  `json:"high_water_bytes"`
}

type debugRequestMemoryFitVars struct {
	Backend          string `json:"backend"`
	Scope            string `json:"scope"`
	Observations     uint64 `json:"observations"`
	WantHighWater    int64  `json:"want_high_water_bytes"`
	MarginLowWater   int64  `json:"margin_low_water_bytes,omitempty"`
	MarginLowWaterOK bool   `json:"margin_low_water_known"`
}

type debugRequestMemoryTokenVars struct {
	Backend      string `json:"backend"`
	Kind         string `json:"kind"`
	Observations uint64 `json:"observations"`
	Total        uint64 `json:"total"`
	HighWater    int    `json:"high_water"`
}

type debugInKernelOOMRetryVars struct {
	Backend         string `json:"backend"`
	Class           string `json:"class"`
	Attempts        uint64 `json:"attempts"`
	Successes       uint64 `json:"successes"`
	Failures        uint64 `json:"failures"`
	LastFailedBytes uint64 `json:"last_failed_bytes"`
	LastSite        string `json:"last_site,omitempty"`
}

type debugInKernelPressureTrimVars struct {
	Backend         string `json:"backend"`
	Scope           string `json:"scope"`
	Class           string `json:"class"`
	Reason          string `json:"reason"`
	Attempts        uint64 `json:"attempts"`
	Trimmed         uint64 `json:"trimmed"`
	NoHooks         uint64 `json:"no_hooks"`
	Resolved        uint64 `json:"resolved"`
	LastWantBytes   uint64 `json:"last_want_bytes"`
	LastBudgetBytes uint64 `json:"last_budget_bytes"`
	LastMarginBytes int64  `json:"last_margin_bytes"`
}

type debugLatencyVars struct {
	Count      uint64            `json:"count"`
	SumSeconds float64           `json:"sum_seconds"`
	Buckets    []debugBucketVars `json:"buckets"`
}

type debugBucketVars struct {
	LESeconds float64 `json:"le_seconds"`
	Count     uint64  `json:"count"`
}

func (s *Server) handleDebugVars(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	response := s.debugVarsContext(r.Context(), time.Now())
	if r.URL.Query().Get("retained_release") == "1" {
		response.RetainedRelease = debugRetainedRelease(s.planner)
	}
	writeJSON(w, http.StatusOK, response)
}

func (s *Server) debugVars(now time.Time) debugVarsResponse {
	return s.debugVarsContext(context.Background(), now)
}

func debugWatchdogVars() *resumemetrics.Snapshot {
	if !resumemetrics.Active() {
		return nil
	}
	snap := resumemetrics.Read()
	return &snap
}

func (s *Server) debugVarsContext(ctx context.Context, now time.Time) debugVarsResponse {
	capture := s.beginRuntimeSnapshot()
	m := s.metrics
	if m == nil {
		m = newGatewayMetrics(now)
	}
	start := m.start
	if start.IsZero() {
		start = now
	}
	uptime := now.Sub(start).Seconds()
	if uptime < 0 {
		uptime = 0
	}

	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)

	c := s.k.Counters()
	ratio := 0.0
	if c.Submits > 0 {
		ratio = float64(c.VDSOHits) / float64(c.Submits)
	}
	httpRows, opRows := m.snapshot()
	compact := m.compactionSnapshotData()
	oomRows := m.inKernelOOMSnapshotData()
	reqMemoryRows := m.requestMemoryAggregateSnapshotData()
	infer := m.inferenceSnapshotData()
	vcacheTurns, vcacheCapped := m.vcacheTurnsSnapshot()
	_, inflightMaxAge := m.inflightSnapshot(now)

	upstream := m.debugUpstreamVars()
	upstream.ProviderExtraBodySet, upstream.ProviderExtraBodyKeys = debugProviderExtraBody(s.planner)
	modelLoad := debugModelLoadProfile(capture.profile)
	startupReport := s.startupReportText()
	adjudication := m.adjudicationSummary()
	observation := s.buildObservationSnapshot(ctx, now, adjudication, c.VDSOHits, m.servedInlineSnapshot())

	response := debugVarsResponse{
		Gateway: debugGatewayVars{
			Up:               true,
			Version:          s.version,
			Engine:           s.engineID,
			Model:            s.model,
			VDSO:             s.k.VDSOEnabled(),
			AuthRequired:     s.requireKey != "",
			StartTimeUnix:    start.Unix(),
			UptimeSeconds:    uptime,
			InflightRequests: atomic.LoadInt64(&m.inflight),
		},
		Runtime: debugRuntimeVars{
			GoVersion:    runtime.Version(),
			GOOS:         runtime.GOOS,
			GOARCH:       runtime.GOARCH,
			NumCPU:       runtime.NumCPU(),
			GOMAXPROCS:   runtime.GOMAXPROCS(0),
			NumGoroutine: runtime.NumGoroutine(),
			Memory:       newDebugMemoryVars(&mem),
			GoRuntime:    goRuntimeCollector().Sample(),
		},
		Kernel: debugKernelVars{
			CUDAGraphReplays: debugCUDAGraphReplays(),
			Submits:          c.Submits,
			VDSOHits:         c.VDSOHits,
			EngineCalls:      c.EngineCalls,
			Denies:           c.Denies,
			Transforms:       c.Transforms,
			Quarantines:      c.Quarantines,
			ResultDenies:     c.ResultDenies,
			Admitted:         c.Admitted,
			VDSOHitRatio:     ratio,
		},
		Inference:        debugInferenceWithV41(inferenceVarsFromSnapshot(infer, inflightMaxAge)),
		Upstream:         upstream,
		VCache:           vcacheVarsFromSnapshot(infer),
		CacheAttribution: observation.CacheAttribution,
		ManagedCache:     observation.ManagedCache,
		TokenSavings:     s.tokenSavingsVars(adjudication),
		ShrinkLevers: shrinkLeverVars(s.wireRunsShrinkLevers(), s.dualRoutesLocalModels(), s.provider,
			s.compactHistoryBudget, s.elideStaleReads, s.deferColdTools),
		VCacheFamilies:   vcacheFamiliesVars(vcacheTurns, vcacheCapped),
		VCacheGovernor:   m.vcacheGovernorDecisionRecords(),
		VCacheGovQuality: m.vcacheGovernorQualityVars(),
		VCacheWarmth:     m.vcacheWarmthDemotionRecords(),
		ModelLoad:        modelLoad,
		Startup:          debugStartupProfile(s.startup.snapshot(), startupReport, modelLoad),
		KVMemory:         debugKVMemory(s.planner),
		RequestMemory:    debugRequestMemory(s.planner),
		MemoryPlanDiff:   debugMemoryPlanDiff(s.planner),
		MoEResidency:     debugMoEResidency(s.planner),
		RequestAdmission: s.debugRequestAdmission(now),
		Sessions:         observation.Sessions,
		Assumptions:      s.debugAssumptions(ctx),
		ContextQueries:   s.contextQueryAuditSnapshot(),
		Endpoints:        s.debugEndpoints(),
		Adjudication:     s.debugAdjudication(),
		Harness:          observation.Harness,
		Fleet:            s.debugFleet(),
		StartupReport:    startupReport,
		Watchdog:         debugWatchdogVars(),
		Metrics: debugMetricsVars{
			HTTP:       debugHTTPRows(httpRows),
			Operations: debugOperationRows(opRows),
			Compaction: debugCompactionVars{
				Attempts:                    debugStableCompactionAttempts(compact.attempts),
				BailReasons:                 compact.bailReasons,
				DroppedTurns:                compact.dropped,
				ShedTokens:                  compact.shed,
				UncachedTrimResults:         compact.uncachedTrimResults,
				UncachedTrimShedTokens:      compact.uncachedTrimShed,
				CacheReadTokens:             compact.cacheReads,
				LastPostFireCacheReadTokens: compact.lastCacheRd,
				AnchorStarved:               compact.anchorStarved,
				SolvencyForced:              compact.solvencyForced,
				Budget:                      s.compactHistoryBudget,
				LastSuffixTokens:            compact.lastSuffixTokens,
				PeakSuffixTokens:            compact.peakSuffixTokens,
			},
			RequestMemory:        debugRequestMemoryMetricRows(reqMemoryRows.plans),
			RequestMemoryFit:     debugRequestMemoryFitRows(reqMemoryRows.fits),
			RequestMemoryTokens:  debugRequestMemoryTokenRows(reqMemoryRows.tokens),
			InKernelOOM:          debugInKernelOOMRows(oomRows),
			InKernelOOMRetries:   debugInKernelOOMRetryRows(s.planner),
			InKernelPressureTrim: debugInKernelPressureTrimRows(s.planner),
		},
	}
	response.RuntimeSnapshot = s.finishRuntimeSnapshot(capture, &response)
	return response
}

func debugProviderExtraBody(planner agent.Planner) (bool, []string) {
	hp := unwrapHTTPPlanner(planner)
	if hp == nil || len(hp.ExtraBody) == 0 {
		return false, nil
	}
	obj := map[string]json.RawMessage{}
	if err := json.Unmarshal(hp.ExtraBody, &obj); err != nil {
		return true, nil
	}
	keys := make([]string, 0, len(obj))
	for k := range obj {
		if strings.TrimSpace(k) != "" {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	return true, keys
}

type debugSessionVars = guardvars.SessionVars

func (s *Server) debugSessions(ctx context.Context, now time.Time) []debugSessionVars {
	if s.listSessions == nil {
		return nil
	}
	sessions := s.listSessions(ctx)
	live := make(map[string]struct{}, len(sessions))
	var out []debugSessionVars
	for _, st := range sessions {
		if strings.EqualFold(strings.TrimSpace(st.Run), "stopped") {
			continue
		}
		trace := strings.TrimSpace(st.TraceID)
		live[trace] = struct{}{}
		row := debugSessionVars{
			TraceID:           trace,
			Run:               strings.TrimSpace(st.Run),
			ParentTrace:       strings.TrimSpace(st.ParentTrace),
			Generation:        st.Generation,
			Priority:          st.Priority,
			TurnsLeft:         st.Budget.TurnsLeft,
			TokensLeft:        st.Budget.TokensLeft,
			ContextTokensLeft: st.Budget.ContextTokensLeft,
			ElapsedSeconds:    st.Time.ElapsedSeconds,
			Assumptions:       len(st.Assumptions),
		}
		if act, ok := s.activity.snapshot(trace, now); ok {
			row.LastTool = act.LastTool
			row.SpawnCount = act.SpawnCount
			row.InflightSeconds = act.InflightSeconds
			row.IdleSeconds = act.IdleSeconds
		}
		out = append(out, row)
	}
	s.activity.retain(live)
	return out
}

func (s *Server) debugEndpoints() *SessionEndpoints {
	ep, ok := s.sessionEndpoints()
	if !ok {
		return nil
	}
	return &ep
}

func (s *Server) debugAdjudication() *AdjudicationSummary {
	sum := s.AdjudicationSummary()
	if sum.Total == 0 && sum.CachedPromptTokens == 0 && sum.InputTokens == 0 &&
		sum.OutputTokens == 0 && sum.CompactionBudget == 0 {
		return nil
	}
	return &sum
}

func (s *Server) debugFleet() *SessionFleet {
	f, ok := s.sessionFleet()
	if !ok {
		return nil
	}
	return &f
}

func (s *Server) debugAssumptions(ctx context.Context) []SessionAssumption {
	if s.listSessions == nil {
		return nil
	}
	sessions := s.listSessions(ctx)
	var out []SessionAssumption
	for _, st := range sessions {
		if strings.EqualFold(strings.TrimSpace(st.Run), "stopped") {
			continue
		}
		for _, a := range st.Assumptions {
			if strings.TrimSpace(a.TraceID) == "" {
				a.TraceID = strings.TrimSpace(st.TraceID)
			}
			out = append(out, a)
		}
	}
	return out
}

func (m *gatewayMetrics) debugUpstreamVars() debugUpstreamVars {
	out := debugUpstreamVars{
		ErrorsByKind: map[string]uint64{},
		AuthRefreshByOutcome: map[string]uint64{
			"recovered": 0,
			"exhausted": 0,
		},
		ForbiddenRetryByOutcome: map[string]uint64{
			"recovered": 0,
			"exhausted": 0,
		},
		AccountFailoverByOutcome: map[string]uint64{
			"recovered": 0,
			"exhausted": 0,
		},
	}
	if m == nil {
		return out
	}
	m.upstreamErrMu.Lock()
	for k, v := range m.upstreamErrors {
		out.ErrorsByKind[k] = v
	}
	for k, v := range m.upstreamAuthRefreshes {
		out.AuthRefreshByOutcome[k] = v
	}
	for k, v := range m.upstreamForbiddenRetries {
		out.ForbiddenRetryByOutcome[k] = v
	}
	for k, v := range m.upstreamAccountFailovers {
		out.AccountFailoverByOutcome[k] = v
	}
	out.LastForbiddenDetail = m.lastForbiddenDetail
	m.upstreamErrMu.Unlock()
	out.Retries = atomic.LoadUint64(&m.upstreamRetries)
	out.RetryWaitSeconds = time.Duration(atomic.LoadUint64(&m.upstreamRetryWaitNS)).Seconds()
	return out
}

func inferenceVarsFromSnapshot(snap inferenceSnapshot, inflightMaxAge float64) debugInferenceVars {
	var turns uint64
	for _, n := range snap.reqs {
		turns += n
	}
	out := debugInferenceVars{
		Turns:                 turns,
		PromptTokens:          snap.promptTok,
		CompletionTokens:      snap.complTok,
		DurationSeconds:       snap.decodeSecs,
		TTFTTurns:             snap.ttftTurns,
		PrefillSeconds:        snap.prefillSecs,
		InflightMaxAgeSeconds: inflightMaxAge,
	}
	if snap.decodeSecs > 0 {
		out.OutputTokensPerSecond = float64(snap.complTok) / snap.decodeSecs
	}
	if snap.prefillSecs > 0 {
		out.PrefillTokensPerSecond = float64(snap.prefillPromptTok) / snap.prefillSecs
	}
	if snap.measuredDecodeSecs > 0 {
		out.DecodeTokensPerSecond = float64(snap.measuredComplTok) / snap.measuredDecodeSecs
	}
	if snap.ttftTurns > 0 {
		out.MeanTTFTSeconds = snap.prefillSecs / float64(snap.ttftTurns)
	}
	return out
}

func debugInferenceWithV41(v debugInferenceVars) debugInferenceVars {
	v.V41GroupedPaths = debugV41GroupedPaths()
	return v
}

func debugMemoryPlanDiff(p agent.Planner) *compute.MemoryPlanLedgerDiff {
	reporter, ok := p.(agent.MemoryPlanDiffReporter)
	if !ok {
		return nil
	}
	d, ok := reporter.MemoryPlanDiff()
	if !ok {
		return nil
	}
	return &d
}

func debugRequestMemory(p agent.Planner) *debugRequestMemoryVars {
	reporter, ok := p.(agent.RequestMemoryReporter)
	if !ok {
		return nil
	}
	st := reporter.RequestMemoryStats()
	if !st.Observed {
		return nil
	}
	backend := defaultBackendLabel(st.Backend)
	out := &debugRequestMemoryVars{
		Backend:       backend,
		PromptTokens:  st.PromptTokens,
		MaxNewTokens:  st.MaxNewTokens,
		PlannedTokens: st.PlannedTokens,
		HeadroomRatio: st.HeadroomRatio,
	}
	for _, row := range st.MemoryPlan {
		out.MemoryPlan = appendDebugMemoryPlanVar(out.MemoryPlan, row.Class, row.Scope, row.Bytes, row.Detail, row.DType)
	}
	for _, cap := range st.Capacities {
		out.Capacities = appendDebugCapacityVar(out.Capacities, cap.Scope, cap.TotalBytes, cap.FreeBytes, cap.Known, cap.FreeKnown)
	}
	out.Fit = debugMemoryFitRows(requestMemoryFitRows(st.MemoryPlan, st.Capacities, st.HeadroomRatio))
	return out
}

func (s *Server) debugRequestAdmission(_ time.Time) *debugRequestAdmissionVars {
	if s == nil {
		return nil
	}
	s.admissionMu.RLock()
	ctl := s.admissionCtl
	s.admissionMu.RUnlock()
	reporter, _ := s.planner.(agent.NativePhaseReporter)
	if ctl == nil && reporter == nil {
		return nil
	}

	rowFor := func(trace string, latest *agent.NativePhaseObservation) *debugRequestAdmissionVars {
		out := &debugRequestAdmissionVars{TraceID: trace}
		if ctl != nil {
			if rec, ok := ctl.LastAdmissionDecision(trace); ok {
				dec := &debugAdmissionDecisionVars{
					TraceID:   rec.TraceID,
					SessionID: rec.SessionID,
					Tokens:    rec.Tokens,
					Priority:  rec.Priority,
					Verdict:   rec.Verdict,
					Admitted:  rec.Admitted,
					Budget:    rec.Budget,
					Reason:    rec.Reason,
				}
				if !rec.At.IsZero() {
					dec.AtUnixNano = rec.At.UnixNano()
				}
				out.Decision = dec
			}
		}
		if reporter != nil || latest != nil {
			var obs agent.NativePhaseObservation
			ok := false
			if reporter != nil {
				obs, ok = reporter.NativePhaseObservation(trace)
			}
			if latest != nil {
				obs, ok = *latest, true
			}
			if ok {
				phase := &debugNativePhaseVars{
					Phase:     obs.Phase.String(),
					Completed: obs.Completed,
					FirstDraw: obs.FirstDraw,
				}
				if !obs.At.IsZero() {
					phase.AtUnixNano = obs.At.UnixNano()
				}
				if obs.Elapsed > 0 {
					phase.ElapsedMs = obs.Elapsed.Milliseconds()
				}
				out.NativePhase = phase
			}
		}
		return out
	}

	trace := s.mostRecentLiveTrace(context.Background())
	if trace != "" {
		out := rowFor(trace, nil)
		if out.Decision != nil || out.NativePhase != nil {
			return out
		}
	}
	if r, ok := s.planner.(agent.NativeLatestPhaseReporter); ok {
		if obs, available := r.LatestNativePhaseObservation(); available {
			return rowFor(obs.TraceID, &obs)
		}
	}
	return nil
}

func (s *Server) mostRecentLiveTrace(ctx context.Context) string {
	if s == nil || s.listSessions == nil {
		return ""
	}
	bestRev := uint64(0)
	best := ""
	for _, st := range s.listSessions(ctx) {
		if strings.EqualFold(strings.TrimSpace(st.Run), "stopped") {
			continue
		}
		trace := strings.TrimSpace(st.TraceID)
		if trace == "" {
			continue
		}
		if best == "" || st.Rev > bestRev || (st.Rev == bestRev && trace < best) {
			bestRev = st.Rev
			best = trace
		}
	}
	return best
}

func debugStableCompactionAttempts(in map[string]uint64) map[string]uint64 {
	out := map[string]uint64{}
	for _, outcome := range []string{"fired", "bailed", "off"} {
		out[outcome] = in[outcome]
	}
	return out
}

func debugMoEResidency(p agent.Planner) *debugMoEResidencyVars {
	reporter, ok := p.(agent.MoEResidencyReporter)
	if !ok {
		return nil
	}
	l := reporter.MoEResidencyStats()
	if l.Requests == 0 && l.Checkpoint == nil && l.V41Phases == nil {
		return nil
	}
	last := l.Last
	out := &debugMoEResidencyVars{
		Requests:               l.Requests,
		Tokens:                 l.Tokens,
		Checkpoint:             l.Checkpoint,
		V41Phases:              l.V41Phases,
		Lookups:                l.Lookups,
		Hits:                   l.Hits,
		PageIns:                l.PageIns,
		Evictions:              l.Evictions,
		Refusals:               l.Refusals,
		PageInBytes:            l.PageInBytes,
		BudgetBytes:            l.BudgetBytes,
		PeakBytes:              l.PeakBytes,
		HitRate:                l.HitRate(),
		RefusalRate:            l.RefusalRate(),
		ExpertBytesPerToken:    l.ExpertBytesPerToken(),
		PeakBudgetUsed:         l.PeakBudgetUsed(),
		Experts:                last.Shape.Experts,
		ExpertsPerToken:        last.Shape.ExpertsPerToken,
		ActivatedFraction:      last.Shape.ActivatedFraction,
		PlacementDrift:         last.Placement.Drift,
		PlacementServedShare:   last.Placement.Coverage,
		AgentsPerPageIn:        last.Rates.AgentsPerPageIn,
		ReconciliationFailures: l.ReconciliationFailures,
	}
	if basis := strings.TrimSpace(last.Placement.Basis); basis != "" && basis != "none" {
		out.PlacementBasis = basis
	}
	if last.Shared != nil {
		out.SharedRingAgents = last.Shared.Agents
	}
	for _, c := range last.Reconciliation.Checks {
		if !c.OK {
			out.FailedChecks = append(out.FailedChecks, c.Name)
		}
	}
	return out
}

func debugKVMemory(p agent.Planner) *debugKVMemoryVars {
	reporter, ok := p.(agent.KVMemoryReporter)
	if !ok {
		return nil
	}
	st := reporter.KVMemoryStats()
	class := strings.TrimSpace(st.MemoryClass)
	if class == "" {
		class = "kv_cache"
	}
	scope := strings.TrimSpace(st.Scope)
	if scope == "" {
		scope = "host"
	}
	backend := defaultBackendLabel(st.Backend)
	dtype := modelLoadDType(st.DType)
	return &debugKVMemoryVars{
		Enabled:                st.Enabled,
		Backend:                backend,
		MemoryClass:            class,
		Scope:                  scope,
		DType:                  dtype,
		BytesPerToken:          st.BytesPerToken,
		ResidentTokens:         st.ResidentTokens,
		ResidentBytes:          st.ResidentBytes,
		CapacityKnown:          st.CapacityKnown,
		CapacityFreeKnown:      st.CapacityKnown && st.CapacityFreeKnown,
		CapacityTotalBytes:     st.CapacityTotalBytes,
		CapacityFreeBytes:      st.CapacityFreeBytes,
		HeadroomRatio:          st.HeadroomRatio,
		FitBudgetBytes:         st.FitBudgetBytes,
		FitMarginBytes:         st.FitMarginBytes,
		BudgetTokens:           st.BudgetTokens,
		LRUTokens:              st.LRUTokens,
		MaxDepthTokens:         st.MaxDepthTokens,
		Nodes:                  st.Nodes,
		Leaves:                 st.Leaves,
		Evictions:              st.Evictions,
		PolicyEvictions:        st.PolicyEvictions,
		Splits:                 st.Splits,
		L1DeviceResidentBytes:  st.L1DeviceResidentBytes,
		L1HostResidentBytes:    st.L1HostResidentBytes,
		L2HostResidentBytes:    st.L2HostResidentBytes,
		L2HostCapacityBytes:    st.L2HostCapacityBytes,
		L1Hits:                 st.L1Hits,
		L1Misses:               st.L1Misses,
		L1Faults:               st.L1Faults,
		L1HitTokens:            st.L1HitTokens,
		L2Hits:                 st.L2Hits,
		L2Misses:               st.L2Misses,
		L2Faults:               st.L2Faults,
		L2HitTokens:            st.L2HitTokens,
		L2StageBytes:           st.L2StageBytes,
		L2RestoreBytes:         st.L2RestoreBytes,
		L2Evictions:            st.L2Evictions,
		L3Enabled:              st.L3Enabled,
		L3ReferencedBytes:      st.L3ReferencedBytes,
		L3Hits:                 st.L3Hits,
		L3Misses:               st.L3Misses,
		L3Faults:               st.L3Faults,
		L3HitTokens:            st.L3HitTokens,
		L3StageBytes:           st.L3StageBytes,
		L3RestoreBytes:         st.L3RestoreBytes,
		L3StageNanos:           st.L3StageNanos,
		L3RestoreNanos:         st.L3RestoreNanos,
		L3StageFaults:          st.L3StageFaults,
		L3RestoreFaults:        st.L3RestoreFaults,
		LocalL3Enabled:         st.LocalL3Enabled,
		LocalL3BudgetBytes:     st.LocalL3BudgetBytes,
		LocalL3ReferencedBytes: st.LocalL3ReferencedBytes,
		LocalL3Hits:            st.LocalL3Hits,
		LocalL3Misses:          st.LocalL3Misses,
		LocalL3Faults:          st.LocalL3Faults,
		LocalL3HitTokens:       st.LocalL3HitTokens,
		LocalL3StageBytes:      st.LocalL3StageBytes,
		LocalL3RestoreBytes:    st.LocalL3RestoreBytes,
		LocalL3Evictions:       st.LocalL3Evictions,
	}
}

func debugRetainedRelease(p agent.Planner) *debugRetainedReleaseVars {
	reporter, ok := p.(agent.RetainedReleaseReporter)
	if !ok {
		return nil
	}
	started := time.Now()
	summary, supported := reporter.RetainedReleaseSummary()
	completed := time.Now()
	if !supported {
		return nil
	}
	return &debugRetainedReleaseVars{StartedAt: started, CompletedAt: completed, Summary: summary,
		Comparison: "partial native retained prefix; sampled on explicit opt-in; not atomic with other debug fields; independent of request completion; never add prefix totals to owner totals"}
}

func (d *DualPlanner) RetainedReleaseSummary() (string, bool) {
	if d == nil {
		return "", false
	}
	reporter, ok := d.local.(agent.RetainedReleaseReporter)
	if !ok {
		return "", false
	}
	return reporter.RetainedReleaseSummary()
}
