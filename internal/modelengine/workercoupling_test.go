package modelengine

import (
	"context"
	"fmt"
	"math"
	"reflect"
	"runtime"
	rmetrics "runtime/metrics"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestWorkerCouplerConfigFromEnv(t *testing.T) {
	t.Setenv("FAK_WORKER_COUPLING", "dynamic")
	t.Setenv("FAK_WORKER_COUPLING_PREFILL_MAX", "12")
	t.Setenv("FAK_WORKER_COUPLING_DECODE_MAX", "4")
	t.Setenv("FAK_WORKER_COUPLING_MIN", "2")
	t.Setenv("FAK_WORKER_COUPLING_INTERVAL_MS", "50")

	p := WorkerCouplingConfigFromEnv()
	if p.Mode != CouplingModeDynamic {
		t.Fatalf("Mode = %v, want %v", p.Mode, CouplingModeDynamic)
	}
	if p.MaxPrefillWorkers != 12 {
		t.Fatalf("MaxPrefillWorkers = %d, want 12", p.MaxPrefillWorkers)
	}
	if p.MaxDecodeWorkers != 4 {
		t.Fatalf("MaxDecodeWorkers = %d, want 4", p.MaxDecodeWorkers)
	}
	if p.MinWorkers != 2 {
		t.Fatalf("MinWorkers = %d, want 2", p.MinWorkers)
	}
	if p.SampleInterval != 50*time.Millisecond {
		t.Fatalf("SampleInterval = %v, want 50ms", p.SampleInterval)
	}
}

func TestRuntimeMetricsSamplingLive(t *testing.T) {
	reader := newRuntimeMetricsReader()
	snap := reader.Sample()

	if snap.GOMAXPROCS <= 0 {
		t.Fatalf("snap.GOMAXPROCS = %d, want > 0", snap.GOMAXPROCS)
	}
	if snap.NumCPU <= 0 {
		t.Fatalf("snap.NumCPU = %d, want > 0", snap.NumCPU)
	}
	if snap.SampledAt.IsZero() {
		t.Fatalf("snap.SampledAt is zero")
	}
	if snap.RunnableGoroutines < 0 {
		t.Fatalf("snap.RunnableGoroutines = %d, want >= 0", snap.RunnableGoroutines)
	}
}

func TestHistogramQuantileMath(t *testing.T) {
	// 4 buckets: [0, 0.001), [0.001, 0.010), [0.010, 0.100), [0.100, +Inf)
	h := &rmetrics.Float64Histogram{
		Buckets: []float64{0.0, 0.001, 0.010, 0.100, math.Inf(1)},
		Counts:  []uint64{100, 80, 15, 5},
	}
	// Total count = 200.
	// P50 is target 100 -> bucket 0 (at boundary or within [0, 0.001)).
	p50 := histogramQuantile(h, nil, 0.50)
	if p50 <= 0 || p50 > time.Millisecond {
		t.Fatalf("p50 = %v, expected in (0, 1ms]", p50)
	}

	// P95 is target 190. Buckets: 100 + 80 + 10 = 190 -> inside bucket 2 [0.010, 0.100).
	p95 := histogramQuantile(h, nil, 0.95)
	if p95 < 10*time.Millisecond || p95 > 100*time.Millisecond {
		t.Fatalf("p95 = %v, expected in [10ms, 100ms]", p95)
	}

	// Test delta handling.
	prevCounts := []uint64{100, 80, 15, 5}
	h2 := &rmetrics.Float64Histogram{
		Buckets: []float64{0.0, 0.001, 0.010, 0.100, math.Inf(1)},
		Counts:  []uint64{110, 80, 15, 5}, // 10 new samples in [0, 0.001)
	}
	pDelta := histogramQuantile(h2, prevCounts, 0.50)
	if pDelta <= 0 || pDelta > time.Millisecond {
		t.Fatalf("pDelta = %v, expected in (0, 1ms]", pDelta)
	}
}

func TestWorkerCouplerPressureClassification(t *testing.T) {
	tests := []struct {
		name      string
		snap      RuntimeMetricsSnapshot
		wantClass RuntimePressureClass
	}{
		{
			name: "nominal",
			snap: RuntimeMetricsSnapshot{
				RunnableGoroutines: 0,
				GOMAXPROCS:         16,
				NumCPU:             16,
				SchedLatencyP95:    50 * time.Microsecond,
				CPUIdleFraction:    0.95,
			},
			wantClass: PressureNominal,
		},
		{
			name: "light",
			snap: RuntimeMetricsSnapshot{
				RunnableGoroutines: 8,
				GOMAXPROCS:         16,
				NumCPU:             16,
				SchedLatencyP95:    800 * time.Microsecond,
				CPUIdleFraction:    0.70,
			},
			wantClass: PressureLight,
		},
		{
			name: "moderate",
			snap: RuntimeMetricsSnapshot{
				RunnableGoroutines: 24,
				GOMAXPROCS:         16,
				NumCPU:             16,
				SchedLatencyP95:    4 * time.Millisecond,
				CPUIdleFraction:    0.35,
			},
			wantClass: PressureModerate,
		},
		{
			name: "high",
			snap: RuntimeMetricsSnapshot{
				RunnableGoroutines: 40,
				GOMAXPROCS:         16,
				NumCPU:             16,
				SchedLatencyP95:    12 * time.Millisecond,
				CPUIdleFraction:    0.10,
			},
			wantClass: PressureHigh,
		},
		{
			name: "critical",
			snap: RuntimeMetricsSnapshot{
				RunnableGoroutines: 80,
				GOMAXPROCS:         16,
				NumCPU:             16,
				SchedLatencyP95:    35 * time.Millisecond,
				CPUIdleFraction:    0.01,
			},
			wantClass: PressureCritical,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			class, score := computePressureScore(tc.snap)
			if class != tc.wantClass {
				t.Fatalf("computePressureScore() class = %v (score = %.4f), want %v", class, score, tc.wantClass)
			}
		})
	}
}

func TestWorkerCouplerOperationDifferentiation(t *testing.T) {
	// High-core host: 16 cores.
	// Prefill max: 16 workers.
	// Decode max: 6 workers (memory bandwidth ceiling).
	policy := WorkerCouplingConfig{
		Mode:               CouplingModeDynamic,
		MaxPrefillWorkers:  16,
		MaxDecodeWorkers:   6,
		MaxBatchWorkers:    12,
		MaxPipelineWorkers: 8,
		MinWorkers:         1,
		SampleInterval:     0, // sample on every call for deterministic testing
	}
	coupler := NewWorkerCoupler(policy)

	// Step 1: Nominal pressure.
	coupler.SetSampler(func() RuntimeMetricsSnapshot {
		return RuntimeMetricsSnapshot{
			RunnableGoroutines: 0,
			GOMAXPROCS:         16,
			NumCPU:             16,
			SchedLatencyP95:    50 * time.Microsecond,
			CPUIdleFraction:    0.95,
			SampledAt:          time.Now(),
		}
	})

	prefillNominal := coupler.WorkersFor(OpPrefill)
	decodeNominal := coupler.WorkersFor(OpDecode)
	batchNominal := coupler.WorkersFor(OpBatch)
	pipelineNominal := coupler.WorkersFor(OpPipeline)

	if prefillNominal != 16 {
		t.Fatalf("prefillNominal = %d, want 16", prefillNominal)
	}
	if decodeNominal != 6 {
		t.Fatalf("decodeNominal = %d, want 6 (memory-bound ceiling)", decodeNominal)
	}
	if batchNominal != 12 {
		t.Fatalf("batchNominal = %d, want 12", batchNominal)
	}
	if pipelineNominal != 8 {
		t.Fatalf("pipelineNominal = %d, want 8", pipelineNominal)
	}
	if prefillNominal == decodeNominal {
		t.Fatalf("prefill (%d) and decode (%d) must be differentiated", prefillNominal, decodeNominal)
	}
	if coupler.IsThrottled() {
		t.Fatalf("IsThrottled() = true under nominal pressure, want false")
	}

	// Step 2: High pressure (runnable backlog = 40 goroutines).
	coupler.SetSampler(func() RuntimeMetricsSnapshot {
		return RuntimeMetricsSnapshot{
			RunnableGoroutines: 40,
			GOMAXPROCS:         16,
			NumCPU:             16,
			SchedLatencyP95:    12 * time.Millisecond,
			CPUIdleFraction:    0.10,
			SampledAt:          time.Now(),
		}
	})

	prefillHigh := coupler.WorkersFor(OpPrefill)
	decodeHigh := coupler.WorkersFor(OpDecode)

	// Prefill scaled down: 16 * 0.35 ~= 6
	if prefillHigh >= prefillNominal {
		t.Fatalf("prefillHigh = %d must be scaled down from prefillNominal = %d", prefillHigh, prefillNominal)
	}
	// Decode clamped aggressively to 2 workers to prevent barrier collapse.
	if decodeHigh > 2 {
		t.Fatalf("decodeHigh = %d, want <= 2 under high pressure", decodeHigh)
	}
	if !coupler.IsThrottled() {
		t.Fatalf("IsThrottled() = false under high pressure, want true")
	}

	// Step 3: Critical pressure (severe run-queue thrash = 80 goroutines).
	coupler.SetSampler(func() RuntimeMetricsSnapshot {
		return RuntimeMetricsSnapshot{
			RunnableGoroutines: 80,
			GOMAXPROCS:         16,
			NumCPU:             16,
			SchedLatencyP95:    35 * time.Millisecond,
			CPUIdleFraction:    0.01,
			SampledAt:          time.Now(),
		}
	})

	prefillCritical := coupler.WorkersFor(OpPrefill)
	decodeCritical := coupler.WorkersFor(OpDecode)

	if prefillCritical > prefillHigh {
		t.Fatalf("prefillCritical = %d, want <= prefillHigh = %d", prefillCritical, prefillHigh)
	}
	if decodeCritical != 1 {
		t.Fatalf("decodeCritical = %d, want 1 (single-worker serialization under critical pressure)", decodeCritical)
	}
}

func TestStrixSharedBandwidthWorkerCoupling(t *testing.T) {
	policy := WorkerCouplingConfig{
		Mode:                      CouplingModeDynamic,
		MaxPrefillWorkers:         8,
		MaxDecodeWorkers:          8,
		MaxBatchWorkers:           8,
		MaxPipelineWorkers:        8,
		MinWorkers:                2,
		SampleInterval:            0,
		HostDRAMThrottleThreshold: 0.90,
		HostDRAMObservationMaxAge: time.Minute,
	}
	coupler := NewWorkerCoupler(policy)
	now := time.Now()
	coupler.SetSampler(func() RuntimeMetricsSnapshot {
		return RuntimeMetricsSnapshot{
			RunnableGoroutines: 0,
			GOMAXPROCS:         8,
			NumCPU:             8,
			SchedLatencyP95:    50 * time.Microsecond,
			CPUIdleFraction:    0.95,
			SampledAt:          now,
		}
	})

	valid := DRAMPressureObservation{
		Status:          DRAMPressureMeasured,
		TotalGBps:       190,
		SustainableGBps: 200,
		Provider:        DRAMProviderHostController,
		Source:          "receipt:strix-host-controller",
		Scope:           DRAMScopeSystem,
		RunningRatio:    1,
		ObservedAt:      now.Add(-100 * time.Millisecond),
		Execution:       DRAMExecutionFakNativeSharedGPUDecode,
	}
	invalid := []struct {
		name string
		edit func(*DRAMPressureObservation)
		want DRAMPressureQualification
	}{
		{"missing", func(o *DRAMPressureObservation) { *o = DRAMPressureObservation{} }, DRAMQualificationUnavailable},
		{"unqualified_provider", func(o *DRAMPressureObservation) { o.Provider = "" }, DRAMQualificationUnsupportedSource},
		{"missing_source", func(o *DRAMPressureObservation) { o.Source = "" }, DRAMQualificationMissingSource},
		{"wrong_scope", func(o *DRAMPressureObservation) { o.Scope = "process" }, DRAMQualificationWrongScope},
		{"partial", func(o *DRAMPressureObservation) { o.RunningRatio = 0.99 }, DRAMQualificationPartial},
		{"invalid_bandwidth", func(o *DRAMPressureObservation) { o.SustainableGBps = 0 }, DRAMQualificationInvalidBandwidth},
		{"nan_total", func(o *DRAMPressureObservation) { o.TotalGBps = math.NaN() }, DRAMQualificationInvalidBandwidth},
		{"infinite_total", func(o *DRAMPressureObservation) { o.TotalGBps = math.Inf(1) }, DRAMQualificationInvalidBandwidth},
		{"negative_total", func(o *DRAMPressureObservation) { o.TotalGBps = -1 }, DRAMQualificationInvalidBandwidth},
		{"stale", func(o *DRAMPressureObservation) { o.ObservedAt = now.Add(-2 * time.Minute) }, DRAMQualificationStale},
		{"future", func(o *DRAMPressureObservation) { o.ObservedAt = now.Add(time.Hour) }, DRAMQualificationFuture},
		{"cpu_decode", func(o *DRAMPressureObservation) { o.Execution = "cpu_decode" }, DRAMQualificationWrongExecution},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			dram := valid
			tc.edit(&dram)
			coupler.ObserveHostDRAMPressure(dram)
			if got := coupler.WorkersFor(OpDecode); got != 8 {
				t.Fatalf("workers = %d, want unchanged 8", got)
			}
			st := coupler.Stats()
			if st.HostDRAMQualified || st.HostDRAMStatus != DRAMPressureUnavailable || st.HostDRAMQualification != tc.want {
				t.Fatalf("invalid observation stats = %+v, want reason %s", st, tc.want)
			}
		})
	}

	for _, mode := range []WorkerCouplingMode{CouplingModeStatic, CouplingModeDisabled} {
		p := policy
		p.Mode = mode
		coupler.SetConfig(p)
		coupler.ObserveHostDRAMPressure(valid)
		if got := coupler.WorkersFor(OpDecode); got != 8 {
			t.Fatalf("decode workers in %s mode = %d, want unchanged 8", mode, got)
		}
		if st := coupler.Stats(); st.HostDRAMQualification != DRAMQualificationCouplingDisabled {
			t.Fatalf("qualification in %s mode = %s, want coupling_disabled", mode, st.HostDRAMQualification)
		}
	}
	coupler.SetConfig(policy)
	coupler.ObserveHostDRAMPressure(valid)
	if got := coupler.WorkersFor(OpDecode); got != 2 {
		t.Fatalf("decode workers under measured shared-DRAM pressure = %d, want floor 2", got)
	}
	if got := coupler.WorkersFor(OpPrefill); got != 8 {
		t.Fatalf("prefill workers under measured shared-DRAM pressure = %d, want unchanged 8", got)
	}
	st := coupler.Stats()
	if !st.HostDRAMQualified || st.HostDRAMStatus != DRAMPressureMeasured ||
		st.HostDRAMQualification != DRAMQualificationQualified || st.HostDRAMTotalGBps != 190 ||
		st.HostDRAMSustainableGBps != 200 || st.HostDRAMUtilization != 0.95 {
		t.Fatalf("qualified DRAM decision inputs = %+v", st)
	}
	if st.DecodeSchedulerWorkers != 8 || st.DecodeDRAMWorkers != 2 || st.DecodeWorkers != 2 ||
		st.DecodeLimitReason != CouplingReasonHostDRAM {
		t.Fatalf("bounded DRAM decode decision = %+v", st)
	}

	var metrics strings.Builder
	coupler.WriteMetrics(&metrics)
	for _, want := range []string{
		"fak_worker_coupling_host_dram_pressure_qualified 1",
		"fak_worker_coupling_host_dram_pressure_total_gb_s 190.0000",
		"fak_worker_coupling_host_dram_pressure_sustainable_gb_s 200.0000",
		"fak_worker_coupling_host_dram_pressure_running_ratio 1.0000",
		"fak_worker_coupling_host_dram_pressure_utilization 0.9500",
		"provider=\"host_controller\",scope=\"system\",execution=\"fak_native_shared_gpu_decode\"",
		"fak_worker_coupling_decode_worker_limit{input=\"scheduler\"} 8",
		"fak_worker_coupling_decode_worker_limit{input=\"host_dram\"} 2",
		"fak_worker_coupling_decode_worker_limit{input=\"selected\"} 2",
		"fak_worker_coupling_decode_limit_reason{reason=\"host_dram\"} 1",
		"fak_worker_coupling_host_dram_throttle_events_total 0",
	} {
		if !strings.Contains(metrics.String(), want) {
			t.Errorf("metrics missing %q:\n%s", want, metrics.String())
		}
	}

	coupler.WithOp(OpDecode, func() {})
	if st := coupler.Stats(); st.ThrottleEvents != 0 || st.HostDRAMThrottleEvents != 1 {
		t.Fatalf("separate throttle counters = %+v", st)
	}

	low := valid
	low.TotalGBps = 0
	coupler.ObserveHostDRAMPressure(low)
	if got := coupler.WorkersFor(OpDecode); got != 8 {
		t.Fatalf("decode workers after shared-DRAM pressure recovers = %d, want 8", got)
	}
	if st := coupler.Stats(); st.DecodeLimitReason != CouplingReasonNone || st.DecodeWorkers != 8 {
		t.Fatalf("recovered decode decision = %+v", st)
	}

	coupler.ObserveHostDRAMPressure(DRAMPressureObservation{})
	if got := coupler.WorkersFor(OpDecode); got != 8 {
		t.Fatalf("decode workers after observation becomes unavailable = %d, want 8", got)
	}
}

func TestWorkerCouplerThrottleScaleAndCap(t *testing.T) {
	policy := WorkerCouplingConfig{
		Mode:              CouplingModeDynamic,
		MaxPrefillWorkers: 16,
		MaxDecodeWorkers:  6,
		MinWorkers:        1,
		SampleInterval:    0,
	}
	coupler := NewWorkerCoupler(policy)

	// Under critical pressure, test CoupledMaxRunning.
	coupler.SetSampler(func() RuntimeMetricsSnapshot {
		return RuntimeMetricsSnapshot{
			RunnableGoroutines: 90,
			GOMAXPROCS:         16,
			NumCPU:             16,
			SchedLatencyP95:    40 * time.Millisecond,
			CPUIdleFraction:    0.0,
			SampledAt:          time.Now(),
		}
	})

	// Configured max running = 8 -> under critical pressure, scales to 8 / 4 = 2.
	cappedRun := coupler.CoupledMaxRunning(8)
	if cappedRun != 2 {
		t.Fatalf("CoupledMaxRunning(8) = %d, want 2", cappedRun)
	}

	// Unbounded (0) -> under critical pressure, bounded to 2 * GOMAXPROCS = 32.
	unboundedCapped := coupler.CoupledMaxRunning(0)
	if unboundedCapped != 32 {
		t.Fatalf("CoupledMaxRunning(0) = %d, want 32", unboundedCapped)
	}
}

func TestWorkerCouplerWithOpAndModelWorkers(t *testing.T) {
	policy := WorkerCouplingConfig{
		Mode:              CouplingModeDynamic,
		MaxPrefillWorkers: 8,
		MaxDecodeWorkers:  2,
		MinWorkers:        1,
		SampleInterval:    0,
	}
	coupler := NewWorkerCoupler(policy)
	coupler.SetSampler(func() RuntimeMetricsSnapshot {
		return RuntimeMetricsSnapshot{
			RunnableGoroutines: 0,
			GOMAXPROCS:         16,
			NumCPU:             16,
			SchedLatencyP95:    50 * time.Microsecond,
			CPUIdleFraction:    0.95,
			SampledAt:          time.Now(),
		}
	})

	var recordedPrefillWorkers int
	coupler.WithOp(OpPrefill, func() {
		recordedPrefillWorkers = model.NumWorkers()
	})
	if recordedPrefillWorkers != 8 {
		t.Fatalf("recordedPrefillWorkers = %d, want 8", recordedPrefillWorkers)
	}

	var recordedDecodeWorkers int
	coupler.WithOp(OpDecode, func() {
		recordedDecodeWorkers = model.NumWorkers()
	})
	if recordedDecodeWorkers != 2 {
		t.Fatalf("recordedDecodeWorkers = %d, want 2", recordedDecodeWorkers)
	}

	// RunWithOp generic test.
	val := RunWithOp(coupler, OpDecode, func() string {
		return fmt.Sprintf("workers=%d", model.NumWorkers())
	})
	if val != "workers=2" {
		t.Fatalf("RunWithOp val = %q, want workers=2", val)
	}

	// RunWithOpErr generic test.
	valErr, err := RunWithOpErr(coupler, OpPrefill, func() (int, error) {
		return model.NumWorkers(), nil
	})
	if err != nil || valErr != 8 {
		t.Fatalf("RunWithOpErr = (%d, %v), want (8, nil)", valErr, err)
	}
}

func TestNativeSchedulerWithDynamicCoupling(t *testing.T) {
	cfg := SyntheticConfig()
	m := model.NewSynthetic(cfg)
	sched := NewNativeScheduler(m)
	defer sched.Close()

	coupler := sched.WorkerCoupler()
	if coupler == nil {
		t.Fatal("scheduler must have non-nil WorkerCoupler")
	}

	// Set sample interval to 0 for instantaneous test evaluation.
	p := coupler.Config()
	p.SampleInterval = 0
	coupler.SetConfig(p)

	ctx := context.Background()
	call := inlineCall("search_flights", `{"from":"SFO","to":"JFK"}`)
	req, err := sched.Admit(ctx, call)
	if err != nil {
		t.Fatalf("Admit: %v", err)
	}

	var tokens []int
	for tok := range req.Tokens() {
		tokens = append(tokens, tok.ID)
	}

	res, err := req.Result()
	if err != nil {
		t.Fatalf("Result: %v", err)
	}
	if res == nil || res.Status != abi.StatusOK {
		t.Fatalf("Result = %+v, want StatusOK", res)
	}
	if len(tokens) != genTokens {
		t.Fatalf("streamed %d tokens, want %d", len(tokens), genTokens)
	}

	// Verify telemetry was recorded.
	st := sched.WorkerCouplingStats()
	if !st.Enabled {
		t.Fatal("WorkerCouplingStats.Enabled = false, want true")
	}
	if st.SampleCount <= 0 {
		t.Fatalf("WorkerCouplingStats.SampleCount = %d, want > 0", st.SampleCount)
	}
}

func TestEngineWorkerCouplingSeams(t *testing.T) {
	eng := New()
	coupler := eng.WorkerCoupler()
	if coupler == nil {
		t.Fatal("engine.WorkerCoupler() is nil")
	}

	stats := eng.WorkerCouplingStats()
	if !stats.Enabled {
		t.Fatal("eng.WorkerCouplingStats().Enabled is false")
	}

	var b strings.Builder
	eng.WriteWorkerCouplingMetrics(&b)
	out := b.String()

	if !strings.Contains(out, "fak_worker_coupling_pressure_score") {
		t.Fatalf("missing pressure_score metric:\n%s", out)
	}
	if !strings.Contains(out, "fak_worker_coupling_active_workers{op=\"prefill\"}") {
		t.Fatalf("missing prefill active_workers metric:\n%s", out)
	}
	if !strings.Contains(out, "fak_worker_coupling_active_workers{op=\"decode\"}") {
		t.Fatalf("missing decode active_workers metric:\n%s", out)
	}
}

func TestWorkerCouplingWriteMetricsFormatting(t *testing.T) {
	coupler := NewDefaultWorkerCoupler()
	var b strings.Builder
	coupler.WriteMetrics(&b)
	metrics := b.String()

	requiredSubstrings := []string{
		"# HELP fak_worker_coupling_pressure_score",
		"# TYPE fak_worker_coupling_pressure_score gauge",
		"fak_worker_coupling_pressure_score",
		"fak_worker_coupling_runnable_goroutines",
		"fak_worker_coupling_sched_latency_p95_seconds",
		"fak_worker_coupling_sched_latency_p50_seconds",
		"fak_worker_coupling_cpu_idle_fraction",
		"fak_worker_coupling_active_workers{op=\"prefill\"}",
		"fak_worker_coupling_active_workers{op=\"decode\"}",
		"fak_worker_coupling_active_workers{op=\"batch\"}",
		"fak_worker_coupling_active_workers{op=\"pipeline\"}",
		"fak_worker_coupling_samples_total",
		"fak_worker_coupling_throttle_events_total",
	}

	for _, sub := range requiredSubstrings {
		if !strings.Contains(metrics, sub) {
			t.Errorf("metrics output missing expected substring %q:\n%s", sub, metrics)
		}
	}
}

func TestWorkerCouplerConcurrentAccessRace(t *testing.T) {
	policy := DefaultWorkerCouplingConfig()
	policy.SampleInterval = time.Millisecond
	coupler := NewWorkerCoupler(policy)

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	var wg sync.WaitGroup
	const goroutines = 8

	for i := 0; i < goroutines; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			op := WorkerOpKind(id % 4)
			for {
				select {
				case <-ctx.Done():
					return
				default:
					coupler.WithOp(op, func() {
						_ = coupler.WorkersFor(op)
						_ = coupler.CurrentPressure
						_ = coupler.Stats()
						_ = coupler.IsThrottled()
					})
				}
			}
		}(i)
	}

	// Background sampler mutator.
	wg.Add(1)
	go func() {
		defer wg.Done()
		tick := time.NewTicker(2 * time.Millisecond)
		defer tick.Stop()
		i := 0
		for {
			select {
			case <-ctx.Done():
				return
			case <-tick.C:
				i++
				val := i
				coupler.SetSampler(func() RuntimeMetricsSnapshot {
					return RuntimeMetricsSnapshot{
						RunnableGoroutines: int64(val % 50),
						GOMAXPROCS:         runtime.GOMAXPROCS(0),
						NumCPU:             runtime.NumCPU(),
						SchedLatencyP95:    time.Duration(val%20) * time.Millisecond,
						CPUIdleFraction:    0.5,
						SampledAt:          time.Now(),
					}
				})
			}
		}
	}()

	wg.Wait()
	if n := coupler.WorkersFor(WorkerOpKind(0)); n < 0 {
		t.Fatalf("unexpected negative worker count: %d", n)
	}
}

// Benchmarks

func BenchmarkWorkerCouplerWorkersFor(b *testing.B) {
	coupler := NewDefaultWorkerCoupler()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = coupler.WorkersFor(OpPrefill)
		_ = coupler.WorkersFor(OpDecode)
	}
}

func BenchmarkWorkerCouplerSample(b *testing.B) {
	coupler := NewDefaultWorkerCoupler()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = coupler.SampleNow()
	}
}

func BenchmarkWorkerCouplerWithOp(b *testing.B) {
	coupler := NewDefaultWorkerCoupler()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		coupler.WithOp(OpDecode, func() {
			// micro-work
		})
	}
}

func BenchmarkNativeSchedulerCoupledBatch(b *testing.B) {
	cfg := SyntheticConfig()
	m := model.NewSynthetic(cfg)
	sched := NewNativeScheduler(m)
	defer sched.Close()

	ctx := context.Background()
	call := inlineCall("bench_call", `{"x":1}`)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		req, err := sched.Admit(ctx, call)
		if err != nil {
			b.Fatalf("Admit: %v", err)
		}
		for range req.Tokens() {
		}
		if _, err := req.Result(); err != nil {
			b.Fatalf("Result: %v", err)
		}
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestWorkerCouplerLatencyWindowRecovery(t *testing.T) {
	// The cumulative histogram retains an old slow interval. A quiet interval
	// has no new latency evidence; it must not replay those lifetime waits.
	buckets := []float64{0, 0.001, 0.040, 0.080}
	oldCounts := []uint64{0, 0, 100}
	quantile := func(counts, previous []uint64) time.Duration {
		return histogramQuantile(&rmetrics.Float64Histogram{
			Buckets: buckets,
			Counts:  counts,
		}, previous, 0.95)
	}
	slow := quantile(oldCounts, nil)
	if slow < 40*time.Millisecond {
		t.Fatalf("cold baseline latency = %v, want the retained slow bucket", slow)
	}
	for _, tc := range []struct {
		name     string
		counts   []uint64
		previous []uint64
		want     time.Duration
	}{
		{"empty_interval", []uint64{0, 0, 100}, oldCounts, 0},
		{"fresh_fast_interval", []uint64{10, 0, 100}, oldCounts, 950 * time.Microsecond},
		{"fresh_slow_interval", []uint64{0, 0, 110}, oldCounts, slow},
		{"counter_reset", []uint64{0, 0, 10}, oldCounts, quantile([]uint64{0, 0, 10}, nil)},
		{"mixed_reset", []uint64{10, 0, 10}, oldCounts, quantile([]uint64{10, 0, 10}, nil)},
		{"shape_reset", []uint64{0, 0, 100}, []uint64{100}, slow},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := quantile(tc.counts, tc.previous); got != tc.want {
				t.Fatalf("interval latency = %v, want %v", got, tc.want)
			}
		})
	}
	if !reflect.DeepEqual(oldCounts, []uint64{0, 0, 100}) {
		t.Fatal("latency calculation mutated the previous interval")
	}

	coupler := NewWorkerCoupler(WorkerCouplingConfig{
		Mode:             CouplingModeDynamic,
		MaxDecodeWorkers: 8,
		MinWorkers:       1,
		SampleInterval:   0,
	})
	current := RuntimeMetricsSnapshot{
		RunnableGoroutines: 8,
		GOMAXPROCS:         8,
		NumCPU:             8,
		CPUIdleFraction:    0.25,
		SchedLatencyP95:    slow,
	}
	coupler.SetSampler(func() RuntimeMetricsSnapshot { return current })
	sched := &NativeScheduler{maxRunning: 8, coupler: coupler}
	check := func(label string, wantRunning, wantWorkers int) {
		t.Helper()
		sched.mu.Lock()
		gotRunning := sched.effectiveMaxRunningLocked()
		sched.mu.Unlock()
		gotWorkers := coupler.WorkersFor(OpDecode)
		if gotRunning != wantRunning || gotWorkers != wantWorkers {
			t.Fatalf("%s: running/workers = %d/%d, want %d/%d",
				label, gotRunning, gotWorkers, wantRunning, wantWorkers)
		}
	}
	check("slow interval", 6, 4)
	current.SchedLatencyP95 = quantile(oldCounts, oldCounts)
	check("no new waits", 8, 6)
	// Other pressure remains authoritative; an empty histogram is not a claim
	// that the host is idle and cannot lift the configured single-lane ceiling.
	current.RunnableGoroutines = 80
	current.CPUIdleFraction = 0
	check("runnable pressure persists", 4, 2)
	sched.maxRunning = 1
	check("single-lane ceiling", 1, 2)
	sched.maxRunning = 8
	current.RunnableGoroutines, current.CPUIdleFraction = 8, 0.25
	current.SchedLatencyP95 = quantile([]uint64{0, 0, 110}, oldCounts)
	check("new waits throttle again", 6, 4)
}

// fak-test:runtime fast est=10ms lane=default
func TestWorkerCouplerHonorsAdmissionCeiling(t *testing.T) {
	for _, tc := range []struct {
		name       string
		mode       WorkerCouplingMode
		configured int
		cap        int
		critical   bool
		want       int
	}{
		{"unbounded", CouplingModeDynamic, 0, 4, false, 4},
		{"negative_unbounded", CouplingModeDynamic, -1, 4, false, 4},
		{"configured_above_cap", CouplingModeDynamic, 8, 4, false, 4},
		{"configured_below_cap", CouplingModeDynamic, 2, 4, false, 2},
		{"single_lane", CouplingModeDynamic, 1, 4, true, 1},
		{"pressure_stricter", CouplingModeDynamic, 8, 4, true, 2},
		{"cap_stricter", CouplingModeDynamic, 0, 4, true, 4},
		{"zero_cap", CouplingModeDynamic, 0, 0, false, 0},
		{"negative_cap", CouplingModeDynamic, 0, -1, false, 0},
		{"static", CouplingModeStatic, 0, 4, true, 4},
		{"static_configured_stricter", CouplingModeStatic, 2, 4, true, 2},
		{"disabled_unbounded", CouplingModeDisabled, 0, 4, true, 0},
		{"disabled_configured", CouplingModeDisabled, 8, 4, true, 8},
	} {
		t.Run(tc.name, func(t *testing.T) {
			coupler := NewWorkerCoupler(WorkerCouplingConfig{
				Mode:           tc.mode,
				MaxRunningCap:  tc.cap,
				SampleInterval: 0,
			})
			coupler.SetSampler(func() RuntimeMetricsSnapshot {
				snap := RuntimeMetricsSnapshot{GOMAXPROCS: 8, NumCPU: 8, CPUIdleFraction: 1}
				if tc.critical {
					snap.RunnableGoroutines = 80
					snap.SchedLatencyP95 = 40 * time.Millisecond
					snap.CPUIdleFraction = 0
				}
				return snap
			})
			sched := &NativeScheduler{maxRunning: tc.configured, coupler: coupler}
			sched.mu.Lock()
			got := sched.effectiveMaxRunningLocked()
			sched.mu.Unlock()
			if got != tc.want {
				t.Fatalf("admission ceiling = %d, want %d", got, tc.want)
			}
		})
	}

	coupler := NewWorkerCoupler(WorkerCouplingConfig{
		Mode:           CouplingModeDynamic,
		MaxRunningCap:  4,
		SampleInterval: 0,
	})
	coupler.SetSampler(func() RuntimeMetricsSnapshot {
		return RuntimeMetricsSnapshot{GOMAXPROCS: 8, NumCPU: 8, CPUIdleFraction: 1}
	})
	for _, cap := range []int{4, 2, 0, 12} {
		policy := coupler.Config()
		policy.MaxRunningCap = cap
		coupler.SetConfig(policy)
		want := 8
		if cap > 0 && cap < want {
			want = cap
		}
		if got := coupler.CoupledMaxRunning(8); got != want {
			t.Fatalf("updated cap %d: admission ceiling = %d, want %d", cap, got, want)
		}
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestWorkerCouplerCPUIdleUnknownIntervals(t *testing.T) {
	reader := &runtimeMetricsReader{}
	for _, tc := range []struct {
		name        string
		idle, total float64
		available   bool
		want        float64
	}{
		{"first_pair", 4, 8, true, -1},
		{"measured_half_idle", 6, 12, true, .5},
		{"no_counter_progress", 6, 12, true, -1},
		{"idle_reset", 5, 14, true, -1},
		{"after_idle_reset", 6, 16, true, .5},
		{"total_reset", 7, 10, true, -1},
		{"after_total_reset", 8, 12, true, .5},
		{"both_reset", 0, 0, true, -1},
		{"measured_fully_busy", 0, 2, true, 0},
		{"estimated_delta_clamp", 3, 3, true, 1},
		{"missing_counter", 0, 0, false, -1},
		{"reseed_after_missing", 20, 40, true, -1},
		{"fresh_after_missing", 21, 42, true, .5},
		{"invalid_idle", math.NaN(), 43, true, -1},
		{"reseed_after_invalid", 22, 44, true, -1},
		{"invalid_total", 22, math.Inf(1), true, -1},
		{"negative_idle", -1, 45, true, -1},
		{"negative_total", 22, -1, true, -1},
		{"reseed_again", 23, 46, true, -1},
		{"measured_idle", 25, 48, true, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := reader.cpuIdleInterval(tc.idle, tc.total, tc.available); got != tc.want {
				t.Fatalf("CPU idle fraction = %v, want %v", got, tc.want)
			}
		})
	}

	// Unknown is excluded by the existing pressure formula. A genuine busy
	// interval still lowers the decode budget; no threshold or cap is changed.
	coupler := NewWorkerCoupler(WorkerCouplingConfig{
		Mode: CouplingModeDynamic, MaxDecodeWorkers: 8, MinWorkers: 1,
		SampleInterval: 0, MaxRunningCap: 1,
	})
	current := RuntimeMetricsSnapshot{GOMAXPROCS: 8, NumCPU: 8, CPUIdleFraction: -1}
	coupler.SetSampler(func() RuntimeMetricsSnapshot { return current })
	for _, tc := range []struct {
		idle    float64
		class   RuntimePressureClass
		workers int
	}{
		{-1, PressureNominal, 8},
		{0, PressureLight, 6},
		{-1, PressureNominal, 8},
	} {
		current.CPUIdleFraction = tc.idle
		coupler.SampleNow()
		if stats := coupler.Stats(); stats.PressureClass != tc.class || stats.DecodeWorkers != tc.workers {
			t.Fatalf("idle=%v: class/workers=%s/%d, want %s/%d", tc.idle, stats.PressureClass, stats.DecodeWorkers, tc.class, tc.workers)
		}
		if got := coupler.CoupledMaxRunning(8); got != 1 {
			t.Fatalf("single-lane admission ceiling changed to %d", got)
		}
	}
}
