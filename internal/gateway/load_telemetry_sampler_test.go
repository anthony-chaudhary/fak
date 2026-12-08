package gateway

import (
	"context"
	"sync"
	"testing"
	"time"
)

func buildCumulativeHistogram(buckets []float64, counts []float64, sum float64, total float64) ServingHistogram {
	sb := make([]ServingBucket, 0, len(buckets)+1)
	for i, le := range buckets {
		sb = append(sb, ServingBucket{LE: promFloat(le), Value: counts[i]})
	}
	sb = append(sb, ServingBucket{LE: "+Inf", Value: total})
	return ServingHistogram{
		Buckets: sb,
		Sum:     ServingGaugeValue(sum),
		Count:   ServingGaugeValue(total),
	}
}

func TestLoadTelemetrySamplerDetectsSpikeAfterBaselineAndRecovers(t *testing.T) {
	ctx := context.Background()
	m := NewFleetMembership(MembershipConfig{Probe: func(context.Context, WorkerSpec) bool { return true }})
	mustAdd(t, m, WorkerSpec{ID: "prefill-0", Role: RolePrefill, Engine: EngineNative})
	mustAdd(t, m, WorkerSpec{ID: "decode-0", Role: RoleDecode, Engine: EngineNative})
	m.ProbeOnce(ctx)

	now := time.Unix(1000, 0)
	sampler := NewLoadTelemetrySampler(LoadTelemetrySamplerConfig{
		Interval: time.Second,
		Alpha:    0.7,
		Clock:    func() time.Time { return now },
	})

	ttftBounds := []float64{0.05, 0.1, 0.5, 1.0, 2.5, 5.0}
	tpotBounds := []float64{0.01, 0.025, 0.05, 0.1, 0.25, 0.5}

	baseRows := []ServingMetricRow{
		{
			Labels:        ServingMetricLabels{Worker: "prefill-0", Engine: "native", Model: "qwen3.8"},
			Goodput:       ServingGaugeValue(200),
			Waiting:       ServingGaugeValue(0),
			KVUtilization: ServingGaugeValue(0.30),
			TTFT:          buildCumulativeHistogram(ttftBounds, []float64{10000, 10000, 10000, 10000, 10000, 10000}, 500.0, 10000),
		},
		{
			Labels:        ServingMetricLabels{Worker: "decode-0", Engine: "native", Model: "qwen3.8"},
			Goodput:       ServingGaugeValue(200),
			Waiting:       ServingGaugeValue(0),
			KVUtilization: ServingGaugeValue(0.35),
			TPOT:          buildCumulativeHistogram(tpotBounds, []float64{10000, 10000, 10000, 10000, 10000, 10000}, 100.0, 10000),
		},
	}
	sampler.Sample(baseRows)

	now = now.Add(time.Second)
	spikeRows := []ServingMetricRow{
		{
			Labels:        ServingMetricLabels{Worker: "prefill-0", Engine: "native", Model: "qwen3.8"},
			Goodput:       ServingGaugeValue(195),
			Waiting:       ServingGaugeValue(1),
			KVUtilization: ServingGaugeValue(0.45),
			TTFT:          buildCumulativeHistogram(ttftBounds, []float64{10000, 10000, 10000, 10000, 10020, 10020}, 540.0, 10020),
		},
		{
			Labels:        ServingMetricLabels{Worker: "decode-0", Engine: "native", Model: "qwen3.8"},
			Goodput:       ServingGaugeValue(195),
			Waiting:       ServingGaugeValue(1),
			KVUtilization: ServingGaugeValue(0.50),
			TPOT:          buildCumulativeHistogram(tpotBounds, []float64{10000, 10000, 10000, 10000, 10020, 10020}, 104.0, 10020),
		},
	}

	lifetimeSignals := ServingSignalsFromMetricRows(m, spikeRows)
	if lifetimeSignals.Prefill.TTFT >= 100*time.Millisecond {
		t.Fatalf("expected cumulative lifetime TTFT to hide spike (<100ms), got %s", lifetimeSignals.Prefill.TTFT)
	}

	cfg := ServingAutoscalerConfig{
		Mode: ScaleModeNative,
		Prefill: PoolObjective{
			MinReplicas: 1,
			MaxReplicas: 4,
			ScaleStep:   1,
			QueueHigh:   10,
			QueueLow:    2,
			TTFTSLO:     500 * time.Millisecond,
		},
		Decode: PoolObjective{
			MinReplicas: 1,
			MaxReplicas: 4,
			ScaleStep:   1,
			QueueHigh:   10,
			QueueLow:    2,
			KVUtilHigh:  0.85,
			KVUtilLow:   0.60,
			TPOTSLO:     50 * time.Millisecond,
		},
		HysteresisTicks: 1,
	}

	blindScaler := NewServingAutoscaler(m, NewNativePoolActuator(nil), cfg)
	blindDecisions, err := blindScaler.Reconcile(ctx, now, lifetimeSignals)
	if err != nil {
		t.Fatalf("blind Reconcile: %v", err)
	}
	for _, d := range blindDecisions {
		if d.Action == ScaleActionScaleUp {
			t.Fatalf("expected lifetime-mean scaler to miss spike, got %s for %s", d.Action, d.Role)
		}
	}

	sampler.Sample(spikeRows)
	windowedSignals := ServingSignalsFromMetricRowsWithSampler(m, spikeRows, sampler)
	if windowedSignals.Prefill.TTFT < 500*time.Millisecond {
		t.Fatalf("windowed prefill TTFT = %s, want >= 500ms", windowedSignals.Prefill.TTFT)
	}
	if windowedSignals.Decode.TPOT < 50*time.Millisecond {
		t.Fatalf("windowed decode TPOT = %s, want >= 50ms", windowedSignals.Decode.TPOT)
	}

	enrichedSignals := ServingSignalsFromMetricRows(m, sampler.EnrichMetricRows(spikeRows))
	if enrichedSignals.Prefill.TTFT != windowedSignals.Prefill.TTFT {
		t.Fatalf("enriched TTFT %s != sampler TTFT %s", enrichedSignals.Prefill.TTFT, windowedSignals.Prefill.TTFT)
	}

	scaler := NewServingAutoscaler(m, NewNativePoolActuator(nil), cfg)
	decisions, err := scaler.Reconcile(ctx, now, windowedSignals)
	if err != nil {
		t.Fatalf("windowed Reconcile: %v", err)
	}
	for _, d := range decisions {
		if d.Action != ScaleActionScaleUp {
			t.Fatalf("%s action = %s, want scale_up on windowed spike (%+v)", d.Role, d.Action, d)
		}
	}

	now = now.Add(time.Second)
	recover1 := []ServingMetricRow{
		{
			Labels:        ServingMetricLabels{Worker: "prefill-0", Engine: "native", Model: "qwen3.8"},
			Waiting:       ServingGaugeValue(0),
			KVUtilization: ServingGaugeValue(0.30),
			TTFT:          buildCumulativeHistogram(ttftBounds, []float64{10020, 10020, 10020, 10020, 10040, 10040}, 541.0, 10040),
		},
		{
			Labels:        ServingMetricLabels{Worker: "decode-0", Engine: "native", Model: "qwen3.8"},
			Waiting:       ServingGaugeValue(0),
			KVUtilization: ServingGaugeValue(0.30),
			TPOT:          buildCumulativeHistogram(tpotBounds, []float64{10020, 10020, 10020, 10020, 10040, 10040}, 104.2, 10040),
		},
	}
	sampler.Sample(recover1)

	now = now.Add(time.Second)
	recover2 := []ServingMetricRow{
		{
			Labels:        ServingMetricLabels{Worker: "prefill-0", Engine: "native", Model: "qwen3.8"},
			Waiting:       ServingGaugeValue(0),
			KVUtilization: ServingGaugeValue(0.25),
			TTFT:          buildCumulativeHistogram(ttftBounds, []float64{10040, 10040, 10040, 10040, 10060, 10060}, 542.0, 10060),
		},
		{
			Labels:        ServingMetricLabels{Worker: "decode-0", Engine: "native", Model: "qwen3.8"},
			Waiting:       ServingGaugeValue(0),
			KVUtilization: ServingGaugeValue(0.25),
			TPOT:          buildCumulativeHistogram(tpotBounds, []float64{10040, 10040, 10040, 10040, 10060, 10060}, 104.4, 10060),
		},
	}
	sampler.Sample(recover2)

	recoveredSignals := ServingSignalsFromMetricRowsWithSampler(m, recover2, sampler)
	if recoveredSignals.Prefill.TTFT >= 500*time.Millisecond {
		t.Fatalf("recovered prefill TTFT = %s, want < 500ms within 2 ticks", recoveredSignals.Prefill.TTFT)
	}
	if recoveredSignals.Decode.TPOT >= 50*time.Millisecond {
		t.Fatalf("recovered decode TPOT = %s, want < 50ms within 2 ticks", recoveredSignals.Decode.TPOT)
	}

	clearDecisions, err := scaler.Reconcile(ctx, now, recoveredSignals)
	if err != nil {
		t.Fatalf("recovery Reconcile: %v", err)
	}
	for _, d := range clearDecisions {
		if d.Action == ScaleActionScaleUp {
			t.Fatalf("%s action = %s after recovery, want scale_down or hold", d.Role, d.Action)
		}
	}
}

func TestLoadTelemetrySamplerWindowedGoodputArrivalAndKVVelocity(t *testing.T) {
	now := time.Unix(2000, 0)
	sampler := NewLoadTelemetrySampler(LoadTelemetrySamplerConfig{
		Interval: 500 * time.Millisecond,
		Alpha:    1.0,
		Clock:    func() time.Time { return now },
	})

	bounds := []float64{0.1, 0.5, 1.0}
	sampler.Sample([]ServingMetricRow{{
		Labels:        ServingMetricLabels{Worker: "w0", Engine: "native", Model: "qwen3.8"},
		Waiting:       ServingGaugeValue(2),
		KVUtilization: ServingGaugeValue(0.40),
		TTFT:          buildCumulativeHistogram(bounds, []float64{100, 100, 100}, 5.0, 100),
	}})

	now = now.Add(2 * time.Second)
	snap := sampler.Sample([]ServingMetricRow{{
		Labels:        ServingMetricLabels{Worker: "w0", Engine: "native", Model: "qwen3.8"},
		Waiting:       ServingGaugeValue(6),
		KVUtilization: ServingGaugeValue(0.60),
		TTFT:          buildCumulativeHistogram(bounds, []float64{120, 120, 120}, 7.0, 120),
	}})

	w, ok := snap.Worker("w0")
	if !ok {
		t.Fatalf("expected worker w0 in snapshot")
	}
	if w.CompletionRPS != 10.0 {
		t.Fatalf("CompletionRPS = %v, want 10.0", w.CompletionRPS)
	}
	if w.ArrivalRPS != 12.0 {
		t.Fatalf("ArrivalRPS = %v, want 12.0", w.ArrivalRPS)
	}
	if w.KVUtilVelocity < 0.099 || w.KVUtilVelocity > 0.101 {
		t.Fatalf("KVUtilVelocity = %v, want ~0.10/s", w.KVUtilVelocity)
	}

	now = now.Add(time.Second)
	resetSnap := sampler.Sample([]ServingMetricRow{{
		Labels:        ServingMetricLabels{Worker: "w0", Engine: "native", Model: "qwen3.8"},
		Waiting:       ServingGaugeValue(0),
		KVUtilization: ServingGaugeValue(0.20),
		TTFT:          buildCumulativeHistogram(bounds, []float64{5, 5, 5}, 0.5, 5),
	}})
	rw, ok := resetSnap.Worker("w0")
	if !ok {
		t.Fatalf("expected worker w0 after counter reset")
	}
	if rw.TTFTDeltaCount != 5 || rw.CompletionRPS != 5.0 {
		t.Fatalf("after counter reset: delta=%v goodput=%v, want 5/5.0", rw.TTFTDeltaCount, rw.CompletionRPS)
	}
}

func TestLoadTelemetrySamplerSnapshotConcurrencyAndLifecycle(t *testing.T) {
	sampler := NewLoadTelemetrySampler(LoadTelemetrySamplerConfig{
		Interval: 5 * time.Millisecond,
		Alpha:    0.5,
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var countMu sync.Mutex
	var n float64
	sampler.Start(ctx, func() []ServingMetricRow {
		countMu.Lock()
		n += 2
		cur := n
		countMu.Unlock()
		return []ServingMetricRow{{
			Labels: ServingMetricLabels{Worker: "local", Engine: "native", Model: "qwen3.8"},
			TTFT:   ServingHistogram{Sum: ServingGaugeValue(cur * 0.05), Count: ServingGaugeValue(cur)},
		}}
	})

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				snap := sampler.Snapshot()
				if snap != nil {
					_, _ = snap.Worker("local")
				}
			}
		}()
	}
	wg.Wait()
	sampler.Stop()
	sampler.Stop()
}

func TestLoadTelemetrySamplerHoldsLatencyWhileStalledAndPrunesDepartedWorkers(t *testing.T) {
	now := time.Unix(3000, 0)
	sampler := NewLoadTelemetrySampler(LoadTelemetrySamplerConfig{
		Interval: time.Second,
		Alpha:    0.5,
		Clock:    func() time.Time { return now },
	})
	bounds := []float64{0.1, 0.5, 1.0}
	row := func(worker string, waiting float64, hist ServingHistogram) ServingMetricRow {
		return ServingMetricRow{
			Labels:  ServingMetricLabels{Worker: worker, Engine: "native", Model: "qwen3.8"},
			Waiting: ServingGaugeValue(waiting),
			TTFT:    hist,
		}
	}
	h1 := buildCumulativeHistogram(bounds, []float64{0, 10, 10}, 4.0, 10)
	h2 := buildCumulativeHistogram(bounds, []float64{0, 20, 20}, 8.0, 20)
	sampler.Sample([]ServingMetricRow{row("busy", 0, h1), row("idle", 0, h1), row("gone", 0, h1)})
	now = now.Add(time.Second)
	sampler.Sample([]ServingMetricRow{row("busy", 0, h2), row("idle", 0, h2), row("gone", 0, h2)})
	base, _ := sampler.Snapshot().Worker("busy")
	if base.TTFTMean == 0 {
		t.Fatalf("expected a baseline TTFT window")
	}

	now = now.Add(time.Second)
	snap := sampler.Sample([]ServingMetricRow{row("busy", 3, h2), row("idle", 0, h2)})
	busy, _ := snap.Worker("busy")
	if busy.TTFTMean != base.TTFTMean || busy.TTFTP95 != base.TTFTP95 {
		t.Fatalf("stalled worker TTFT = %s/%s, want held %s/%s", busy.TTFTMean, busy.TTFTP95, base.TTFTMean, base.TTFTP95)
	}
	idle, _ := snap.Worker("idle")
	if idle.TTFTMean >= base.TTFTMean {
		t.Fatalf("idle worker TTFT = %s, want decayed below %s", idle.TTFTMean, base.TTFTMean)
	}

	sampler.mu.Lock()
	_, prevKept := sampler.prev["gone"]
	_, ewmaKept := sampler.ewma["gone"]
	sampler.mu.Unlock()
	if prevKept || ewmaKept {
		t.Fatalf("departed worker state retained: prev=%v ewma=%v", prevKept, ewmaKept)
	}
}

func TestLoadTelemetrySamplerCompletionRateDoesNotOverrideExportedGoodput(t *testing.T) {
	ctx := context.Background()
	m := NewFleetMembership(MembershipConfig{Probe: func(context.Context, WorkerSpec) bool { return true }})
	mustAdd(t, m, WorkerSpec{ID: "prefill-0", Role: RolePrefill, Engine: EngineNative})
	mustAdd(t, m, WorkerSpec{ID: "prefill-1", Role: RolePrefill, Engine: EngineNative})
	m.ProbeOnce(ctx)

	now := time.Unix(4000, 0)
	sampler := NewLoadTelemetrySampler(LoadTelemetrySamplerConfig{
		Interval: time.Second,
		Alpha:    1.0,
		Clock:    func() time.Time { return now },
	})
	bounds := []float64{0.1, 0.5, 1.0}
	rows := func(total float64) []ServingMetricRow {
		h := buildCumulativeHistogram(bounds, []float64{total, total, total}, total*0.05, total)
		return []ServingMetricRow{
			{Labels: ServingMetricLabels{Worker: "prefill-0", Engine: "native", Model: "qwen3.8"}, Goodput: ServingGaugeValue(3), TTFT: h},
			{Labels: ServingMetricLabels{Worker: "prefill-1", Engine: "native", Model: "qwen3.8"}, TTFT: h},
		}
	}
	sampler.Sample(rows(100))
	now = now.Add(time.Second)
	latest := rows(140)
	sampler.Sample(latest)

	w, _ := sampler.Snapshot().Worker("prefill-0")
	if w.CompletionRPS != 40 {
		t.Fatalf("CompletionRPS = %v, want 40", w.CompletionRPS)
	}
	for _, sig := range []ServingSignals{
		ServingSignalsFromMetricRowsWithSampler(m, latest, sampler),
		ServingSignalsFromMetricRows(m, sampler.EnrichMetricRows(latest)),
	} {
		got := map[string]float64{}
		for _, ws := range sig.Workers {
			got[ws.WorkerID] = ws.Goodput
		}
		if got["prefill-0"] != 3 {
			t.Fatalf("prefill-0 goodput = %v, want exported 3", got["prefill-0"])
		}
		if got["prefill-1"] != 40 {
			t.Fatalf("prefill-1 goodput = %v, want completion-rate fallback 40", got["prefill-1"])
		}
	}
}
