package gateway

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"runtime"
	"sort"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/policy"
)

func newReloadLatencyServer(t *testing.T) (*Server, *adjudicator.Adjudicator) {
	t.Helper()
	rt, err := policy.ParseRuntime(guardTraceFloorJSON)
	if err != nil {
		t.Fatalf("parse testdata guard floor: %v", err)
	}
	adj := adjudicator.New(rt.Adjudicator)

	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, adj) // the REAL floor, not toolAdj

	srv, err := New(Config{EngineID: "test", Model: "test-model", VDSO: true, WorkspaceAdmission: string(WorkspaceAdmissionStrict)})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv, adj
}

func reloadFloorVariants(t *testing.T) (adjudicator.Policy, adjudicator.Policy) {
	t.Helper()
	rt, err := policy.ParseRuntime(guardTraceFloorJSON)
	if err != nil {
		t.Fatalf("parse testdata guard floor: %v", err)
	}
	a := rt.Adjudicator
	b := rt.Adjudicator
	extra := make([]adjudicator.ArgPredicate, len(a.ArgPredicates), len(a.ArgPredicates)+1)
	copy(extra, a.ArgPredicates)
	extra = append(extra, adjudicator.ArgPredicate{
		Tool:   "Bash",
		Arg:    "command",
		Kind:   adjudicator.ArgDenyRegex,
		Re:     regexp.MustCompile(`\bchmod\s+777\b`),
		Reason: abi.ReasonPolicyBlock,
	})
	b.ArgPredicates = extra
	return a, b
}

type reloadLatencyAttempt struct {
	frac      float64
	p50       time.Duration
	p99       time.Duration
	maxd      time.Duration
	floorMean time.Duration // cheapest batch mean: the clock-granularity-immune reading
	medMean   time.Duration // median batch mean, for contrast (contention is one-sided)
	swaps     int64
	gcCycles  uint32
}

func TestAdjudicationLatencyUnderPolicyReload(t *testing.T) {
	if raceDetectorEnabled {
		t.Skip("latency distribution gate is not meaningful under go test -race instrumentation")
	}

	const (
		budget      = 100 * time.Microsecond // #282 acceptance bar (unchanged)
		iters       = 120_000                // sized to the cadence: ~750ms window => ~75 swaps
		warmup      = 200                    // amortize first-call allocation/path warmup
		minUnder    = 0.99                   // ≥99% of requests must clear the bar
		minSwaps    = 50                     // the run must provably overlap real reloads
		swapCadence = 10 * time.Millisecond  // production hot-reload cadence
		args        = `{"x":1}`              // a small, representative ALLOW payload
		allowTool   = "read_kb"              // floor allow_prefix "read_" -> ALLOW
		batch       = 2000                   // 60 batches of 2000; batch wall (~8ms) >> one ~505µs tick
		meanBudget  = 40 * time.Microsecond  // ~6x over the 5.0-6.5µs floor mean measured on this host
	)

	srv, adj := newReloadLatencyServer(t)
	ctx := context.Background()

	srv.logf = nil

	floorA, floorB := reloadFloorVariants(t)

	for i := 0; i < warmup; i++ {
		wv, _, err := srv.adjudicate(ctx, allowTool, args, false, "", "warmup")
		if err != nil {
			t.Fatalf("adjudicate warmup: %v", err)
		}
		if wv.Kind != "ALLOW" {
			t.Fatalf("warmup verdict = %q, want ALLOW (must measure the admit-and-forward path)", wv.Kind)
		}
	}

	runAttempt := func() reloadLatencyAttempt {
		var swaps atomic.Int64
		stop := make(chan struct{})
		done := make(chan struct{})
		go func() {
			defer close(done)
			tick := time.NewTicker(swapCadence)
			defer tick.Stop()
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				case <-tick.C:
					if i%2 == 0 {
						adj.SetPolicy(floorB)
					} else {
						adj.SetPolicy(floorA)
					}
					swaps.Add(1)
				}
			}
		}()

		var gcBefore, gcAfter runtime.MemStats
		runtime.ReadMemStats(&gcBefore)

		argPool := make([]string, 512)
		for i := range argPool {
			argPool[i] = fmt.Sprintf(`{"x":%d}`, i)
		}

		// Measure twice over the same hops: per-sample durations for the distribution, and
		// per-BATCH wall for the granularity-immune mean. The batch window brackets `batch`
		// adjudications in ONE pair of clock reads, so it resolves on a coarse clock where an
		// individual sample cannot (see the CLOCK-QUANTIZATION note above).
		durs := make([]time.Duration, 0, iters)
		batchMeans := make([]time.Duration, 0, iters/batch)
		for b := 0; b < iters/batch; b++ {
			batchStart := time.Now()
			for i := 0; i < batch; i++ {
				a := argPool[(b*batch+i)%len(argPool)]
				start := time.Now()
				wv, _, err := srv.adjudicate(ctx, allowTool, a, false, "", "reload-lat-bench")
				d := time.Since(start)
				if err != nil {
					t.Fatalf("adjudicate iter %d: %v", b*batch+i, err)
				}
				if wv.Kind != "ALLOW" {
					t.Fatalf("iter %d verdict = %q, want ALLOW across the reload storm", b*batch+i, wv.Kind)
				}
				durs = append(durs, d)
			}
			batchMeans = append(batchMeans, time.Since(batchStart)/batch)
		}

		runtime.ReadMemStats(&gcAfter)
		close(stop)
		<-done

		sort.Slice(durs, func(i, j int) bool { return durs[i] < durs[j] })
		sort.Slice(batchMeans, func(i, j int) bool { return batchMeans[i] < batchMeans[j] })

		under := 0
		for _, d := range durs {
			if d <= budget {
				under++
			}
		}
		return reloadLatencyAttempt{
			frac:      float64(under) / float64(len(durs)),
			p50:       durs[len(durs)*50/100],
			p99:       durs[len(durs)*99/100],
			maxd:      durs[len(durs)-1],
			floorMean: batchMeans[0],
			medMean:   batchMeans[len(batchMeans)/2],
			swaps:     swaps.Load(),
			gcCycles:  gcAfter.NumGC - gcBefore.NumGC,
		}
	}

	gran := monotonicGranularity()
	strict := gran <= budget || os.Getenv("FAK_STRICT_SERVE_LATENCY") == "1"

	const maxAttempts = 3
	var best reloadLatencyAttempt
	bestFloor := time.Duration(0)
	for attempt := 1; attempt <= maxAttempts; attempt++ {
		a := runAttempt()
		t.Logf("attempt %d/%d: #4969 adjudication latency under policy reload over %d requests (%d batches of %d): p50=%v p99=%v max=%v; %.2f%% ≤ %v; per-request batch mean floor=%v median=%v; swaps=%d; gc-cycles=%d; clock granularity=%v",
			attempt, maxAttempts, iters, iters/batch, batch, a.p50, a.p99, a.maxd, a.frac*100, budget, a.floorMean, a.medMean, a.swaps, a.gcCycles, gran)
		if bestFloor == 0 || a.floorMean < bestFloor {
			bestFloor = a.floorMean
		}
		if a.swaps >= minSwaps && a.p50 <= budget && a.floorMean <= meanBudget && (!strict || a.frac >= minUnder) {
			if !strict {
				t.Logf("#4969: per-request ≤ %v bar NOT gated — clock granularity %v cannot resolve it, so the %.2f%% reading counts timer ticks spanned by the window, not slow requests (batch mean floor %v carries the gate; set FAK_STRICT_SERVE_LATENCY=1 to force)",
					budget, gran, a.frac*100, a.floorMean)
			}
			return
		}
		if attempt == 1 || a.frac > best.frac {
			best = a
		}
	}

	if best.swaps < minSwaps {
		t.Errorf("#4969 acceptance: only %d policy swaps overlapped the measured window (want ≥ %d) — the run did not witness a reload storm", best.swaps, minSwaps)
	}
	if best.p50 > budget {
		t.Errorf("#4969 acceptance: median adjudication latency %v exceeds the ≤ %v per-request bar under reload", best.p50, budget)
	}
	if bestFloor > meanBudget {
		t.Errorf("#4969 acceptance: cheapest per-request batch mean %v exceeds the ≤ %v bar under reload — every batch of every attempt was slower than the bar, so this is systemic (reader interference on the reload path or a hop regression), not host contention",
			bestFloor, meanBudget)
	}
	if strict && best.frac < minUnder {
		t.Errorf("#4969 acceptance: only %.2f%% of requests cleared the ≤ %v bar under reload (want ≥ %.0f%%; clock granularity %v)",
			best.frac*100, budget, minUnder*100, gran)
	}
}
