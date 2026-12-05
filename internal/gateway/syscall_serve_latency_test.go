package gateway

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"sort"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/vdso"
)

func monotonicGranularity() time.Duration {
	const probes = 16
	quantum := time.Duration(0)
	for i := 0; i < probes; i++ {
		start := time.Now()
		var d time.Duration
		for d == 0 { // spin until the clock actually advances
			d = time.Since(start)
		}
		if quantum == 0 || d < quantum {
			quantum = d
		}
	}
	return quantum
}

func TestSyscallServeLatencyDistribution(t *testing.T) {
	if raceDetectorEnabled {
		t.Skip("latency distribution gate is not meaningful under go test -race instrumentation")
	}

	if os.Getenv("FAK_TEST_SYSCALL_SERVE_ISOLATED") != "1" {
		cmd := exec.Command(os.Args[0], "-test.run=^TestSyscallServeLatencyDistribution$", "-test.v")
		cmd.Env = append(os.Environ(), "FAK_TEST_SYSCALL_SERVE_ISOLATED=1")
		out, err := cmd.CombinedOutput()
		t.Logf("%s", string(out))
		if err != nil {
			t.Fatalf("isolated latency distribution child failed: %v", err)
		}
		return
	}

	const (
		p50Budget  = 50 * time.Microsecond  // ~15x over the ~3.4µs serve anchor
		p99Budget  = 100 * time.Microsecond // tolerant of rare host outliers
		iters      = 5000                   // enough samples for a stable p50/p99
		warmup     = 200                    // fill the vDSO tier + amortize first-call warmup
		minUnder   = 0.99                   // ≥99% of serves must clear the p99 bar
		batch      = 500                    // 10 batches of 500; batch wall (~2.5ms) >> one 500µs tick
		meanBudget = 50 * time.Microsecond
		tool       = "get_doc"
		args       = `{"id":"turntax-serve-2219"}`
	)

	srv, _ := newSharingServer(t, vdso.Global)
	ctx := context.Background()

	srv.logf = func(string, ...any) {}

	for i := 0; i < warmup; i++ {
		wv, _, err := srv.syscall(ctx, tool, args, true, "", "warmup")
		if err != nil {
			t.Fatalf("serve warmup: %v", err)
		}
		if wv.Kind != "ALLOW" {
			t.Fatalf("warmup verdict = %q, want ALLOW (must measure the served read path)", wv.Kind)
		}
	}

	const maxAttempts = 3
	measure := func(attempt int) (fails []string) {
		hitsBefore := srv.k.Counters().VDSOHits
		engineBefore := srv.k.Counters().EngineCalls

		durs := make([]time.Duration, 0, iters)
		batchMeans := make([]time.Duration, 0, iters/batch)
		bestBatchFrac := 0.0
		for b := 0; b < iters/batch; b++ {
			batchStart := time.Now()
			batchUnder := 0
			for i := 0; i < batch; i++ {
				start := time.Now()
				wv, _, err := srv.syscall(ctx, tool, args, true, "", "serve-bench")
				d := time.Since(start)
				if err != nil {
					t.Fatalf("serve iter %d: %v", b*batch+i, err)
				}
				if wv.Kind != "ALLOW" {
					t.Fatalf("iter %d verdict = %q, want ALLOW", b*batch+i, wv.Kind)
				}
				durs = append(durs, d)
				if d <= p99Budget {
					batchUnder++
				}
			}
			batchMeans = append(batchMeans, time.Since(batchStart)/batch)
			if f := float64(batchUnder) / batch; f > bestBatchFrac {
				bestBatchFrac = f
			}
		}

		if got := srv.k.Counters().VDSOHits - hitsBefore; got < int64(iters) {
			t.Fatalf("measured window served only %d of %d reads from the vDSO — not the serve path", got, iters)
		}
		if got := srv.k.Counters().EngineCalls; got != engineBefore {
			t.Fatalf("EngineCalls %d -> %d during the measured window — a served read fell through to the engine", engineBefore, got)
		}

		sort.Slice(durs, func(i, j int) bool { return durs[i] < durs[j] })
		p50 := durs[len(durs)*50/100]
		p99 := durs[len(durs)*99/100]
		maxd := durs[len(durs)-1]

		sort.Slice(batchMeans, func(i, j int) bool { return batchMeans[i] < batchMeans[j] })
		floorMean, medMean := batchMeans[0], batchMeans[len(batchMeans)/2]

		under := 0
		for _, d := range durs {
			if d <= p99Budget {
				under++
			}
		}
		frac := float64(under) / float64(len(durs))

		gran := monotonicGranularity()

		t.Logf("#2219 attempt %d/%d: vDSO serve latency over %d in-process folds (%d batches of %d): p50=%v p99=%v max=%v; %.2f%% ≤ %v (best batch %.2f%%); per-serve batch mean floor=%v median=%v; clock granularity=%v",
			attempt, maxAttempts, iters, iters/batch, batch, p50, p99, maxd, frac*100, p99Budget, bestBatchFrac*100, floorMean, medMean, gran)

		if p50 > p50Budget {
			fails = append(fails, fmt.Sprintf("#2219: median vDSO serve latency %v exceeds the ≤ %v bar (order-of-magnitude regression on the hottest path)", p50, p50Budget))
		}
		if floorMean > meanBudget {
			fails = append(fails, fmt.Sprintf("#2219: cheapest per-serve batch mean %v exceeds the ≤ %v bar — every one of %d batches was slower than the bar, so this is a systemic serve regression, not host contention (batch means=%v)",
				floorMean, meanBudget, len(batchMeans), batchMeans))
		}
		switch strict := gran <= p99Budget || os.Getenv("FAK_STRICT_SERVE_LATENCY") == "1"; {
		case strict && bestBatchFrac < minUnder:
			fails = append(fails, fmt.Sprintf("#2219: best batch had only %.2f%% of serves clear the ≤ %v bar (want ≥ %.0f%% in at least one of %d batches; overall %.2f%%; clock granularity %v)", bestBatchFrac*100, p99Budget, minUnder*100, iters/batch, frac*100, gran))
		case !strict:
			t.Logf("#2219: per-request ≤ %v bar NOT gated — clock granularity %v cannot resolve it, so the %.2f%% reading counts timer ticks spanned by the loop, not slow serves (batch mean floor %v carries the gate; set FAK_STRICT_SERVE_LATENCY=1 to force)",
				p99Budget, gran, frac*100, floorMean)
		}
		return fails
	}
	var fails []string
	for attempt := 1; attempt <= maxAttempts; attempt++ {
		if fails = measure(attempt); len(fails) == 0 {
			return
		}
	}
	for _, f := range fails {
		t.Error(f)
	}
}
