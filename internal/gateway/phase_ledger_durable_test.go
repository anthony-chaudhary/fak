package gateway

import (
	"bytes"
	"math"
	"net/http"
	"os"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/modelperfobs"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
)

// fak-test:runtime fast est=3s lane=default — synthetic planner on the CPU
func TestPhaseLedgerDurableSiblingJoinsPerfRowAndReducesBuckets(t *testing.T) {
	t.Cleanup(compute.RegisterDeviceWorkReader("phase-durable", func() compute.DeviceWork {
		return compute.DeviceWork{Dispatches: phaseTestDispatches.Load(), SubmitWaitNS: phaseTestSubmitWait.Load(), SubmitWaitObserved: true}
	}))
	h := newPerfServedHarness(t, phasePlanner{})
	h.chat("phase-model", "decode", false)

	rep := h.recent()
	if len(rep.Records) != 1 {
		t.Fatalf("rows = %d, want 1", len(rep.Records))
	}
	row := rep.Records[0]

	if err := h.srv.ClosePhaseLedger(); err != nil {
		t.Fatalf("phase ledger close: %v", err)
	}
	sibling := PhaseLedgerSiblingPath(h.path)
	raw, err := os.ReadFile(sibling)
	if err != nil {
		t.Fatalf("read durable phase sibling %s: %v", sibling, err)
	}
	receipts, err := modelperfobs.ReadRequestPhaseReceipts(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("read phase receipts: %v", err)
	}
	if len(receipts) != 1 {
		t.Fatalf("durable phase receipts = %d, want 1", len(receipts))
	}
	env := receipts[0]
	if env.RequestID != row.RequestID || env.Model != row.Model {
		t.Fatalf("receipt identity %q/%q does not join perf row %q/%q", env.RequestID, env.Model, row.RequestID, row.Model)
	}
	exclusive := map[nativeperf.Phase]time.Duration{}
	for _, p := range env.Receipt.Phases {
		exclusive[p.Phase] = p.Exclusive.Wall
	}
	if exclusive[nativeperf.PhaseKernel] != 2*time.Millisecond {
		t.Fatalf("durable receipt kernel = %s, want the measured 2 ms decode submit-wait", exclusive[nativeperf.PhaseKernel])
	}

	obs := modelperfobs.Observation{Schema: modelperfobs.Schema, RequestID: row.RequestID, Model: row.Model, Backend: env.Backend, Status: http.StatusOK, DurationMS: row.E2EMS}
	burndown, err := modelperfobs.ReduceTimeBurndownBuckets([]modelperfobs.Observation{obs}, receipts, modelperfobs.BurndownTargets{PrefillMS: 4, DecodeMS: 20}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(burndown.BucketGroups) != 1 {
		t.Fatalf("bucket groups = %d, want 1", len(burndown.BucketGroups))
	}
	g := burndown.BucketGroups[0]
	buckets := map[string]float64{}
	for _, b := range g.Buckets {
		buckets[b.Bucket] += b.TotalMS
	}
	for _, name := range modelperfobs.BurndownBuckets() {
		if _, ok := buckets[name]; !ok {
			t.Fatalf("bucket %q absent from durable reduction: %v", name, buckets)
		}
	}
	if buckets[modelperfobs.BucketGPUKernel] <= 0 {
		t.Fatalf("gpu_kernel = %v, want the measured kernel time booked", buckets[modelperfobs.BucketGPUKernel])
	}
	if buckets[modelperfobs.BucketCPUWork] <= 0 {
		t.Fatalf("cpu_work = %v, want admission/prefill/decode/output active work booked", buckets[modelperfobs.BucketCPUWork])
	}
	if math.Abs(g.BucketedMS-g.APIWallMS) > 1e-9 {
		t.Fatalf("bucketed %g ms != api wall %g ms: every millisecond must land in exactly one bucket", g.BucketedMS, g.APIWallMS)
	}
}
