package bench

import (
	"testing"
	"time"
)

func TestKumoHonestyAndSortKeyAndOffsets(t *testing.T) {
	rep := EvaluateKumoHonesty([]KumoWorkerSample{
		{WorkerID: "w1", CompletedSeeds: 500, Duration: 2 * time.Second, StatusOK: true},
		{WorkerID: "w2", CompletedSeeds: 500, Duration: 5 * time.Second, StatusOK: true},
	})
	if !rep.Valid || rep.TotalSeeds != 1000 || rep.SlowestWorkerTime != 5*time.Second || rep.RateSeedsPerSec != 200 {
		t.Fatalf("unexpected honesty report: %+v", rep)
	}
	reused := EvaluateKumoHonesty([]KumoWorkerSample{
		{WorkerID: "w1", CompletedSeeds: 500, Duration: 2 * time.Second, StatusOK: true, ReusedSnapshot: true},
	})
	if reused.Valid {
		t.Fatal("reused snapshot must not be marked valid")
	}

	keys := []uint64{
		PackSortKey(100, 1),
		PackSortKey(200, 2),
		PackSortKey(300, 3),
		PackSortKey(400, 4),
	}
	got := FindMostRecentAtOrBefore(keys, 300, 2)
	if len(got) != 2 {
		t.Fatalf("got %d keys, want 2", len(got))
	}
	ts0, _ := UnpackSortKey(got[0])
	ts1, _ := UnpackSortKey(got[1])
	if ts0 != 300 || ts1 != 200 {
		t.Fatalf("timestamps = [%d, %d], want [300, 200]", ts0, ts1)
	}

	offsets := make([]uint64, 130)
	for i := range offsets {
		if i < 64 {
			offsets[i] = uint64(i * 10)
		} else {
			offsets[i] = 100000 + uint64((i-64)*2000)
		}
	}
	enc, err := EncodeKumoOffsets(offsets)
	if err != nil {
		t.Fatalf("EncodeKumoOffsets: %v", err)
	}
	if enc.DeltaWidth[0] != 2 || enc.DeltaWidth[1] != 4 {
		t.Fatalf("adaptive widths = %v, want [2 4 ...]", enc.DeltaWidth)
	}
	for _, idx := range []int{0, 63, 64, 129} {
		v, err := enc.Lookup(idx)
		if err != nil || v != offsets[idx] {
			t.Fatalf("Lookup(%d) = %d, %v; want %d", idx, v, err, offsets[idx])
		}
	}
}

func TestKumoDurabilityDualGateAndIOBudget(t *testing.T) {
	if st, err := InspectKumoShardMarker(nil, "s0"); err != nil || st != ShardRebuild {
		t.Fatalf("missing marker = %s, %v", st, err)
	}
	if st, err := InspectKumoShardMarker([]byte(`{bad`), "s0"); err == nil || st != ShardCorruptErr {
		t.Fatalf("corrupt marker = %s, %v", st, err)
	}
	if st, err := InspectKumoShardMarker([]byte(`{"shard_id":"s0","rows":10}`), "s0"); err != nil || st != ShardCommitted {
		t.Fatalf("valid marker = %s, %v", st, err)
	}

	if err := VerifyDualGateDerivedPredicate(true, false, "lp_rhs_is_temporal"); err == nil {
		t.Fatal("mismatched dual-gate predicate must fail loud")
	}
	if err := VerifyDualGateDerivedPredicate(true, true, "lp_rhs_is_temporal"); err != nil {
		t.Fatalf("matching dual-gate predicate failed: %v", err)
	}

	b := NewKumoIOBudget(16, 1024)
	if b.MaxWorkers != 32 {
		t.Fatalf("MaxWorkers = %d, want 32 cap", b.MaxWorkers)
	}
	if err := b.Reserve("job1", 600); err != nil {
		t.Fatalf("Reserve job1: %v", err)
	}
	if err := b.Reserve("job2", 600); err == nil {
		t.Fatal("over-cap reservation accepted")
	}
	b.Release("job1")
	if err := b.Reserve("job2", 600); err != nil {
		t.Fatalf("Reserve after Release: %v", err)
	}
}
