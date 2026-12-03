package engine

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/xenginekv"
)

func TestCapacityTierLeasePinSurvivesEvictionStorm(t *testing.T) {
	ctx := context.Background()
	arena := xenginekv.NewArena(4096)

	pinnedRef, err := arena.Put(ctx, make([]byte, 256))
	if err != nil {
		t.Fatalf("Put pinned: %v", err)
	}
	unpinnedRef, err := arena.Put(ctx, make([]byte, 256))
	if err != nil {
		t.Fatalf("Put unpinned: %v", err)
	}
	if err := PinTierSpan(arena, pinnedRef); err != nil {
		t.Fatalf("PinTierSpan: %v", err)
	}
	if CanEvictTierSpan(arena, pinnedRef) {
		t.Fatal("pinned span must not be evictable")
	}
	if !CanEvictTierSpan(arena, unpinnedRef) {
		t.Fatal("unpinned span must be evictable")
	}

	const total = 100 << 20
	kv := &sweepFakeKV{len: 4096, stageOut: abi.KVResidencyOK}
	rec := NewCacheEventRecorder()
	req := expensivePrefixRequest()
	res, err := RunCapacityPressureSweep(ctx, CapacityPressureSweep{
		Backend:        fakeCapBackend{Backend: compute.Default(), total: total, free: compute.FreeUnknown, probe: true},
		Adapter:        &CapacityAdapter{KV: kv, Recorder: rec},
		LeaseArena:     arena,
		ResidentBytes:  90 << 20,
		TargetPressure: 0.50,
		Candidates: []CapacityPressureCandidate{
			{
				Request:      req,
				Region:       pinnedRef,
				ReclaimBytes: 25 << 20,
				Move: PlacementMove{
					SpanDigest:   "span-pinned",
					From:         0,
					N:            2048,
					ModelID:      "sweep-model",
					TokenizerID:  "tok",
					PositionMode: cachemeta.PositionPrefixAligned,
					Owner:        "agent-a",
					Lease:        "lease-a",
				},
			},
			{
				Request:      req,
				Region:       unpinnedRef,
				ReclaimBytes: 25 << 20,
				Move: PlacementMove{
					SpanDigest:   "span-unpinned",
					From:         2048,
					N:            2048,
					ModelID:      "sweep-model",
					TokenizerID:  "tok",
					PositionMode: cachemeta.PositionPrefixAligned,
					Owner:        "agent-b",
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("RunCapacityPressureSweep: %v", err)
	}
	if res.SkippedLeasePinned != 1 {
		t.Fatalf("SkippedLeasePinned = %d, want 1", res.SkippedLeasePinned)
	}
	if res.AppliedMoves != 1 {
		t.Fatalf("AppliedMoves = %d, want 1", res.AppliedMoves)
	}
	if len(kv.evicts) != 1 || kv.evicts[0].from != 2048 {
		t.Fatalf("evicts = %+v, want only unpinned span (from=2048)", kv.evicts)
	}

	if err := UnpinTierSpan(arena, pinnedRef); err != nil {
		t.Fatalf("UnpinTierSpan: %v", err)
	}
	if !CanEvictTierSpan(arena, pinnedRef) {
		t.Fatal("unpinned span must become evictable")
	}
}
