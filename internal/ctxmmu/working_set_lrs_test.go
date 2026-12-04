package ctxmmu

import (
	"math"
	"testing"
)

func TestWorkingSetLRS_PartitionInvariants(t *testing.T) {
	t.Run("ValidFixedWLayout", func(t *testing.T) {
		layout, err := NewWorkingSetPartition(16, 2, 4)
		if err != nil {
			t.Fatalf("NewWorkingSetPartition failed: %v", err)
		}
		if layout.W != 16 || layout.SinkBlocks != 2 || layout.LocalBlocks != 4 {
			t.Fatalf("unexpected layout fields: %+v", layout)
		}
		if layout.LocalSlotStart != 12 || layout.TailSlot != 15 {
			t.Fatalf("unexpected localSlotStart=%d tailSlot=%d", layout.LocalSlotStart, layout.TailSlot)
		}
		if layout.SparseCount() != 10 {
			t.Fatalf("SparseCount = %d, want 10", layout.SparseCount())
		}
		if layout.LocalRingLen() != 3 {
			t.Fatalf("LocalRingLen = %d, want 3", layout.LocalRingLen())
		}
		for s := 0; s < layout.W; s++ {
			count := 0
			if layout.IsSinkSlot(s) {
				count++
			}
			if layout.IsSparseSlot(s) {
				count++
			}
			if layout.IsLocalRingSlot(s) {
				count++
			}
			if layout.IsTailSlot(s) {
				count++
			}
			if count != 1 {
				t.Fatalf("slot %d matched %d partitions, want 1", s, count)
			}
		}
	})

	t.Run("InvalidLayoutsRejected", func(t *testing.T) {
		cases := []struct {
			w, sink, local int
		}{
			{0, 0, 1},
			{8, -1, 2},
			{8, 2, 0},
			{8, 5, 4},
		}
		for _, tc := range cases {
			if _, err := NewWorkingSetPartition(tc.w, tc.sink, tc.local); err == nil {
				t.Errorf("expected error for layout (%d, %d, %d)", tc.w, tc.sink, tc.local)
			}
		}
	})
}

func TestPropagateSuccessorScores_OneHopBoost(t *testing.T) {
	t.Run("StrictlyOneHopAndBelowSource", func(t *testing.T) {
		in := []float64{10.0, 1.0, 2.0, 3.0}
		got := PropagateSuccessorScores(in)
		if in[1] != 1.0 {
			t.Fatalf("input slice mutated: in[1]=%v", in[1])
		}
		want1 := math.Nextafter(10.0, math.Inf(-1))
		if got[1] != want1 {
			t.Fatalf("got[1]=%v, want %v", got[1], want1)
		}
		if !(got[1] < got[0] && got[1] > 9.0) {
			t.Fatalf("expected got[1] strictly below got[0] and boosted: %v vs %v", got[1], got[0])
		}
		if got[2] != 2.0 || got[3] != 3.0 {
			t.Fatalf("transitive smearing occurred: got[2]=%v got[3]=%v", got[2], got[3])
		}
	})

	t.Run("NeverPromotesNonFinite", func(t *testing.T) {
		in := []float64{math.Inf(-1), 5.0, math.Inf(-1), math.NaN(), 4.0}
		got := PropagateSuccessorScores(in)
		if got[1] != 5.0 {
			t.Fatalf("got[1]=%v, want 5.0", got[1])
		}
		if !math.IsInf(got[2], -1) {
			t.Fatalf("got[2]=%v, want -inf", got[2])
		}
		if !math.IsNaN(got[3]) {
			t.Fatalf("got[3]=%v, want NaN", got[3])
		}
		if got[4] != 4.0 {
			t.Fatalf("got[4]=%v, want 4.0", got[4])
		}
	})

	t.Run("InPlaceMatchesCopy", func(t *testing.T) {
		in := []float64{8.0, 0.5, 4.0, 1.0}
		want := PropagateSuccessorScores(in)
		PropagateSuccessorScoresInPlace(in)
		for i := range want {
			if in[i] != want[i] {
				t.Fatalf("index %d: in-place=%v, copy=%v", i, in[i], want[i])
			}
		}
	})
}

func TestWorkingSetLRS_DeltaSelectAndEvict(t *testing.T) {
	assertBijection := func(t *testing.T, ws *WorkingSetLRS) {
		t.Helper()
		g2c := ws.GPUToCPU()
		c2g := ws.CPUToGPU()
		for slot, cpu := range g2c {
			if cpu >= 0 {
				if c2g[cpu] != slot {
					t.Fatalf("bijection broken: g2c[%d]=%d but c2g[%d]=%d", slot, cpu, cpu, c2g[cpu])
				}
			}
		}
		for cpu, slot := range c2g {
			if slot >= 0 {
				if g2c[slot] != cpu {
					t.Fatalf("bijection broken: c2g[%d]=%d but g2c[%d]=%d", cpu, slot, slot, g2c[slot])
				}
			}
		}
	}

	t.Run("EmptySlotsFilledFirstThenCappedC", func(t *testing.T) {
		layout, err := NewWorkingSetPartition(6, 1, 2)
		if err != nil {
			t.Fatalf("layout failed: %v", err)
		}
		ws, err := NewWorkingSetLRS(layout, 12)
		if err != nil {
			t.Fatalf("NewWorkingSetLRS failed: %v", err)
		}
		scores := []float64{100, 5, 9, 7, 1, 2, 3, 4, 99, 99}
		plan, err := ws.DeltaSelectAndEvict(scores, 1, 8, 10, 2)
		if err != nil {
			t.Fatalf("DeltaSelectAndEvict failed: %v", err)
		}
		if plan.Admitted != 2 || len(plan.SrcCPUBlocks) != 2 || len(plan.DstGPUSlots) != 2 {
			t.Fatalf("unexpected plan: %+v", plan)
		}
		if plan.SrcCPUBlocks[0] != 2 || plan.SrcCPUBlocks[1] != 3 {
			t.Fatalf("SrcCPUBlocks = %v, want [2 3]", plan.SrcCPUBlocks)
		}
		if plan.DstGPUSlots[0] != 1 || plan.DstGPUSlots[1] != 2 {
			t.Fatalf("DstGPUSlots = %v, want [1 2]", plan.DstGPUSlots)
		}
		assertBijection(t, ws)
	})

	t.Run("ProtectsTopKHitsAndEvictsOldestUnprotectedLRS", func(t *testing.T) {
		layout, _ := NewWorkingSetPartition(6, 1, 2)
		ws, _ := NewWorkingSetLRS(layout, 12)

		scores1 := []float64{0, 10, 8, 6, 1, 1, 1, 1, 0, 0}
		if _, err := ws.DeltaSelectAndEvict(scores1, 1, 8, 10, 3); err != nil {
			t.Fatalf("step 1 failed: %v", err)
		}
		scores2 := []float64{0, 1, 12, 1, 1, 1, 1, 1, 0, 0}
		if _, err := ws.DeltaSelectAndEvict(scores2, 5, 8, 10, 1); err != nil {
			t.Fatalf("step 2 failed: %v", err)
		}
		scores3 := []float64{0, 1, 15, 1, 14, 13, 1, 1, 0, 0}
		plan3, err := ws.DeltaSelectAndEvict(scores3, 10, 8, 10, 1)
		if err != nil {
			t.Fatalf("step 3 failed: %v", err)
		}
		if plan3.CacheHits != 1 || plan3.TotalMisses != 2 || plan3.Admitted != 1 {
			t.Fatalf("unexpected plan3: %+v", plan3)
		}
		if plan3.SrcCPUBlocks[0] != 4 || plan3.DstGPUSlots[0] != 1 {
			t.Fatalf("expected block 4 into oldest unprotected slot 1, got src=%v dst=%v",
				plan3.SrcCPUBlocks, plan3.DstGPUSlots)
		}
		c2g := ws.CPUToGPU()
		if c2g[1] != -1 || c2g[2] != 2 || c2g[3] != 3 || c2g[4] != 1 {
			t.Fatalf("unexpected c2g after eviction: %v", c2g)
		}
		assertBijection(t, ws)
	})

	t.Run("ZeroTransferCapCRefreshesHitsOnly", func(t *testing.T) {
		layout, _ := NewWorkingSetPartition(6, 1, 2)
		ws, _ := NewWorkingSetLRS(layout, 10)
		scores := []float64{0, 10, 9, 8, 1, 1, 0, 0}
		if _, err := ws.DeltaSelectAndEvict(scores, 1, 6, 8, 3); err != nil {
			t.Fatalf("step 1 failed: %v", err)
		}
		scores2 := []float64{0, 10, 1, 1, 20, 19, 0, 0}
		plan, err := ws.DeltaSelectAndEvict(scores2, 9, 6, 8, 0)
		if err != nil {
			t.Fatalf("step 2 failed: %v", err)
		}
		if plan.Admitted != 0 || plan.CacheHits != 1 || plan.TotalMisses != 2 {
			t.Fatalf("unexpected zero-cap plan: %+v", plan)
		}
		lrs := ws.LastSelectedStep()
		if lrs[1] != 9 {
			t.Fatalf("expected hit slot 1 LRS refreshed to 9, got %d", lrs[1])
		}
		assertBijection(t, ws)
	})

	t.Run("KVPoolEvictWorkingSetLRSWithCofetch", func(t *testing.T) {
		pool, err := NewKVPool(KVPoolConfig{TotalPages: 8})
		if err != nil {
			t.Fatalf("NewKVPool failed: %v", err)
		}
		layout, _ := NewWorkingSetPartition(6, 1, 2)
		ws, _ := NewWorkingSetLRS(layout, 10)
		scores := []float64{0, 1, 10, 0.5, 5, 4, 0, 0}
		plan, err := pool.EvictWorkingSetLRS(ws, scores, 1, 6, 8, 3, true)
		if err != nil {
			t.Fatalf("EvictWorkingSetLRS failed: %v", err)
		}
		if plan.Admitted != 3 {
			t.Fatalf("Admitted = %d, want 3", plan.Admitted)
		}
		if plan.PredictedTopK[0] != 2 || plan.PredictedTopK[1] != 3 {
			t.Fatalf("expected 1-hop successor 3 boosted behind 2, got topk=%v", plan.PredictedTopK)
		}
		assertBijection(t, ws)
	})
}
