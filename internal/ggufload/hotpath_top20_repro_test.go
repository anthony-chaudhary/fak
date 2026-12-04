package ggufload

import (
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type bug6FallbackTestDev struct {
	*inkling2LRUTestBackend
	compute.Inkling2Device
	compute.Inkling2PrefillDevice
	expertMatVecCalls int
	sortedCalls       int
	groupedCalls      int
	verifyCalls       int
}

func (d *bug6FallbackTestDev) Ink2Alloc(n int) (compute.Tensor, error) {
	return compute.Tensor{Dtype: compute.F32, Shape: []int{n}}, nil
}

func (d *bug6FallbackTestDev) Ink2ReadInts(_ compute.Ink2Ref, n int) ([]int32, error) {
	return make([]int32, n), nil
}

func (d *bug6FallbackTestDev) Ink2ExpertMatVec(_ compute.Tensor, _ int, _, _ compute.Ink2Ref, _ int, _ compute.Ink2Ref, _ int, _ compute.Ink2Ref, _ *compute.Ink2Situ) (bool, error) {
	d.expertMatVecCalls++
	return true, nil
}

func (d *bug6FallbackTestDev) Ink2PExpertGrouped(_ compute.Tensor, _, _ int, _, _ compute.Ink2Ref, _, _ int, _ compute.Ink2Ref, _ int, _, _ compute.Ink2Ref, _ bool) (bool, error) {
	d.groupedCalls++
	return false, nil
}

func (d *bug6FallbackTestDev) Ink2PExpertSorted(_ compute.Tensor, _, _ int, _, _ compute.Ink2Ref, _, _ int, _ compute.Ink2Ref, _ int, _, _, _, _, _ compute.Ink2Ref) (bool, error) {
	d.sortedCalls++
	return true, nil
}

func (d *bug6FallbackTestDev) Ink2VExperts(_ compute.Tensor, _ int, _, _ compute.Ink2Ref, _, _ int, _ compute.Ink2Ref, _ int, _ compute.Ink2Ref) (bool, error) {
	d.verifyCalls++
	return true, nil
}

func (d *bug6FallbackTestDev) Ink2ExpertMatVecPtrs(_ compute.Tensor, _ unsafe.Pointer, _ int, _, _ compute.Ink2Ref, _ int, _ compute.Ink2Ref, _ int, _ compute.Ink2Ref, _ *compute.Ink2Situ) (bool, error) {
	return false, nil
}

func TestBug6DemandPagedExpertLRUFallbackGuards(t *testing.T) {
	origProbe := inkling2HostMemoryProbe
	t.Cleanup(func() { inkling2HostMemoryProbe = origProbe })
	inkling2HostMemoryProbe = func() (int64, int64, bool) {
		return 64 << 30, 48 << 30, true
	}

	t.Setenv(inkling2ExpertLRUEnv, "1")
	t.Setenv(inkling2ExpertLRUFullEnv, "1")
	t.Setenv(inkling2ExpertLRUAdmitEnv, "1")
	t.Setenv(inkling2ExpertLRUDemandHostEnv, "")

	be := &inkling2LRUTestBackend{Backend: compute.Default(), totalVRAM: 1 << 20, freeVRAM: 1 << 20}
	ds := &inkling2DeviceSet{be: be, placement: Inkling2DevicePlacement{ColdLayers: 3}}
	m := newInkling2LRUTestModel(4, 8)
	m.HP.ExpertsUsed = 2

	used, err := ds.bindExpertLRUPool(m, 517<<10)
	if err != nil {
		t.Fatalf("bindExpertLRUPool failed: %v", err)
	}
	if !used {
		t.Fatal("expected bindExpertLRUPool to activate")
	}

	dev := &bug6FallbackTestDev{inkling2LRUTestBackend: be}
	sRes := &inkling2Resident{be: dev, dev: dev, ptrDev: dev, hp: m.HP}
	exps := sRes.experts(m.Weights.Layers[1].GateUp, nil)
	if sRes.err != nil {
		t.Fatalf("sRes.experts failed: %v", sRes.err)
	}

	t.Run("resident_expertMatVec_rejects_demand_paged_fallback", func(t *testing.T) {
		sRes.err = nil
		dev.expertMatVecCalls = 0
		sRes.expertMatVec(&exps, compute.Ink2Ref{}, compute.Ink2Ref{}, 0, compute.Ink2Ref{}, 1, nil)
		if dev.expertMatVecCalls != 0 {
			t.Fatalf("Ink2ExpertMatVec called %d times on demand-paged experts, want 0", dev.expertMatVecCalls)
		}
		if sRes.err == nil {
			t.Fatal("expected error when demand-paged expertMatVec falls back")
		}
	})

	t.Run("batch_expertMatVecC1_rejects_demand_paged_fallback", func(t *testing.T) {
		sRes.err = nil
		dev.expertMatVecCalls = 0
		b := &inkling2Batch{s: sRes}
		b.expertMatVecC1(&exps, compute.Ink2Ref{}, compute.Ink2Ref{}, 0, compute.Ink2Ref{}, 1)
		if dev.expertMatVecCalls != 0 {
			t.Fatalf("Ink2ExpertMatVec called %d times from expertMatVecC1 on demand-paged experts, want 0", dev.expertMatVecCalls)
		}
		if sRes.err == nil {
			t.Fatal("expected error when demand-paged expertMatVecC1 falls back")
		}
	})

	t.Run("prefill_experts_nongrouped_rejects_demand_paged_fallback", func(t *testing.T) {
		sRes.err = nil
		dev.sortedCalls = 0
		p := &ink2Prefill{s: sRes, pd: dev, T: 2, grouped: false, scrFloats: 1 << 20}
		p.experts(&exps, compute.Ink2Ref{}, compute.Ink2Ref{}, 1, 1, compute.Ink2Ref{}, 1, &ink2Bucket{})
		if dev.sortedCalls != 0 {
			t.Fatalf("Ink2PExpertSorted called %d times on demand-paged experts, want 0", dev.sortedCalls)
		}
		if sRes.err == nil {
			t.Fatal("expected error when demand-paged prefill experts runs ungrouped")
		}
	})

	t.Run("prefill_verifyExperts_skips_demand_paged", func(t *testing.T) {
		sRes.err = nil
		dev.verifyCalls = 0
		p := &ink2Prefill{s: sRes, pd: dev, T: 2, verify: true, scrFloats: 1 << 20}
		if p.verifyExperts(&exps, compute.Ink2Ref{}, compute.Ink2Ref{}, 1, 1, compute.Ink2Ref{}, 1, 4) {
			t.Fatal("verifyExperts returned true on demand-paged experts")
		}
		if dev.verifyCalls != 0 {
			t.Fatalf("Ink2VExperts called %d times on demand-paged experts, want 0", dev.verifyCalls)
		}
	})
}

func TestBug10ExpertLRUAccessPreservesBatchExperts(t *testing.T) {
	t.Run("hit_after_miss_not_evicted", func(t *testing.T) {
		l := newInk2ExpertLRULazy(8, 2, 1)
		l.access([]int32{0, 1})
		refills := l.access([]int32{2, 0})
		if l.expertIdx[0] < 0 {
			t.Fatalf("expert 0 was evicted by same-batch miss 2: refills=%+v", refills)
		}
		if l.expertIdx[2] < 0 {
			t.Fatalf("expert 2 was not admitted: refills=%+v", refills)
		}
		if len(refills) != 1 || refills[0].expertID != 2 || refills[0].evicted != 1 {
			t.Fatalf("unexpected refills %+v, want single refill of 2 evicting 1", refills)
		}
	})

	t.Run("misses_exceeding_limit_do_not_evict_same_batch", func(t *testing.T) {
		l := newInk2ExpertLRULazy(8, 2, 1)
		refills := l.access([]int32{2, 3, 4})
		if l.expertIdx[2] < 0 || l.expertIdx[3] < 0 {
			t.Fatalf("same-batch experts 2 and 3 must stay resident: idx2=%d idx3=%d refills=%+v", l.expertIdx[2], l.expertIdx[3], refills)
		}
		if len(refills) != 2 {
			t.Fatalf("expected 2 refills (no same-batch eviction for 4), got %+v", refills)
		}
	})
}
