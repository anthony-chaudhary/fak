package model

import (
	"errors"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func geometryTestConfig() Config {
	return Config{NumLayers: 2, NumKVHeads: 2, HeadDim: 4}
}

func TestMemoryComponentPlanConservesBytes(t *testing.T) {
	components := []MemoryComponent{
		{Kind: MemoryComponentKV, Bytes: 96},
		{Kind: MemoryComponentRecurrent, Bytes: 32},
		{Kind: MemoryComponentExpert, Bytes: 16},
		{Kind: MemoryComponentScratch, Bytes: 8},
	}
	plan, err := PlanMemoryComponents(components, 152)
	if err != nil {
		t.Fatal(err)
	}
	if plan.TotalBytes != 152 || len(plan.Components) != len(components) {
		t.Fatalf("plan = %+v, want four components totaling 152 bytes", plan)
	}
	for i, want := range components {
		if plan.Components[i] != want {
			t.Fatalf("component %d = %+v, want %+v", i, plan.Components[i], want)
		}
	}
	components[0].Bytes = 1
	if plan.Components[0].Bytes != 96 {
		t.Fatal("plan retained the caller's mutable component slice")
	}
	empty, err := PlanMemoryComponents(nil, 0)
	if err != nil || empty.TotalBytes != 0 || len(empty.Components) != 0 {
		t.Fatalf("empty plan = %+v, err=%v", empty, err)
	}

	for _, tc := range []struct {
		name       string
		components []MemoryComponent
		budget     int64
	}{
		{"duplicate zero-byte kind", []MemoryComponent{{Kind: MemoryComponentKV}, {Kind: MemoryComponentKV}}, 1},
		{"over budget", []MemoryComponent{{Kind: MemoryComponentKV, Bytes: 2}}, 1},
		{"overflow", []MemoryComponent{{Kind: MemoryComponentKV, Bytes: math.MaxInt64}, {Kind: MemoryComponentScratch, Bytes: 1}}, math.MaxInt64},
		{"invalid budget", nil, -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := PlanMemoryComponents(tc.components, tc.budget)
			var rebuildErr *CacheRebuildError
			if !errors.As(err, &rebuildErr) || rebuildErr.Reason != CacheRebuildInvalidBudget {
				t.Fatalf("error = %v, want %s", err, CacheRebuildInvalidBudget)
			}
		})
	}

	cfg := geometryTestConfig()
	legacy, err := planCacheGeometry(cfg, CacheGeometryRequest{
		ExpertRingBytes:   17,
		KVCapacityTokens:  3,
		DeviceBudgetBytes: 4 << 30,
	})
	if err != nil {
		t.Fatal(err)
	}
	compat, err := PlanMemoryComponents([]MemoryComponent{
		{Kind: MemoryComponentKV, Bytes: legacy.KVBytes},
		{Kind: MemoryComponentRecurrent, Bytes: legacy.RecurrentBytes},
		{Kind: MemoryComponentExpert, Bytes: legacy.ExpertRingBytes},
	}, 4<<30)
	if err != nil {
		t.Fatal(err)
	}
	if compat.TotalBytes != legacy.TotalBytes || legacy.TotalBytes != 17+576 {
		t.Fatalf("legacy total=%d component total=%d, want %d", legacy.TotalBytes, compat.TotalBytes, 17+576)
	}
}

func TestPlanCacheGeometryRejectsOvercommit(t *testing.T) {
	_, err := planCacheGeometry(geometryTestConfig(), CacheGeometryRequest{ExpertRingBytes: 100, KVCapacityTokens: 4, DeviceBudgetBytes: 200})
	var rebuildErr *CacheRebuildError
	if !errors.As(err, &rebuildErr) || rebuildErr.Reason != CacheRebuildInvalidBudget {
		t.Fatalf("reason = %v, want %s", err, CacheRebuildInvalidBudget)
	}
}

func TestRebuildCacheGeometrySuccessInvalidatesContext(t *testing.T) {
	s := &Session{M: &Model{Cfg: geometryTestConfig()}, Cache: NewKVCache(geometryTestConfig())}
	s.Cache.pos = []int{0, 1}
	snapshot, err := s.PrefixSnapshot()
	if err != nil {
		t.Fatal(err)
	}
	oldModel := s.M
	report, err := s.RebuildCacheGeometry(CacheGeometryRequest{ExpertRingBytes: 64, KVCapacityTokens: 8, DeviceBudgetBytes: 4 << 30})
	if err != nil {
		t.Fatal(err)
	}
	if s.M != oldModel {
		t.Fatal("rebuild reloaded model")
	}
	if err := snapshot.Restore(s); err == nil {
		t.Fatal("stale snapshot restored after rebuild")
	}
	if s.Cache.Len() != 0 || report.InvalidatedEntries != 2 {
		t.Fatalf("context len=%d invalidated=%d", s.Cache.Len(), report.InvalidatedEntries)
	}
	if got := cap(s.Cache.K[0]) / s.Cache.kvStride(); got != 8 {
		t.Fatalf("KV capacity=%d, want 8", got)
	}
	if s.expertRing.budget() != 64 || report.Status != "OK" {
		t.Fatalf("ring=%d status=%q", s.expertRing.budget(), report.Status)
	}
}

func TestRebuildCacheGeometryRejectsBusy(t *testing.T) {
	s := &Session{M: &Model{Cfg: geometryTestConfig()}, Cache: NewKVCache(geometryTestConfig())}
	s.cacheGeometryMu.RLock()
	defer s.cacheGeometryMu.RUnlock()
	_, err := s.RebuildCacheGeometry(CacheGeometryRequest{KVCapacityTokens: 1, DeviceBudgetBytes: 4 << 30})
	var rebuildErr *CacheRebuildError
	if !errors.As(err, &rebuildErr) || rebuildErr.Reason != CacheRebuildBusy {
		t.Fatalf("reason=%v", err)
	}
}

func TestRebuildCacheGeometryRollsBackAllocationFailure(t *testing.T) {
	cfg := geometryTestConfig()
	s := &Session{M: &Model{Cfg: cfg}, Cache: NewKVCache(cfg), ExpertRingBytes: 32, expertRing: newPagedRing(nil, 32)}
	s.Cache.Reserve(3)
	oldAllocator := cacheGeometryAllocator
	calls := 0
	cacheGeometryAllocator = func(s *Session, g CacheGeometry) (allocatedCacheGeometry, error) {
		calls++
		if calls == 1 {
			return allocatedCacheGeometry{}, errors.New("injected allocation failure")
		}
		return allocateCacheGeometry(s, g)
	}
	defer func() { cacheGeometryAllocator = oldAllocator }()
	report, err := s.RebuildCacheGeometry(CacheGeometryRequest{ExpertRingBytes: 64, KVCapacityTokens: 8, DeviceBudgetBytes: 4 << 30})
	var rebuildErr *CacheRebuildError
	if !errors.As(err, &rebuildErr) || rebuildErr.Reason != CacheRebuildFailed {
		t.Fatalf("reason=%v", err)
	}
	if s.expertRing.budget() != 32 || cap(s.Cache.K[0])/s.Cache.kvStride() != 3 {
		t.Fatalf("rollback geometry ring=%d kv=%d", s.expertRing.budget(), cap(s.Cache.K[0])/s.Cache.kvStride())
	}
	if report.Status != CacheRebuildFailed || s.cacheGeometryFailed {
		t.Fatalf("status=%q latched=%v", report.Status, s.cacheGeometryFailed)
	}
}

func TestRebuildCacheGeometryLatchesRollbackFailure(t *testing.T) {
	cfg := geometryTestConfig()
	s := &Session{M: &Model{Cfg: cfg}, Cache: NewKVCache(cfg)}
	oldAllocator := cacheGeometryAllocator
	cacheGeometryAllocator = func(*Session, CacheGeometry) (allocatedCacheGeometry, error) {
		return allocatedCacheGeometry{}, errors.New("injected failure")
	}
	defer func() { cacheGeometryAllocator = oldAllocator }()
	_, err := s.RebuildCacheGeometry(CacheGeometryRequest{KVCapacityTokens: 8, DeviceBudgetBytes: 4 << 30})
	var rebuildErr *CacheRebuildError
	if !errors.As(err, &rebuildErr) || rebuildErr.Reason != CacheRebuildRollbackFailed || !s.cacheGeometryFailed {
		t.Fatalf("reason=%v latched=%v", err, s.cacheGeometryFailed)
	}
}

func TestRebuildCacheGeometryNativeBackendPreservesOutputAndWeights(t *testing.T) {
	cfg := qwen35HybridTestCfg()
	m := NewSynthetic(cfg)
	prompt := []int{3, 7, 11, 5}

	baseline, err := m.NewBackendSessionChecked(newRecordingQwen35Backend(m))
	if err != nil {
		t.Fatal(err)
	}
	before := baseline.Prefill(prompt)
	baseline.Close()

	s, err := m.NewBackendSessionChecked(newRecordingQwen35Backend(m))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	loaded := s.M
	report, err := s.RebuildCacheGeometry(CacheGeometryRequest{
		KVCapacityTokens:  16,
		DeviceBudgetBytes: 4 << 30,
	})
	if err != nil {
		t.Fatal(err)
	}
	after := s.Prefill(prompt)
	if cosine := cosineF32(t, before, after); cosine < Qwen35GDNParityCosineMin {
		t.Fatalf("native backend output cosine %.9f < %.3f after idle cache rebuild", cosine, Qwen35GDNParityCosineMin)
	}
	if s.M != loaded {
		t.Fatal("cache rebuild reloaded model weights")
	}
	if report.Status != "OK" || report.New.KVCapacityTokens != 16 {
		t.Fatalf("report = %+v", report)
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestPlanCacheGeometryReservesResidentWeightsAndActivationHeadroom24GB(t *testing.T) {
	const device24GB int64 = 24 << 30
	const residentWeights int64 = 18 << 30
	cfg := Config{NumLayers: 32, NumKVHeads: 8, HeadDim: 128}

	afterHeadroom := compute.BudgetAfterHeadroomFloor(device24GB, compute.DefaultDeviceHeadroomFraction, compute.DefaultDeviceHeadroomFloorBytes)
	headroomReserve := device24GB - afterHeadroom
	if headroomReserve < compute.DefaultDeviceHeadroomFloorBytes {
		t.Fatalf("headroom reserve = %d, want >= %d", headroomReserve, compute.DefaultDeviceHeadroomFloorBytes)
	}
	availPool := afterHeadroom - residentWeights
	kvPerToken := int64(cfg.NumLayers) * int64(cfg.NumKVHeads) * int64(cfg.HeadDim) * 3 * 4
	maxTokens := int(availPool / kvPerToken)
	if maxTokens < 1 {
		t.Fatalf("expected positive maxTokens on 24 GB with 18 GiB weights, got %d", maxTokens)
	}

	// Fitting within (deviceBudget - activationHeadroom - residentWeights) succeeds.
	geom, err := planCacheGeometry(cfg, CacheGeometryRequest{
		KVCapacityTokens:    maxTokens,
		DeviceBudgetBytes:   device24GB,
		ResidentWeightBytes: residentWeights,
	})
	if err != nil {
		t.Fatalf("expected %d tokens to fit within pool budget %d: %v", maxTokens, availPool, err)
	}
	if geom.TotalBytes > availPool {
		t.Fatalf("planned pool %d > available %d (starves activation headroom %d)", geom.TotalBytes, availPool, headroomReserve)
	}

	// One extra token encroaches on the 24 GB activation headroom and must be rejected.
	_, err = planCacheGeometry(cfg, CacheGeometryRequest{
		KVCapacityTokens:    maxTokens + 1,
		DeviceBudgetBytes:   device24GB,
		ResidentWeightBytes: residentWeights,
	})
	var rebuildErr *CacheRebuildError
	if !errors.As(err, &rebuildErr) || rebuildErr.Reason != CacheRebuildInvalidBudget {
		t.Fatalf("over-headroom plan err = %v, want %s", err, CacheRebuildInvalidBudget)
	}

	// RebuildCacheGeometry automatically accounts for Model.ResidentDeviceWeightBytes(be).
	m := NewSynthetic(immutableResidencyTestConfig())
	be := newImmutableWeightRecordingBackend()
	s, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	_ = s.weightHAL("model.norm.weight")
	resident := m.ResidentDeviceWeightBytes(be)
	if resident <= 0 {
		t.Fatalf("expected positive resident weight bytes, got %d", resident)
	}
	// Choose a device budget where after headroom + resident, 1 token (192 bytes) barely does not fit.
	tightBudget := compute.DefaultDeviceHeadroomFloorBytes + resident + 100
	if compute.BudgetAfterHeadroomFloor(tightBudget, compute.DefaultDeviceHeadroomFraction, compute.DefaultDeviceHeadroomFloorBytes)-resident >= 192 {
		t.Fatalf("test setup error: tightBudget=%d leaves too much room", tightBudget)
	}
	_, err = s.RebuildCacheGeometry(CacheGeometryRequest{
		KVCapacityTokens:  1,
		DeviceBudgetBytes: tightBudget,
	})
	if !errors.As(err, &rebuildErr) || rebuildErr.Reason != CacheRebuildInvalidBudget {
		t.Fatalf("RebuildCacheGeometry with resident weights err = %v, want %s", err, CacheRebuildInvalidBudget)
	}
}
