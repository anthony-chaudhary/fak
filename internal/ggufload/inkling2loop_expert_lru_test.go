package ggufload

import (
	"os"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUEvictionAndHits(t *testing.T) {
	lru := newInk2ExpertLRU(8, 3) // slots 0,1,2 initially hold experts 0,1,2
	// Access cached experts 0, 2 -> 2 hits, 0 refills.
	if refills := lru.access([]int32{0, 2}); len(refills) != 0 {
		t.Fatalf("expected 0 refills on cached experts, got %+v", refills)
	}
	// Access uncached expert 5 -> evicts 1 (LRU, since 0 and 2 were touched).
	refills := lru.access([]int32{5})
	if len(refills) != 1 || refills[0].expertID != 5 || refills[0].evicted != 1 || refills[0].slot != 1 {
		t.Fatalf("unexpected refill: %+v", refills)
	}
	// Access 5 again -> hit.
	if r2 := lru.access([]int32{5}); len(r2) != 0 {
		t.Fatalf("expected hit on 5, got %+v", r2)
	}
	h, m, rf := lru.stats()
	if h != 3 || m != 1 || rf != 1 {
		t.Fatalf("expected 3 hits, 1 miss, 1 refill, got hits=%d misses=%d refills=%d", h, m, rf)
	}
}

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUAdmitThreshold(t *testing.T) {
	lru := newInk2ExpertLRUWithAdmit(8, 2, 2) // slots 0,1 hold experts 0,1; admit=2
	// First miss on expert 5 -> should NOT evict yet.
	if refills := lru.access([]int32{5}); len(refills) != 0 {
		t.Fatalf("1st miss with admit=2 must not refill, got %+v", refills)
	}
	// Second miss on expert 5 -> should evict 0 and admit 5 into slot 0.
	refills := lru.access([]int32{5})
	if len(refills) != 1 || refills[0].expertID != 5 || refills[0].evicted != 0 || refills[0].slot != 0 {
		t.Fatalf("2nd miss with admit=2 should refill slot 0, got %+v", refills)
	}
}

func testEnvLookup(kv map[string]string) func(string) (string, bool) {
	return func(k string) (string, bool) {
		v, ok := kv[k]
		return v, ok
	}
}

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUModeParsing(t *testing.T) {
	cases := []struct {
		name    string
		env     map[string]string
		want    inkling2ExpertLRUMode
		enabled bool
	}{
		{name: "unset", env: map[string]string{}, want: inkling2ExpertLRUAuto, enabled: true},
		{name: "empty", env: map[string]string{inkling2ExpertLRUEnv: ""}, want: inkling2ExpertLRUAuto, enabled: true},
		{name: "zero", env: map[string]string{inkling2ExpertLRUEnv: "0"}, want: inkling2ExpertLRUOff, enabled: false},
		{name: "false", env: map[string]string{inkling2ExpertLRUEnv: "false"}, want: inkling2ExpertLRUOff, enabled: false},
		{name: "off", env: map[string]string{inkling2ExpertLRUEnv: "off"}, want: inkling2ExpertLRUOff, enabled: false},
		{name: "one", env: map[string]string{inkling2ExpertLRUEnv: "1"}, want: inkling2ExpertLRUOn, enabled: true},
		{name: "true", env: map[string]string{inkling2ExpertLRUEnv: " TRUE "}, want: inkling2ExpertLRUOn, enabled: true},
		{name: "on", env: map[string]string{inkling2ExpertLRUEnv: "on"}, want: inkling2ExpertLRUOn, enabled: true},
		{name: "auto", env: map[string]string{inkling2ExpertLRUEnv: "auto"}, want: inkling2ExpertLRUAuto, enabled: true},
		{name: "auto_upper", env: map[string]string{inkling2ExpertLRUEnv: " AUTO "}, want: inkling2ExpertLRUAuto, enabled: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			lookup := testEnvLookup(tc.env)
			if got := inkling2ExpertLRUModeFor(lookup); got != tc.want {
				t.Fatalf("mode = %v, want %v", got, tc.want)
			}
			if got := inkling2ExpertLRUEnabled(lookup); got != tc.enabled {
				t.Fatalf("enabled = %v, want %v", got, tc.enabled)
			}
		})
	}
}

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUReserveBytesAuto(t *testing.T) {
	const mib = int64(1) << 20
	const gib = int64(1) << 30
	cases := []struct {
		name     string
		env      map[string]string
		freeVRAM int64
		budget   int64
		want     int64
	}{
		{name: "8GiB_vram", freeVRAM: 8 * gib, want: 2 * gib},
		{name: "12GiB_vram", freeVRAM: 12 * gib, want: 3 * gib},
		{name: "16GiB_vram", freeVRAM: 16 * gib, want: 4 * gib},
		{name: "24GiB_vram", freeVRAM: 24 * gib, want: 6 * gib},
		{name: "48GiB_vram_capped", freeVRAM: 48 * gib, want: 6 * gib},
		{name: "1GiB_vram_floor", freeVRAM: 1 * gib, want: 512 * mib},
		{name: "200MiB_tiny_vram", freeVRAM: 200 * mib, want: 100 * mib},
		{name: "free_unknown_uses_budget", freeVRAM: 0, budget: 16 * gib, want: 4 * gib},
		{name: "both_unknown_default", freeVRAM: 0, budget: 0, want: defaultLRUHeadroomReserve},
		{name: "explicit_override_zero", env: map[string]string{inkling2ExpertLRUHeadroom: "0"}, freeVRAM: 16 * gib, want: 0},
		{name: "explicit_override_1GiB", env: map[string]string{inkling2ExpertLRUHeadroom: "1073741824"}, freeVRAM: 24 * gib, want: 1 * gib},
		{name: "invalid_override_falls_back", env: map[string]string{inkling2ExpertLRUHeadroom: "-5"}, freeVRAM: 16 * gib, want: 4 * gib},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := inkling2LRUReserveBytesAuto(testEnvLookup(tc.env), tc.freeVRAM, tc.budget)
			if got != tc.want {
				t.Fatalf("reserveBytes = %d, want %d", got, tc.want)
			}
		})
	}
}

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUFullLayersAuto(t *testing.T) {
	const mib = int64(1) << 20
	const gib = int64(1) << 30
	// Model: 32 layers, 64 experts, 4 used, 10 MiB/expert-pair -> 640 MiB/full-layer, 20.48 GiB total.
	const (
		layers      = 32
		numExperts  = 64
		expertsUsed = 4
		pairBytes   = 10 * mib
	)

	t.Run("ample_vram_and_ram", func(t *testing.T) {
		layout := inkling2PlanLRULayout(nil, layers, numExperts, expertsUsed, pairBytes, 16*gib, 64*gib)
		if layout.fullLayers <= 0 || layout.fullLayers >= layers {
			t.Fatalf("expected partial fullLayers in (0,%d), got %d", layers, layout.fullLayers)
		}
		if layout.slotsPerLayer < 16 {
			t.Fatalf("expected >= 16 slots/layer (target working set), got %d", layout.slotsPerLayer)
		}
		if layout.fullTotalBytes+int64(layout.lruLayers*layout.slotsPerLayer)*pairBytes > 16*gib {
			t.Fatalf("layout exceeds availVRAM: %+v", layout)
		}
	})

	t.Run("tight_vram_scales_full_layers_down", func(t *testing.T) {
		// 4 GiB availVRAM cannot hold default 16 full layers (10.24 GiB); must scale fullLayers
		// down (here 5 full layers + 3 slots/layer across 27 LRU layers) instead of failing.
		layout := inkling2PlanLRULayout(nil, layers, numExperts, expertsUsed, pairBytes, 4*gib, 64*gib)
		if layout.fullLayers >= defaultLRUFullLayers {
			t.Fatalf("expected fullLayers < %d under tight VRAM, got %d", defaultLRUFullLayers, layout.fullLayers)
		}
		if layout.slotsPerLayer < 1 {
			t.Fatalf("expected slotsPerLayer >= 1, got %d", layout.slotsPerLayer)
		}
		if layout.fullTotalBytes+int64(layout.lruLayers*layout.slotsPerLayer)*pairBytes > 4*gib {
			t.Fatalf("layout exceeds 4 GiB availVRAM: %+v", layout)
		}
	})

	t.Run("tight_host_ram_forces_more_full_layers", func(t *testing.T) {
		// 8 GiB hostUsableRAM fits at most 12 LRU layers (12 * 640 MiB = 7.5 GiB), forcing fullLayers >= 20.
		layout := inkling2PlanLRULayout(nil, layers, numExperts, expertsUsed, pairBytes, 16*gib, 8*gib)
		if layout.fullLayers < 20 {
			t.Fatalf("expected fullLayers >= 20 for 8 GiB HostRAM, got %d", layout.fullLayers)
		}
		if int64(layout.lruLayers)*layout.fullLayerBytes > 8*gib {
			t.Fatalf("mapped-host bytes %d exceed 8 GiB HostRAM", int64(layout.lruLayers)*layout.fullLayerBytes)
		}
	})

	t.Run("unknown_host_ram_unconstrained", func(t *testing.T) {
		layout := inkling2PlanLRULayout(nil, layers, numExperts, expertsUsed, pairBytes, 4*gib, -1)
		if layout.fullLayers >= defaultLRUFullLayers || layout.slotsPerLayer < 1 {
			t.Fatalf("unexpected layout with unknown HostRAM: %+v", layout)
		}
	})

	t.Run("explicit_full_layers_override", func(t *testing.T) {
		got := inkling2LRUFullLayersAuto(testEnvLookup(map[string]string{inkling2ExpertLRUFullEnv: "5"}), layers, numExperts, expertsUsed, pairBytes, 16*gib, 64*gib)
		if got != 5 {
			t.Fatalf("explicit fullLayers = %d, want 5", got)
		}
		clamped := inkling2LRUFullLayersAuto(testEnvLookup(map[string]string{inkling2ExpertLRUFullEnv: "999"}), layers, numExperts, expertsUsed, pairBytes, 16*gib, 64*gib)
		if clamped != layers {
			t.Fatalf("clamped fullLayers = %d, want %d", clamped, layers)
		}
		invalid := inkling2LRUFullLayersAuto(testEnvLookup(map[string]string{inkling2ExpertLRUFullEnv: "-1"}), layers, numExperts, expertsUsed, pairBytes, 4*gib, 64*gib)
		if invalid >= defaultLRUFullLayers {
			t.Fatalf("invalid override should fall back to auto (<%d), got %d", defaultLRUFullLayers, invalid)
		}
	})
}

// inkling2LRUTestBackend mocks a discrete GPU backend supporting MappedHostWeightUploader,
// Inkling2ExpertPtrDevice, and DeviceMemoryInfo for testing bindExpertLRUPool.
type inkling2LRUTestBackend struct {
	compute.Backend
	freeVRAM      int64
	totalVRAM     int64
	dummyBase     byte
	ptrTables     [][]unsafe.Pointer
	mappedUploads int
	copyCalls     int
	freeCalls     int
	ptrTableFrees int
}

func (b *inkling2LRUTestBackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.CapacityProbe = true
	return c
}

func (b *inkling2LRUTestBackend) DeviceMemory() (total, free int64, ok bool) {
	return b.totalVRAM, b.freeVRAM, true
}

func (b *inkling2LRUTestBackend) Upload(t compute.Tensor, _ compute.Dtype) compute.Tensor {
	return t
}

func (b *inkling2LRUTestBackend) Free(t compute.Tensor) {
	b.freeCalls++
}

func (b *inkling2LRUTestBackend) UploadMappedHostWeight(t compute.Tensor, _ compute.Dtype, _ int64) (compute.Tensor, bool, error) {
	b.mappedUploads++
	return t, true, nil
}

func (b *inkling2LRUTestBackend) Ink2PtrTableAlloc(nExperts int) (unsafe.Pointer, error) {
	tbl := make([]unsafe.Pointer, nExperts)
	b.ptrTables = append(b.ptrTables, tbl)
	return unsafe.Pointer(&tbl[0]), nil
}

func (b *inkling2LRUTestBackend) Ink2PtrTableFree(unsafe.Pointer) {
	b.ptrTableFrees++
}

func (b *inkling2LRUTestBackend) Ink2PtrTableWrite(_ unsafe.Pointer, _ []unsafe.Pointer) error {
	return nil
}

func (b *inkling2LRUTestBackend) Ink2CopyExpertAsync(_, _ unsafe.Pointer, _ int) error {
	b.copyCalls++
	return nil
}

func (b *inkling2LRUTestBackend) Ink2StreamSync() error { return nil }

func (b *inkling2LRUTestBackend) Ink2TensorBasePtr(_ compute.Tensor) unsafe.Pointer {
	return unsafe.Pointer(&b.dummyBase)
}

func (b *inkling2LRUTestBackend) Ink2ExpertMatVecPtrs(_ compute.Tensor, _ unsafe.Pointer, _ int, _, _ compute.Ink2Ref, _ int, _ compute.Ink2Ref, _ int, _ compute.Ink2Ref, _ *compute.Ink2Situ) (bool, error) {
	return false, nil
}

func newInkling2LRUTestModel(layers, experts int) *Inkling2LoopModel {
	// Q3_K block = 110 bytes for 256 elements -> rows=1, cols=256 => 110 bytes/expert.
	const cols = 256
	const expertBytes = 110
	lw := make([]model.Inkling2LoopLayerWeights, layers)
	for i := range lw {
		lw[i] = model.Inkling2LoopLayerWeights{
			GateUp: &inkling2QuantExperts{
				typ:     TensorQ3_K,
				experts: experts,
				rows:    1,
				cols:    cols,
				raw:     make([]byte, experts*expertBytes),
			},
			Down: &inkling2QuantExperts{
				typ:     TensorQ3_K,
				experts: experts,
				rows:    1,
				cols:    cols,
				raw:     make([]byte, experts*expertBytes),
			},
		}
	}
	return &Inkling2LoopModel{
		HP: model.Inkling2LoopHParams{
			Layers:      layers,
			Experts:     experts,
			ExpertsUsed: 2,
		},
		Weights: &model.Inkling2LoopWeights{Layers: lw},
	}
}

// fak-test:runtime fast est=5ms
func TestInkling2ExpertLRUBindAutoMode(t *testing.T) {
	origProbe := inkling2HostMemoryProbe
	t.Cleanup(func() { inkling2HostMemoryProbe = origProbe })

	t.Run("auto_skips_when_no_cold_layers", func(t *testing.T) {
		t.Setenv(inkling2ExpertLRUEnv, "auto")
		be := &inkling2LRUTestBackend{Backend: compute.Default(), totalVRAM: 16 << 30, freeVRAM: 16 << 30}
		s := &inkling2DeviceSet{be: be, placement: Inkling2DevicePlacement{ColdLayers: 0}}
		used, err := s.bindExpertLRUPool(newInkling2LRUTestModel(4, 8), 16<<30)
		if err != nil || used {
			t.Fatalf("expected (false, nil) when ColdLayers==0, got (%v, %v)", used, err)
		}
	})

	t.Run("auto_skips_unsupported_backend_without_error", func(t *testing.T) {
		t.Setenv(inkling2ExpertLRUEnv, "auto")
		s := &inkling2DeviceSet{be: compute.Default(), placement: Inkling2DevicePlacement{ColdLayers: 2}}
		used, err := s.bindExpertLRUPool(newInkling2LRUTestModel(4, 8), 16<<30)
		if err != nil || used {
			t.Fatalf("expected (false, nil) on unsupported backend in auto mode, got (%v, %v)", used, err)
		}
	})

	t.Run("explicit_on_errors_on_unsupported_backend", func(t *testing.T) {
		t.Setenv(inkling2ExpertLRUEnv, "on")
		s := &inkling2DeviceSet{be: compute.Default(), placement: Inkling2DevicePlacement{ColdLayers: 2}}
		used, err := s.bindExpertLRUPool(newInkling2LRUTestModel(4, 8), 16<<30)
		if err == nil || used {
			t.Fatalf("expected error on unsupported backend when LRU=on, got (%v, %v)", used, err)
		}
	})

	t.Run("auto_activates_with_cold_layers_and_fits_envelope", func(t *testing.T) {
		t.Setenv(inkling2ExpertLRUEnv, "auto")
		inkling2HostMemoryProbe = func() (int64, int64, bool) {
			return 64 << 30, 48 << 30, true
		}
		// Give a tight VRAM budget (only enough for reserve + partial expert slots) so some
		// layers become LRU layers and mapped-host pools are created.
		be := &inkling2LRUTestBackend{Backend: compute.Default(), totalVRAM: 1 << 20, freeVRAM: 1 << 20}
		// freeVRAM=1 MiB -> reserve=512 KiB; budget=515 KiB -> availVRAM=3 KiB (3072 B).
		// 4 layers * 8 experts * 220 B = 7040 B > 3072 B, so LRU layers are required.
		s := &inkling2DeviceSet{be: be, placement: Inkling2DevicePlacement{ColdLayers: 2}}
		m := newInkling2LRUTestModel(4, 8)
		used, err := s.bindExpertLRUPool(m, 515<<10)
		if err != nil {
			t.Fatalf("bindExpertLRUPool(auto) failed: %v", err)
		}
		if !used {
			t.Fatal("expected bindExpertLRUPool(auto) to activate")
		}
		if len(s.lruPools) == 0 || s.placement.MappedHostBytes <= 0 {
			t.Fatalf("expected non-empty lruPools and MappedHostBytes, got pools=%d mappedBytes=%d", len(s.lruPools), s.placement.MappedHostBytes)
		}
		s.Close()
	})

	t.Run("auto_declines_when_host_ram_insufficient", func(t *testing.T) {
		t.Setenv(inkling2ExpertLRUEnv, "auto")
		// Host has only 4 GiB total / 2 GiB avail -> usableHostRAM = 0 after 4 GiB headroom.
		inkling2HostMemoryProbe = func() (int64, int64, bool) {
			return 4 << 30, 2 << 30, true
		}
		be := &inkling2LRUTestBackend{Backend: compute.Default(), totalVRAM: 1 << 20, freeVRAM: 1 << 20}
		s := &inkling2DeviceSet{be: be, placement: Inkling2DevicePlacement{ColdLayers: 2}}
		m := newInkling2LRUTestModel(4, 8)
		used, err := s.bindExpertLRUPool(m, 515<<10)
		if err != nil || used {
			t.Fatalf("expected (false, nil) when HostRAM insufficient, got (%v, %v)", used, err)
		}
	})

	t.Run("unset_with_offload_enables_lru", func(t *testing.T) {
		t.Setenv(inkling2ExpertLRUEnv, "")
		_ = os.Unsetenv(inkling2ExpertLRUEnv)
		inkling2HostMemoryProbe = func() (int64, int64, bool) {
			return 64 << 30, 48 << 30, true
		}
		be := &inkling2LRUTestBackend{Backend: compute.Default(), totalVRAM: 1 << 20, freeVRAM: 1 << 20}
		s := &inkling2DeviceSet{be: be, placement: Inkling2DevicePlacement{ColdLayers: 2}}
		m := newInkling2LRUTestModel(4, 8)
		used, err := s.bindExpertLRUPool(m, 515<<10)
		if err != nil {
			t.Fatalf("bindExpertLRUPool(unset) failed: %v", err)
		}
		if !used {
			t.Fatal("expected bindExpertLRUPool(unset) to activate with mapped-host offload")
		}
		if len(s.lruPools) == 0 || s.placement.MappedHostBytes <= 0 {
			t.Fatalf("expected non-empty lruPools and MappedHostBytes, got pools=%d mappedBytes=%d", len(s.lruPools), s.placement.MappedHostBytes)
		}
		s.Close()
	})

	t.Run("unset_all_resident_noop", func(t *testing.T) {
		t.Setenv(inkling2ExpertLRUEnv, "")
		_ = os.Unsetenv(inkling2ExpertLRUEnv)
		be := &inkling2LRUTestBackend{Backend: compute.Default(), totalVRAM: 16 << 30, freeVRAM: 16 << 30}
		s := &inkling2DeviceSet{be: be, placement: Inkling2DevicePlacement{ColdLayers: 0}}
		used, err := s.bindExpertLRUPool(newInkling2LRUTestModel(4, 8), 16<<30)
		if err != nil || used {
			t.Fatalf("expected (false, nil) when all layers fit in VRAM, got (%v, %v)", used, err)
		}
	})

	t.Run("explicit_zero_disables_with_offload", func(t *testing.T) {
		t.Setenv(inkling2ExpertLRUEnv, "0")
		inkling2HostMemoryProbe = func() (int64, int64, bool) {
			return 64 << 30, 48 << 30, true
		}
		be := &inkling2LRUTestBackend{Backend: compute.Default(), totalVRAM: 1 << 20, freeVRAM: 1 << 20}
		s := &inkling2DeviceSet{be: be, placement: Inkling2DevicePlacement{ColdLayers: 2}}
		used, err := s.bindExpertLRUPool(newInkling2LRUTestModel(4, 8), 515<<10)
		if err != nil || used {
			t.Fatalf("expected (false, nil) when %s=0, got (%v, %v)", inkling2ExpertLRUEnv, used, err)
		}
	})
}

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUDemandHostGating(t *testing.T) {
	cases := []struct {
		name        string
		env         map[string]string
		admit       int
		slots       int
		expertsUsed int
		want        bool
	}{
		{name: "default_on_admit1_enough_slots", env: map[string]string{}, admit: 1, slots: 4, expertsUsed: 2, want: true},
		{name: "opt_out_zero", env: map[string]string{inkling2ExpertLRUDemandHostEnv: "0"}, admit: 1, slots: 4, expertsUsed: 2, want: false},
		{name: "opt_out_false", env: map[string]string{inkling2ExpertLRUDemandHostEnv: "false"}, admit: 1, slots: 4, expertsUsed: 2, want: false},
		{name: "opt_out_off", env: map[string]string{inkling2ExpertLRUDemandHostEnv: "OFF"}, admit: 1, slots: 4, expertsUsed: 2, want: false},
		{name: "admit_gt_1_disables", env: map[string]string{}, admit: 2, slots: 4, expertsUsed: 2, want: false},
		{name: "slots_lt_experts_used_disables", env: map[string]string{}, admit: 1, slots: 1, expertsUsed: 2, want: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := inkling2LRUDemandHostActive(testEnvLookup(tc.env), tc.admit, tc.slots, tc.expertsUsed)
			if got != tc.want {
				t.Fatalf("inkling2LRUDemandHostActive = %v, want %v", got, tc.want)
			}
		})
	}
}

// fak-test:runtime fast est=5ms
func TestInkling2ExpertLRUDemandHostBindAndLazyApplyWave(t *testing.T) {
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
	s := &inkling2DeviceSet{be: be, placement: Inkling2DevicePlacement{ColdLayers: 3}}
	m := newInkling2LRUTestModel(4, 8)
	origGateUpRaw := m.Weights.Layers[1].GateUp.(*inkling2QuantExperts).raw

	used, err := s.bindExpertLRUPool(m, 517<<10)
	if err != nil {
		t.Fatalf("bindExpertLRUPool failed: %v", err)
	}
	if !used {
		t.Fatal("expected bindExpertLRUPool to activate")
	}
	if be.mappedUploads != 0 {
		t.Fatalf("expected 0 UploadMappedHostWeight calls in demand-paged mode, got %d", be.mappedUploads)
	}
	if be.copyCalls != 0 {
		t.Fatalf("expected 0 eager H2D copies in demand-paged mode, got %d", be.copyCalls)
	}

	l1gu, ok := m.Weights.Layers[1].GateUp.(*inkling2DeviceExperts)
	if !ok || l1gu.pool == nil || l1gu.pool.gateUp == nil {
		t.Fatalf("expected layer 1 GateUp device experts with LRU pool")
	}
	st := l1gu.pool.gateUp
	if !st.demandHost {
		t.Fatalf("expected demandHost=true, slotsPerLayer=%d", l1gu.pool.lru.expertLimit)
	}
	if len(st.hostRaw) != len(origGateUpRaw) || &st.hostRaw[0] != &origGateUpRaw[0] {
		t.Fatalf("expected st.hostRaw to alias mmap raw slice directly")
	}
	if st.mappedBase != unsafe.Pointer(&origGateUpRaw[0]) {
		t.Fatalf("expected mappedBase to point to &q.raw[0]")
	}
	if l1gu.stack.Dtype != compute.Q3_K || len(l1gu.stack.Shape) != 2 || l1gu.stack.Shape[0] != 8 {
		t.Fatalf("unexpected stack metadata: dtype=%v shape=%v", l1gu.stack.Dtype, l1gu.stack.Shape)
	}
	for e, p := range st.hostPtrs {
		if p != nil {
			t.Fatalf("expert %d hostPtr=%v, want nil before first access", e, p)
		}
	}

	if err := l1gu.pool.apply([]int32{0, 1}); err != nil {
		t.Fatalf("apply on lazy LRU failed: %v", err)
	}
	if st.hostPtrs[0] == nil || st.hostPtrs[1] == nil {
		t.Fatalf("experts 0,1 must be promoted to VRAM after apply")
	}

	slots := l1gu.pool.lru.expertLimit
	waveIDs := make([]int32, slots)
	for i := 0; i < slots; i++ {
		waveIDs[i] = int32(2 + i)
	}
	if err := l1gu.pool.applyWave(waveIDs); err != nil {
		t.Fatalf("applyWave on lazy LRU failed: %v", err)
	}
	for _, id := range waveIDs {
		if st.hostPtrs[id] == nil {
			t.Fatalf("expert %d must be resident in VRAM after applyWave", id)
		}
	}
	if st.hostPtrs[0] != nil || st.hostPtrs[1] != nil {
		t.Fatalf("evicted experts 0,1 must have nil hostPtrs in demand-paged mode, got %v, %v", st.hostPtrs[0], st.hostPtrs[1])
	}

	s.Close()
	if be.ptrTableFrees != len(s.lruPools)*2 && be.ptrTableFrees == 0 {
		t.Fatalf("expected ptr tables freed on Close, got %d", be.ptrTableFrees)
	}
	if be.freeCalls == 0 {
		t.Fatalf("expected VRAM slot tensors freed on Close")
	}
}
