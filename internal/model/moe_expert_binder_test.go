package model

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestMoEExpertBinderMultiFamilyBindingAndSizing(t *testing.T) {
	const miB = int64(1) << 20
	oracle := compute.NewCPUExpertPtrOracle()
	be := compute.Default()

	const (
		expertRows = 4
		inCols     = 8
	)

	cases := []struct {
		name            string
		cfg             Config
		wantFamily      MoEFamily
		totalVRAM       int64
		denseBytes      int64
		reserveBytes    int64
		headroomRatio   float64
		expertBytes     int64
		fullLayers      int
		wantMoELayers   []int
		wantFullLayers  int
		wantLRULayers   int
		wantResidentCap int
		wantAllResident bool
	}{
		{
			name: "Qwen3-MoE",
			cfg: Config{
				ModelType:        "qwen3_moe",
				NumLayers:        4,
				NumExperts:       8,
				NumExpertsPerTok: 2,
			},
			wantFamily:      MoEFamilyQwen3,
			totalVRAM:       32 * miB,
			denseBytes:      4 * miB,
			reserveBytes:    4 * miB, // 24 MiB avail
			expertBytes:     1 * miB, // 1 full layer = 8 MiB -> 16 MiB left for 3 LRU layers -> 5 per layer
			fullLayers:      1,
			wantMoELayers:   []int{0, 1, 2, 3},
			wantFullLayers:  1,
			wantLRULayers:   3,
			wantResidentCap: 5,
			wantAllResident: false,
		},
		{
			name: "DeepSeek-with-dense-prefix",
			cfg: Config{
				ModelType:          "deepseek_v3",
				NumLayers:          5,
				FirstKDenseReplace: 2,
				NumExperts:         8,
				NumExpertsPerTok:   2,
			},
			wantFamily:      MoEFamilyDeepSeek,
			totalVRAM:       32 * miB,
			denseBytes:      4 * miB,
			reserveBytes:    4 * miB, // 24 MiB avail
			headroomRatio:   0.125,   // 4 MiB headroom (matches reserve)
			expertBytes:     1 * miB, // 1 full layer = 8 MiB -> 16 MiB left for 2 LRU layers -> 8 (clamped to NumExperts)
			fullLayers:      1,
			wantMoELayers:   []int{2, 3, 4},
			wantFullLayers:  1,
			wantLRULayers:   2,
			wantResidentCap: 8,
			wantAllResident: true,
		},
		{
			name: "GLM-MoE-with-dense-prefix",
			cfg: Config{
				ModelType:          "glm_moe_dsa",
				GLM5Next:           true,
				NumLayers:          4,
				FirstKDenseReplace: 1,
				NumExperts:         6,
				NumExpertsPerTok:   2,
			},
			wantFamily:      MoEFamilyGLM,
			totalVRAM:       20 * miB,
			denseBytes:      4 * miB,
			reserveBytes:    4 * miB, // 12 MiB avail
			expertBytes:     1 * miB, // 0 full, 3 LRU -> 4 per layer
			fullLayers:      0,
			wantMoELayers:   []int{1, 2, 3},
			wantFullLayers:  0,
			wantLRULayers:   3,
			wantResidentCap: 4,
			wantAllResident: false,
		},
		{
			name: "Mixtral-all-resident",
			cfg: Config{
				ModelType:        "mixtral",
				NumLayers:        2,
				NumExperts:       4,
				NumExpertsPerTok: 2,
			},
			wantFamily:      MoEFamilyMixtral,
			totalVRAM:       16 * miB,
			denseBytes:      2 * miB,
			reserveBytes:    2 * miB, // 12 MiB avail
			expertBytes:     1 * miB, // 2 * 4 * 1 MiB = 8 MiB <= 12 MiB
			fullLayers:      0,
			wantMoELayers:   []int{0, 1},
			wantFullLayers:  0,
			wantLRULayers:   2,
			wantResidentCap: 4,
			wantAllResident: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
				Model:          tc.cfg,
				HAL:            oracle,
				TotalVRAMBytes: tc.totalVRAM,
				DenseBytes:     tc.denseBytes,
				ReserveBytes:   tc.reserveBytes,
				HeadroomRatio:  tc.headroomRatio,
				ExpertBytes:    tc.expertBytes,
				FullLayers:     tc.fullLayers,
			})
			if err != nil {
				t.Fatalf("NewMoEExpertBinder: %v", err)
			}
			defer binder.Close()

			if binder.Family() != tc.wantFamily {
				t.Errorf("Family() = %q, want %q", binder.Family(), tc.wantFamily)
			}
			sz := binder.Sizing()
			if sz.FullLayers != tc.wantFullLayers || sz.LRULayers != tc.wantLRULayers ||
				sz.ResidentPerLayer != tc.wantResidentCap || sz.AllResident != tc.wantAllResident {
				t.Errorf("Sizing = %+v, want full=%d lru=%d cap=%d allRes=%v",
					sz, tc.wantFullLayers, tc.wantLRULayers, tc.wantResidentCap, tc.wantAllResident)
			}
			if sz.TotalFullVRAMBytes+sz.TotalLRUVRAMBytes > sz.AvailableVRAMBytes {
				t.Errorf("VRAM budget exceeded: full(%d)+lru(%d) > avail(%d)",
					sz.TotalFullVRAMBytes, sz.TotalLRUVRAMBytes, sz.AvailableVRAMBytes)
			}

			gotLayers := binder.MoELayers()
			if len(gotLayers) != len(tc.wantMoELayers) {
				t.Fatalf("MoELayers = %v, want %v", gotLayers, tc.wantMoELayers)
			}
			for i := range gotLayers {
				if gotLayers[i] != tc.wantMoELayers[i] {
					t.Fatalf("MoELayers[%d] = %d, want %d", i, gotLayers[i], tc.wantMoELayers[i])
				}
			}
			for l := 0; l < tc.cfg.FirstKDenseReplace; l++ {
				if binder.IsMoELayer(l) {
					t.Errorf("dense prefix layer %d reported IsMoELayer=true", l)
				}
			}

			// Bind and execute one MatVec on the last MoE layer using small F32 tensors.
			// Re-create a byte-exact binder matching F32 tensor size (expertRows*inCols*4).
			elemBytes := int64(expertRows * inCols * 4)
			execBinder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
				Model:          tc.cfg,
				HAL:            oracle,
				TotalVRAMBytes: int64(len(tc.wantMoELayers))*int64(tc.wantResidentCap)*elemBytes + 1024,
				DenseBytes:     512,
				ReserveBytes:   512,
				ExpertBytes:    elemBytes,
				FullLayers:     tc.fullLayers,
			})
			if err != nil {
				t.Fatalf("execBinder: %v", err)
			}
			defer execBinder.Close()

			targetLayer := tc.wantMoELayers[len(tc.wantMoELayers)-1]
			nExperts := tc.cfg.NumExperts
			capRes := execBinder.LayerResidentCapacity(targetLayer)

			stackData := make([]float32, nExperts*expertRows*inCols)
			for i := range stackData {
				stackData[i] = float32((i%13)-6) * 0.25
			}
			mappedTensor := compute.NewF32(be, []int{nExperts * expertRows, inCols}, stackData)
			vramTensor := compute.NewF32(be, []int{capRes * expertRows, inCols}, make([]float32, capRes*expertRows*inCols))

			if err := execBinder.BindLayerTensors(targetLayer, mappedTensor, vramTensor); err != nil {
				t.Fatalf("BindLayerTensors(layer %d): %v", targetLayer, err)
			}

			k := tc.cfg.NumExpertsPerTok
			ids := []int32{0, int32(nExperts - 1)}
			x := make([]float32, k*inCols)
			for i := range x {
				x[i] = float32((i%7)-3) * 0.5
			}
			y := make([]float32, k*expertRows)
			if err := execBinder.ExpertMatVec(targetLayer, expertRows, inCols, compute.F32, ids, x, inCols, y, k, nil, nil); err != nil {
				t.Fatalf("ExpertMatVec: %v", err)
			}
		})
	}
}

func TestMoEExpertBinderPreGEMVRefillParityF32(t *testing.T) {
	oracle := compute.NewCPUExpertPtrOracle()
	be := compute.Default()

	const (
		nExperts   = 6
		expertRows = 4
		inCols     = 8
		k          = 2
	)
	expertBytes := int64(expertRows * inCols * 4)

	// Budget: 1 MoE layer with 2 resident VRAM slots (experts 0, 1 warm-filled).
	binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model: Config{
			ModelType:        "qwen3_moe",
			NumLayers:        1,
			NumExperts:       nExperts,
			NumExpertsPerTok: k,
		},
		HAL:            oracle,
		TotalVRAMBytes: 2*expertBytes + 1024,
		DenseBytes:     512,
		ReserveBytes:   512,
		ExpertBytes:    expertBytes,
	})
	if err != nil {
		t.Fatalf("NewMoEExpertBinder: %v", err)
	}
	defer binder.Close()

	if cap0 := binder.LayerResidentCapacity(0); cap0 != 2 {
		t.Fatalf("LayerResidentCapacity(0) = %d, want 2", cap0)
	}

	stackData := make([]float32, nExperts*expertRows*inCols)
	for i := range stackData {
		stackData[i] = float32((i%19)-9) * 0.125
	}
	mappedTensor := compute.NewF32(be, []int{nExperts * expertRows, inCols}, stackData)
	vramTensor := compute.NewF32(be, []int{2 * expertRows, inCols}, make([]float32, 2*expertRows*inCols))

	if err := binder.BindLayerTensors(0, mappedTensor, vramTensor); err != nil {
		t.Fatalf("BindLayerTensors: %v", err)
	}

	// Build a pure mapped-host reference table on CPUExpertPtrOracle for parity.
	refTbl, err := oracle.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatalf("AllocPtrTable: %v", err)
	}
	defer oracle.FreePtrTable(refTbl)
	refEntries := make([]compute.ExpertSlotAddr, nExperts)
	for e := 0; e < nExperts; e++ {
		refEntries[e] = compute.ExpertSlotAddr{
			Addr:        uint64(0x10000 + e*int(expertBytes)),
			Backing:     mappedTensor,
			OffsetBytes: e * int(expertBytes),
			Resident:    false,
		}
	}
	if err := oracle.WritePtrTable(refTbl, refEntries); err != nil {
		t.Fatalf("WritePtrTable: %v", err)
	}

	scale := []float32{0.5, 1.25, 0.75, 1.0, 2.0, 0.25}
	batches := [][]int32{
		{0, 1}, // both hit
		{4, 1}, // 4 misses -> evicts 0, keeps 1; patches tbl before MatVec
		{5, 4}, // 5 misses -> evicts 1, keeps 4
		{0, 5}, // 0 misses -> evicts 4, keeps 5
	}

	for step, ids := range batches {
		x := make([]float32, k*inCols)
		for i := range x {
			x[i] = float32(((i+step*3)%11)-5) * 0.25
		}
		gotY := make([]float32, k*expertRows)
		wantY := make([]float32, k*expertRows)

		if err := binder.ExpertMatVec(0, expertRows, inCols, compute.F32, ids, x, inCols, gotY, k, scale, nil); err != nil {
			t.Fatalf("step %d ExpertMatVec: %v", step, err)
		}
		if err := oracle.ExpertMatVecIndirect(refTbl, expertRows, inCols, compute.F32, ids, x, inCols, wantY, k, scale, nil); err != nil {
			t.Fatalf("step %d oracle ExpertMatVecIndirect: %v", step, err)
		}

		for i := range gotY {
			if math.Abs(float64(gotY[i]-wantY[i])) > 1e-6 {
				t.Fatalf("step %d y[%d] = %g, want %g", step, i, gotY[i], wantY[i])
			}
		}
	}

	// Verify pointer table entries reflect final resident experts {0, 5} and mapped {1, 2, 3, 4}.
	entries, err := binder.LayerEntries(0)
	if err != nil {
		t.Fatalf("LayerEntries: %v", err)
	}
	for e, ent := range entries {
		wantRes := e == 0 || e == 5
		if ent.Resident != wantRes {
			t.Errorf("expert %d Resident = %v, want %v", e, ent.Resident, wantRes)
		}
	}

	st := binder.Stats()
	if st.Hits != 5 || st.Misses != 3 || st.Refills != 3 || st.EvictionBlocked != 0 {
		t.Errorf("Stats = %+v, want Hits=5 Misses=3 Refills=3 EvictionBlocked=0", st)
	}
}

func TestMoEExpertBinderPreGEMVRefillParityQ8(t *testing.T) {
	oracle := compute.NewCPUExpertPtrOracle()
	be := compute.Default()

	const (
		nExperts   = 5
		expertRows = 4
		inCols     = 16
		block      = 8
		k          = 2
	)
	elemsPerExpert := expertRows * inCols
	scalesPerExpert := elemsPerExpert / block
	expertBytes := int64(elemsPerExpert)

	binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model: Config{
			ModelType:        "mixtral",
			NumLayers:        1,
			NumExperts:       nExperts,
			NumExpertsPerTok: k,
		},
		HAL:            oracle,
		TotalVRAMBytes: 2*expertBytes + 256,
		DenseBytes:     128,
		ReserveBytes:   128,
		ExpertBytes:    expertBytes,
	})
	if err != nil {
		t.Fatalf("NewMoEExpertBinder: %v", err)
	}
	defer binder.Close()

	codes := make([]int8, nExperts*elemsPerExpert)
	scales := make([]float32, nExperts*scalesPerExpert)
	for e := 0; e < nExperts; e++ {
		for b := 0; b < scalesPerExpert; b++ {
			scales[e*scalesPerExpert+b] = float32(e+1) * 0.05
		}
		for i := 0; i < elemsPerExpert; i++ {
			codes[e*elemsPerExpert+i] = int8(((e*7 + i) % 21) - 10)
		}
	}
	mappedQ8 := compute.NewQ8(be, []int{nExperts * expertRows, inCols}, codes, scales, block)
	vramQ8 := compute.NewQ8(be, []int{2 * expertRows, inCols}, make([]int8, 2*elemsPerExpert), make([]float32, 2*scalesPerExpert), block)

	if err := binder.BindLayerTensors(0, mappedQ8, vramQ8); err != nil {
		t.Fatalf("BindLayerTensors: %v", err)
	}

	refTbl, err := oracle.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatalf("AllocPtrTable: %v", err)
	}
	defer oracle.FreePtrTable(refTbl)
	refEntries := make([]compute.ExpertSlotAddr, nExperts)
	for e := 0; e < nExperts; e++ {
		refEntries[e] = compute.ExpertSlotAddr{
			Addr:        uint64(0x10000 + e*int(expertBytes)),
			Backing:     mappedQ8,
			OffsetBytes: e * int(expertBytes),
		}
	}
	if err := oracle.WritePtrTable(refTbl, refEntries); err != nil {
		t.Fatalf("WritePtrTable: %v", err)
	}

	ids := []int32{3, 0} // 3 misses & refills into slot 1 (evicts 1), 0 hits slot 0
	x := make([]float32, k*inCols)
	for i := range x {
		x[i] = float32((i%9)-4) * 0.25
	}
	gotY := make([]float32, k*expertRows)
	wantY := make([]float32, k*expertRows)

	if err := binder.ExpertMatVec(0, expertRows, inCols, compute.Q8_0, ids, x, inCols, gotY, k, nil, nil); err != nil {
		t.Fatalf("ExpertMatVec Q8_0: %v", err)
	}
	if err := oracle.ExpertMatVecIndirect(refTbl, expertRows, inCols, compute.Q8_0, ids, x, inCols, wantY, k, nil, nil); err != nil {
		t.Fatalf("oracle ExpertMatVecIndirect Q8_0: %v", err)
	}

	for i := range gotY {
		if math.Abs(float64(gotY[i]-wantY[i])) > 1e-6 {
			t.Fatalf("Q8_0 y[%d] = %g, want %g", i, gotY[i], wantY[i])
		}
	}
}

func TestMoEExpertBinderStatsEvictionBlockedAndReset(t *testing.T) {
	oracle := compute.NewCPUExpertPtrOracle()
	be := compute.Default()

	const (
		nExperts   = 6
		expertRows = 2
		inCols     = 4
	)
	expertBytes := int64(expertRows * inCols * 4)

	// 2 MoE layers, 2 resident slots per layer, admitThreshold=1.
	binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model: Config{
			ModelType:        "glm4_moe",
			NumLayers:        2,
			NumExperts:       nExperts,
			NumExpertsPerTok: 3,
		},
		HAL:            oracle,
		TotalVRAMBytes: 4*expertBytes + 512,
		DenseBytes:     256,
		ReserveBytes:   256,
		ExpertBytes:    expertBytes,
	})
	if err != nil {
		t.Fatalf("NewMoEExpertBinder: %v", err)
	}
	defer binder.Close()

	for l := 0; l < 2; l++ {
		m := compute.NewF32(be, []int{nExperts * expertRows, inCols}, make([]float32, nExperts*expertRows*inCols))
		v := compute.NewF32(be, []int{2 * expertRows, inCols}, make([]float32, 2*expertRows*inCols))
		if err := binder.BindLayerTensors(l, m, v); err != nil {
			t.Fatalf("BindLayerTensors(%d): %v", l, err)
		}
	}

	// Batch on layer 0 uses both resident experts {0, 1} plus cold expert {4}:
	// eviction of {0, 1} is blocked, so 4 stays on mapped-host fallback.
	x := make([]float32, 3*inCols)
	y := make([]float32, 3*expertRows)
	if err := binder.ExpertMatVec(0, expertRows, inCols, compute.F32, []int32{0, 1, 4}, x, inCols, y, 3, nil, nil); err != nil {
		t.Fatalf("ExpertMatVec layer 0: %v", err)
	}
	// Layer 1 has 1 hit (0) and 1 refill (2).
	if err := binder.ExpertMatVec(1, expertRows, inCols, compute.F32, []int32{0, 2}, x[:2*inCols], inCols, y[:2*expertRows], 2, nil, nil); err != nil {
		t.Fatalf("ExpertMatVec layer 1: %v", err)
	}

	l0, err := binder.LayerStats(0)
	if err != nil {
		t.Fatalf("LayerStats(0): %v", err)
	}
	if l0.Hits != 2 || l0.Misses != 1 || l0.Refills != 0 || l0.EvictionBlocked != 1 {
		t.Errorf("LayerStats(0) = %+v, want Hits=2 Misses=1 Refills=0 EvictionBlocked=1", l0)
	}

	l1, err := binder.LayerStats(1)
	if err != nil {
		t.Fatalf("LayerStats(1): %v", err)
	}
	if l1.Hits != 1 || l1.Misses != 1 || l1.Refills != 1 || l1.EvictionBlocked != 0 {
		t.Errorf("LayerStats(1) = %+v, want Hits=1 Misses=1 Refills=1 EvictionBlocked=0", l1)
	}

	tot := binder.Stats()
	if tot.Hits != 3 || tot.Misses != 2 || tot.Refills != 1 || tot.EvictionBlocked != 1 {
		t.Errorf("Stats = %+v, want Hits=3 Misses=2 Refills=1 EvictionBlocked=1", tot)
	}

	binder.ResetStats()
	if after := binder.Stats(); after != (MoEExpertBinderStats{}) {
		t.Errorf("Stats after ResetStats = %+v, want zero", after)
	}
}

func TestMoEExpertBinderValidationErrors(t *testing.T) {
	oracle := compute.NewCPUExpertPtrOracle()

	if _, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model:          Config{ModelType: "llama", NumLayers: 4, NumExperts: 0},
		HAL:            oracle,
		TotalVRAMBytes: 1 << 20,
		ExpertBytes:    1024,
	}); err == nil {
		t.Fatal("expected error for non-MoE model")
	}

	if _, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model:          Config{ModelType: "mixtral", NumLayers: 2, NumExperts: 4},
		HAL:            nil,
		TotalVRAMBytes: 1 << 20,
		ExpertBytes:    1024,
	}); err == nil {
		t.Fatal("expected error for nil HAL")
	}

	binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model:          Config{ModelType: "mixtral", NumLayers: 2, NumExperts: 4, NumExpertsPerTok: 2},
		HAL:            oracle,
		TotalVRAMBytes: 1 << 20,
		ExpertBytes:    1024,
	})
	if err != nil {
		t.Fatalf("NewMoEExpertBinder: %v", err)
	}
	if _, err := binder.PrepareExpertPtrs(0, []int32{0}); err == nil {
		t.Fatal("expected error preparing unbound layer")
	}
	if _, err := binder.LayerStats(99); err == nil {
		t.Fatal("expected error for out-of-range layer")
	}
	binder.Close()
	binder.Close() // idempotent
	if _, err := binder.PrepareExpertPtrs(0, []int32{0}); err == nil {
		t.Fatal("expected error after Close")
	}
}

type spyExpertRefillSource struct {
	tier    compute.ExpertRefillTier
	inner   compute.ExpertRefillSource
	copies  int
	syncs   int
	streams []compute.ExpertRefillStream
}

func (s *spyExpertRefillSource) Tier() compute.ExpertRefillTier { return s.tier }
func (s *spyExpertRefillSource) Name() string                   { return "spy:" + string(s.tier) }
func (s *spyExpertRefillSource) RefillSlotAsync(layer int, dst, src compute.ExpertSlotAddr, nbytes int, stream compute.ExpertRefillStream) error {
	s.copies++
	s.streams = append(s.streams, stream)
	return s.inner.RefillSlotAsync(layer, dst, src, nbytes, stream)
}
func (s *spyExpertRefillSource) SyncStream(stream compute.ExpertRefillStream) error {
	s.syncs++
	return s.inner.SyncStream(stream)
}

func TestMoEExpertBinderSetRefillSourceAndTwoStreamPinning(t *testing.T) {
	oracle := compute.NewCPUExpertPtrOracle()
	be := compute.Default()

	const (
		nExperts   = 4
		expertRows = 4
		inCols     = 8
		k          = 2
	)
	expertBytes := int64(expertRows * inCols * 4)

	binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model: Config{
			ModelType:        "qwen3_moe",
			NumLayers:        2,
			NumExperts:       nExperts,
			NumExpertsPerTok: k,
		},
		HAL:            oracle,
		TotalVRAMBytes: 2*2*expertBytes + 1024, // 2 layers * 2 slots each
		DenseBytes:     512,
		ReserveBytes:   512,
		ExpertBytes:    expertBytes,
	})
	if err != nil {
		t.Fatalf("NewMoEExpertBinder: %v", err)
	}
	defer binder.Close()

	halSrc, err := compute.NewHALExpertRefillSource(oracle, compute.ExpertRefillTierGPUDirectStorage)
	if err != nil {
		t.Fatalf("NewHALExpertRefillSource: %v", err)
	}
	spy := &spyExpertRefillSource{
		tier:  compute.ExpertRefillTierGPUDirectStorage,
		inner: halSrc,
	}
	binder.SetRefillSource(spy)
	if got := binder.RefillSource(); got != spy {
		t.Fatalf("RefillSource() = %v, want spy", got)
	}

	stackData := make([]float32, nExperts*expertRows*inCols)
	for i := range stackData {
		stackData[i] = float32(i+1) * 0.125
	}
	for l := 0; l < 2; l++ {
		mapped := compute.NewF32(be, []int{nExperts * expertRows, inCols}, stackData)
		vram := compute.NewF32(be, []int{2 * expertRows, inCols}, make([]float32, 2*expertRows*inCols))
		if err := binder.BindLayerTensors(l, mapped, vram); err != nil {
			t.Fatalf("BindLayerTensors(%d): %v", l, err)
		}
	}
	// Warm-fill copied 2 slots per layer = 4 copies, 2 syncs.
	if spy.copies != 4 || spy.syncs != 2 {
		t.Fatalf("after warm-fill: copies=%d syncs=%d, want (4, 2)", spy.copies, spy.syncs)
	}

	// Pin both resident slots (experts 0, 1 -> slots 0, 1) on layer 0 for in-flight compute.
	pinnedSlots, err := binder.PinLayerExperts(0, []int32{0, 1})
	if err != nil {
		t.Fatalf("PinLayerExperts: %v", err)
	}
	if len(pinnedSlots) != 2 {
		t.Fatalf("pinnedSlots = %v, want 2 slots", pinnedSlots)
	}
	if rc, err := binder.LayerSlotPinRefCount(0, 0); err != nil || rc != 1 {
		t.Fatalf("LayerSlotPinRefCount(0, 0) = (%d, %v), want (1, nil)", rc, err)
	}

	// Prefetching a cold expert (2) into layer 0 while all slots are pinned must
	// be blocked with ErrSlotPinnedInFlight and must NOT issue a refill copy.
	copiesBefore := spy.copies
	if _, err := binder.PrefetchNextLayer(0, []int32{2}); !errors.Is(err, compute.ErrSlotPinnedInFlight) {
		t.Fatalf("PrefetchNextLayer while pinned = %v, want ErrSlotPinnedInFlight", err)
	}
	if spy.copies != copiesBefore {
		t.Fatalf("spy.copies changed during blocked prefetch: %d -> %d", copiesBefore, spy.copies)
	}

	// Unpin layer 0 slots; prefetching cold expert 3 on ExpertStreamPrefetch now succeeds.
	if err := binder.UnpinLayerSlots(0, pinnedSlots); err != nil {
		t.Fatalf("UnpinLayerSlots: %v", err)
	}
	if rc, err := binder.LayerSlotPinRefCount(0, 0); err != nil || rc != 0 {
		t.Fatalf("LayerSlotPinRefCount(0, 0) after unpin = (%d, %v), want (0, nil)", rc, err)
	}

	nRefills, err := binder.PrefetchNextLayer(1, []int32{2})
	if err != nil {
		t.Fatalf("PrefetchNextLayer(1, [2]): %v", err)
	}
	if nRefills != 1 {
		t.Fatalf("PrefetchNextLayer(1, [2]) refills = %d, want 1", nRefills)
	}
	if spy.streams[len(spy.streams)-1] != compute.ExpertStreamPrefetch {
		t.Fatalf("last refill stream = %v, want ExpertStreamPrefetch", spy.streams[len(spy.streams)-1])
	}

	// Clearing SetRefillSource(nil) reverts cleanly to the default HAL path.
	binder.SetRefillSource(nil)
	if _, err := binder.PrepareExpertPtrs(1, []int32{3}); err != nil {
		t.Fatalf("PrepareExpertPtrs after SetRefillSource(nil): %v", err)
	}
}

// TestMoEExpertBinderHasProductionCallers locks that MoEExpertBinder is wired
// into non-test production code in internal/model/ rather than remaining test-only.
func TestMoEExpertBinderHasProductionCallers(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatalf("os.ReadDir: %v", err)
	}
	var callers []string
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") || name == "moe_expert_binder.go" {
			continue
		}
		data, err := os.ReadFile(filepath.Join(".", name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		if strings.Contains(string(data), "NewMoEExpertBinder(") {
			callers = append(callers, name)
		}
	}
	if len(callers) == 0 {
		t.Fatal("MoEExpertBinder has no non-test production callers in internal/model")
	}
}

func TestMoEExpertBinderTier3OverflowHook(t *testing.T) {
	oracle := compute.NewCPUExpertPtrOracle()
	be := compute.Default()

	const (
		nExperts   = 6
		expertRows = 4
		inCols     = 8
		k          = 2
	)
	expertBytes := int64(expertRows * inCols * 4)

	// Disabled by default: LayerTier3Coordinator returns nil.
	disabledBinder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model: Config{
			ModelType:        "qwen3_moe",
			NumLayers:        1,
			NumExperts:       nExperts,
			NumExpertsPerTok: k,
		},
		HAL:            oracle,
		TotalVRAMBytes: 2*expertBytes + 1024,
		DenseBytes:     512,
		ReserveBytes:   512,
		ExpertBytes:    expertBytes,
	})
	if err != nil {
		t.Fatalf("NewMoEExpertBinder (disabled): %v", err)
	}
	defer disabledBinder.Close()
	if coord, err := disabledBinder.LayerTier3Coordinator(0); err != nil || coord != nil {
		t.Fatalf("disabled LayerTier3Coordinator(0) = (%v, %v), want (nil, nil)", coord, err)
	}

	// Enabled with 2 VRAM slots, 2 Host RAM slots, 2 NVMe experts.
	binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model: Config{
			ModelType:        "qwen3_moe",
			NumLayers:        1,
			NumExperts:       nExperts,
			NumExpertsPerTok: k,
		},
		HAL:                 oracle,
		TotalVRAMBytes:      2*expertBytes + 1024,
		DenseBytes:          512,
		ReserveBytes:        512,
		ExpertBytes:         expertBytes,
		EnableTier3Overflow: true,
		Tier3RAMSlots:       2,
	})
	if err != nil {
		t.Fatalf("NewMoEExpertBinder (tier3): %v", err)
	}
	defer binder.Close()

	coord, err := binder.LayerTier3Coordinator(0)
	if err != nil || coord == nil {
		t.Fatalf("LayerTier3Coordinator(0) = (%v, %v), want non-nil", coord, err)
	}
	vram, ram, nvme := coord.ResidencyCounts()
	if vram != 2 || ram != 2 || nvme != 2 {
		t.Fatalf("initial ResidencyCounts = (%d, %d, %d), want (2, 2, 2)", vram, ram, nvme)
	}

	stackData := make([]float32, nExperts*expertRows*inCols)
	for i := range stackData {
		stackData[i] = float32(i+1) * 0.25
	}
	mapped := compute.NewF32(be, []int{nExperts * expertRows, inCols}, stackData)
	vramT := compute.NewF32(be, []int{2 * expertRows, inCols}, make([]float32, 2*expertRows*inCols))
	if err := binder.BindLayerTensors(0, mapped, vramT); err != nil {
		t.Fatalf("BindLayerTensors: %v", err)
	}

	// Access cold NVMe expert 4 and Host RAM expert 2; Tier3Coordinator should
	// record hits/promotions and preserve tier capacity invariants.
	if _, err := binder.PrepareExpertPtrs(0, []int32{2, 4}); err != nil {
		t.Fatalf("PrepareExpertPtrs: %v", err)
	}
	st := coord.Stats()
	if st.RAMHits == 0 || st.NVMeHits == 0 {
		t.Fatalf("expected RAMHits > 0 and NVMeHits > 0 after cold access, got %+v", st)
	}
	vram, ram, nvme = coord.ResidencyCounts()
	if vram+ram+nvme != nExperts || vram > 2 || ram > 2 {
		t.Fatalf("post-access ResidencyCounts = (%d, %d, %d), violated capacity bounds", vram, ram, nvme)
	}
}
