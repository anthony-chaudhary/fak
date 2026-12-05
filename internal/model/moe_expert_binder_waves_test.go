package model

import (
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func newTestMoEWaveBinder(t *testing.T, numExperts, residentCap int) *MoEExpertBinder {
	t.Helper()
	const eb = 64
	oracle := compute.NewCPUExpertPtrOracle()
	be := compute.Default()
	binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model: Config{
			ModelType:        "inkling2",
			NumLayers:        1,
			NumExperts:       numExperts,
			NumExpertsPerTok: 2,
		},
		HAL:            oracle,
		TotalVRAMBytes: int64(residentCap*eb + 128),
		DenseBytes:     64,
		ReserveBytes:   64,
		ExpertBytes:    eb,
		FullLayers:     0,
		AdmitThreshold: 1,
	})
	if err != nil {
		t.Fatalf("NewMoEExpertBinder: %v", err)
	}
	if binder.Family() != MoEFamilyInkling2 {
		t.Fatalf("family = %q, want %q", binder.Family(), MoEFamilyInkling2)
	}
	mappedT := compute.NewF32(be, []int{numExperts, eb / 4}, make([]float32, numExperts*(eb/4)))
	vramT := compute.NewF32(be, []int{residentCap, eb / 4}, make([]float32, residentCap*(eb/4)))
	if err := binder.BindLayerTensors(0, mappedT, vramT); err != nil {
		t.Fatalf("BindLayerTensors: %v", err)
	}
	t.Cleanup(binder.Close)
	return binder
}

func TestMoEExpertBinderPlanPrefillWavesResidentFirst(t *testing.T) {
	binder := newTestMoEWaveBinder(t, 8, 3)

	if _, err := binder.PrepareExpertPtrs(0, []int32{5, 6, 7}); err != nil {
		t.Fatalf("seed PrepareExpertPtrs: %v", err)
	}

	hostIDs := []int32{0, 5, 1, 6, 2, 7, 5, 3, -1, 99}
	waves, err := binder.PlanPrefillWaves(0, hostIDs)
	if err != nil {
		t.Fatalf("PlanPrefillWaves: %v", err)
	}
	if len(waves) != 3 {
		t.Fatalf("waves = %d, want 3 (7 valid unique / 3 slots)", len(waves))
	}

	slotIDs0, refills0, err := binder.PreparePrefillWave(0, waves[0], compute.ExpertStreamCompute)
	if err != nil {
		t.Fatalf("PreparePrefillWave[0]: %v", err)
	}
	if refills0 != 0 {
		t.Fatalf("wave 0 refills = %d, want 0 (resident-first affinity)", refills0)
	}
	for i, s := range slotIDs0 {
		if s < 0 || s >= 3 {
			t.Fatalf("wave 0 slotIDs[%d] = %d out of [0,3)", i, s)
		}
	}

	totalPairs := 0
	for wIdx, w := range waves {
		if len(w.Experts) > 3 {
			t.Fatalf("wave %d experts=%d exceeds slots=3", wIdx, len(w.Experts))
		}
		if len(w.Pairs) != len(w.IDs) {
			t.Fatalf("wave %d pairs=%d != ids=%d", wIdx, len(w.Pairs), len(w.IDs))
		}
		totalPairs += len(w.Pairs)
		if wIdx > 0 {
			slotIDs, refills, err := binder.PreparePrefillWave(0, w, compute.ExpertStreamCompute)
			if err != nil {
				t.Fatalf("PreparePrefillWave[%d]: %v", wIdx, err)
			}
			if refills != len(w.Experts) {
				t.Fatalf("wave %d refills = %d, want %d", wIdx, refills, len(w.Experts))
			}
			for i, s := range slotIDs {
				if s < 0 || s >= 3 {
					t.Fatalf("wave %d slotIDs[%d] = %d out of [0,3)", wIdx, i, s)
				}
			}
		}
	}
	if totalPairs != 8 {
		t.Fatalf("totalPairs = %d, want 8", totalPairs)
	}
}

func TestMoEExpertBinderPingPongPrefillWaves(t *testing.T) {
	binder := newTestMoEWaveBinder(t, 12, 4)

	if _, err := binder.PrepareExpertPtrs(0, []int32{6, 7}); err != nil {
		t.Fatalf("seed PrepareExpertPtrs: %v", err)
	}

	hostIDs := []int32{8, 6, 9, 7, 10, 4, 11, 5, 6}
	waves, err := binder.PlanPingPongPrefillWaves(0, hostIDs)
	if err != nil {
		t.Fatalf("PlanPingPongPrefillWaves: %v", err)
	}
	if len(waves) != 4 {
		t.Fatalf("waves = %d, want 4 (8 unique / 2 half-pool slots)", len(waves))
	}
	totalPairs := 0
	for wIdx, w := range waves {
		if len(w.Experts) > 2 {
			t.Fatalf("wave %d experts=%d exceeds half-pool width=2", wIdx, len(w.Experts))
		}
		if len(w.Pairs) != len(w.IDs) {
			t.Fatalf("wave %d pairs=%d != ids=%d", wIdx, len(w.Pairs), len(w.IDs))
		}
		totalPairs += len(w.Pairs)
	}
	if totalPairs != len(hostIDs) {
		t.Fatalf("totalPairs = %d, want %d", totalPairs, len(hostIDs))
	}

	slotIDs, pinned, refills, err := binder.PreparePrefillWavePinned(0, waves[0], compute.ExpertStreamCompute)
	if err != nil {
		t.Fatalf("PreparePrefillWavePinned[0]: %v", err)
	}
	if refills != 0 {
		t.Fatalf("wave 0 refills = %d, want 0 (resident-first affinity)", refills)
	}
	if len(pinned) != len(waves[0].Experts) {
		t.Fatalf("wave 0 pinned = %d, want %d", len(pinned), len(waves[0].Experts))
	}

	for wIdx := 0; wIdx < len(waves); wIdx++ {
		if len(slotIDs) != len(waves[wIdx].IDs) {
			t.Fatalf("wave %d slotIDs len = %d, want %d", wIdx, len(slotIDs), len(waves[wIdx].IDs))
		}
		pinnedSet := make(map[int]struct{}, len(pinned))
		for _, s := range pinned {
			pinnedSet[s] = struct{}{}
			rc, err := binder.LayerSlotPinRefCount(0, s)
			if err != nil {
				t.Fatalf("LayerSlotPinRefCount(0, %d): %v", s, err)
			}
			if rc != 1 {
				t.Fatalf("wave %d slot %d pin refcount = %d, want 1", wIdx, s, rc)
			}
		}
		for i, s := range slotIDs {
			if s < 0 || s >= 4 {
				t.Fatalf("wave %d slotIDs[%d] = %d out of [0,4)", wIdx, i, s)
			}
			if _, ok := pinnedSet[int(s)]; !ok {
				t.Fatalf("wave %d slotIDs[%d] = %d not in pinned set %v", wIdx, i, s, pinned)
			}
		}

		if wIdx+1 < len(waves) {
			nextSlots, nextRefills, err := binder.PreparePrefillWave(0, waves[wIdx+1], compute.ExpertStreamPrefetch)
			if err != nil {
				if errors.Is(err, compute.ErrSlotPinnedInFlight) {
					t.Fatalf("wave %d prefetch hit ErrSlotPinnedInFlight: %v", wIdx+1, err)
				}
				t.Fatalf("PreparePrefillWave[%d] prefetch: %v", wIdx+1, err)
			}
			if nextRefills != len(waves[wIdx+1].Experts) {
				t.Fatalf("wave %d prefetch refills = %d, want %d", wIdx+1, nextRefills, len(waves[wIdx+1].Experts))
			}
			for i, s := range nextSlots {
				if s < 0 || s >= 4 {
					t.Fatalf("wave %d prefetch slotIDs[%d] = %d out of [0,4)", wIdx+1, i, s)
				}
				if _, conflict := pinnedSet[int(s)]; conflict {
					t.Fatalf("wave %d prefetch slot %d overlaps pinned wave %d slots %v", wIdx+1, s, wIdx, pinned)
				}
			}
		}

		if err := binder.ReleasePrefillWavePins(0, pinned); err != nil {
			t.Fatalf("ReleasePrefillWavePins[%d]: %v", wIdx, err)
		}
		for _, s := range pinned {
			rc, err := binder.LayerSlotPinRefCount(0, s)
			if err != nil {
				t.Fatalf("LayerSlotPinRefCount(0, %d) after release: %v", s, err)
			}
			if rc != 0 {
				t.Fatalf("wave %d slot %d pin refcount after release = %d, want 0", wIdx, s, rc)
			}
		}

		if wIdx+1 < len(waves) {
			slotIDs, pinned, refills, err = binder.PreparePrefillWavePinned(0, waves[wIdx+1], compute.ExpertStreamCompute)
			if err != nil {
				t.Fatalf("PreparePrefillWavePinned[%d]: %v", wIdx+1, err)
			}
			if refills != 0 {
				t.Fatalf("wave %d compute refills after prefetch = %d, want 0", wIdx+1, refills)
			}
		}
	}
}

func TestMoEExpertBinderMultiFamilyWaveParity(t *testing.T) {
	families := []struct {
		name       string
		modelType  string
		wantFamily MoEFamily
		numExperts int
		topK       int
		slots      int
	}{
		{name: "Inkling2", modelType: "inkling2", wantFamily: MoEFamilyInkling2, numExperts: 16, topK: 2, slots: 4},
		{name: "Qwen3MoE", modelType: "qwen3moe", wantFamily: MoEFamilyQwen3, numExperts: 16, topK: 2, slots: 4},
		{name: "DeepSeekV41", modelType: "deepseek2", wantFamily: MoEFamilyDeepSeek, numExperts: 16, topK: 2, slots: 4},
		{name: "Mixtral", modelType: "mixtral", wantFamily: MoEFamilyMixtral, numExperts: 16, topK: 2, slots: 4},
	}

	const eb = 64
	be := compute.Default()
	hostIDs := []int32{0, 5, 1, 6, 2, 7, 5, 3, 8, 9}
	var baselineExperts [][]int32

	for idx, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			oracle := compute.NewCPUExpertPtrOracle()
			binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
				Model: Config{
					ModelType:        fam.modelType,
					NumLayers:        1,
					NumExperts:       fam.numExperts,
					NumExpertsPerTok: fam.topK,
				},
				HAL:            oracle,
				TotalVRAMBytes: int64(fam.slots*eb + 128),
				DenseBytes:     64,
				ReserveBytes:   64,
				ExpertBytes:    eb,
				FullLayers:     0,
				AdmitThreshold: 1,
			})
			if err != nil {
				t.Fatalf("NewMoEExpertBinder: %v", err)
			}
			defer binder.Close()
			if binder.Family() != fam.wantFamily {
				t.Fatalf("family = %q, want %q", binder.Family(), fam.wantFamily)
			}
			mappedT := compute.NewF32(be, []int{fam.numExperts, eb / 4}, make([]float32, fam.numExperts*(eb/4)))
			vramT := compute.NewF32(be, []int{fam.slots, eb / 4}, make([]float32, fam.slots*(eb/4)))
			if err := binder.BindLayerTensors(0, mappedT, vramT); err != nil {
				t.Fatalf("BindLayerTensors: %v", err)
			}
			if _, err := binder.PrepareExpertPtrs(0, []int32{5, 6, 7}); err != nil {
				t.Fatalf("seed PrepareExpertPtrs: %v", err)
			}
			waves, err := binder.PlanPrefillWaves(0, hostIDs)
			if err != nil {
				t.Fatalf("PlanPrefillWaves: %v", err)
			}
			if len(waves) != 3 {
				t.Fatalf("waves = %d, want 3", len(waves))
			}
			slotIDs0, refills0, err := binder.PreparePrefillWave(0, waves[0], compute.ExpertStreamCompute)
			if err != nil {
				t.Fatalf("PreparePrefillWave[0]: %v", err)
			}
			if refills0 != 0 {
				t.Fatalf("wave 0 refills = %d, want 0", refills0)
			}
			if len(slotIDs0) != len(waves[0].IDs) {
				t.Fatalf("slotIDs0 len=%d != wave0 IDs len=%d", len(slotIDs0), len(waves[0].IDs))
			}
			gotExperts := make([][]int32, len(waves))
			for i, w := range waves {
				gotExperts[i] = append([]int32(nil), w.Experts...)
			}
			if idx == 0 {
				baselineExperts = gotExperts
				return
			}
			if len(gotExperts) != len(baselineExperts) {
				t.Fatalf("wave count %d != baseline %d", len(gotExperts), len(baselineExperts))
			}
			for w := range gotExperts {
				if len(gotExperts[w]) != len(baselineExperts[w]) {
					t.Fatalf("wave %d len=%d != baseline %d", w, len(gotExperts[w]), len(baselineExperts[w]))
				}
				for j := range gotExperts[w] {
					if gotExperts[w][j] != baselineExperts[w][j] {
						t.Fatalf("wave %d expert[%d]=%d != baseline %d", w, j, gotExperts[w][j], baselineExperts[w][j])
					}
				}
			}
		})
	}
}
