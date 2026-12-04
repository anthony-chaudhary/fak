package model

import (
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
