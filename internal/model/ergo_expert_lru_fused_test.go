package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

type ergoFusedOracle struct {
	*compute.CPUExpertPtrOracle
	calls int
}

func (o *ergoFusedOracle) CanReLU2MLP() bool { return true }

func (o *ergoFusedOracle) ExpertReLU2MLPIndirect(up, down *compute.ExpertPtrHALTable, upDtype, downDtype compute.Dtype, inter, hidden int, ids []int32, x, y []float32, k int) (bool, error) {
	o.calls++
	mid := make([]float32, k*inter)
	if err := o.ExpertMatVecIndirect(up, inter, hidden, upDtype, ids, x, compute.ExpertXShared, mid, k, nil, nil); err != nil {
		return false, err
	}
	if err := ffn.ReLU2InPlace(mid); err != nil {
		return false, err
	}
	return true, o.ExpertMatVecIndirect(down, hidden, inter, downDtype, ids, mid, inter, y, k, nil, nil)
}

// fak-test:runtime fast est=3s
func TestErgoExpertLRUFusedReLU2MLPMatchesTwoStep(t *testing.T) {
	_, streamed, _, _, _, _ := ergoQ4KExpertModels(t)
	prompt := []int{1, 7, 3, 12, 5}
	const slots, steps = 3, 6

	twoStep := streamed.NewSession()
	if err := twoStep.AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: slots}); err != nil {
		t.Fatal(err)
	}
	want, wantIDs := ergoGreedyRun(twoStep, prompt, steps)

	oracle := &ergoFusedOracle{CPUExpertPtrOracle: compute.NewCPUExpertPtrOracle()}
	s := streamed.NewSession()
	if err := s.AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: slots, HAL: oracle}); err != nil {
		t.Fatal(err)
	}
	got, gotIDs := ergoGreedyRun(s, prompt, steps)
	for i := range wantIDs {
		if gotIDs[i] != wantIDs[i] {
			t.Fatalf("fused greedy %v, two-step %v", gotIDs, wantIDs)
		}
	}
	for step := range want {
		for j := range want[step] {
			if got[step][j] != want[step][j] {
				t.Fatalf("step %d logit %d: fused %v, two-step %v", step, j, got[step][j], want[step][j])
			}
		}
	}
	st, _ := s.ErgoExpertLRU()
	ref, _ := twoStep.ErgoExpertLRU()
	if oracle.calls == 0 || st.FusedReLU2MLPs != int64(oracle.calls) || ref.FusedReLU2MLPs != 0 {
		t.Fatalf("fused calls %d, stats %d, two-step stats %d", oracle.calls, st.FusedReLU2MLPs, ref.FusedReLU2MLPs)
	}
	if st.Refills != ref.Refills || st.Hits != ref.Hits || st.Misses != ref.Misses || st.MissBytes != ref.MissBytes || st.Fallbacks != 0 {
		t.Fatalf("fused LRU stats %+v, two-step %+v", st, ref)
	}
}
