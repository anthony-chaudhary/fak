package radixkv

import "testing"

func TestSlotstreamExtraRouterTapCorrection(t *testing.T) {
	corr := &RouterTapCorrection{
		HiddenDim: 2,
		Rank:      2,
		NumExpert: 3,
		A:         []float32{1, 0, 0, 2},
		B:         []float32{0.5, -0.5, 0, 0, 0.25, 1.0},
	}
	state := []float32{2, 1} // latent = [2, 2]
	base := []float32{0.1, 0.2, 0.3}
	got := corr.Apply(state, base)
	// delta = [2*0.5, 2*(-0.5)+2*0.25, 2*1.0] = [1.0, -0.5, 2.0]
	want := []float32{1.1, -0.3, 2.3}
	for i := range want {
		if diff := got[i] - want[i]; diff < -1e-5 || diff > 1e-5 {
			t.Fatalf("got[%d]=%v, want %v", i, got[i], want[i])
		}
	}
}
