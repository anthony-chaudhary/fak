package metalgemm

import (
	"math"
	"testing"
)

func TestB25FusedGDNConvSiLUPreworkParity(t *testing.T) {
	cfg := GDNConvSiLUConfig{
		Tokens:     3,
		Channels:   2,
		KernelSize: 4,
	}
	input := []float32{
		1.0, -0.5,
		0.25, 0.75,
		-1.0, 1.5,
	}
	initState := []float32{
		0.1, 0.2, 0.3,
		-0.4, 0.5, -0.1,
	}
	weight := []float32{
		0.5, -0.25, 0.75, 1.0,
		-0.5, 0.5, 0.25, 0.8,
	}
	bias := []float32{0.1, -0.2}

	got, nextState, receipt, err := FusedGDNConvSiLUPrework(cfg, input, initState, weight, bias)
	if err != nil {
		t.Fatalf("FusedGDNConvSiLUPrework failed: %v", err)
	}
	if receipt.SavedLaunches != 1 || receipt.EliminatedDRAMBytes <= 0 {
		t.Fatalf("unexpected receipt: %+v", receipt)
	}

	// Two-step reference: causal conv1d over [initState, input], then SiLU.
	for c := 0; c < cfg.Channels; c++ {
		series := make([]float32, 0, (cfg.KernelSize-1)+cfg.Tokens)
		series = append(series, initState[c*(cfg.KernelSize-1):(c+1)*(cfg.KernelSize-1)]...)
		for tIdx := 0; tIdx < cfg.Tokens; tIdx++ {
			series = append(series, input[tIdx*cfg.Channels+c])
		}
		for tIdx := 0; tIdx < cfg.Tokens; tIdx++ {
			var conv float64
			for k := 0; k < cfg.KernelSize; k++ {
				conv += float64(series[tIdx+k]) * float64(weight[c*cfg.KernelSize+k])
			}
			conv += float64(bias[c])
			c32 := float32(conv)
			want := c32 * float32(1.0/(1.0+math.Exp(-float64(c32))))
			idx := tIdx*cfg.Channels + c
			if diff := math.Abs(float64(got[idx] - want)); diff > 1e-6 {
				t.Fatalf("token %d ch %d: got %v want %v", tIdx, c, got[idx], want)
			}
		}

		// Final convState must hold the last (KernelSize-1) samples of series.
		wantState := series[len(series)-(cfg.KernelSize-1):]
		gotState := nextState[c*(cfg.KernelSize-1) : (c+1)*(cfg.KernelSize-1)]
		for k := range wantState {
			if gotState[k] != wantState[k] {
				t.Fatalf("state ch %d tap %d: got %v want %v", c, k, gotState[k], wantState[k])
			}
		}
	}
}

func TestB25FusedGDNConvSiLUKernelSizeOneAndValidation(t *testing.T) {
	out, state, _, err := FusedGDNConvSiLUPrework(GDNConvSiLUConfig{
		Tokens:     1,
		Channels:   2,
		KernelSize: 1,
	}, []float32{2.0, -1.0}, nil, []float32{0.5, 1.5}, nil)
	if err != nil {
		t.Fatalf("KernelSize=1 failed: %v", err)
	}
	if len(state) != 0 {
		t.Fatalf("expected empty state for KernelSize=1, got len %d", len(state))
	}
	want0 := float32(1.0) * sigmoidF32(1.0)
	if math.Abs(float64(out[0]-want0)) > 1e-6 {
		t.Fatalf("got %v want %v", out[0], want0)
	}

	if _, _, _, err := FusedGDNConvSiLUPrework(GDNConvSiLUConfig{
		Tokens:     1,
		Channels:   2,
		KernelSize: 4,
	}, []float32{1.0, 2.0}, []float32{0.0}, make([]float32, 8), nil); err == nil {
		t.Fatal("expected error for mismatched convState length")
	}
}
