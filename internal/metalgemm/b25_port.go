package metalgemm

import (
	"fmt"
	"math"
)

// GDNConvSiLUConfig configures the causal depthwise 1D convolution + SiLU
// prework fused into the GDN recurrence prologue.
type GDNConvSiLUConfig struct {
	Tokens     int
	Channels   int
	KernelSize int
}

// GDNConvSiLUReceipt summarizes one fused GDN conv+SiLU prework pass.
type GDNConvSiLUReceipt struct {
	Tokens              int
	Channels            int
	KernelSize          int
	SavedLaunches       int
	EliminatedDRAMBytes int64
}

// FusedGDNConvSiLUPrework executes causal depthwise 1D convolution followed by
// SiLU in a single prework pass without materializing the intermediate
// unactivated convolution tensor to memory.
//
// Layout conventions:
//   - input: [Tokens][Channels]
//   - convState: [Channels][KernelSize-1] (oldest-to-newest history per channel)
//   - weight: [Channels][KernelSize]
//   - bias: optional [Channels] (may be nil)
func FusedGDNConvSiLUPrework(
	cfg GDNConvSiLUConfig,
	input, convState, weight, bias []float32,
) ([]float32, []float32, GDNConvSiLUReceipt, error) {
	var receipt GDNConvSiLUReceipt

	if cfg.Tokens <= 0 || cfg.Channels <= 0 || cfg.KernelSize <= 0 {
		return nil, nil, receipt, fmt.Errorf("metalgemm: gdn conv+silu dims must be positive: tokens=%d channels=%d kernel=%d",
			cfg.Tokens, cfg.Channels, cfg.KernelSize)
	}
	if len(input) != cfg.Tokens*cfg.Channels {
		return nil, nil, receipt, fmt.Errorf("metalgemm: gdn conv+silu input len %d != %d", len(input), cfg.Tokens*cfg.Channels)
	}
	stateWidth := cfg.KernelSize - 1
	if len(convState) != cfg.Channels*stateWidth {
		return nil, nil, receipt, fmt.Errorf("metalgemm: gdn conv+silu convState len %d != %d", len(convState), cfg.Channels*stateWidth)
	}
	if len(weight) != cfg.Channels*cfg.KernelSize {
		return nil, nil, receipt, fmt.Errorf("metalgemm: gdn conv+silu weight len %d != %d", len(weight), cfg.Channels*cfg.KernelSize)
	}
	if bias != nil && len(bias) != cfg.Channels {
		return nil, nil, receipt, fmt.Errorf("metalgemm: gdn conv+silu bias len %d != %d", len(bias), cfg.Channels)
	}

	out := make([]float32, cfg.Tokens*cfg.Channels)
	nextState := append([]float32(nil), convState...)

	for t := 0; t < cfg.Tokens; t++ {
		inBase := t * cfg.Channels
		for c := 0; c < cfg.Channels; c++ {
			x := input[inBase+c]
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				return nil, nil, receipt, fmt.Errorf("metalgemm: non-finite gdn conv+silu input at index %d", inBase+c)
			}

			wBase := c * cfg.KernelSize
			sBase := c * stateWidth
			var acc float64
			for k := 0; k < stateWidth; k++ {
				acc += float64(nextState[sBase+k]) * float64(weight[wBase+k])
			}
			acc += float64(x) * float64(weight[wBase+stateWidth])
			if bias != nil {
				acc += float64(bias[c])
			}

			if stateWidth > 0 {
				copy(nextState[sBase:sBase+stateWidth-1], nextState[sBase+1:sBase+stateWidth])
				nextState[sBase+stateWidth-1] = x
			}

			val := float32(acc)
			out[inBase+c] = val * sigmoidF32(val)
		}
	}

	receipt = GDNConvSiLUReceipt{
		Tokens:              cfg.Tokens,
		Channels:            cfg.Channels,
		KernelSize:          cfg.KernelSize,
		SavedLaunches:       1,
		EliminatedDRAMBytes: int64(cfg.Tokens*cfg.Channels) * 4 * 2,
	}
	return out, nextState, receipt, nil
}
