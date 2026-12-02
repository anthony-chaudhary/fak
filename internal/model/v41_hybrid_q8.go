package model

import (
	"errors"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// v41_hybrid_q8.go: the q8 integer-exact activation contract shared by the host hybrid
// router and the device q8 MMID path (ticket ds41-hybrid-routing-20261202). The contract is
// the hostiq q8_K quantizer, hostiq.QuantizeQ8K, and nothing else:
//
//   - activations are split into blocks of v41Q8BlockSize (256) floats;
//   - per block, scale = -127/maxv where maxv is the signed value of the first largest |x_i|,
//     q_i = clamp(RoundToEven(scale*x_i), -127, 127), D = 1/scale; an all-zero block has D = 0;
//   - weight x activation products are exact integer sums per block, and the float combine
//     (block scale * integer sum) is accumulated in block order.
//
// v41QuantizeRowQ8 delegates to hostiq.QuantizeQ8K so the host hybrid path, the hostiq CPU
// kernels, and the CUDA q8c witness share one rounding rule (scale sign, RNE ties, clamp).
// This is a numerics contract change: hybrid mode has its own greedy shas and is KL-gated
// against the current device path, not pinned to it.

const v41Q8BlockSize = 256

// v41Q8Row is one quantized activation row: len(Scales) == len(Quants)/v41Q8BlockSize.
type v41Q8Row struct {
	Scales []float32
	Quants []int8
}

var errV41Q8Width = errors.New("q8 row width must be a positive multiple of 256")

// v41QuantizeRowQ8 quantizes one f32 row under the q8 contract (hostiq.QuantizeQ8K).
func v41QuantizeRowQ8(x []float32) (v41Q8Row, error) {
	if len(x) == 0 || len(x)%v41Q8BlockSize != 0 {
		return v41Q8Row{}, errV41Q8Width
	}
	nb := len(x) / v41Q8BlockSize
	blocks := make([]hostiq.Q8KBlock, nb)
	if err := hostiq.QuantizeQ8K(blocks, x); err != nil {
		return v41Q8Row{}, err
	}
	row := v41Q8Row{Scales: make([]float32, nb), Quants: make([]int8, len(x))}
	for b := range blocks {
		row.Scales[b] = blocks[b].D
		copy(row.Quants[b*v41Q8BlockSize:(b+1)*v41Q8BlockSize], blocks[b].Qs[:])
	}
	return row, nil
}

// v41EnvIsOne reports whether an environment variable is exactly "1" after trimming.
func v41EnvIsOne(name string) bool {
	return strings.TrimSpace(os.Getenv(name)) == "1"
}
