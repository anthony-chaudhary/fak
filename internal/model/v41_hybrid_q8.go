package model

import (
	"errors"
	"math"
	"os"
	"strings"
)

// v41_hybrid_q8.go: the q8 integer-exact activation contract shared by the host hybrid
// router and the device q8 MMID path (ticket ds41-hybrid-routing-20261202). The contract:
//
//   - activations are split into blocks of v41Q8BlockSize (256) floats;
//   - per block, amax = max|x_i|, d = amax/127 (float32), inv = 127/amax, and
//     q_i = clamp(roundHalfAway(x_i*inv), -127, 127); an all-zero block has d = 0 and q = 0;
//   - weight x activation products are exact integer sums per block, and the float combine
//     (block scale * integer sum) is accumulated in block order.
//
// Rounding is half-away-from-zero and every float32 step is explicit, so the CPU and GPU
// implementations agree bit for bit. This is a numerics contract change: hybrid mode has
// its own greedy shas and is KL-gated against the current device path, not pinned to it.

const v41Q8BlockSize = 256

// v41Q8Row is one quantized activation row: len(Scales) == len(Quants)/v41Q8BlockSize.
type v41Q8Row struct {
	Scales []float32
	Quants []int8
}

var errV41Q8Width = errors.New("q8 row width must be a positive multiple of 256")

// v41QuantizeRowQ8 quantizes one f32 row under the q8 contract.
func v41QuantizeRowQ8(x []float32) (v41Q8Row, error) {
	if len(x) == 0 || len(x)%v41Q8BlockSize != 0 {
		return v41Q8Row{}, errV41Q8Width
	}
	nb := len(x) / v41Q8BlockSize
	row := v41Q8Row{Scales: make([]float32, nb), Quants: make([]int8, len(x))}
	for b := 0; b < nb; b++ {
		blk := x[b*v41Q8BlockSize : (b+1)*v41Q8BlockSize]
		var amax float32
		for _, v := range blk {
			a := float32(math.Abs(float64(v)))
			if a > amax {
				amax = a
			}
		}
		if amax == 0 {
			continue
		}
		row.Scales[b] = float32(amax / 127)
		inv := float32(127 / amax)
		q := row.Quants[b*v41Q8BlockSize : (b+1)*v41Q8BlockSize]
		for i, v := range blk {
			q[i] = int8(v41Q8Round(float32(v * inv)))
		}
	}
	return row, nil
}

// v41Q8Round rounds half away from zero and clamps to the int8 range the contract uses.
func v41Q8Round(v float32) float64 {
	r := math.Round(float64(v))
	if r > 127 {
		return 127
	}
	if r < -127 {
		return -127
	}
	return r
}

// v41EnvIsOne reports whether an environment variable is exactly "1" after trimming.
func v41EnvIsOne(name string) bool {
	return strings.TrimSpace(os.Getenv(name)) == "1"
}
