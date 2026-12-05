package model

import (
	"errors"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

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
