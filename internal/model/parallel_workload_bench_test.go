package model

import (
	"fmt"
	"testing"
)

var f32DecodeMatRowsSink []float32

func BenchmarkF32DecodeMatRowsSmolLM2Shapes(b *testing.B) {
	shapes := []struct {
		name    string
		out, in int
	}{
		{name: "q_o_proj", out: 576, in: 576},
		{name: "k_v_proj", out: 192, in: 576},
		{name: "gate_up_proj", out: 1536, in: 576},
		{name: "down_proj", out: 576, in: 1536},
		{name: "lm_head", out: 49152, in: 576},
	}

	for _, shape := range shapes {
		b.Run(fmt.Sprintf("%s_%dx%d", shape.name, shape.out, shape.in), func(b *testing.B) {
			weights := make([]float32, shape.out*shape.in)
			input := make([]float32, shape.in)
			for i := range weights {
				weights[i] = float32((i%251)-125) / 251
			}
			for i := range input {
				input[i] = float32((i%127)-63) / 127
			}

			b.ReportAllocs()
			b.SetBytes(int64(len(weights)) * 4)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				f32DecodeMatRowsSink = parMatRows(weights, input, shape.out, shape.in)
			}
		})
	}
}
