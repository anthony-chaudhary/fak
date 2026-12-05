package model

import (
	"math/rand"
	"testing"
)

func buildQ4KExpertBench(rng *rand.Rand, out, in int) *q4kTensor {
	nblk := in / qkK
	raw := make([]byte, out*nblk*q4kBlockBytes)
	blk := make([]byte, q4kBlockBytes)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			randQ4KBlock(rng, blk)
			off := (o*nblk + b) * q4kBlockBytes
			copy(raw[off:off+q4kBlockBytes], blk)
		}
	}
	return quantizeQ4KFromRaw(raw, out, in)
}

func benchGLMExpertDispatch(b *testing.B, K, MI, H int, batched bool) {
	rng := rand.New(rand.NewSource(11))
	x := make([]float32, H)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	weightGiB := float64(K*MI*H/qkK*q4kBlockBytes) / (1 << 30)
	if batched {
		big := buildQ4KExpertBench(rng, K*MI, H)
		y := make([]float32, K*MI)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			q4kMatRowsInto(big, x, y)
		}
	} else {
		gates := make([]*q4kTensor, K)
		for e := range gates {
			gates[e] = buildQ4KExpertBench(rng, MI, H)
		}
		y := make([]float32, MI)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			for _, g := range gates {
				q4kMatRowsInto(g, x, y)
			}
		}
	}
	b.ReportMetric(weightGiB, "weightGiB")
}

func BenchmarkGLMExpertDispatchLooped(b *testing.B) { benchGLMExpertDispatch(b, 8, 1536, 5120, false) }

func BenchmarkGLMExpertDispatchBatched(b *testing.B) { benchGLMExpertDispatch(b, 8, 1536, 5120, true) }
