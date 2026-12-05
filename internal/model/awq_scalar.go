package model

import (
	"math"
	"unsafe"
)

const (
	awqTierScalar = iota
	awqTierAVX2
	awqTierAVX512
)

const zeroPoint = 8 // symmetric 4-bit zero-point

// awqDequantRowScalar is the scalar reference implementation for AWQ dequantization.
func awqDequantRowScalar(dst []float32, scale float32, src *byte, n int) {
	srcSlice := unsafe.Slice(src, (n+1)/2)

	for i := 0; i < n/2; i++ {
		b := srcSlice[i]
		lo, hi := unpack4bit(b)
		dst[i*2] = scale * float32(int16(lo)-zeroPoint)
		dst[i*2+1] = scale * float32(int16(hi)-zeroPoint)
	}
}

func awqDotProductScalar(src *byte, scale float32, x *float32, n int) float32 {
	srcSlice := unsafe.Slice(src, (n+1)/2)
	xSlice := unsafe.Slice(x, n)

	var acc float32
	for i := 0; i < n/2; i++ {
		b := srcSlice[i]
		lo, hi := unpack4bit(b)
		acc += scale * float32(int16(lo)-zeroPoint) * xSlice[i*2]
		acc += scale * float32(int16(hi)-zeroPoint) * xSlice[i*2+1]
	}
	return acc
}

// cosineSimilarity computes cosine similarity between two float32 vectors.
func cosineSimilarity(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}

	var dot, normA, normB float32
	for i := range a {
		ai, bi := a[i], b[i]
		dot += ai * bi
		normA += ai * ai
		normB += bi * bi
	}

	if normA == 0 || normB == 0 {
		return 0
	}

	return dot / (float32(math.Sqrt(float64(normA))) * float32(math.Sqrt(float64(normB))))
}
