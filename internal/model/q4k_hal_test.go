package model

import (
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func buildRawQ4K(t *testing.T, out, in, seed int) []byte {
	t.Helper()
	if in%qkK != 0 {
		t.Fatalf("in=%d not a multiple of %d", in, qkK)
	}
	nblk := in / qkK
	raw := make([]byte, out*nblk*q4kBlockBytes)
	rng := rand.New(rand.NewSource(int64(seed)))
	for b := 0; b < out*nblk; b++ {
		randQ4KBlock(rng, raw[b*q4kBlockBytes:(b+1)*q4kBlockBytes])
	}
	return raw
}

func TestCPURefQ4KMatMulIsReference(t *testing.T) {
	const out, in = 6, 512 // in = 2 super-blocks
	raw := buildRawQ4K(t, out, in, 1)
	qt := quantizeQ4KFromRaw(raw, out, in)

	x := make([]float32, in)
	rng := rand.New(rand.NewSource(99))
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}

	yRef := make([]float32, out)
	q4kMatRowsRange(qt, x, yRef, 0, out)

	be := compute.Default()
	wt := compute.NewQ4K(be, []int{out, in}, raw)
	xt := be.Upload(compute.NewF32(be, []int{in}, x), compute.F32)
	yBE := be.Read(be.MatMul(wt, xt))

	if len(yBE) != out {
		t.Fatalf("cpu-ref Q4_K MatMul len %d, want %d", len(yBE), out)
	}
	for o := 0; o < out; o++ {
		if yBE[o] != yRef[o] {
			t.Fatalf("cpu-ref Q4_K MatMul not Reference at row %d: %v != model f32 %v", o, yBE[o], yRef[o])
		}
	}

	const P = 3
	X := make([]float32, P*in)
	for t2 := 0; t2 < P; t2++ {
		copy(X[t2*in:], x) // same row thrice — every batched row must reproduce yRef
	}
	Xt := be.Upload(compute.NewF32(be, []int{P, in}, X), compute.F32)
	YB := be.Read(be.BatchedMatMul(wt, Xt, P))
	for t2 := 0; t2 < P; t2++ {
		for o := 0; o < out; o++ {
			if YB[t2*out+o] != yRef[o] {
				t.Fatalf("cpu-ref Q4_K BatchedMatMul[%d,%d]=%v != MatMul %v", t2, o, YB[t2*out+o], yRef[o])
			}
		}
	}
}

func TestGLMDsaWeightHALServesQ4K(t *testing.T) {
	const out, in = 8, 256
	raw := buildRawQ4K(t, out, in, 7)
	qt := quantizeQ4KFromRaw(raw, out, in)

	be := compute.Default()
	m := &Model{q4kw: map[string]*q4kTensor{"w": qt}}
	s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}

	x := make([]float32, in)
	rng := rand.New(rand.NewSource(123))
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}

	yHost := make([]float32, out)
	q4kMatRowsRange(qt, x, yHost, 0, out)

	wt := s.glmDsaWeightHAL("w", out, in)
	if wt.Dtype != compute.Q4_K {
		t.Fatalf("glmDsaWeightHAL staged dtype %v, want Q4_K", wt.Dtype)
	}
	xt := be.Upload(compute.NewF32(be, []int{in}, x), compute.F32)
	yBE := be.Read(be.MatMul(wt, xt))
	if len(yBE) != out {
		t.Fatalf("staged Q4_K MatMul len %d, want %d", len(yBE), out)
	}
	for o := 0; o < out; o++ {
		if yBE[o] != yHost[o] {
			t.Fatalf("glmDsaWeightHAL Q4_K MatMul[%d]=%v != host q4kMatRows %v", o, yBE[o], yHost[o])
		}
	}

	if _, ok := s.halW["q4k:w"]; !ok {
		t.Errorf("glmDsaWeightHAL did not cache the staged Q4_K weight under q4k:w")
	}
}
