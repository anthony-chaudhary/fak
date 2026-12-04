//go:build cuda

package model

import (
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestMiniMaxM4CUDATinyParity(t *testing.T) {
	be, ok := compute.Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered")
	}
	if _, ok := be.(msa2CUDABackend); !ok {
		t.Fatalf("cuda backend does not implement msa2CUDABackend")
	}
	m, prompt := buildMiniMaxM4Fixture(t, 2, 4, 2)
	sCPU := &Session{M: m, Cache: NewKVCache(m.Cfg)}
	lCPU := sCPU.Prefill(prompt)

	sGPU := &Session{M: m, Cache: NewKVCache(m.Cfg), Backend: be}
	lGPU := sGPU.Prefill(prompt)
	if diff := maxAbsDiffF32(lCPU, lGPU); diff > 1e-3 {
		t.Fatalf("CUDA vs CPU tiny M4 parity maxAbsDiff = %g > 1e-3", diff)
	}
	t.Logf("TestMiniMaxM4CUDATinyParity PASS: maxAbsDiff=%g tier=%s class=%s", maxAbsDiffF32(lCPU, lGPU), be.Tier(), be.Class())
}

func TestMiniMaxM4CUDARealDimsMSA2(t *testing.T) {
	be, ok := compute.Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered")
	}
	msa2BE, ok := be.(msa2CUDABackend)
	if !ok {
		t.Fatalf("cuda backend does not implement msa2CUDABackend")
	}

	const (
		nHeads    = 128
		headDim   = 256
		rotaryDim = 64
		vDim      = 192
		blockSize = 16
		topK      = 128
		nAdmitted = topK * blockSize
		seqLen    = 4096
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	q := make([]float32, nHeads*headDim)
	for i := range q {
		q[i] = float32(math.Sin(float64(i)*0.013)) * 0.1
	}
	sharedKV := make([]float32, seqLen*headDim)
	for i := range sharedKV {
		sharedKV[i] = float32(math.Cos(float64(i)*0.007)) * 0.1
	}
	admitted := make([]int, nAdmitted)
	for i := 0; i < nAdmitted; i++ {
		admitted[i] = i * 2
	}

	// CPU reference
	cpuOut := make([]float32, nHeads*vDim)
	for h := 0; h < nHeads; h++ {
		qh := q[h*headDim : (h+1)*headDim]
		scores := make([]float32, nAdmitted)
		for i, kp := range admitted {
			scores[i] = dot(qh, sharedKV[kp*headDim:(kp+1)*headDim]) * scale
		}
		softmaxInPlace(scores)
		o := cpuOut[h*vDim : (h+1)*vDim]
		for i, kp := range admitted {
			saxpy(o, sharedKV[kp*headDim+rotaryDim:kp*headDim+rotaryDim+vDim], scores[i])
		}
	}

	// Warmup + timed CUDA calls
	if _, err := msa2BE.MSA2SparseMQAAttn(q, sharedKV, admitted, nHeads, headDim, rotaryDim, vDim, scale); err != nil {
		t.Fatal(err)
	}
	const iters = 10
	start := time.Now()
	var gpuOut []float32
	for i := 0; i < iters; i++ {
		var err error
		gpuOut, err = msa2BE.MSA2SparseMQAAttn(q, sharedKV, admitted, nHeads, headDim, rotaryDim, vDim, scale)
		if err != nil {
			t.Fatal(err)
		}
	}
	elapsed := time.Since(start) / iters
	diff := maxAbsDiffF32(cpuOut, gpuOut)
	if diff > 1e-3 {
		t.Fatalf("real-dims M4 MSA2 CUDA vs CPU maxAbsDiff = %g > 1e-3", diff)
	}
	t.Logf("TestMiniMaxM4CUDARealDimsMSA2 PASS: seq=%d Hq=%d dh=%d vdim=%d admitted=%d mean_wall=%s maxAbsDiff=%g",
		seqLen, nHeads, headDim, vDim, nAdmitted, elapsed, diff)
}

func TestMiniMaxM4CUDAMFlashKVOffload(t *testing.T) {
	be, ok := compute.Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered")
	}
	msa2BE, ok := be.(msa2CUDABackend)
	if !ok {
		t.Fatalf("cuda backend does not implement msa2CUDABackend")
	}
	tmp := filepath.Join(t.TempDir(), "mflashkv_cuda.bin")
	store, err := NewMFlashKVStore(tmp, 1, 16, 256, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	const nBlocks = 128
	for b := 0; b < nBlocks; b++ {
		blk := make([]byte, 4096)
		for i := range blk {
			blk[i] = byte((b*31 + i) & 0xff)
		}
		if err := store.PutBlock(0, b, blk); err != nil {
			t.Fatal(err)
		}
	}
	ids := make([]int, nBlocks)
	for i := range ids {
		ids[i] = i
	}
	start := time.Now()
	if err := store.Prefetch(0, ids); err != nil {
		t.Fatal(err)
	}
	prefetchDur := time.Since(start)
	for _, b := range ids {
		if _, err := store.GetBlock(0, b); err != nil {
			t.Fatal(err)
		}
	}
	st := store.Stats()
	if st.Hits != nBlocks || st.SSDReads != nBlocks || st.BytesRead != nBlocks*4096 {
		t.Fatalf("unexpected MFlashKV stats: %+v", st)
	}
	_ = msa2BE
	t.Logf("TestMiniMaxM4CUDAMFlashKVOffload PASS: %d blocks (512 KiB, 4 KiB/page) prefetched in %s, hits=%d",
		nBlocks, prefetchDur, st.Hits)
}
