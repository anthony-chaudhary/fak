//go:build cuda && cgo

// SPDX-License-Identifier: MIT

package compute

import (
	"math"
	"testing"
	"time"
)

// fak-test:runtime integration est=2s lane=optin
func TestDFly2DSACUDAPhysicalParity(t *testing.T) {
	be := cudaGDNBackend(t)
	t.Cleanup(be.Recycle)
	if !CUDADFly2Available() {
		t.Fatal("CUDADFly2Available() = false on cuda+cgo build")
	}

	// 1. Lightning Indexer Logits parity on physical CUDA silicon.
	idxCfg := DFly2LightningIndexerConfig{
		QueryLen: 4,
		KeyLen:   32,
		Heads:    8,
		IndexDim: 64,
	}
	qIdx := make([]float32, idxCfg.QueryLen*idxCfg.Heads*idxCfg.IndexDim)
	kIdx := make([]float32, idxCfg.KeyLen*idxCfg.IndexDim)
	wIdx := make([]float32, idxCfg.QueryLen*idxCfg.Heads)
	for i := range qIdx {
		qIdx[i] = float32((i%17)-8) * 0.1
	}
	for i := range kIdx {
		kIdx[i] = float32((i%19)-9) * 0.1
	}
	for i := range wIdx {
		wIdx[i] = float32((i%7)-2) * 0.15
	}
	keyStarts := []int32{0, 2, 4, 8}
	keyEnds := []int32{16, 24, 28, 32}

	wantLogits, err := DFly2LightningIndexerLogits(qIdx, kIdx, wIdx, keyStarts, keyEnds, idxCfg)
	if err != nil {
		t.Fatalf("host DFly2LightningIndexerLogits: %v", err)
	}
	t0 := time.Now()
	gotLogits, err := CUDADFly2LightningIndexerLogits(be, qIdx, kIdx, wIdx, keyStarts, keyEnds, idxCfg)
	idxDur := time.Since(t0)
	if err != nil {
		t.Fatalf("CUDADFly2LightningIndexerLogits: %v", err)
	}
	if len(gotLogits) != len(wantLogits) {
		t.Fatalf("logits len=%d, want %d", len(gotLogits), len(wantLogits))
	}
	var maxLogitDiff float64
	for i := range wantLogits {
		w, g := wantLogits[i], gotLogits[i]
		if math.IsInf(float64(w), -1) {
			if !math.IsInf(float64(g), -1) {
				t.Fatalf("logits[%d]=%v, want -Inf", i, g)
			}
			continue
		}
		d := math.Abs(float64(w - g))
		if d > maxLogitDiff {
			maxLogitDiff = d
		}
	}
	if maxLogitDiff > 1e-4 {
		t.Fatalf("lightning indexer maxAbsDiff=%g > 1e-4", maxLogitDiff)
	}

	// 2. Sparse MLA Forward parity on physical CUDA silicon (D=512, D_tail=64).
	mlaCfg := DFly2SparseMLAConfig{
		Batch:    2,
		SeqLen:   3,
		SeqLenKV: 24,
		Heads:    4,
		Dim:      DFly2DSALatentDim,
		TailDim:  DFly2DSARoPEDim,
		TopK:     12,
	}
	totalDim := mlaCfg.Dim + mlaCfg.TailDim
	qMLA := make([]float32, mlaCfg.Batch*mlaCfg.SeqLen*mlaCfg.Heads*totalDim)
	kvMLA := make([]float32, mlaCfg.Batch*mlaCfg.SeqLenKV*totalDim)
	for i := range qMLA {
		qMLA[i] = float32((i%13)-6) * 0.05
	}
	for i := range kvMLA {
		kvMLA[i] = float32((i%11)-5) * 0.05
	}
	indices := make([]int32, mlaCfg.Batch*mlaCfg.SeqLen*mlaCfg.TopK)
	for row := 0; row < mlaCfg.Batch*mlaCfg.SeqLen; row++ {
		for k := 0; k < mlaCfg.TopK; k++ {
			if k >= 9 {
				indices[row*mlaCfg.TopK+k] = -1
			} else {
				indices[row*mlaCfg.TopK+k] = int32((row*3 + k*2) % mlaCfg.SeqLenKV)
			}
		}
	}
	sink := []float32{0.1, -0.2, 0.35, 0.0}

	wantOut, wantLSE, err := DFly2SparseMLAFwd(qMLA, kvMLA, indices, sink, mlaCfg)
	if err != nil {
		t.Fatalf("host DFly2SparseMLAFwd: %v", err)
	}
	t1 := time.Now()
	gotOut, gotLSE, err := CUDADFly2SparseMLAFwd(be, qMLA, kvMLA, indices, sink, mlaCfg)
	mlaDur := time.Since(t1)
	if err != nil {
		t.Fatalf("CUDADFly2SparseMLAFwd: %v", err)
	}
	var maxOutDiff, maxLSEDiff float64
	for i := range wantOut {
		d := math.Abs(float64(wantOut[i] - gotOut[i]))
		if d > maxOutDiff {
			maxOutDiff = d
		}
	}
	for i := range wantLSE {
		d := math.Abs(float64(wantLSE[i] - gotLSE[i]))
		if d > maxLSEDiff {
			maxLSEDiff = d
		}
	}
	if maxOutDiff > 1e-4 || maxLSEDiff > 1e-4 {
		t.Fatalf("sparse mla parity failed: maxOutDiff=%g maxLSEDiff=%g", maxOutDiff, maxLSEDiff)
	}
	t.Logf("[HW-WITNESSED] device=%s lightning_indexer_max_diff=%g (%v) sparse_mla_max_out_diff=%g max_lse_diff=%g (%v)",
		be.Name(), maxLogitDiff, idxDur, maxOutDiff, maxLSEDiff, mlaDur)
}
