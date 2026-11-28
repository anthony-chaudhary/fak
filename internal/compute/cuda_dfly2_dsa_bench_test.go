//go:build cuda && cgo

// SPDX-License-Identifier: MIT

package compute

import (
	"fmt"
	"testing"
)

// fak-test:runtime integration est=15s lane=optin
func TestDFly2SpecDecHardwareComparison(t *testing.T) {
	be := cudaGDNBackend(t)
	t.Cleanup(be.Recycle)

	const (
		heads    = 8
		dim      = DFly2DSALatentDim
		tailDim  = DFly2DSARoPEDim
		totalDim = dim + tailDim
		blockLen = 6
		warmup   = 2
		iters    = 10
	)

	type benchArm struct {
		name        string
		seqLen      int
		launches    int
		topK        int
		draftKVRawB int64
	}

	ctxLens := []int{1024, 4096, 16384, 32768}
	t.Logf("[HW-WITNESSED] device=%s heads=%d dim=%d tail_dim=%d block_len=%d warmup=%d iters=%d",
		be.Name(), heads, dim, tailDim, blockLen, warmup, iters)

	for _, ctxLen := range ctxLens {
		topK2K := min(2048, ctxLen)
		arms := []benchArm{
			{name: "DFly2-DSV41(topK=640)", seqLen: blockLen, launches: 1, topK: 640, draftKVRawB: 0},
			{name: "DFly2-2K(topK=2048)", seqLen: blockLen, launches: 1, topK: topK2K, draftKVRawB: 0},
			{name: "DSpark(window=128)", seqLen: blockLen, launches: 1, topK: 128, draftKVRawB: int64(128 * totalDim * 4)},
			{name: "DFlash-Dense(full-ctx)", seqLen: blockLen, launches: 1, topK: ctxLen, draftKVRawB: int64(ctxLen * totalDim * 4)},
			{name: "MTP-6-Serial(6x1)", seqLen: 1, launches: blockLen, topK: 640, draftKVRawB: 0},
		}

		kvHost := make([]float32, ctxLen*totalDim)
		for i := range kvHost {
			kvHost[i] = float32((i%19)-9) * 0.01
		}
		sinkHost := make([]float32, heads)

		var dflashP50 float64
		for _, arm := range arms {
			qHost := make([]float32, arm.seqLen*heads*totalDim)
			for i := range qHost {
				qHost[i] = float32((i%13)-6) * 0.02
			}
			idxHost := make([]int32, arm.seqLen*arm.topK)
			stride := max(1, ctxLen/arm.topK)
			for s := 0; s < arm.seqLen; s++ {
				for k := 0; k < arm.topK; k++ {
					idxHost[s*arm.topK+k] = int32((k*stride + s) % ctxLen)
				}
			}

			cfg := DFly2SparseMLAConfig{
				Batch:    1,
				SeqLen:   arm.seqLen,
				SeqLenKV: ctxLen,
				Heads:    heads,
				Dim:      dim,
				TailDim:  tailDim,
				TopK:     arm.topK,
			}
			p50, p90, err := BenchmarkCUDADFly2SparseMLAStep(be, qHost, kvHost, idxHost, sinkHost, cfg, arm.launches, warmup, iters)
			if err != nil {
				t.Fatalf("ctx=%d arm=%s: %v", ctxLen, arm.name, err)
			}
			if arm.name == "DFlash-Dense(full-ctx)" {
				dflashP50 = p50
			}
			speedup := ""
			if dflashP50 > 0 {
				speedup = fmt.Sprintf("%.2fx_vs_dflash", dflashP50/p50)
			}
			t.Logf("H2H ctx=%d arm=%-24s p50_us=%.1f p90_us=%.1f draft_kv_bytes=%d %s",
				ctxLen, arm.name, p50, p90, arm.draftKVRawB, speedup)
		}
	}
}
