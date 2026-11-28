//go:build cuda && cgo

// SPDX-License-Identifier: MIT

package compute

/*
#include <stdint.h>
#include "cuda_backend.h"

int fak_dfly2_sparse_mla_fwd_f32(
    const float *q, const float *kv, const int32_t *indices,
    const float *sink, float *out, float *lse,
    int batch, int seq_len, int seq_len_kv, int heads,
    int dim, int tail_dim, int top_k, double sm_scale_log2);
*/
import "C"

import (
	"fmt"
	"math"
	"sort"
	"testing"
	"time"
	"unsafe"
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
	smScaleLog2 := (1.0 / math.Sqrt(float64(totalDim))) * math.Log2E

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

		// Allocate max-size KV once per context length on device.
		kvHost := make([]float32, ctxLen*totalDim)
		for i := range kvHost {
			kvHost[i] = float32((i%19)-9) * 0.01
		}
		dkv := C.fcuda_malloc(C.size_t(len(kvHost) * 4))
		if dkv == nil {
			t.Fatalf("ctx=%d: fcuda_malloc kv failed", ctxLen)
		}
		if st := C.fcuda_h2d_checked(dkv, unsafe.Pointer(&kvHost[0]), C.size_t(len(kvHost)*4)); st != 0 {
			C.fcuda_free(dkv)
			t.Fatalf("ctx=%d: fcuda_h2d_checked kv failed (%d)", ctxLen, int(st))
		}

		sinkHost := make([]float32, heads)
		dsink := C.fcuda_malloc(C.size_t(len(sinkHost) * 4))
		if dsink == nil {
			C.fcuda_free(dkv)
			t.Fatalf("ctx=%d: fcuda_malloc sink failed", ctxLen)
		}
		if st := C.fcuda_h2d_checked(dsink, unsafe.Pointer(&sinkHost[0]), C.size_t(len(sinkHost)*4)); st != 0 {
			C.fcuda_free(dsink)
			C.fcuda_free(dkv)
			t.Fatalf("ctx=%d: fcuda_h2d_checked sink failed (%d)", ctxLen, int(st))
		}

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

			cudaMu.Lock()
			dq := C.fcuda_malloc(C.size_t(len(qHost) * 4))
			didx := C.fcuda_malloc(C.size_t(len(idxHost) * 4))
			dout := C.fcuda_malloc(C.size_t(arm.seqLen * heads * dim * 4))
			dlse := C.fcuda_malloc(C.size_t(arm.seqLen * heads * 4))
			if dq == nil || didx == nil || dout == nil || dlse == nil {
				if dq != nil {
					C.fcuda_free(dq)
				}
				if didx != nil {
					C.fcuda_free(didx)
				}
				if dout != nil {
					C.fcuda_free(dout)
				}
				if dlse != nil {
					C.fcuda_free(dlse)
				}
				cudaMu.Unlock()
				C.fcuda_free(dsink)
				C.fcuda_free(dkv)
				t.Fatalf("ctx=%d arm=%s: fcuda_malloc failed", ctxLen, arm.name)
			}
			if st := C.fcuda_h2d_checked(dq, unsafe.Pointer(&qHost[0]), C.size_t(len(qHost)*4)); st != 0 {
				cudaMu.Unlock()
				t.Fatalf("ctx=%d arm=%s: h2d q failed (%d)", ctxLen, arm.name, int(st))
			}
			if st := C.fcuda_h2d_checked(didx, unsafe.Pointer(&idxHost[0]), C.size_t(len(idxHost)*4)); st != 0 {
				cudaMu.Unlock()
				t.Fatalf("ctx=%d arm=%s: h2d idx failed (%d)", ctxLen, arm.name, int(st))
			}

			runOnce := func() error {
				for l := 0; l < arm.launches; l++ {
					st := C.fak_dfly2_sparse_mla_fwd_f32(
						(*C.float)(dq), (*C.float)(dkv), (*C.int32_t)(didx), (*C.float)(dsink),
						(*C.float)(dout), (*C.float)(dlse),
						1, C.int(arm.seqLen), C.int(ctxLen), C.int(heads),
						C.int(dim), C.int(tailDim), C.int(arm.topK), C.double(smScaleLog2),
					)
					if st != 0 {
						return fmt.Errorf("kernel error %d", int(st))
					}
				}
				return nil
			}

			for w := 0; w < warmup; w++ {
				if err := runOnce(); err != nil {
					cudaMu.Unlock()
					t.Fatalf("ctx=%d arm=%s warmup: %v", ctxLen, arm.name, err)
				}
			}

			samplesUS := make([]float64, iters)
			for it := 0; it < iters; it++ {
				t0 := time.Now()
				if err := runOnce(); err != nil {
					cudaMu.Unlock()
					t.Fatalf("ctx=%d arm=%s iter=%d: %v", ctxLen, arm.name, it, err)
				}
				samplesUS[it] = float64(time.Since(t0).Nanoseconds()) / 1000.0
			}

			C.fcuda_free(dlse)
			C.fcuda_free(dout)
			C.fcuda_free(didx)
			C.fcuda_free(dq)
			cudaMu.Unlock()

			sort.Float64s(samplesUS)
			p50 := samplesUS[len(samplesUS)/2]
			p90 := samplesUS[(len(samplesUS)*9)/10]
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

		C.fcuda_free(dsink)
		C.fcuda_free(dkv)
	}
}
