//go:build cuda && cgo

// SPDX-License-Identifier: MIT

package compute

/*
#include <stdint.h>
#include "cuda_backend.h"

int fak_dfly2_lightning_indexer_logits_f32(
    const float *q, const float *k, const float *weights,
    const int32_t *key_starts, const int32_t *key_ends, float *logits,
    int query_len, int key_len, int heads, int index_dim);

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
	"time"
	"unsafe"
)

// CUDADFly2Available reports whether the CUDA DFly2 DSA kernels are compiled in.
func CUDADFly2Available() bool { return true }

// CUDADFly2LightningIndexerLogits executes the CUDA lightning indexer kernel on
// device 0 and returns row-major [QueryLen, KeyLen] logits.
func CUDADFly2LightningIndexerLogits(
	be *cudaBackend,
	q, k, weights []float32,
	keyStarts, keyEnds []int32,
	cfg DFly2LightningIndexerConfig,
) ([]float32, error) {
	if be == nil {
		return nil, fmt.Errorf("dfly2 dsa cuda: nil cudaBackend")
	}
	if _, err := DFly2LightningIndexerLogits(q[:0], k[:0], weights[:0], keyStarts[:0], keyEnds[:0], DFly2LightningIndexerConfig{Heads: cfg.Heads, IndexDim: cfg.IndexDim}); err != nil {
		return nil, err
	}
	total := cfg.QueryLen * cfg.KeyLen
	if total == 0 {
		return []float32{}, nil
	}

	cudaMu.Lock()
	defer cudaMu.Unlock()

	allocCopy := func(src unsafe.Pointer, bytes int) (unsafe.Pointer, error) {
		ptr := C.fcuda_malloc(C.size_t(bytes))
		if ptr == nil {
			return nil, fmt.Errorf("dfly2 dsa cuda: device malloc %d bytes failed", bytes)
		}
		if st := C.fcuda_h2d_checked(ptr, src, C.size_t(bytes)); st != 0 {
			C.fcuda_free(ptr)
			return nil, fmt.Errorf("dfly2 dsa cuda: H2D memcpy failed (%d)", int(st))
		}
		return ptr, nil
	}

	dq, err := allocCopy(unsafe.Pointer(&q[0]), len(q)*4)
	if err != nil {
		return nil, err
	}
	defer C.fcuda_free(dq)

	dk, err := allocCopy(unsafe.Pointer(&k[0]), len(k)*4)
	if err != nil {
		return nil, err
	}
	defer C.fcuda_free(dk)

	dw, err := allocCopy(unsafe.Pointer(&weights[0]), len(weights)*4)
	if err != nil {
		return nil, err
	}
	defer C.fcuda_free(dw)

	dks, err := allocCopy(unsafe.Pointer(&keyStarts[0]), len(keyStarts)*4)
	if err != nil {
		return nil, err
	}
	defer C.fcuda_free(dks)

	dke, err := allocCopy(unsafe.Pointer(&keyEnds[0]), len(keyEnds)*4)
	if err != nil {
		return nil, err
	}
	defer C.fcuda_free(dke)

	dlog := C.fcuda_malloc(C.size_t(total * 4))
	if dlog == nil {
		return nil, fmt.Errorf("dfly2 dsa cuda: device malloc logits failed")
	}
	defer C.fcuda_free(dlog)

	if st := C.fak_dfly2_lightning_indexer_logits_f32(
		(*C.float)(dq), (*C.float)(dk), (*C.float)(dw),
		(*C.int32_t)(dks), (*C.int32_t)(dke), (*C.float)(dlog),
		C.int(cfg.QueryLen), C.int(cfg.KeyLen), C.int(cfg.Heads), C.int(cfg.IndexDim),
	); st != 0 {
		return nil, fmt.Errorf("dfly2 dsa cuda: lightning indexer kernel error %d", int(st))
	}

	out := make([]float32, total)
	if st := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dlog, C.size_t(total*4)); st != 0 {
		return nil, fmt.Errorf("dfly2 dsa cuda: D2H memcpy failed (%d)", int(st))
	}
	return out, nil
}

// CUDADFly2SparseMLAFwd executes the CUDA sparse MLA forward kernel on device 0
// and returns [Batch, SeqLen, Heads, Dim] output and [Batch, SeqLen, Heads] LSE.
func CUDADFly2SparseMLAFwd(
	be *cudaBackend,
	q, kv []float32,
	indices []int32,
	sink []float32,
	cfg DFly2SparseMLAConfig,
) (out []float32, lse []float32, err error) {
	if be == nil {
		return nil, nil, fmt.Errorf("dfly2 dsa cuda: nil cudaBackend")
	}
	dim := cfg.Dim
	if dim == 0 {
		dim = DFly2DSALatentDim
	}
	totalDim := dim + cfg.TailDim
	outLen := cfg.Batch * cfg.SeqLen * cfg.Heads * dim
	lseLen := cfg.Batch * cfg.SeqLen * cfg.Heads
	if outLen == 0 {
		return []float32{}, []float32{}, nil
	}

	smScale := float64(cfg.SMScale)
	if smScale == 0 {
		smScale = 1.0 / math.Sqrt(float64(totalDim))
	}
	smScaleLog2 := smScale * math.Log2E

	cudaMu.Lock()
	defer cudaMu.Unlock()

	allocCopy := func(src unsafe.Pointer, bytes int) (unsafe.Pointer, error) {
		if bytes == 0 {
			return nil, nil
		}
		ptr := C.fcuda_malloc(C.size_t(bytes))
		if ptr == nil {
			return nil, fmt.Errorf("dfly2 dsa cuda: device malloc %d bytes failed", bytes)
		}
		if st := C.fcuda_h2d_checked(ptr, src, C.size_t(bytes)); st != 0 {
			C.fcuda_free(ptr)
			return nil, fmt.Errorf("dfly2 dsa cuda: H2D memcpy failed (%d)", int(st))
		}
		return ptr, nil
	}

	dq, err := allocCopy(unsafe.Pointer(&q[0]), len(q)*4)
	if err != nil {
		return nil, nil, err
	}
	defer C.fcuda_free(dq)

	dkv, err := allocCopy(unsafe.Pointer(&kv[0]), len(kv)*4)
	if err != nil {
		return nil, nil, err
	}
	defer C.fcuda_free(dkv)

	var didx unsafe.Pointer
	if len(indices) > 0 {
		didx, err = allocCopy(unsafe.Pointer(&indices[0]), len(indices)*4)
		if err != nil {
			return nil, nil, err
		}
		defer C.fcuda_free(didx)
	}

	var dsink unsafe.Pointer
	if len(sink) > 0 {
		dsink, err = allocCopy(unsafe.Pointer(&sink[0]), len(sink)*4)
		if err != nil {
			return nil, nil, err
		}
		defer C.fcuda_free(dsink)
	}

	dout := C.fcuda_malloc(C.size_t(outLen * 4))
	if dout == nil {
		return nil, nil, fmt.Errorf("dfly2 dsa cuda: device malloc out failed")
	}
	defer C.fcuda_free(dout)

	dlse := C.fcuda_malloc(C.size_t(lseLen * 4))
	if dlse == nil {
		return nil, nil, fmt.Errorf("dfly2 dsa cuda: device malloc lse failed")
	}
	defer C.fcuda_free(dlse)

	if st := C.fak_dfly2_sparse_mla_fwd_f32(
		(*C.float)(dq), (*C.float)(dkv), (*C.int32_t)(didx), (*C.float)(dsink),
		(*C.float)(dout), (*C.float)(dlse),
		C.int(cfg.Batch), C.int(cfg.SeqLen), C.int(cfg.SeqLenKV), C.int(cfg.Heads),
		C.int(dim), C.int(cfg.TailDim), C.int(cfg.TopK), C.double(smScaleLog2),
	); st != 0 {
		return nil, nil, fmt.Errorf("dfly2 dsa cuda: sparse mla kernel error %d", int(st))
	}

	out = make([]float32, outLen)
	lse = make([]float32, lseLen)
	if st := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dout, C.size_t(outLen*4)); st != 0 {
		return nil, nil, fmt.Errorf("dfly2 dsa cuda: out D2H memcpy failed (%d)", int(st))
	}
	if st := C.fcuda_d2h_checked(unsafe.Pointer(&lse[0]), dlse, C.size_t(lseLen*4)); st != 0 {
		return nil, nil, fmt.Errorf("dfly2 dsa cuda: lse D2H memcpy failed (%d)", int(st))
	}
	return out, lse, nil
}

// BenchmarkCUDADFly2SparseMLAStep allocates device-resident buffers, runs
// warmup + timed launches of fak_dfly2_sparse_mla_fwd_f32 without H2D/D2H in
// the timed loop, and returns P50 and P90 kernel latency in microseconds.
func BenchmarkCUDADFly2SparseMLAStep(
	be *cudaBackend,
	q, kv []float32,
	indices []int32,
	sink []float32,
	cfg DFly2SparseMLAConfig,
	launches, warmup, iters int,
) (p50US, p90US float64, err error) {
	if be == nil {
		return 0, 0, fmt.Errorf("dfly2 dsa cuda: nil cudaBackend")
	}
	if launches <= 0 || iters <= 0 {
		return 0, 0, fmt.Errorf("dfly2 dsa cuda: launches=%d iters=%d must be > 0", launches, iters)
	}
	dim := cfg.Dim
	if dim == 0 {
		dim = DFly2DSALatentDim
	}
	totalDim := dim + cfg.TailDim
	outLen := cfg.Batch * cfg.SeqLen * cfg.Heads * dim
	lseLen := cfg.Batch * cfg.SeqLen * cfg.Heads
	smScale := float64(cfg.SMScale)
	if smScale == 0 {
		smScale = 1.0 / math.Sqrt(float64(totalDim))
	}
	smScaleLog2 := smScale * math.Log2E

	cudaMu.Lock()
	defer cudaMu.Unlock()

	allocCopy := func(src unsafe.Pointer, bytes int) (unsafe.Pointer, error) {
		ptr := C.fcuda_malloc(C.size_t(bytes))
		if ptr == nil {
			return nil, fmt.Errorf("dfly2 dsa cuda: device malloc %d bytes failed", bytes)
		}
		if st := C.fcuda_h2d_checked(ptr, src, C.size_t(bytes)); st != 0 {
			C.fcuda_free(ptr)
			return nil, fmt.Errorf("dfly2 dsa cuda: H2D memcpy failed (%d)", int(st))
		}
		return ptr, nil
	}

	dq, err := allocCopy(unsafe.Pointer(&q[0]), len(q)*4)
	if err != nil {
		return 0, 0, err
	}
	defer C.fcuda_free(dq)

	dkv, err := allocCopy(unsafe.Pointer(&kv[0]), len(kv)*4)
	if err != nil {
		return 0, 0, err
	}
	defer C.fcuda_free(dkv)

	didx, err := allocCopy(unsafe.Pointer(&indices[0]), len(indices)*4)
	if err != nil {
		return 0, 0, err
	}
	defer C.fcuda_free(didx)

	dsink, err := allocCopy(unsafe.Pointer(&sink[0]), len(sink)*4)
	if err != nil {
		return 0, 0, err
	}
	defer C.fcuda_free(dsink)

	dout := C.fcuda_malloc(C.size_t(outLen * 4))
	if dout == nil {
		return 0, 0, fmt.Errorf("dfly2 dsa cuda: device malloc out failed")
	}
	defer C.fcuda_free(dout)

	dlse := C.fcuda_malloc(C.size_t(lseLen * 4))
	if dlse == nil {
		return 0, 0, fmt.Errorf("dfly2 dsa cuda: device malloc lse failed")
	}
	defer C.fcuda_free(dlse)

	runOnce := func() error {
		for l := 0; l < launches; l++ {
			st := C.fak_dfly2_sparse_mla_fwd_f32(
				(*C.float)(dq), (*C.float)(dkv), (*C.int32_t)(didx), (*C.float)(dsink),
				(*C.float)(dout), (*C.float)(dlse),
				C.int(cfg.Batch), C.int(cfg.SeqLen), C.int(cfg.SeqLenKV), C.int(cfg.Heads),
				C.int(dim), C.int(cfg.TailDim), C.int(cfg.TopK), C.double(smScaleLog2),
			)
			if st != 0 {
				return fmt.Errorf("kernel error %d", int(st))
			}
		}
		return nil
	}

	for w := 0; w < warmup; w++ {
		if err := runOnce(); err != nil {
			return 0, 0, err
		}
	}

	samplesUS := make([]float64, iters)
	for it := 0; it < iters; it++ {
		t0 := time.Now()
		if err := runOnce(); err != nil {
			return 0, 0, err
		}
		samplesUS[it] = float64(time.Since(t0).Nanoseconds()) / 1000.0
	}
	sort.Float64s(samplesUS)
	return samplesUS[len(samplesUS)/2], samplesUS[(len(samplesUS)*9)/10], nil
}
