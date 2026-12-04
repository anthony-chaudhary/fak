//go:build cuda && cgo

package compute

/*
#include <stdint.h>
#include "cuda_backend.h"

int fcuda_cascade_attend_f32(
    const float *q, const float *sinks, const float *prefKC, const float *prefVC,
    const float *sufKC, const float *sufVC, float *partOut, float *partML,
    float *out, const int32_t *positions, int heads, int kvHeads, int keyDim,
    int valueDim, int window, int prefLen, int sufCap, float scale,
    int hasSink, int C);
*/
import "C"

import (
	"fmt"
	"math"
	"unsafe"
)

func init() {
	RegisterCascadeDevice("cuda", (*cudaBackend)(nil))
}

func CUDACascadeAttentionAvailable() bool { return true }

func (c *cudaBackend) CascadeAttendBatch(params CascadeAttentionParams, pool *SharedPrefixPool, sufK, sufV, q, sinks, out []float32, positions []int) error {
	if pool == nil {
		return fmt.Errorf("cuda cascade attention: nil SharedPrefixPool")
	}
	if err := params.validate(); err != nil {
		return err
	}
	cBatch := len(positions)
	if cBatch == 0 {
		return nil
	}
	kd := params.effectiveKeyDim()
	vd := params.effectiveValueDim()
	scale := params.Scale
	if scale == 0 {
		scale = float32(1.0 / math.Sqrt(float64(kd)))
	}

	posI32 := make([]int32, cBatch)
	for i, p := range positions {
		posI32[i] = int32(p)
	}

	cudaMu.Lock()
	defer cudaMu.Unlock()

	allocCopy := func(src unsafe.Pointer, bytes int) (unsafe.Pointer, error) {
		ptr := C.fcuda_malloc(C.size_t(bytes))
		if ptr == nil {
			return nil, fmt.Errorf("cuda cascade attention: malloc %d bytes failed", bytes)
		}
		if st := C.fcuda_h2d_checked(ptr, src, C.size_t(bytes)); st != 0 {
			C.fcuda_free(ptr)
			return nil, fmt.Errorf("cuda cascade attention: h2d failed (%d)", int(st))
		}
		return ptr, nil
	}

	dq, err := allocCopy(unsafe.Pointer(&q[0]), len(q)*4)
	if err != nil {
		return err
	}
	defer C.fcuda_free(dq)

	pool.mu.RLock()
	dpk, err := allocCopy(unsafe.Pointer(&pool.PrefK[0]), len(pool.PrefK)*4)
	if err != nil {
		pool.mu.RUnlock()
		return err
	}
	defer C.fcuda_free(dpk)
	dpv, err := allocCopy(unsafe.Pointer(&pool.PrefV[0]), len(pool.PrefV)*4)
	if err != nil {
		pool.mu.RUnlock()
		return err
	}
	defer C.fcuda_free(dpv)
	pool.mu.RUnlock()

	dsk, err := allocCopy(unsafe.Pointer(&sufK[0]), len(sufK)*4)
	if err != nil {
		return err
	}
	defer C.fcuda_free(dsk)
	dsv, err := allocCopy(unsafe.Pointer(&sufV[0]), len(sufV)*4)
	if err != nil {
		return err
	}
	defer C.fcuda_free(dsv)

	dpos, err := allocCopy(unsafe.Pointer(&posI32[0]), len(posI32)*4)
	if err != nil {
		return err
	}
	defer C.fcuda_free(dpos)

	var dsinks unsafe.Pointer
	hasSink := C.int(0)
	if params.HasSink && len(sinks) > 0 {
		dsinks, err = allocCopy(unsafe.Pointer(&sinks[0]), len(sinks)*4)
		if err != nil {
			return err
		}
		defer C.fcuda_free(dsinks)
		hasSink = 1
	}

	const nSplits = 16
	partOutBytes := cBatch * params.Heads * nSplits * vd * 4
	partMLBytes := cBatch * params.Heads * nSplits * 2 * 4
	outBytes := cBatch * params.Heads * vd * 4

	dPartOut := C.fcuda_malloc(C.size_t(partOutBytes))
	if dPartOut == nil {
		return fmt.Errorf("cuda cascade attention: malloc partOut failed")
	}
	defer C.fcuda_free(dPartOut)

	dPartML := C.fcuda_malloc(C.size_t(partMLBytes))
	if dPartML == nil {
		return fmt.Errorf("cuda cascade attention: malloc partML failed")
	}
	defer C.fcuda_free(dPartML)

	dOut := C.fcuda_malloc(C.size_t(outBytes))
	if dOut == nil {
		return fmt.Errorf("cuda cascade attention: malloc out failed")
	}
	defer C.fcuda_free(dOut)

	st := C.fcuda_cascade_attend_f32(
		(*C.float)(dq),
		(*C.float)(dsinks),
		(*C.float)(dpk),
		(*C.float)(dpv),
		(*C.float)(dsk),
		(*C.float)(dsv),
		(*C.float)(dPartOut),
		(*C.float)(dPartML),
		(*C.float)(dOut),
		(*C.int32_t)(dpos),
		C.int(params.Heads),
		C.int(params.KVHeads),
		C.int(kd),
		C.int(vd),
		C.int(params.Window),
		C.int(params.PrefLen),
		C.int(params.SufCap),
		C.float(scale),
		hasSink,
		C.int(cBatch),
	)
	if st != 0 {
		return fmt.Errorf("cuda cascade attention: kernel failed (%d)", int(st))
	}
	if cp := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dOut, C.size_t(outBytes)); cp != 0 {
		return fmt.Errorf("cuda cascade attention: d2h failed (%d)", int(cp))
	}
	return nil
}
