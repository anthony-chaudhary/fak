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

int fcuda_cascade_2d_attend_fp8(
    const float *q, const float *prefK, const float *prefV,
    const uint8_t *sufK, const uint8_t *sufV,
    const float *sufScaleK, const float *sufScaleV,
    float *partOut, float *partML, float *out,
    int C, int P, int S, int heads, int kvHeads, int headDim,
    int bm, int nSplits, float scale, void *stream);

int fcuda_cascade_2d_attend_q8_0(
    const float *q, const float *prefK, const float *prefV,
    const uint8_t *sufK, const uint8_t *sufV,
    float *partOut, float *partML, float *out,
    int C, int P, int S, int heads, int kvHeads, int headDim,
    int bm, int nSplits, float scale, void *stream);
*/
import "C"

import (
	"fmt"
	"unsafe"
)

func cudaCascadeAlloc(bytes int) (unsafe.Pointer, error) {
	ptr := C.fcuda_malloc(C.size_t(bytes))
	if ptr == nil {
		return nil, fmt.Errorf("fcuda_malloc(%d) returned nil", bytes)
	}
	return ptr, nil
}

func cudaCascadeAllocCopy(src unsafe.Pointer, bytes int) (unsafe.Pointer, error) {
	ptr, err := cudaCascadeAlloc(bytes)
	if err != nil {
		return nil, err
	}
	if st := C.fcuda_h2d_checked(ptr, src, C.size_t(bytes)); st != 0 {
		C.fcuda_free(ptr)
		return nil, fmt.Errorf("fcuda_h2d_checked(%d) failed: %d", bytes, int(st))
	}
	return ptr, nil
}

func cudaCascadeFree(ptr unsafe.Pointer) {
	if ptr != nil {
		C.fcuda_free(ptr)
	}
}

func cudaCascadeSync() {
	C.fcuda_sync()
}

func cudaCascadeD2H(dst, src unsafe.Pointer, bytes int) {
	C.fcuda_d2h(dst, src, C.size_t(bytes))
}

func cudaCascadeMemInfo() (freeBytes, totalBytes uint64, err error) {
	var f, t C.size_t
	if st := C.fcuda_mem_info(&f, &t); st != 0 {
		return 0, 0, fmt.Errorf("fcuda_mem_info failed: %d", int(st))
	}
	return uint64(f), uint64(t), nil
}

func cudaCascade2DAttendFP8Raw(dq, dpk, dpv, dfp8K, dfp8V, dfp8ScK, dfp8ScV, dPartOut, dPartML, dOut unsafe.Pointer, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits int, scale float32) error {
	st := C.fcuda_cascade_2d_attend_fp8(
		(*C.float)(dq), (*C.float)(dpk), (*C.float)(dpv),
		(*C.uint8_t)(dfp8K), (*C.uint8_t)(dfp8V),
		(*C.float)(dfp8ScK), (*C.float)(dfp8ScV),
		(*C.float)(dPartOut), (*C.float)(dPartML), (*C.float)(dOut),
		C.int(cAgents), C.int(pLen), C.int(sLen), C.int(heads), C.int(kvHeads), C.int(headDim),
		C.int(bm), C.int(nSplits), C.float(scale), nil,
	)
	if st != 0 {
		return fmt.Errorf("fcuda_cascade_2d_attend_fp8 failed: %d", int(st))
	}
	return nil
}

func cudaCascade2DAttendQ8Raw(dq, dpk, dpv, dq8K, dq8V, dPartOut, dPartML, dOut unsafe.Pointer, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits int, scale float32) error {
	st := C.fcuda_cascade_2d_attend_q8_0(
		(*C.float)(dq), (*C.float)(dpk), (*C.float)(dpv),
		(*C.uint8_t)(dq8K), (*C.uint8_t)(dq8V),
		(*C.float)(dPartOut), (*C.float)(dPartML), (*C.float)(dOut),
		C.int(cAgents), C.int(pLen), C.int(sLen), C.int(heads), C.int(kvHeads), C.int(headDim),
		C.int(bm), C.int(nSplits), C.float(scale), nil,
	)
	if st != 0 {
		return fmt.Errorf("fcuda_cascade_2d_attend_q8_0 failed: %d", int(st))
	}
	return nil
}

func cudaCascade1DAttendF32Raw(dq, dpk, dpv, dsk, dsv, dPartOut, dPartML, dOut, dpos unsafe.Pointer, heads, kvHeads, headDim, pLen, sLen int, scale float32, cAgents int) error {
	st := C.fcuda_cascade_attend_f32(
		(*C.float)(dq), nil, (*C.float)(dpk), (*C.float)(dpv),
		(*C.float)(dsk), (*C.float)(dsv),
		(*C.float)(dPartOut), (*C.float)(dPartML), (*C.float)(dOut),
		(*C.int32_t)(dpos), C.int(heads), C.int(kvHeads), C.int(headDim),
		C.int(headDim), 0, C.int(pLen), C.int(sLen), C.float(scale), 0, C.int(cAgents),
	)
	if st != 0 {
		return fmt.Errorf("fcuda_cascade_attend_f32 failed: %d", int(st))
	}
	return nil
}
