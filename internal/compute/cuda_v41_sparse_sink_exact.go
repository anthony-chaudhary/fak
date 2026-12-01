//go:build cuda && cgo && !fak_cuda_v41_shared_attention

// SPDX-License-Identifier: Apache-2.0
package compute

/*
#include <stdint.h>
#include "cuda_backend.h"
int fak_v41s_sink_exact_f32(const float *q, const float *kv, const float *sink, float *out,
    float *scratch, unsigned *headw, unsigned *dstatus, unsigned *hstatus,
    int heads, int dim, int rows, int mode, int has_sink, float scale);
*/
import "C"

import (
	"fmt"
	"sync/atomic"
	"unsafe"
)

// The default CUDA build implements the exact three-pass contract
// (cuda/v41_sparse_sink_exact.cuh). The FlashMLA-class candidate in
// cuda_v41_shared_attention.go replaces it under fak_cuda_v41_shared_attention.
var _ V41SharedAttentionBackend = (*cudaBackend)(nil)

// cudaV41SparseSinkExactDispatches counts successful exact dispatches; tests
// use it to witness that the session binding reached the device kernel.
var cudaV41SparseSinkExactDispatches atomic.Uint64

const cudaV41SparseSinkHeadWords = 8 // FAK_V41S_HEAD_WORDS

// SupportsV41SharedAttention admits the exact kernel only behind
// FAK_V41_DEVICE_SPARSE_ATTN=1 on a live, non-capturing, unfaulted backend.
// Absent the opt-in the model keeps the host sink contraction.
func (c *cudaBackend) SupportsV41SharedAttention() bool {
	if c == nil || !V41DeviceSparseAttentionEnabled() {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.cudaV41SparseSinkAdmit("SupportsV41SharedAttention") == nil
}

func cudaV41SparseSinkError(site, message string, status int, cause error) error {
	return &BackendError{Backend: "cuda", Site: site, Class: "cuda-v41-sparse-sink-exact-failed",
		Message: fmt.Sprintf("%s (status %d)", message, status), Err: cause, Recovered: cause}
}

// Caller holds cudaMu.
func (c *cudaBackend) cudaV41SparseSinkAdmit(site string) error {
	if c == nil || c.capturing {
		return cudaV41SparseSinkError(site, "nil backend or active capture", -3, nil)
	}
	if err := c.faultLatch.Admit(site); err != nil {
		return cudaV41SparseSinkError(site, "sticky CUDA fault", -3, err)
	}
	return nil
}

func (c *cudaBackend) V41SharedAttention(q, sharedKV, sink Tensor, selectedRows, heads, headDim int, scale float32, mode V41SharedAttentionMode, hasSink bool) (out Tensor, err error) {
	const site = "V41SharedAttention"
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var output, scratch *cudaBuf
	leak := false
	defer func() {
		if recovered := recover(); recovered != nil {
			cause, _ := ConvertCUDAPanic(recovered, site, "sparse-sink-exact")
			err = cudaV41SparseSinkError(site, "exact sink panicked", -1, cause)
		}
		// An uncertain drain may still have kernels writing: never return
		// those allocations to the pool.
		if scratch != nil && scratch.ptr != nil && !leak {
			C.fcuda_free(scratch.ptr)
			scratch.ptr, scratch.n = nil, 0
		}
		if err != nil {
			if output != nil && output.ptr != nil && !leak {
				C.fcuda_free(output.ptr)
				output.ptr, output.n = nil, 0
			}
			out = Tensor{}
		}
	}()
	qBytes, kvBytes, sinkBytes, statusBytes, validation := validateV41SharedAttention(q, sharedKV, sink, selectedRows, heads, headDim, scale, mode, hasSink)
	if validation != nil {
		return Tensor{}, cudaV41SparseSinkError(site, "invalid geometry", 2, validation)
	}
	if err = c.cudaV41SparseSinkAdmit(site); err != nil {
		return Tensor{}, err
	}
	var buffers [3]*cudaBuf
	for i, operand := range []struct {
		name  string
		t     Tensor
		bytes int
	}{{"q", q, qBytes}, {"sharedKV", sharedKV, kvBytes}, {"sink", sink, sinkBytes}} {
		b, ok := operand.t.buf.(*cudaBuf)
		if operand.t.be != c || !ok || b == nil || b.ptr == nil || b.n < operand.bytes || b.managed ||
			b.device != 0 || b.scales != nil || b.scalesN != 0 || (b.be != nil && b.be != c) {
			return Tensor{}, cudaV41SparseSinkError(site, operand.name+" is not owned device-only F32 storage", -2, nil)
		}
		if invalid := b.invalidStateError(site + " " + operand.name); invalid != nil {
			return Tensor{}, cudaV41SparseSinkError(site, "invalid storage lifetime", -2, invalid)
		}
		buffers[i] = b
	}
	// validateV41SharedAttention bounds heads*rows and heads*16 within int32
	// element range; the scratch tail is heads*(8+4) words.
	scoreBytes := heads * selectedRows * 4
	headBytes := heads * cudaV41SparseSinkHeadWords * 4
	if scoreBytes/4/heads != selectedRows {
		return Tensor{}, cudaV41SparseSinkError(site, "score scratch overflows", 2, nil)
	}
	scoreBytes = (scoreBytes + 255) &^ 255 // keep the u64 head words 8-byte aligned
	output, err = c.dallocDeviceOnlyClass(qBytes, MemoryActivation, "v41-sparse-sink-exact-output")
	if err != nil {
		return Tensor{}, cudaV41SparseSinkError(site, "device-only output allocation failed", -2, err)
	}
	scratch, err = c.dallocDeviceOnlyClass(scoreBytes+headBytes+statusBytes, MemoryActivation, "v41-sparse-sink-exact-scratch")
	if err != nil {
		return Tensor{}, cudaV41SparseSinkError(site, "device-only scratch allocation failed", -2, err)
	}
	words := make([]uint32, statusBytes/4)
	var sinkFlag C.int
	if hasSink {
		sinkFlag = 1
	}
	status := int(C.fak_v41s_sink_exact_f32((*C.float)(buffers[0].ptr), (*C.float)(buffers[1].ptr),
		(*C.float)(buffers[2].ptr), (*C.float)(output.ptr), (*C.float)(scratch.ptr),
		(*C.unsigned)(unsafe.Add(scratch.ptr, scoreBytes)),
		(*C.unsigned)(unsafe.Add(scratch.ptr, scoreBytes+headBytes)),
		(*C.unsigned)(unsafe.Pointer(&words[0])),
		C.int(heads), C.int(headDim), C.int(selectedRows), C.int(mode), sinkFlag, C.float(scale)))
	if status != 0 {
		var cause error
		if status >= 30000 {
			leak = status >= 40000
			cause = c.faultLatch.Observe(DeviceFaultExecution, site, status)
		}
		return Tensor{}, cudaV41SparseSinkError(site, "checked CUDA exact sink refused", status, cause)
	}
	atomic.AddUint64(&c.fenceGen, 1)
	if statusErr := decodeV41SharedAttentionStatus(words, heads, selectedRows, headDim); statusErr != nil {
		return Tensor{}, cudaV41SparseSinkError(site, statusErr.Error(), 1, statusErr)
	}
	cudaV41SparseSinkExactDispatches.Add(1)
	return makeTensor(c, F32, RowMajor, []int{heads, headDim}, nil, output), nil
}

// V41SparseSinkExactDispatches reports successful exact CUDA sink dispatches
// in this process. It is a test witness, not a metric.
func V41SparseSinkExactDispatches() uint64 { return cudaV41SparseSinkExactDispatches.Load() }
