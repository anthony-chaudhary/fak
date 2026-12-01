//go:build cuda && cgo && !fak_cuda_v41_shared_attention

// SPDX-License-Identifier: Apache-2.0
package compute

/*
#include <stdint.h>
#include <stddef.h>
#include "cuda_backend.h"
int fak_v41s_sink_exact_launch(const float *q, const float *kv, const float *sink, float *out,
    float *scratch, unsigned *headw, unsigned *dstatus, const int *rowidx, const int *counts,
    int heads, int dim, int k, int positions, int mode, int has_sink, float scale);
int fak_v41s_status_readback(unsigned *hstatus, const unsigned *dstatus, size_t bytes);
*/
import "C"

import (
	"fmt"
	"sync/atomic"
	"unsafe"
)

// The default CUDA build implements the exact three-pass contract
// (cuda/v41_sparse_sink_exact.cuh), per call and batched over prefill
// positions. The FlashMLA-class candidate in cuda_v41_shared_attention.go
// replaces it under fak_cuda_v41_shared_attention.
var (
	_ V41SharedAttentionBackend      = (*cudaBackend)(nil)
	_ V41SharedAttentionBatchBackend = (*cudaBackend)(nil)
)

// cudaV41SparseSinkExactDispatches counts successful exact dispatches and
// cudaV41SparseSinkExactBatches successful batched ones; tests use them to
// witness that the session reached the device kernel.
var cudaV41SparseSinkExactDispatches, cudaV41SparseSinkExactBatches atomic.Uint64

const (
	cudaV41SparseSinkHeadWords = 8 // FAK_V41S_HEAD_WORDS
	// cudaV41SparseSinkScoreBudget bounds the per-launch score scratch; a
	// batch whose positions*heads*rows exceeds it launches in position chunks
	// on one stream, still with one status readback.
	cudaV41SparseSinkScoreBudget  = 64 << 20
	cudaV41SparseSinkMaxPositions = 65535 // gridDim.y/z
)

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

// SupportsV41SharedAttentionBatch follows the same opt-in and admission.
func (c *cudaBackend) SupportsV41SharedAttentionBatch() bool {
	if c == nil || !V41DeviceSparseAttentionEnabled() {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.cudaV41SparseSinkAdmit("SupportsV41SharedAttentionBatch") == nil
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

// Caller holds cudaMu.
func (c *cudaBackend) cudaV41SparseSinkOperands(site string, operands ...struct {
	name  string
	t     Tensor
	bytes int
}) ([]*cudaBuf, error) {
	buffers := make([]*cudaBuf, len(operands))
	for i, operand := range operands {
		b, ok := operand.t.buf.(*cudaBuf)
		if operand.t.be != c || !ok || b == nil || b.ptr == nil || b.n < operand.bytes || b.managed ||
			b.device != 0 || b.scales != nil || b.scalesN != 0 || (b.be != nil && b.be != c) {
			return nil, cudaV41SparseSinkError(site, operand.name+" is not owned device-only F32 storage", -2, nil)
		}
		if invalid := b.invalidStateError(site + " " + operand.name); invalid != nil {
			return nil, cudaV41SparseSinkError(site, "invalid storage lifetime", -2, invalid)
		}
		buffers[i] = b
	}
	return buffers, nil
}

// cudaV41SparseSinkRun launches the exact contraction for positions of k
// slots each (rows/counts nil: one identity-selected position) and reads the
// status back once. Caller holds cudaMu and owns output; the returned leak
// reports an uncertain drain whose allocations must not return to the pool.
func (c *cudaBackend) cudaV41SparseSinkRun(site string, q, kv, sink, output *cudaBuf, rows, counts []int32, positions, k, heads, headDim int, scale float32, mode V41SharedAttentionMode, hasSink bool) (words []uint32, leak bool, err error) {
	chunk := positions
	if perPosition := heads * max(k, 1) * 4; perPosition > 0 {
		chunk = max(1, min(positions, cudaV41SparseSinkScoreBudget/perPosition))
	}
	chunk = min(chunk, cudaV41SparseSinkMaxPositions)
	scoreBytes := (chunk*heads*k*4 + 255) &^ 255 // keep the u64 head words 8-byte aligned
	headBytes := chunk * heads * cudaV41SparseSinkHeadWords * 4
	statusBytes := positions * heads * v41SharedAttentionStatusBytes
	selectBytes := 0
	if counts != nil {
		selectBytes = (len(rows) + len(counts)) * 4
	}
	scratch, err := c.dallocDeviceOnlyClass(max(scoreBytes+headBytes+statusBytes+selectBytes, 256), MemoryActivation, "v41-sparse-sink-exact-scratch")
	if err != nil {
		return nil, false, cudaV41SparseSinkError(site, "device-only scratch allocation failed", -2, err)
	}
	defer func() {
		if !leak {
			C.fcuda_free(scratch.ptr)
			scratch.ptr, scratch.n = nil, 0
		}
	}()
	dstatus := unsafe.Add(scratch.ptr, scoreBytes+headBytes)
	var drows, dcounts unsafe.Pointer
	if counts != nil {
		drows = unsafe.Add(scratch.ptr, scoreBytes+headBytes+statusBytes)
		dcounts = unsafe.Add(drows, len(rows)*4)
		if len(rows) > 0 {
			if x := int(C.fcuda_h2d_checked(drows, unsafe.Pointer(&rows[0]), C.size_t(len(rows)*4))); x != 0 {
				return nil, false, cudaV41SparseSinkError(site, "selection upload failed", x, nil)
			}
		}
		if x := int(C.fcuda_h2d_checked(dcounts, unsafe.Pointer(&counts[0]), C.size_t(len(counts)*4))); x != 0 {
			return nil, false, cudaV41SparseSinkError(site, "count upload failed", x, nil)
		}
	}
	var sinkFlag C.int
	if hasSink {
		sinkFlag = 1
	}
	for p0 := 0; p0 < positions; p0 += chunk {
		pc := min(chunk, positions-p0)
		var crows, ccounts *C.int
		if counts != nil {
			crows = (*C.int)(unsafe.Add(drows, p0*k*4))
			ccounts = (*C.int)(unsafe.Add(dcounts, p0*4))
		}
		status := int(C.fak_v41s_sink_exact_launch(
			(*C.float)(unsafe.Add(q.ptr, p0*heads*headDim*4)), (*C.float)(kv.ptr), (*C.float)(sink.ptr),
			(*C.float)(unsafe.Add(output.ptr, p0*heads*headDim*4)), (*C.float)(scratch.ptr),
			(*C.unsigned)(unsafe.Add(scratch.ptr, scoreBytes)),
			(*C.unsigned)(unsafe.Add(dstatus, p0*heads*v41SharedAttentionStatusBytes)),
			crows, ccounts, C.int(heads), C.int(headDim), C.int(k), C.int(pc), C.int(mode), sinkFlag, C.float(scale)))
		if status != 0 {
			var cause error
			if status >= 30000 {
				// Earlier chunks may still be in flight on g_stream.
				leak = true
				cause = c.faultLatch.Observe(DeviceFaultExecution, site, status)
			}
			return nil, leak, cudaV41SparseSinkError(site, "checked CUDA exact sink refused", status, cause)
		}
	}
	words = make([]uint32, statusBytes/4)
	if status := int(C.fak_v41s_status_readback((*C.unsigned)(unsafe.Pointer(&words[0])), (*C.unsigned)(dstatus), C.size_t(statusBytes))); status != 0 {
		leak = true
		cause := c.faultLatch.Observe(DeviceFaultExecution, site, status)
		return nil, leak, cudaV41SparseSinkError(site, "checked CUDA exact sink readback refused", status, cause)
	}
	atomic.AddUint64(&c.fenceGen, 1)
	return words, false, nil
}

func (c *cudaBackend) V41SharedAttention(q, sharedKV, sink Tensor, selectedRows, heads, headDim int, scale float32, mode V41SharedAttentionMode, hasSink bool) (out Tensor, err error) {
	const site = "V41SharedAttention"
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var output *cudaBuf
	leak := false
	defer func() {
		if recovered := recover(); recovered != nil {
			cause, _ := ConvertCUDAPanic(recovered, site, "sparse-sink-exact")
			err = cudaV41SparseSinkError(site, "exact sink panicked", -1, cause)
		}
		if err != nil {
			// An uncertain drain may still have kernels writing: never return
			// that allocation to the pool.
			if output != nil && output.ptr != nil && !leak {
				C.fcuda_free(output.ptr)
				output.ptr, output.n = nil, 0
			}
			out = Tensor{}
		}
	}()
	qBytes, kvBytes, sinkBytes, _, validation := validateV41SharedAttention(q, sharedKV, sink, selectedRows, heads, headDim, scale, mode, hasSink)
	if validation != nil {
		return Tensor{}, cudaV41SparseSinkError(site, "invalid geometry", 2, validation)
	}
	if err = c.cudaV41SparseSinkAdmit(site); err != nil {
		return Tensor{}, err
	}
	buffers, err := c.cudaV41SparseSinkOperands(site,
		struct {
			name  string
			t     Tensor
			bytes int
		}{"q", q, qBytes},
		struct {
			name  string
			t     Tensor
			bytes int
		}{"sharedKV", sharedKV, kvBytes},
		struct {
			name  string
			t     Tensor
			bytes int
		}{"sink", sink, sinkBytes})
	if err != nil {
		return Tensor{}, err
	}
	output, err = c.dallocDeviceOnlyClass(qBytes, MemoryActivation, "v41-sparse-sink-exact-output")
	if err != nil {
		return Tensor{}, cudaV41SparseSinkError(site, "device-only output allocation failed", -2, err)
	}
	var words []uint32
	words, leak, err = c.cudaV41SparseSinkRun(site, buffers[0], buffers[1], buffers[2], output, nil, nil, 1, selectedRows, heads, headDim, scale, mode, hasSink)
	if err != nil {
		return Tensor{}, err
	}
	if statusErr := decodeV41SharedAttentionStatus(words, heads, selectedRows, headDim); statusErr != nil {
		return Tensor{}, cudaV41SparseSinkError(site, statusErr.Error(), 1, statusErr)
	}
	cudaV41SparseSinkExactDispatches.Add(1)
	return makeTensor(c, F32, RowMajor, []int{heads, headDim}, nil, output), nil
}

func (c *cudaBackend) V41SharedAttentionBatch(q, bank, sink Tensor, rows, counts []int32, positions, maxRows, heads, headDim int, scale float32, mode V41SharedAttentionMode, hasSink bool) (out Tensor, err error) {
	const site = "V41SharedAttentionBatch"
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var output *cudaBuf
	leak := false
	defer func() {
		if recovered := recover(); recovered != nil {
			cause, _ := ConvertCUDAPanic(recovered, site, "sparse-sink-exact-batch")
			err = cudaV41SparseSinkError(site, "exact sink batch panicked", -1, cause)
		}
		if err != nil {
			if output != nil && output.ptr != nil && !leak {
				C.fcuda_free(output.ptr)
				output.ptr, output.n = nil, 0
			}
			out = Tensor{}
		}
	}()
	bankRows, validation := validateV41SharedAttentionBatch(q, bank, sink, rows, counts, positions, maxRows, heads, headDim, scale, mode, hasSink)
	if validation != nil {
		return Tensor{}, cudaV41SparseSinkError(site, "invalid batch", 2, validation)
	}
	if err = c.cudaV41SparseSinkAdmit(site); err != nil {
		return Tensor{}, err
	}
	sinkElements := 1
	if hasSink {
		sinkElements = heads
	}
	qBytes := positions * heads * headDim * 4
	buffers, err := c.cudaV41SparseSinkOperands(site,
		struct {
			name  string
			t     Tensor
			bytes int
		}{"q", q, qBytes},
		struct {
			name  string
			t     Tensor
			bytes int
		}{"bank", bank, bankRows * headDim * 4},
		struct {
			name  string
			t     Tensor
			bytes int
		}{"sink", sink, sinkElements * 4})
	if err != nil {
		return Tensor{}, err
	}
	output, err = c.dallocDeviceOnlyClass(qBytes, MemoryActivation, "v41-sparse-sink-exact-batch-output")
	if err != nil {
		return Tensor{}, cudaV41SparseSinkError(site, "device-only output allocation failed", -2, err)
	}
	var words []uint32
	words, leak, err = c.cudaV41SparseSinkRun(site, buffers[0], buffers[1], buffers[2], output, rows, counts, positions, maxRows, heads, headDim, scale, mode, hasSink)
	if err != nil {
		return Tensor{}, err
	}
	if statusErr := decodeV41SharedAttentionBatchStatus(words, counts, heads, headDim); statusErr != nil {
		return Tensor{}, cudaV41SparseSinkError(site, statusErr.Error(), 1, statusErr)
	}
	cudaV41SparseSinkExactBatches.Add(1)
	return makeTensor(c, F32, RowMajor, []int{positions, heads, headDim}, nil, output), nil
}

// V41SparseSinkExactDispatches reports successful exact CUDA sink dispatches
// in this process. It is a test witness, not a metric.
func V41SparseSinkExactDispatches() uint64 { return cudaV41SparseSinkExactDispatches.Load() }

// V41SparseSinkExactBatches reports successful batched exact CUDA sink
// dispatches in this process. It is a test witness, not a metric.
func V41SparseSinkExactBatches() uint64 { return cudaV41SparseSinkExactBatches.Load() }
