//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"os"
	"unsafe"
)

// CUDA implementation of V41RowLogBackend (opt-in: FAK_CUDA_V41_ROW_LOG=on).
// The env gate sits inside V41RowLogAvailable, so with the switch off every caller
// keeps the host-upload path and default behavior is unchanged. Copies are byte-exact
// g_stream device-to-device transfers; a selected failure propagates as a BackendError.

var _ V41RowLogBackend = (*cudaBackend)(nil)

func cudaV41RowLogEnabled() bool {
	return os.Getenv("FAK_CUDA_V41_ROW_LOG") == "on"
}

func cudaV41RowLogError(site string, err error) error {
	return &BackendError{Backend: "cuda", Site: site, Class: VulkanClassInvalidGeometry, Err: err, Message: err.Error()}
}

func cudaV41RowLogStatusError(site string, status C.int) error {
	if status == 0 {
		return nil
	}
	return &BackendError{Backend: "cuda", Site: site, Class: VulkanClassSubmissionFailed, Err: ErrVulkanSubmissionFailed,
		Message: fmt.Sprintf("row-log device copy failed closed (cudaError %d)", int(status))}
}

// v41RowLogBuf is the ownership check ported from the Vulkan row log: the tensor must
// belong to this backend, carry a live, unpoisoned cudaBuf, and hold numel*4 bytes.
// Caller holds cudaMu.
func (c *cudaBackend) v41RowLogBuf(t Tensor) (*cudaBuf, bool) {
	b, ok := t.buf.(*cudaBuf)
	if t.be != c || !ok || b == nil || b.ptr == nil || b.invalidForSubmit() || b.n < t.Numel()*4 {
		return nil, false
	}
	return b, true
}

// V41RowLogAvailable is a capability probe. It is false unless the env gate is on,
// so the caller's host-upload path is the default.
func (c *cudaBackend) V41RowLogAvailable() bool {
	if c == nil || !cudaV41RowLogEnabled() {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return !c.capturing
}

func (c *cudaBackend) V41RowLogAlloc(rows, width int) (Tensor, error) {
	if c == nil || !cudaV41RowLogEnabled() {
		return Tensor{}, cudaV41RowLogError("V41RowLogAlloc", fmt.Errorf("%w: cuda row log disabled", ErrV41RowLogGeometry))
	}
	if err := ValidateV41RowLogAlloc(rows, width); err != nil {
		return Tensor{}, cudaV41RowLogError("V41RowLogAlloc", err)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.capturing {
		return Tensor{}, cudaV41RowLogError("V41RowLogAlloc", fmt.Errorf("%w: row log allocation during graph capture", ErrV41RowLogGeometry))
	}
	buf, err := c.dallocDeviceOnlyClass(rows*width*4, MemoryKVCache, "V4.1 CUDA row log")
	if err != nil {
		return Tensor{}, err
	}
	return makeTensor(c, F32, RowMajor, []int{rows, width}, nil, buf), nil
}

func (c *cudaBackend) V41RowLogCopy(dst Tensor, dstRow int, src Tensor, srcRow, rows int) error {
	if c == nil || !cudaV41RowLogEnabled() {
		return cudaV41RowLogError("V41RowLogCopy", fmt.Errorf("%w: cuda row log disabled", ErrV41RowLogGeometry))
	}
	rowBytes, err := ValidateV41RowLogCopy(dst, dstRow, src, srcRow, rows)
	if err != nil {
		return cudaV41RowLogError("V41RowLogCopy", err)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.capturing {
		return cudaV41RowLogError("V41RowLogCopy", fmt.Errorf("%w: row log copy during graph capture", ErrV41RowLogGeometry))
	}
	db, dOK := c.v41RowLogBuf(dst)
	sb, sOK := c.v41RowLogBuf(src)
	if !dOK || !sOK {
		return cudaV41RowLogError("V41RowLogCopy", fmt.Errorf("%w: operands must be live F32 buffers owned by this backend", ErrV41RowLogGeometry))
	}
	if db == sb && dstRow < srcRow+rows && srcRow < dstRow+rows {
		return cudaV41RowLogError("V41RowLogCopy", fmt.Errorf("%w: overlapping in-place copy", ErrV41RowLogGeometry))
	}
	c.cudaBufForSubmit(dst)
	c.cudaBufForSubmit(src)
	status := C.fcuda_d2d_status(unsafe.Add(db.ptr, dstRow*rowBytes), unsafe.Add(sb.ptr, srcRow*rowBytes), C.size_t(rows*rowBytes))
	return cudaV41RowLogStatusError("V41RowLogCopy", status)
}

func (c *cudaBackend) V41RowLogGather(spans []V41RowSpan, width int) (Tensor, error) {
	if c == nil || !cudaV41RowLogEnabled() {
		return Tensor{}, cudaV41RowLogError("V41RowLogGather", fmt.Errorf("%w: cuda row log disabled", ErrV41RowLogGeometry))
	}
	return c.cudaV41RowGather("V41RowLogGather", spans, width)
}

// cudaV41RowGather is the byte-exact span gather shared by the row log (FAK_CUDA_V41_ROW_LOG)
// and the grouped-union expert panel (FAK_CUDA_V41_GROUPED_UNION). Each caller owns its gate.
func (c *cudaBackend) cudaV41RowGather(site string, spans []V41RowSpan, width int) (Tensor, error) {
	total, err := ValidateV41RowLogGather(spans, width)
	if err != nil {
		return Tensor{}, cudaV41RowLogError(site, err)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.capturing {
		return Tensor{}, cudaV41RowLogError(site, fmt.Errorf("%w: row log gather during graph capture", ErrV41RowLogGeometry))
	}
	bufs := make([]*cudaBuf, len(spans))
	for i, span := range spans {
		b, ok := c.v41RowLogBuf(span.Src)
		if !ok {
			return Tensor{}, cudaV41RowLogError(site, fmt.Errorf("%w: span %d source must be a live F32 buffer owned by this backend", ErrV41RowLogGeometry, i))
		}
		bufs[i] = b
	}
	rowBytes := width * 4
	outBuf, err := c.dallocDeviceClass(total*rowBytes, MemoryActivation, "V4.1 CUDA row-log panel")
	if err != nil {
		return Tensor{}, err
	}
	out := makeTensor(c, F32, RowMajor, []int{total, width}, nil, outBuf)
	at := 0
	for i, span := range spans {
		c.cudaBufForSubmit(span.Src)
		status := C.fcuda_d2d_status(unsafe.Add(outBuf.ptr, at*rowBytes), unsafe.Add(bufs[i].ptr, span.Row*rowBytes), C.size_t(span.Rows*rowBytes))
		if err := cudaV41RowLogStatusError(site, status); err != nil {
			c.cudaFreeLocked(out)
			return Tensor{}, err
		}
		at += span.Rows
	}
	return out, nil
}
