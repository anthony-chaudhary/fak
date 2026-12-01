//go:build cuda && cgo

// SPDX-License-Identifier: Apache-2.0
package compute

/*
#include <stdint.h>
#include "cuda_backend.h"
int fak_v41x_swiglu_launch(const uint64_t *g, const uint64_t *u, const uint64_t *o, const uint32_t *w, int k, int n, uint32_t limit, const float *lut, unsigned *status);
int fak_v41x_gather_launch(const uint64_t *r, int k, int h, const unsigned *status, float *out);
*/
import "C"
import (
	"fmt"
	"math"
	"runtime"
	"sync/atomic"
	"unsafe"
)

var _ V41ExactRoutedBatchBackend = (*cudaBackend)(nil)

// cudaV41ExactLUT is the resident SiLU lookup, keyed by backend and the clamp
// limit bits (entries 0..65535 never change; the tail entry is the limit).
// Guarded by cudaMu.
var cudaV41ExactLUT = map[*cudaBackend]struct {
	buf   *cudaBuf
	limit uint32
}{}

func (c *cudaBackend) v41ExactError(site string, status int, cause error) error {
	if status == -2 || status == -3 {
		// Admission, not execution: nothing was launched, so the per-pick
		// route can still serve the layer.
		if cause == nil {
			return fmt.Errorf("%w: %s (status %d)", ErrV41ExactRoutedDeclined, site, status)
		}
		return fmt.Errorf("%w: %s (status %d): %v", ErrV41ExactRoutedDeclined, site, status, cause)
	}
	if c != nil && status > 0 {
		cause = c.faultLatch.Observe(DeviceFaultExecution, site, status)
	}
	return &BackendError{Backend: "cuda", Site: site, Class: "cuda-v41-exact-routed-failed", Message: fmt.Sprintf("exact routed batch refused (status %d)", status), Err: cause}
}

// V41ExactRoutedBatchAvailable admits the seam only on a live, non-capturing,
// unfaulted device-0 stream. Compiled into every CUDA artifact; the model
// binds it only behind FAK_V41_EXACT_ROUTED_BATCH=1.
func (c *cudaBackend) V41ExactRoutedBatchAvailable() bool {
	if c == nil {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.capturing {
		return false
	}
	return c.faultLatch.Admit("V41ExactRoutedBatch") == nil
}

func (c *cudaBackend) v41ExactDevicePtr(t Tensor, minBytes int) (uint64, error) {
	b, ok := t.buf.(*cudaBuf)
	if t.be != c || !ok || b == nil || b.ptr == nil || b.n < minBytes || b.managed || b.device != 0 || b.scales != nil || b.scalesN != 0 || (b.be != nil && b.be != c) {
		return 0, fmt.Errorf("compute: v41 exact routed operand is not a resident device-0 F32 buffer")
	}
	if e := b.invalidStateError("V41ExactRoutedBatch"); e != nil {
		return 0, e
	}
	return uint64(uintptr(b.ptr)), nil
}

// v41ExactLUTLocked returns the resident lookup for limit, uploading it once.
// Caller holds cudaMu.
func (c *cudaBackend) v41ExactLUTLocked(limit float32) (*cudaBuf, error) {
	bits := math.Float32bits(limit)
	if cur, ok := cudaV41ExactLUT[c]; ok && cur.buf != nil && cur.buf.ptr != nil && cur.limit == bits {
		return cur.buf, nil
	}
	if cur, ok := cudaV41ExactLUT[c]; ok && cur.buf != nil && cur.buf.ptr != nil {
		C.fcuda_free(cur.buf.ptr)
		cur.buf.ptr = nil
		delete(cudaV41ExactLUT, c)
	}
	lut := V41ExactSiLULUT(limit)
	buf, err := c.dallocDeviceOnlyClass(len(lut)*4, MemoryActivation, "v41-exact-silu-lut")
	if err != nil {
		return nil, err
	}
	if x := int(C.fcuda_h2d_checked(buf.ptr, unsafe.Pointer(&lut[0]), C.size_t(len(lut)*4))); x != 0 {
		C.fcuda_free(buf.ptr)
		buf.ptr = nil
		return nil, fmt.Errorf("compute: v41 exact SiLU LUT upload failed (%d)", x)
	}
	runtime.KeepAlive(lut)
	cudaV41ExactLUT[c] = struct {
		buf   *cudaBuf
		limit uint32
	}{buf, bits}
	return buf, nil
}

// V41ExactRoutedSwiGLUBatch launches one async kernel over all picks; the
// activations and the status record stay resident (no host wait).
func (c *cudaBackend) V41ExactRoutedSwiGLUBatch(gates, ups []Tensor, weights []float32, limit float32) (acts []Tensor, status Tensor, err error) {
	const site = "V41ExactRoutedSwiGLUBatch"
	n, invalid := ValidateV41ExactRoutedBatch(gates, ups, weights, limit)
	if invalid != nil {
		return nil, Tensor{}, c.v41ExactError(site, -1, invalid)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	k := len(gates)
	var outs []*cudaBuf
	var statusBuf *cudaBuf
	defer func() {
		if v := recover(); v != nil {
			e, _ := ConvertCUDAPanic(v, site, "routed activation batch")
			err = c.v41ExactError(site, -1, e)
		}
		if err != nil {
			for _, b := range append(outs, statusBuf) {
				if b != nil && b.ptr != nil {
					C.fcuda_free(b.ptr)
					b.ptr, b.n = nil, 0
				}
			}
			acts, status = nil, Tensor{}
		}
		runtime.KeepAlive(gates)
		runtime.KeepAlive(ups)
	}()
	if c == nil || c.capturing {
		return nil, Tensor{}, c.v41ExactError(site, -3, nil)
	}
	if e := c.faultLatch.Admit(site); e != nil {
		return nil, Tensor{}, c.v41ExactError(site, -3, e)
	}
	lut, err := c.v41ExactLUTLocked(limit)
	if err != nil {
		return nil, Tensor{}, c.v41ExactError(site, -2, err)
	}
	var g, u, o [V41ExactRoutedMaxPicks]uint64
	var w [V41ExactRoutedMaxPicks]uint32
	for p := 0; p < k; p++ {
		if g[p], err = c.v41ExactDevicePtr(gates[p], n*4); err != nil {
			return nil, Tensor{}, c.v41ExactError(site, -2, err)
		}
		if u[p], err = c.v41ExactDevicePtr(ups[p], n*4); err != nil {
			return nil, Tensor{}, c.v41ExactError(site, -2, err)
		}
		w[p] = math.Float32bits(weights[p])
	}
	for p := 0; p < k; p++ {
		b, e := c.dallocDeviceOnlyClass(n*4, MemoryActivation, "v41-exact-routed-activation")
		if e != nil {
			return nil, Tensor{}, c.v41ExactError(site, -2, e)
		}
		outs = append(outs, b)
		o[p] = uint64(uintptr(b.ptr))
	}
	statusBuf, err = c.dallocDeviceOnlyClass(V41ExactRoutedStatusWords*4, MemoryActivation, "v41-exact-routed-status")
	if err != nil {
		return nil, Tensor{}, c.v41ExactError(site, -2, err)
	}
	x := int(C.fak_v41x_swiglu_launch((*C.uint64_t)(unsafe.Pointer(&g[0])), (*C.uint64_t)(unsafe.Pointer(&u[0])), (*C.uint64_t)(unsafe.Pointer(&o[0])),
		(*C.uint32_t)(unsafe.Pointer(&w[0])), C.int(k), C.int(n), C.uint32_t(math.Float32bits(limit)), (*C.float)(lut.ptr), (*C.uint)(statusBuf.ptr)))
	if x != 0 {
		return nil, Tensor{}, c.v41ExactError(site, x, nil)
	}
	atomic.AddUint64(&c.fenceGen, 1)
	acts = make([]Tensor, k)
	for p := range acts {
		acts[p] = makeTensor(c, F32, RowMajor, []int{n}, nil, outs[p])
	}
	return acts, makeTensor(c, F32, RowMajor, []int{V41ExactRoutedStatusWords}, nil, statusBuf), nil
}

// V41ExactRoutedGather packs rows and the status record for one readback.
func (c *cudaBackend) V41ExactRoutedGather(rows []Tensor, width int, status Tensor) (out Tensor, err error) {
	const site = "V41ExactRoutedGather"
	k := len(rows)
	if k == 0 || k > V41ExactRoutedMaxPicks || width <= 0 {
		return Tensor{}, c.v41ExactError(site, -1, fmt.Errorf("compute: v41 exact gather wants 1..%d rows of positive width", V41ExactRoutedMaxPicks))
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var dst *cudaBuf
	defer func() {
		if v := recover(); v != nil {
			e, _ := ConvertCUDAPanic(v, site, "routed gather")
			err = c.v41ExactError(site, -1, e)
		}
		if err != nil {
			if dst != nil && dst.ptr != nil {
				C.fcuda_free(dst.ptr)
				dst.ptr, dst.n = nil, 0
			}
			out = Tensor{}
		}
		runtime.KeepAlive(rows)
		runtime.KeepAlive(status)
	}()
	if c == nil || c.capturing {
		return Tensor{}, c.v41ExactError(site, -3, nil)
	}
	if e := c.faultLatch.Admit(site); e != nil {
		return Tensor{}, c.v41ExactError(site, -3, e)
	}
	var r [V41ExactRoutedMaxPicks]uint64
	for p := 0; p < k; p++ {
		if rows[p].Dtype != F32 || rows[p].Numel() != width {
			return Tensor{}, c.v41ExactError(site, -1, fmt.Errorf("compute: v41 exact gather row %d is not F32[%d]", p, width))
		}
		if r[p], err = c.v41ExactDevicePtr(rows[p], width*4); err != nil {
			return Tensor{}, c.v41ExactError(site, -2, err)
		}
	}
	if _, err = c.v41ExactDevicePtr(status, V41ExactRoutedStatusWords*4); err != nil {
		return Tensor{}, c.v41ExactError(site, -2, err)
	}
	statusPtr := status.buf.(*cudaBuf).ptr
	total := k*width + V41ExactRoutedStatusWords
	dst, err = c.dallocDeviceOnlyClass(total*4, MemoryActivation, "v41-exact-routed-gather")
	if err != nil {
		return Tensor{}, c.v41ExactError(site, -2, err)
	}
	x := int(C.fak_v41x_gather_launch((*C.uint64_t)(unsafe.Pointer(&r[0])), C.int(k), C.int(width), (*C.uint)(statusPtr), (*C.float)(dst.ptr)))
	if x != 0 {
		return Tensor{}, c.v41ExactError(site, x, nil)
	}
	atomic.AddUint64(&c.fenceGen, 1)
	return makeTensor(c, F32, RowMajor, []int{total}, nil, dst), nil
}
