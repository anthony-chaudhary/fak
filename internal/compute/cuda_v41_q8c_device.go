//go:build cuda && cgo

package compute

// cuda_v41_q8c_device.go - device memory helpers for the DS4.1 q8 contract dispatch
// (ds41-q8c-expert-ptrs-20261202). The model-side stager builds per-expert pointer tables and
// per-layer arenas through these. Every helper takes cudaMu itself, so callers outside this
// package need no lock. Allocations are device 0 and live until V41Q8CDeviceFree.

/*
#include <stddef.h>
extern void *fcuda_malloc(size_t bytes);
extern void fcuda_free(void *d);
extern int fcuda_h2d_checked(void *d, const void *h, size_t n);
extern int fcuda_d2h_checked(void *h, const void *d, size_t n);
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// V41Q8CDeviceAlloc returns bytes of device memory on device 0.
func V41Q8CDeviceAlloc(bytes int) (unsafe.Pointer, error) {
	if bytes <= 0 {
		return nil, fmt.Errorf("compute: v41 q8c device alloc of %d bytes", bytes)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	p := C.fcuda_malloc(C.size_t(bytes))
	if p == nil {
		return nil, fmt.Errorf("compute: v41 q8c device alloc of %d bytes failed", bytes)
	}
	return p, nil
}

// V41Q8CDeviceFree releases memory from V41Q8CDeviceAlloc. A nil pointer is a no-op.
func V41Q8CDeviceFree(p unsafe.Pointer) {
	if p == nil {
		return
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_free(p)
}

// V41Q8CDeviceUpload copies bytes from host src to device dst, synchronously.
func V41Q8CDeviceUpload(dst, src unsafe.Pointer, bytes int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_h2d_checked(dst, src, C.size_t(bytes)); rc != 0 {
		return fmt.Errorf("compute: v41 q8c h2d of %d bytes failed (cuda error %d)", bytes, int(rc))
	}
	return nil
}

// V41Q8CDeviceDownload copies bytes from device src to host dst, synchronously.
func V41Q8CDeviceDownload(dst, src unsafe.Pointer, bytes int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_d2h_checked(dst, src, C.size_t(bytes)); rc != 0 {
		return fmt.Errorf("compute: v41 q8c d2h of %d bytes failed (cuda error %d)", bytes, int(rc))
	}
	return nil
}

// V41Q8CTensorDevicePtr returns the device address of a resident raw weight held by be. The
// tensor must be a plain device-0 allocation of at least minBytes, not managed, not a view and
// without a scale side-channel, so the kernel reads exactly the bytes the ring staged.
func V41Q8CTensorDevicePtr(be Backend, t Tensor, minBytes int) (unsafe.Pointer, error) {
	c, ok := be.(*cudaBackend)
	if !ok || c == nil {
		return nil, fmt.Errorf("compute: v41 q8c tensor pointer needs the cuda backend")
	}
	b, ok := t.buf.(*cudaBuf)
	if t.be != c || !ok || b == nil || b.ptr == nil || b.n < minBytes || b.managed || b.device != 0 ||
		b.scales != nil || b.scalesN != 0 || b.view || (b.be != nil && b.be != c) {
		return nil, fmt.Errorf("compute: v41 q8c operand is not a resident device-0 weight of %d bytes", minBytes)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if e := b.invalidStateError("V41Q8CTensorDevicePtr"); e != nil {
		return nil, e
	}
	return b.ptr, nil
}
