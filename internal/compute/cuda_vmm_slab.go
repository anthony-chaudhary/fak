//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"
import (
	"fmt"
	"unsafe"
)

func (c *cudaBackend) VMMAvailable() bool {
	return C.fcuda_vmm_available() != 0
}

func (c *cudaBackend) VMMGranularity() int64 {
	return int64(C.fcuda_vmm_granularity())
}

func (c *cudaBackend) CreateVMMSlab(bytes int64) (unsafe.Pointer, int64, int, error) {
	if bytes <= 0 {
		return nil, 0, -1, fmt.Errorf("vmm slab: invalid size %d", bytes)
	}
	gran := int64(C.fcuda_vmm_granularity())
	if gran <= 0 {
		return nil, 0, -1, fmt.Errorf("vmm slab: unavailable on this CUDA driver/platform")
	}
	aligned := ((bytes + gran - 1) / gran) * gran
	var base unsafe.Pointer
	var fd C.int
	if rc := int(C.fcuda_vmm_slab_create(C.size_t(aligned), &base, &fd)); rc != 0 {
		return nil, 0, -1, fmt.Errorf("vmm slab create (%d bytes): error %d", aligned, rc)
	}
	return base, aligned, int(fd), nil
}

func (c *cudaBackend) ImportVMMSlab(exportFD int, alignedBytes int64) (unsafe.Pointer, error) {
	if exportFD < 0 || alignedBytes <= 0 {
		return nil, fmt.Errorf("vmm slab import: invalid fd=%d bytes=%d", exportFD, alignedBytes)
	}
	var base unsafe.Pointer
	if rc := int(C.fcuda_vmm_slab_import(C.int(exportFD), C.size_t(alignedBytes), &base)); rc != 0 {
		return nil, fmt.Errorf("vmm slab import (fd=%d, %d bytes): error %d", exportFD, alignedBytes, rc)
	}
	return base, nil
}

func (c *cudaBackend) ReleaseVMMSlab(base unsafe.Pointer, alignedBytes int64) error {
	if base == nil || alignedBytes <= 0 {
		return nil
	}
	if rc := int(C.fcuda_vmm_slab_release(base, C.size_t(alignedBytes))); rc != 0 {
		return fmt.Errorf("vmm slab release (%d bytes): error %d", alignedBytes, rc)
	}
	return nil
}

func (c *cudaBackend) CopyToVMMSlab(dst unsafe.Pointer, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	if rc := int(C.fcuda_vmm_h2d_copy(dst, unsafe.Pointer(&src[0]), C.size_t(len(src)))); rc != 0 {
		return fmt.Errorf("vmm slab h2d copy (%d bytes): cuda error %d", len(src), rc)
	}
	return nil
}

func (c *cudaBackend) NewSlabTensor(ptr unsafe.Pointer, n int, scales unsafe.Pointer, scalesN int, shape []int, dt Dtype, lo Layout, q *QuantSpec) Tensor {
	buf := &cudaBuf{
		ptr:     ptr,
		n:       n,
		scales:  scales,
		scalesN: scalesN,
		class:   MemoryWeights,
		view:    true,
	}
	return makeTensor(c, dt, lo, shape, q, buf)
}

func (c *cudaBackend) AllocPinnedSlab(bytes int64) (unsafe.Pointer, error) {
	var ptr unsafe.Pointer
	if rc := int(C.fcuda_slab_pinned_alloc(C.size_t(bytes), &ptr)); rc != 0 {
		return nil, fmt.Errorf("pinned slab alloc (%d bytes): cuda error %d", bytes, rc)
	}
	return ptr, nil
}

func (c *cudaBackend) FreePinnedSlab(ptr unsafe.Pointer) {
	C.fcuda_slab_pinned_free(ptr)
}

func (c *cudaBackend) H2DSlabMultiStream(dstSlab, pinnedHostSlab unsafe.Pointer, bytes int64, streams int) error {
	if rc := int(C.fcuda_slab_h2d_multistream(dstSlab, pinnedHostSlab, C.size_t(bytes), C.int(streams))); rc != 0 {
		return fmt.Errorf("multistream slab h2d (%d bytes): error %d", bytes, rc)
	}
	return nil
}
