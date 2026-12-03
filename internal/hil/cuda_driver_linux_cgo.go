//go:build linux && cgo

package hil

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>

typedef int (*pfn_cuInit)(unsigned int);
typedef int (*pfn_cuDeviceGet)(int32_t*, int);
typedef int (*pfn_cuCtxCreate_v2)(uintptr_t*, unsigned int, int32_t);
typedef int (*pfn_cuCtxDestroy_v2)(uintptr_t);
typedef int (*pfn_cuMemAlloc_v2)(uint64_t*, size_t);
typedef int (*pfn_cuMemFree_v2)(uint64_t);
typedef int (*pfn_cuMemcpyHtoD_v2)(uint64_t, const void*, size_t);
typedef int (*pfn_cuMemcpyDtoH_v2)(void*, uint64_t, size_t);

static void* fak_dlopen_cuda(void) {
	return dlopen("libcuda.so.1", RTLD_LAZY);
}

static int call_cuInit(void* fn, unsigned int flags) {
	return ((pfn_cuInit)fn)(flags);
}

static int call_cuDeviceGet(void* fn, int32_t* dev, int ordinal) {
	return ((pfn_cuDeviceGet)fn)(dev, ordinal);
}

static int call_cuCtxCreate_v2(void* fn, uintptr_t* ctx, unsigned int flags, int32_t dev) {
	return ((pfn_cuCtxCreate_v2)fn)(ctx, flags, dev);
}

static int call_cuCtxDestroy_v2(void* fn, uintptr_t ctx) {
	return ((pfn_cuCtxDestroy_v2)fn)(ctx);
}

static int call_cuMemAlloc_v2(void* fn, uint64_t* dptr, size_t sz) {
	return ((pfn_cuMemAlloc_v2)fn)(dptr, sz);
}

static int call_cuMemFree_v2(void* fn, uint64_t dptr) {
	return ((pfn_cuMemFree_v2)fn)(dptr);
}

static int call_cuMemcpyHtoD_v2(void* fn, uint64_t dst, const void* src, size_t sz) {
	return ((pfn_cuMemcpyHtoD_v2)fn)(dst, src, sz);
}

static int call_cuMemcpyDtoH_v2(void* fn, void* dst, uint64_t src, size_t sz) {
	return ((pfn_cuMemcpyDtoH_v2)fn)(dst, src, sz);
}
*/
import "C"

import (
	"fmt"
	"unsafe"
)

type linuxCUDADriver struct {
	handle         unsafe.Pointer
	cuInit         unsafe.Pointer
	cuDeviceGet    unsafe.Pointer
	cuCtxCreateV2  unsafe.Pointer
	cuCtxDestroyV2 unsafe.Pointer
	cuMemAllocV2   unsafe.Pointer
	cuMemFreeV2    unsafe.Pointer
	cuMemcpyHtoDV2 unsafe.Pointer
	cuMemcpyDtoHV2 unsafe.Pointer
}

func openCUDADriver() (cudaDriver, error) {
	handle := C.fak_dlopen_cuda()
	if handle == nil {
		return nil, fmt.Errorf("dlopen libcuda.so.1 failed")
	}
	resolve := func(name string) (unsafe.Pointer, error) {
		cname := C.CString(name)
		defer C.free(unsafe.Pointer(cname))
		sym := C.dlsym(handle, cname)
		if sym == nil {
			return nil, fmt.Errorf("resolve %s in libcuda.so.1 failed", name)
		}
		return sym, nil
	}
	d := &linuxCUDADriver{handle: handle}
	var err error
	if d.cuInit, err = resolve("cuInit"); err != nil {
		return nil, err
	}
	if d.cuDeviceGet, err = resolve("cuDeviceGet"); err != nil {
		return nil, err
	}
	if d.cuCtxCreateV2, err = resolve("cuCtxCreate_v2"); err != nil {
		return nil, err
	}
	if d.cuCtxDestroyV2, err = resolve("cuCtxDestroy_v2"); err != nil {
		return nil, err
	}
	if d.cuMemAllocV2, err = resolve("cuMemAlloc_v2"); err != nil {
		return nil, err
	}
	if d.cuMemFreeV2, err = resolve("cuMemFree_v2"); err != nil {
		return nil, err
	}
	if d.cuMemcpyHtoDV2, err = resolve("cuMemcpyHtoD_v2"); err != nil {
		return nil, err
	}
	if d.cuMemcpyDtoHV2, err = resolve("cuMemcpyDtoH_v2"); err != nil {
		return nil, err
	}
	return d, nil
}

func cuResultLinuxErr(op string, code C.int) error {
	if code != 0 {
		return fmt.Errorf("%s failed with CUresult=%d", op, int(code))
	}
	return nil
}

func (d *linuxCUDADriver) Init() error {
	return cuResultLinuxErr("cuInit", C.call_cuInit(d.cuInit, 0))
}

func (d *linuxCUDADriver) DeviceGet(ordinal int32) (int32, error) {
	var dev C.int32_t
	if err := cuResultLinuxErr("cuDeviceGet", C.call_cuDeviceGet(d.cuDeviceGet, &dev, C.int(ordinal))); err != nil {
		return 0, err
	}
	return int32(dev), nil
}

func (d *linuxCUDADriver) CtxCreate(flags uint32, dev int32) (uintptr, error) {
	var ctx C.uintptr_t
	if err := cuResultLinuxErr("cuCtxCreate_v2", C.call_cuCtxCreate_v2(d.cuCtxCreateV2, &ctx, C.uint(flags), C.int32_t(dev))); err != nil {
		return 0, err
	}
	return uintptr(ctx), nil
}

func (d *linuxCUDADriver) CtxDestroy(ctx uintptr) error {
	return cuResultLinuxErr("cuCtxDestroy_v2", C.call_cuCtxDestroy_v2(d.cuCtxDestroyV2, C.uintptr_t(ctx)))
}

func (d *linuxCUDADriver) MemAlloc(byteSize uintptr) (uint64, error) {
	var dptr C.uint64_t
	if err := cuResultLinuxErr("cuMemAlloc_v2", C.call_cuMemAlloc_v2(d.cuMemAllocV2, &dptr, C.size_t(byteSize))); err != nil {
		return 0, err
	}
	return uint64(dptr), nil
}

func (d *linuxCUDADriver) MemFree(dptr uint64) error {
	return cuResultLinuxErr("cuMemFree_v2", C.call_cuMemFree_v2(d.cuMemFreeV2, C.uint64_t(dptr)))
}

func (d *linuxCUDADriver) MemcpyHtoD(dst uint64, src unsafe.Pointer, byteSize uintptr) error {
	return cuResultLinuxErr("cuMemcpyHtoD_v2", C.call_cuMemcpyHtoD_v2(d.cuMemcpyHtoDV2, C.uint64_t(dst), src, C.size_t(byteSize)))
}

func (d *linuxCUDADriver) MemcpyDtoH(dst unsafe.Pointer, src uint64, byteSize uintptr) error {
	return cuResultLinuxErr("cuMemcpyDtoH_v2", C.call_cuMemcpyDtoH_v2(d.cuMemcpyDtoHV2, dst, C.uint64_t(src), C.size_t(byteSize)))
}
