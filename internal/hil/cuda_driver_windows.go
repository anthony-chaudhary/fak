//go:build windows

package hil

import (
	"fmt"
	"syscall"
	"unsafe"
)

type windowsCUDADriver struct {
	dll              *syscall.LazyDLL
	cuInit           *syscall.LazyProc
	cuDeviceGet      *syscall.LazyProc
	cuCtxCreateV2    *syscall.LazyProc
	cuCtxDestroyV2   *syscall.LazyProc
	cuMemAllocV2     *syscall.LazyProc
	cuMemFreeV2      *syscall.LazyProc
	cuMemcpyHtoDV2   *syscall.LazyProc
	cuMemcpyDtoHV2   *syscall.LazyProc
}

func openCUDADriver() (cudaDriver, error) {
	dll := syscall.NewLazyDLL("nvcuda.dll")
	if err := dll.Load(); err != nil {
		return nil, fmt.Errorf("load nvcuda.dll: %w", err)
	}
	d := &windowsCUDADriver{
		dll:            dll,
		cuInit:         dll.NewProc("cuInit"),
		cuDeviceGet:    dll.NewProc("cuDeviceGet"),
		cuCtxCreateV2:  dll.NewProc("cuCtxCreate_v2"),
		cuCtxDestroyV2: dll.NewProc("cuCtxDestroy_v2"),
		cuMemAllocV2:   dll.NewProc("cuMemAlloc_v2"),
		cuMemFreeV2:    dll.NewProc("cuMemFree_v2"),
		cuMemcpyHtoDV2: dll.NewProc("cuMemcpyHtoD_v2"),
		cuMemcpyDtoHV2: dll.NewProc("cuMemcpyDtoH_v2"),
	}
	for _, proc := range []*syscall.LazyProc{
		d.cuInit,
		d.cuDeviceGet,
		d.cuCtxCreateV2,
		d.cuCtxDestroyV2,
		d.cuMemAllocV2,
		d.cuMemFreeV2,
		d.cuMemcpyHtoDV2,
		d.cuMemcpyDtoHV2,
	} {
		if err := proc.Find(); err != nil {
			return nil, fmt.Errorf("resolve %s in nvcuda.dll: %w", proc.Name, err)
		}
	}
	return d, nil
}

func cuResultErr(op string, r1 uintptr) error {
	code := int32(r1)
	if code != 0 {
		return fmt.Errorf("%s failed with CUresult=%d", op, code)
	}
	return nil
}

func (d *windowsCUDADriver) Init() error {
	r1, _, _ := d.cuInit.Call(0)
	return cuResultErr("cuInit", r1)
}

func (d *windowsCUDADriver) DeviceGet(ordinal int32) (int32, error) {
	var dev int32
	r1, _, _ := d.cuDeviceGet.Call(uintptr(unsafe.Pointer(&dev)), uintptr(ordinal))
	if err := cuResultErr("cuDeviceGet", r1); err != nil {
		return 0, err
	}
	return dev, nil
}

func (d *windowsCUDADriver) CtxCreate(flags uint32, dev int32) (uintptr, error) {
	var ctx uintptr
	r1, _, _ := d.cuCtxCreateV2.Call(uintptr(unsafe.Pointer(&ctx)), uintptr(flags), uintptr(dev))
	if err := cuResultErr("cuCtxCreate_v2", r1); err != nil {
		return 0, err
	}
	return ctx, nil
}

func (d *windowsCUDADriver) CtxDestroy(ctx uintptr) error {
	r1, _, _ := d.cuCtxDestroyV2.Call(ctx)
	return cuResultErr("cuCtxDestroy_v2", r1)
}

func (d *windowsCUDADriver) MemAlloc(byteSize uintptr) (uint64, error) {
	var dptr uint64
	r1, _, _ := d.cuMemAllocV2.Call(uintptr(unsafe.Pointer(&dptr)), byteSize)
	if err := cuResultErr("cuMemAlloc_v2", r1); err != nil {
		return 0, err
	}
	return dptr, nil
}

func (d *windowsCUDADriver) MemFree(dptr uint64) error {
	r1, _, _ := d.cuMemFreeV2.Call(uintptr(dptr))
	return cuResultErr("cuMemFree_v2", r1)
}

func (d *windowsCUDADriver) MemcpyHtoD(dst uint64, src unsafe.Pointer, byteSize uintptr) error {
	r1, _, _ := d.cuMemcpyHtoDV2.Call(uintptr(dst), uintptr(src), byteSize)
	return cuResultErr("cuMemcpyHtoD_v2", r1)
}

func (d *windowsCUDADriver) MemcpyDtoH(dst unsafe.Pointer, src uint64, byteSize uintptr) error {
	r1, _, _ := d.cuMemcpyDtoHV2.Call(uintptr(dst), uintptr(src), byteSize)
	return cuResultErr("cuMemcpyDtoH_v2", r1)
}
