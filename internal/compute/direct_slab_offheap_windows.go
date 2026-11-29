//go:build windows

package compute

import (
	"fmt"
	"sync"
	"syscall"
	"unsafe"
)

const (
	slabMemCommit  = 0x1000
	slabMemReserve = 0x2000
	slabMemRelease = 0x8000
	slabPageRW     = 0x04
)

var (
	slabKernel32DLL      = syscall.NewLazyDLL("kernel32.dll")
	slabProcVirtualAlloc = slabKernel32DLL.NewProc("VirtualAlloc")
	slabProcVirtualFree  = slabKernel32DLL.NewProc("VirtualFree")
)

func allocOffHeapSlab(size int64) ([]byte, func() error, error) {
	if size <= 0 {
		return nil, nil, fmt.Errorf("compute: off-heap slab size must be positive, got %d", size)
	}
	addr, _, err := slabProcVirtualAlloc.Call(
		0,
		uintptr(size),
		uintptr(slabMemCommit|slabMemReserve),
		uintptr(slabPageRW),
	)
	if addr == 0 {
		return nil, nil, fmt.Errorf("compute: VirtualAlloc(%d) failed: %w", size, err)
	}
	ptr := *(*unsafe.Pointer)(unsafe.Pointer(&addr))
	buf := unsafe.Slice((*byte)(ptr), int(size))
	var once sync.Once
	var releaseErr error
	release := func() error {
		once.Do(func() {
			r1, _, freeErr := slabProcVirtualFree.Call(addr, 0, uintptr(slabMemRelease))
			if r1 == 0 {
				releaseErr = fmt.Errorf("compute: VirtualFree(0x%x) failed: %w", addr, freeErr)
			}
		})
		return releaseErr
	}
	return buf, release, nil
}
