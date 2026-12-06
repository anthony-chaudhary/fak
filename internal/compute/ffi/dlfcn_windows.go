// SPDX-License-Identifier: Apache-2.0

//go:build windows

package ffi

import (
	"fmt"
	"runtime"
	"syscall"
	"unsafe"
)

const LoadLibrarySearchDefaultDirs uintptr = 0x00000800

var (
	kernel32DLL        = syscall.NewLazyDLL("kernel32.dll")
	procLoadLibraryExW = kernel32DLL.NewProc("LoadLibraryExW")
)

func OpenLibrary(path string) (uintptr, error) {
	if path == "" {
		return 0, ErrEmptyPath
	}
	p, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return 0, fmt.Errorf("ffi: encode path %q: %w", path, err)
	}
	if err := procLoadLibraryExW.Find(); err != nil {
		return 0, fmt.Errorf("ffi: resolve LoadLibraryExW: %w", err)
	}
	h, _, callErr := procLoadLibraryExW.Call(uintptr(unsafe.Pointer(p)), 0, LoadLibrarySearchDefaultDirs)
	runtime.KeepAlive(p)
	if h == 0 {
		return 0, fmt.Errorf("ffi: LoadLibraryExW(%q): %w", path, callErr)
	}
	return h, nil
}

func Sym(handle uintptr, name string) (uintptr, error) {
	if handle == 0 {
		return 0, ErrClosedLibrary
	}
	if name == "" {
		return 0, ErrEmptySymbol
	}
	addr, err := syscall.GetProcAddress(syscall.Handle(handle), name)
	if err != nil {
		return 0, fmt.Errorf("ffi: GetProcAddress(%q): %w", name, err)
	}
	return addr, nil
}

func CloseLibrary(handle uintptr) error {
	if handle == 0 {
		return nil
	}
	if err := syscall.FreeLibrary(syscall.Handle(handle)); err != nil {
		return fmt.Errorf("ffi: FreeLibrary: %w", err)
	}
	return nil
}

//go:uintptrescapes
func syscallN(fn uintptr, args ...uintptr) (r1, r2 uintptr, err error) {
	var errno syscall.Errno
	r1, r2, errno = syscall.SyscallN(fn, args...)
	if errno != 0 {
		return r1, r2, errno
	}
	return r1, r2, nil
}
