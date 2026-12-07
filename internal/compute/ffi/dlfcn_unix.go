// SPDX-License-Identifier: Apache-2.0

//go:build linux || darwin

package ffi

import (
	"bytes"
	"errors"
	"fmt"
	"runtime"
	"structs"
	"sync"
	"syscall"
	"unsafe"
)

//go:linkname runtime_cgocall runtime.cgocall
func runtime_cgocall(fn uintptr, arg unsafe.Pointer) int32

var syscallXABI0 uintptr

type syscallArgs struct {
	_ structs.HostLayout

	fn, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15                uintptr
	a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32 uintptr
	f1, f2, f3, f4, f5, f6, f7, f8                                                      uintptr
	arm64_r8                                                                            uintptr
}

var syscallArgsPool = sync.Pool{
	New: func() any {
		return new(syscallArgs)
	},
}

// checkDLBinding fails closed when a dl* ABI0 entry point did not resolve to a
// usable trampoline, so callers return an error instead of jumping through it.
func checkDLBinding(name string, fn uintptr) error {
	if fn == 0 {
		return fmt.Errorf("ffi: %s binding unresolved: %w", name, ErrNilFunction)
	}
	return nil
}

func OpenLibrary(path string) (uintptr, error) {
	if path == "" {
		return 0, ErrEmptyPath
	}
	if err := checkDLBinding("dlopen", dlopenABI0); err != nil {
		return 0, err
	}
	buf, ptr, err := CString(path)
	if err != nil {
		return 0, fmt.Errorf("ffi: encode path %q: %w", path, err)
	}
	h, _, _ := syscallN(dlopenABI0, ptr, uintptr(rtldNow|rtldLocal))
	runtime.KeepAlive(buf)
	if h == 0 {
		return 0, fmt.Errorf("ffi: dlopen(%q): %w", path, dlError())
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
	if err := checkDLBinding("dlsym", dlsymABI0); err != nil {
		return 0, err
	}
	buf, ptr, err := CString(name)
	if err != nil {
		return 0, fmt.Errorf("ffi: encode symbol %q: %w", name, err)
	}
	addr, _, _ := syscallN(dlsymABI0, handle, ptr)
	runtime.KeepAlive(buf)
	if addr == 0 {
		return 0, fmt.Errorf("ffi: dlsym(%q): %w", name, dlError())
	}
	return addr, nil
}

func CloseLibrary(handle uintptr) error {
	if handle == 0 {
		return nil
	}
	ret, _, _ := syscallN(dlcloseABI0, handle)
	if ret != 0 {
		return fmt.Errorf("ffi: dlclose: %w", dlError())
	}
	return nil
}

func dlError() error {
	ptr, _, _ := syscallN(dlerrorABI0)
	if ptr == 0 {
		return errors.New("unknown dlerror")
	}
	msg := cStringFromPtr(ptr)
	if msg == "" {
		return errors.New("unknown dlerror")
	}
	return errors.New(msg)
}

func cStringFromPtr(ptr uintptr) string {
	if ptr == 0 {
		return ""
	}
	const maxLen = 4096
	base := *(*unsafe.Pointer)(unsafe.Pointer(&ptr))
	raw := unsafe.Slice((*byte)(base), maxLen)
	if idx := bytes.IndexByte(raw, 0); idx >= 0 {
		return string(raw[:idx])
	}
	return string(raw)
}

//go:uintptrescapes
func syscallN(fn uintptr, args ...uintptr) (r1, r2 uintptr, err error) {
	var tmp [MaxSyscallArgs]uintptr
	copy(tmp[:], args)

	s := syscallArgsPool.Get().(*syscallArgs)
	*s = syscallArgs{
		fn: fn,
		a1: tmp[0], a2: tmp[1], a3: tmp[2], a4: tmp[3],
		a5: tmp[4], a6: tmp[5], a7: tmp[6], a8: tmp[7],
		a9: tmp[8], a10: tmp[9], a11: tmp[10], a12: tmp[11],
		a13: tmp[12], a14: tmp[13], a15: tmp[14], a16: tmp[15],
		a17: tmp[16], a18: tmp[17], a19: tmp[18], a20: tmp[19],
		a21: tmp[20], a22: tmp[21], a23: tmp[22], a24: tmp[23],
		a25: tmp[24], a26: tmp[25], a27: tmp[26], a28: tmp[27],
		a29: tmp[28], a30: tmp[29], a31: tmp[30], a32: tmp[31],
		f1: tmp[0], f2: tmp[1], f3: tmp[2], f4: tmp[3],
		f5: tmp[4], f6: tmp[5], f7: tmp[6], f8: tmp[7],
	}
	runtime_cgocall(syscallXABI0, unsafe.Pointer(s))
	r1, r2, errno := s.a1, s.a2, s.a3
	*s = syscallArgs{}
	syscallArgsPool.Put(s)
	if errno != 0 {
		return r1, r2, syscall.Errno(errno)
	}
	return r1, r2, nil
}
