// SPDX-License-Identifier: Apache-2.0

//go:build !cgo && linux

package ffi

// On the pure-Go (CGO_ENABLED=0) linux path the ABI0 entry points are
// defined by dlfcn_stubs_nocgo_linux.s as DATA words that hold the address of
// the assembly TEXT trampolines (dlopen, dlsym, dlclose, dlerror). Declaring
// them as linkname'd Go variables here instead would alias the trampoline
// symbols with data objects, so a call through the resolved address jumps to
// a non-executable address and SIGSEGVs inside cgocall.
var (
	dlopenABI0  uintptr
	dlsymABI0   uintptr
	dlcloseABI0 uintptr
	dlerrorABI0 uintptr
)
