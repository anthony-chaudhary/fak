// SPDX-License-Identifier: Apache-2.0

//go:build darwin

package ffi

const (
	rtldDefault = 1<<64 - 2
	rtldLazy    = 0x1
	rtldNow     = 0x2
	rtldLocal   = 0x4
	rtldGlobal  = 0x8
)

//go:cgo_import_dynamic ffi_dlopen dlopen "/usr/lib/libSystem.B.dylib"
//go:cgo_import_dynamic ffi_dlsym dlsym "/usr/lib/libSystem.B.dylib"
//go:cgo_import_dynamic ffi_dlerror dlerror "/usr/lib/libSystem.B.dylib"
//go:cgo_import_dynamic ffi_dlclose dlclose "/usr/lib/libSystem.B.dylib"
//go:cgo_import_dynamic ffi_error __error "/usr/lib/libSystem.B.dylib"
