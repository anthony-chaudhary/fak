// SPDX-License-Identifier: Apache-2.0

//go:build linux

package ffi

//go:cgo_import_dynamic ffi_dlopen dlopen "libdl.so.2"
//go:cgo_import_dynamic ffi_dlsym dlsym "libdl.so.2"
//go:cgo_import_dynamic ffi_dlerror dlerror "libdl.so.2"
//go:cgo_import_dynamic ffi_dlclose dlclose "libdl.so.2"
//go:cgo_import_dynamic _ _ "libdl.so.2"
