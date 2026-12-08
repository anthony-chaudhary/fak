// SPDX-License-Identifier: Apache-2.0

//go:build cgo && (darwin || linux)

package ffi

// Link runtime/cgo so runtime.cgocall (used by syscallN) is usable. Without an
// import "C" anywhere in the binary the runtime throws "cgocall unavailable".
import _ "runtime/cgo"
