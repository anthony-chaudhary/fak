// SPDX-License-Identifier: Apache-2.0

//go:build !cgo

package ffi

func init() {
	if err := RegisterNoCgoProvider(DefaultNoCgoProvider); err != nil {
		panic(err)
	}
}
