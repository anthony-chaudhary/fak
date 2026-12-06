// SPDX-License-Identifier: Apache-2.0

//go:build linux

package ffi

const (
	rtldDefault = 0x00000
	rtldLazy    = 0x00001
	rtldNow     = 0x00002
	rtldLocal   = 0x00000
	rtldGlobal  = 0x00100
)
