// SPDX-License-Identifier: Apache-2.0

//go:build !cgo && linux

#include "textflag.h"

GLOBL ·dlopenABI0(SB), NOPTR|RODATA, $8
DATA ·dlopenABI0(SB)/8, $dlopen(SB)

GLOBL ·dlsymABI0(SB), NOPTR|RODATA, $8
DATA ·dlsymABI0(SB)/8, $dlsym(SB)

GLOBL ·dlcloseABI0(SB), NOPTR|RODATA, $8
DATA ·dlcloseABI0(SB)/8, $dlclose(SB)

GLOBL ·dlerrorABI0(SB), NOPTR|RODATA, $8
DATA ·dlerrorABI0(SB)/8, $dlerror(SB)
