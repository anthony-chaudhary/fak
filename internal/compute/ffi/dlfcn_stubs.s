// SPDX-License-Identifier: Apache-2.0

//go:build darwin || (!cgo && linux)

#include "textflag.h"

TEXT dlopen(SB), NOSPLIT|NOFRAME, $0-0
	JMP ffi_dlopen(SB)

TEXT dlsym(SB), NOSPLIT|NOFRAME, $0-0
	JMP ffi_dlsym(SB)

TEXT dlerror(SB), NOSPLIT|NOFRAME, $0-0
	JMP ffi_dlerror(SB)

TEXT dlclose(SB), NOSPLIT|NOFRAME, $0-0
	JMP ffi_dlclose(SB)
