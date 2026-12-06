// SPDX-License-Identifier: Apache-2.0

//go:build darwin || linux

#include "textflag.h"
#include "go_asm.h"
#include "funcdata.h"

#define STACK_SIZE 208
#define PTR_ADDRESS (STACK_SIZE - 8)

GLOBL ·syscallXABI0(SB), NOPTR|RODATA, $8
DATA ·syscallXABI0(SB)/8, $syscallX(SB)
TEXT syscallX(SB), NOSPLIT, $0
	SUB  $STACK_SIZE, RSP
	MOVD R0, PTR_ADDRESS(RSP)
	MOVD R0, R9

	FMOVD syscallArgs_f1(R9), F0
	FMOVD syscallArgs_f2(R9), F1
	FMOVD syscallArgs_f3(R9), F2
	FMOVD syscallArgs_f4(R9), F3
	FMOVD syscallArgs_f5(R9), F4
	FMOVD syscallArgs_f6(R9), F5
	FMOVD syscallArgs_f7(R9), F6
	FMOVD syscallArgs_f8(R9), F7

	MOVD syscallArgs_a1(R9), R0
	MOVD syscallArgs_a2(R9), R1
	MOVD syscallArgs_a3(R9), R2
	MOVD syscallArgs_a4(R9), R3
	MOVD syscallArgs_a5(R9), R4
	MOVD syscallArgs_a6(R9), R5
	MOVD syscallArgs_a7(R9), R6
	MOVD syscallArgs_a8(R9), R7
	MOVD syscallArgs_arm64_r8(R9), R8

	MOVD syscallArgs_a9(R9), R10
	MOVD R10, 0(RSP)
	MOVD syscallArgs_a10(R9), R10
	MOVD R10, 8(RSP)
	MOVD syscallArgs_a11(R9), R10
	MOVD R10, 16(RSP)
	MOVD syscallArgs_a12(R9), R10
	MOVD R10, 24(RSP)
	MOVD syscallArgs_a13(R9), R10
	MOVD R10, 32(RSP)
	MOVD syscallArgs_a14(R9), R10
	MOVD R10, 40(RSP)
	MOVD syscallArgs_a15(R9), R10
	MOVD R10, 48(RSP)
	MOVD syscallArgs_a16(R9), R10
	MOVD R10, 56(RSP)
	MOVD syscallArgs_a17(R9), R10
	MOVD R10, 64(RSP)
	MOVD syscallArgs_a18(R9), R10
	MOVD R10, 72(RSP)
	MOVD syscallArgs_a19(R9), R10
	MOVD R10, 80(RSP)
	MOVD syscallArgs_a20(R9), R10
	MOVD R10, 88(RSP)
	MOVD syscallArgs_a21(R9), R10
	MOVD R10, 96(RSP)
	MOVD syscallArgs_a22(R9), R10
	MOVD R10, 104(RSP)
	MOVD syscallArgs_a23(R9), R10
	MOVD R10, 112(RSP)
	MOVD syscallArgs_a24(R9), R10
	MOVD R10, 120(RSP)
	MOVD syscallArgs_a25(R9), R10
	MOVD R10, 128(RSP)
	MOVD syscallArgs_a26(R9), R10
	MOVD R10, 136(RSP)
	MOVD syscallArgs_a27(R9), R10
	MOVD R10, 144(RSP)
	MOVD syscallArgs_a28(R9), R10
	MOVD R10, 152(RSP)
	MOVD syscallArgs_a29(R9), R10
	MOVD R10, 160(RSP)
	MOVD syscallArgs_a30(R9), R10
	MOVD R10, 168(RSP)
	MOVD syscallArgs_a31(R9), R10
	MOVD R10, 176(RSP)
	MOVD syscallArgs_a32(R9), R10
	MOVD R10, 184(RSP)

	MOVD syscallArgs_fn(R9), R10
	BL   (R10)

	MOVD PTR_ADDRESS(RSP), R2

	MOVD  R0, syscallArgs_a1(R2)
	MOVD  R1, syscallArgs_a2(R2)
	FMOVD F0, syscallArgs_f1(R2)
	FMOVD F1, syscallArgs_f2(R2)
	FMOVD F2, syscallArgs_f3(R2)
	FMOVD F3, syscallArgs_f4(R2)

#ifdef GOOS_darwin
	BL   ffi_error(SB)
	MOVD PTR_ADDRESS(RSP), R2
	MOVW (R0), R0
	MOVD R0, syscallArgs_a3(R2)
#else
	MOVD $0, syscallArgs_a3(R2)
#endif
	ADD  $STACK_SIZE, RSP
	RET
