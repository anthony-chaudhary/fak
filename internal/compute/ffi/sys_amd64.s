// SPDX-License-Identifier: Apache-2.0

//go:build darwin || linux

#include "textflag.h"
#include "go_asm.h"
#include "funcdata.h"

#define STACK_SIZE 224
#define PTR_ADDRESS (STACK_SIZE - 8)

GLOBL ·syscallXABI0(SB), NOPTR|RODATA, $8
DATA ·syscallXABI0(SB)/8, $syscallX(SB)
TEXT syscallX(SB), NOSPLIT, $STACK_SIZE
	MOVQ  DI, PTR_ADDRESS(SP)
	MOVQ  DI, R11

	MOVQ syscallArgs_f1(R11), X0
	MOVQ syscallArgs_f2(R11), X1
	MOVQ syscallArgs_f3(R11), X2
	MOVQ syscallArgs_f4(R11), X3
	MOVQ syscallArgs_f5(R11), X4
	MOVQ syscallArgs_f6(R11), X5
	MOVQ syscallArgs_f7(R11), X6
	MOVQ syscallArgs_f8(R11), X7

	MOVQ syscallArgs_a1(R11), DI
	MOVQ syscallArgs_a2(R11), SI
	MOVQ syscallArgs_a3(R11), DX
	MOVQ syscallArgs_a4(R11), CX
	MOVQ syscallArgs_a5(R11), R8
	MOVQ syscallArgs_a6(R11), R9

	MOVQ syscallArgs_a7(R11), R12
	MOVQ R12, 0(SP)
	MOVQ syscallArgs_a8(R11), R12
	MOVQ R12, 8(SP)
	MOVQ syscallArgs_a9(R11), R12
	MOVQ R12, 16(SP)
	MOVQ syscallArgs_a10(R11), R12
	MOVQ R12, 24(SP)
	MOVQ syscallArgs_a11(R11), R12
	MOVQ R12, 32(SP)
	MOVQ syscallArgs_a12(R11), R12
	MOVQ R12, 40(SP)
	MOVQ syscallArgs_a13(R11), R12
	MOVQ R12, 48(SP)
	MOVQ syscallArgs_a14(R11), R12
	MOVQ R12, 56(SP)
	MOVQ syscallArgs_a15(R11), R12
	MOVQ R12, 64(SP)
	MOVQ syscallArgs_a16(R11), R12
	MOVQ R12, 72(SP)
	MOVQ syscallArgs_a17(R11), R12
	MOVQ R12, 80(SP)
	MOVQ syscallArgs_a18(R11), R12
	MOVQ R12, 88(SP)
	MOVQ syscallArgs_a19(R11), R12
	MOVQ R12, 96(SP)
	MOVQ syscallArgs_a20(R11), R12
	MOVQ R12, 104(SP)
	MOVQ syscallArgs_a21(R11), R12
	MOVQ R12, 112(SP)
	MOVQ syscallArgs_a22(R11), R12
	MOVQ R12, 120(SP)
	MOVQ syscallArgs_a23(R11), R12
	MOVQ R12, 128(SP)
	MOVQ syscallArgs_a24(R11), R12
	MOVQ R12, 136(SP)
	MOVQ syscallArgs_a25(R11), R12
	MOVQ R12, 144(SP)
	MOVQ syscallArgs_a26(R11), R12
	MOVQ R12, 152(SP)
	MOVQ syscallArgs_a27(R11), R12
	MOVQ R12, 160(SP)
	MOVQ syscallArgs_a28(R11), R12
	MOVQ R12, 168(SP)
	MOVQ syscallArgs_a29(R11), R12
	MOVQ R12, 176(SP)
	MOVQ syscallArgs_a30(R11), R12
	MOVQ R12, 184(SP)
	MOVQ syscallArgs_a31(R11), R12
	MOVQ R12, 192(SP)
	MOVQ syscallArgs_a32(R11), R12
	MOVQ R12, 200(SP)
	XORL AX, AX

	MOVQ syscallArgs_fn(R11), R10
	CALL R10

	MOVQ PTR_ADDRESS(SP), DI
	MOVQ AX, syscallArgs_a1(DI)
	MOVQ DX, syscallArgs_a2(DI)
	MOVQ X0, syscallArgs_f1(DI)
	MOVQ X1, syscallArgs_f2(DI)

#ifdef GOOS_darwin
	CALL ffi_error(SB)
	MOVQ PTR_ADDRESS(SP), DI
	MOVLQSX (AX), AX
	MOVQ AX, syscallArgs_a3(DI)
#else
	MOVQ $0, syscallArgs_a3(DI)
#endif

	XORL AX, AX
	RET
