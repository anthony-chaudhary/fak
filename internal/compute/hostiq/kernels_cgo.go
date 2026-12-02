//go:build cgo && (cuda || fak_hostiq_cgo)

package hostiq

/*
#cgo CFLAGS: -O3 -std=c11
#include <stdint.h>
#include "hostiq.h"
*/
import "C"

import (
	"os"
	"unsafe"
)

// The cgo build binds the C kernels in hostiq.c. Without cgo, kernels_nocgo.go
// provides pure-Go kernels with the same results.

func init() {
	C.hostiq_load_tables(
		(*C.uint64_t)(unsafe.Pointer(&iq2xxsGrid[0])),
		(*C.uint64_t)(unsafe.Pointer(&iq2xsGrid[0])),
		(*C.uint64_t)(unsafe.Pointer(&iq1sGrid[0])),
		(*C.uint8_t)(unsafe.Pointer(&ksignsIQ2XS[0])),
	)
	// FAK_HOSTIQ_SCALAR=1 forces the scalar C path.
	haveAVX2 = C.hostiq_have_avx2() == 1 && os.Getenv("FAK_HOSTIQ_SCALAR") != "1"
	// FAK_HOSTIQ_NOVNNI=1 keeps the AVX2 kernels even when VNNI is present.
	haveVNNI = haveAVX2 && C.hostiq_have_avx512vnni() == 1 && os.Getenv("FAK_HOSTIQ_NOVNNI") != "1"
}

// runExact writes out[o-lo] = dot(row o, x) for o in [lo, hi), with f32 activations.
func runExact(m *Matrix, x []float32, lo, hi int, out []float32, avx bool) {
	if hi <= lo {
		return
	}
	C.hostiq_exact_rows(C.int(m.Format), boolInt(avx), (*C.uint8_t)(unsafe.Pointer(&m.Raw[0])),
		C.int64_t(m.RowBytes()), C.int64_t(m.Cols/BlockWeights), (*C.float)(unsafe.Pointer(&x[0])),
		C.int64_t(lo), C.int64_t(hi), (*C.float)(unsafe.Pointer(&out[0])))
}

// runQ8KISA writes out[o-lo] = dot(row o, q) for o in [lo, hi), with q8_K activations,
// at instruction level isa (isaScalar, isaAVX2 or isaVNNI). Every level gives the same bits.
func runQ8KISA(m *Matrix, q []Q8KBlock, lo, hi int, out []float32, isa int) {
	if hi <= lo {
		return
	}
	raw := m.Raw
	rb := m.RowBytes()
	nb := m.Cols / BlockWeights
	C.hostiq_q8k_rows_isa(C.int(m.Format), C.int(isa), (*C.uint8_t)(unsafe.Pointer(&raw[0])), C.int64_t(rb),
		C.int64_t(nb), (*C.hostiq_q8k)(unsafe.Pointer(&q[0])), C.int64_t(lo), C.int64_t(hi),
		(*C.float)(unsafe.Pointer(&out[0])))
}

func boolInt(b bool) C.int {
	if b {
		return 1
	}
	return 0
}

// cQ8CExpf and cQ8CSwiGLU run the C q8c expf and SwiGLU, for the bit-identity test
// against q8cExpf and SwiGLU in swiglu_q8c.go.
func cQ8CExpf(x float32) float32 { return float32(C.hostiq_q8c_expf(C.float(x))) }

func cQ8CSwiGLU(g, u float32) float32 { return float32(C.hostiq_q8c_swiglu(C.float(g), C.float(u))) }
