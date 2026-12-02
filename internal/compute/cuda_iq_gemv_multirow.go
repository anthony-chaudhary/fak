//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
)

// cudaIQGEMVMulti computes Y[P,out] = X[P,in] @ W^T for IQ2_XXS, IQ2_XS, IQ1_M or Q2_K resident weights in one
// launch per eight rows (cuda/iq_gemv_multirow.cuh, cuda/quant_matmul_multirow.cuh). Each output
// row is bit-identical to cudaIQGEMV at P=1 on that row's activation; the weight bytes are read
// once per super-block for all rows. Caller holds cudaMu and has validated the weight shape.
// x and y are device pointers to row-major [P,in] and [P,out] F32 panels.
func cudaIQGEMVMulti(dt Dtype, wb *cudaBuf, x, y *C.float, out, in, P int) error {
	if wb == nil || wb.ptr == nil || P <= 0 || out <= 0 || in <= 0 || in%rawIQSuper != 0 {
		return fmt.Errorf("cudaIQGEMVMulti: refused geometry dtype=%s out=%d in=%d P=%d", dt.String(), out, in, P)
	}
	w := (*C.uint8_t)(wb.ptr)
	var rc C.int
	switch dt {
	case IQ2_XXS:
		rc = C.fcuda_iq2xxs_gemv_multi(w, x, y, C.int(out), C.int(in), C.int(P))
	case IQ2_XS:
		rc = C.fcuda_iq2xs_gemv_multi(w, x, y, C.int(out), C.int(in), C.int(P))
	case IQ1_M:
		rc = C.fcuda_iq1m_gemv_multi(w, x, y, C.int(out), C.int(in), C.int(P))
	case Q2_K:
		rc = C.fcuda_q2k_gemv_multi(w, x, y, C.int(out), C.int(in), C.int(P))
	default:
		return fmt.Errorf("cudaIQGEMVMulti: unsupported dtype %s", dt.String())
	}
	if rc != 0 {
		return fmt.Errorf("cudaIQGEMVMulti: kernel refused geometry (code %d)", int(rc))
	}
	return nil
}
