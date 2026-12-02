//go:build cuda && cgo

package compute

import (
	"fmt"
	"os"
)

/*
#include "cuda_backend.h"
*/
import "C"

// CUDA grouped routed-expert projection (opt-in: FAK_CUDA_V41_GROUPED_UNION=on).
//
// One launch projects every row routed to the same expert: cudaIQGEMVMulti reads the
// resident weight once per super-block for all rows (cuda/iq_gemv_multirow.cuh). Each row
// is bit-identical to the rows=1 MatMul, because that MatMul is cudaIQGEMV(P=1), the same
// reduction the multi-row kernel replays. IQ2_XXS, IQ2_XS and IQ1_M are admitted: the rows=1 Q2_K MatMul
// goes through fcuda_q2k_matmul_f32, whose reduction order is not verified against
// fcuda_q2k_gemv, so Q2_K stays on the per-row path. IQ2_XS and IQ1_M follow the same rule
// through their own multi-row launches, bit-identical to their rows=1 kernels.

var _ V41RoutedExpertGroupBackend = (*cudaBackend)(nil)

func cudaV41GroupedUnionEnabled() bool {
	return os.Getenv("FAK_CUDA_V41_GROUPED_UNION") == "on"
}

// cudaV41GroupedDtypeAdmitted lists the i-quant dtypes whose rows=1 MatMul has a multi-row
// launch with the same per-row reduction (cuda/iq_gemv_multirow.cuh). Q2_K stays per-row.
func cudaV41GroupedDtypeAdmitted(dtype Dtype) bool {
	switch dtype {
	case IQ2_XXS, IQ2_XS, IQ1_M:
		return true
	default:
		return false
	}
}

func cudaV41GroupError(site string, err error) error {
	return &BackendError{Backend: "cuda", Site: site, Class: VulkanClassSubmissionFailed, Err: err, Message: err.Error()}
}

// V41RoutedExpertGroupAvailable is a capability probe: env gate, dtype, and row ceiling only.
func (c *cudaBackend) V41RoutedExpertGroupAvailable(dtype Dtype, rows int) bool {
	return c != nil && cudaV41GroupedUnionEnabled() && cudaV41GroupedDtypeAdmitted(dtype) && rows >= 1 && rows <= cudaIQGEMVMaxTokens
}

// V41RoutedExpertGroupProject returns Y[rows,out] = X[rows,in] @ W^T in one grouped launch.
func (c *cudaBackend) V41RoutedExpertGroupProject(w Tensor, x Tensor, rows int) (Tensor, error) {
	if !c.V41RoutedExpertGroupAvailable(w.Dtype, rows) {
		return Tensor{}, cudaV41GroupError("V41RoutedExpertGroupProject", fmt.Errorf("grouped projection not admitted for dtype %s rows %d", w.Dtype.String(), rows))
	}
	if len(w.Shape) != 2 || w.Shape[0] <= 0 || w.Shape[1] <= 0 || x.Dtype != F32 || x.Quant != nil || x.Numel() != rows*w.Shape[1] {
		return Tensor{}, cudaV41GroupError("V41RoutedExpertGroupProject", fmt.Errorf("%w: operand geometry", ErrV41RowLogGeometry))
	}
	outDim, in := w.Shape[0], w.Shape[1]
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.capturing {
		return Tensor{}, cudaV41GroupError("V41RoutedExpertGroupProject", fmt.Errorf("grouped projection during graph capture"))
	}
	wb, wOK := w.buf.(*cudaBuf)
	xb, xOK := x.buf.(*cudaBuf)
	if w.be != c || !wOK || wb == nil || wb.ptr == nil || wb.invalidForSubmit() ||
		x.be != c || !xOK || xb == nil || xb.ptr == nil || xb.invalidForSubmit() || xb.n < x.Numel()*4 {
		return Tensor{}, cudaV41GroupError("V41RoutedExpertGroupProject", fmt.Errorf("%w: operands must be live buffers owned by this backend", ErrV41RowLogGeometry))
	}
	wb = c.cudaBufForSubmit(w)
	xb = c.cudaBufForSubmit(x)
	y, yb := c.devTr([]int{rows, outDim}, F32)
	if err := cudaIQGEMVMulti(w.Dtype, wb, (*C.float)(xb.ptr), (*C.float)(yb.ptr), outDim, in, rows); err != nil {
		c.cudaFreeLocked(y)
		return Tensor{}, cudaV41GroupError("V41RoutedExpertGroupProject", err)
	}
	return y, nil
}

// V41RoutedExpertGroupGather packs rows of several F32 sources into one [total,width] panel
// by byte-exact device copies. It is gated by the grouped-union switch alone, so the union
// path does not depend on FAK_CUDA_V41_ROW_LOG.
func (c *cudaBackend) V41RoutedExpertGroupGather(spans []V41RowSpan, width int) (Tensor, error) {
	if c == nil || !cudaV41GroupedUnionEnabled() {
		return Tensor{}, cudaV41GroupError("V41RoutedExpertGroupGather", fmt.Errorf("grouped union disabled"))
	}
	return c.cudaV41RowGather("V41RoutedExpertGroupGather", spans, width)
}
