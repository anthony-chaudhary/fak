//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"os"
	"strconv"
)

// cudaV41PrefillGemmDefaultMinRows is the smallest routed-expert row count that takes the grouped
// fp16 GEMM arm; smaller groups keep the resident i-quant GEMV, which is cheaper below this size.
const cudaV41PrefillGemmDefaultMinRows = 8

// cudaV41PrefillGemmMinRows reads FAK_V41_PREFILL_GEMM_MIN_ROWS. An unset, empty, non-numeric, or
// non-positive value keeps the default.
func cudaV41PrefillGemmMinRows() int {
	v, err := strconv.Atoi(os.Getenv("FAK_V41_PREFILL_GEMM_MIN_ROWS"))
	if err != nil || v <= 0 {
		return cudaV41PrefillGemmDefaultMinRows
	}
	return v
}

// cudaV41PrefillGemmSelected reports whether an expert panel of rows rows takes the grouped fp16
// GEMM arm. It is off unless FAK_V41_PREFILL_EXPERT_PANEL=1, so the default greedy path is unchanged.
func cudaV41PrefillGemmSelected(rows int) bool {
	return os.Getenv("FAK_V41_PREFILL_EXPERT_PANEL") == "1" && rows >= cudaV41PrefillGemmMinRows()
}

// cudaV41PrefillGemmPanelLocked runs Y[rows,out] = X[rows,in] @ W^T through the dequant-to-fp16 plus
// cublasGemmEx arm. The caller holds cudaMu; cudaV41PrefillDequantFP16 must not be used here because
// it takes cudaMu itself.
func cudaV41PrefillGemmPanelLocked(dt Dtype, wb *cudaBuf, x, y *C.float, out, in, rows int) error {
	fmtCode, err := cudaV41PrefillDequantFmt(dt)
	if err != nil {
		return err
	}
	if wb == nil || wb.ptr == nil {
		return fmt.Errorf("cudaV41PrefillGemm: nil weight buffer")
	}
	if out <= 0 || in <= 0 || rows <= 0 || in%rawIQSuper != 0 {
		return fmt.Errorf("cudaV41PrefillGemm: refused geometry out=%d in=%d rows=%d", out, in, rows)
	}
	// The weight buffer must hold the raw [out, in] matrix, as cudaV41PrefillDequantFP16 checks.
	if wantW := out * (in / rawIQSuper) * cudaV41PrefillDequantBytesPerSuper(dt); wb.n < wantW {
		return fmt.Errorf("cudaV41PrefillGemm: weight buffer too small (%d<%d)", wb.n, wantW)
	}
	if rc := C.fcuda_v41_prefill_gemm_panel(C.int(fmtCode), (*C.uint8_t)(wb.ptr), x, y, C.int(out), C.int(in), C.int(rows)); rc != 0 {
		return fmt.Errorf("cudaV41PrefillGemm: launch failed (code %d)", int(rc))
	}
	return nil
}

// cuda_v41_prefill_gemm.go -- cgo entry for the whole-matrix IQ-to-fp16 dequant that feeds the
// DS4.1 batched prefill GEMM (cuda/v41_prefill_dequant.cuh, ticket ds41-prefill-gemm-20261202).
//
// The device kernel decodes each resident super-block with the same grid tables and lane
// arithmetic as the decode GEMVs in cuda/iq_gemv.cuh, rounding each weight once to fp16 (RNE).
// It is only reachable behind FAK_V41_PREFILL_EXPERT_PANEL=1; the default greedy path does not
// call it.

// cudaV41PrefillDequantFmt maps a resident IQ dtype to the kernel's fmt code.
func cudaV41PrefillDequantFmt(dt Dtype) (int, error) {
	switch dt {
	case IQ2_XXS:
		return 0, nil
	case IQ2_XS:
		return 1, nil
	case IQ1_M:
		return 2, nil
	}
	return 0, fmt.Errorf("cudaV41PrefillDequant: unsupported dtype %s", dt.String())
}

// cudaV41PrefillDequantBytesPerSuper is the verbatim super-block size of each supported dtype.
func cudaV41PrefillDequantBytesPerSuper(dt Dtype) int {
	switch dt {
	case IQ2_XXS:
		return 66
	case IQ2_XS:
		return 74
	case IQ1_M:
		return 56
	}
	return 0
}

// cudaV41PrefillDequantFP16 dequantizes the resident [out, in] IQ1_M / IQ2_XXS / IQ2_XS matrix wb
// into the fp16 scratch dst (row-major, out*in*2 bytes). It takes cudaMu. Geometry is refused
// before the lock: in must be a multiple of 256, and both buffers must be large enough.
func cudaV41PrefillDequantFP16(dt Dtype, wb, dst *cudaBuf, out, in int) error {
	fmtCode, err := cudaV41PrefillDequantFmt(dt)
	if err != nil {
		return err
	}
	if wb == nil || wb.ptr == nil || dst == nil || dst.ptr == nil {
		return fmt.Errorf("cudaV41PrefillDequant: nil device buffer")
	}
	if out <= 0 || in <= 0 || in%rawIQSuper != 0 {
		return fmt.Errorf("cudaV41PrefillDequant: refused geometry out=%d in=%d", out, in)
	}
	wantW := out * (in / rawIQSuper) * cudaV41PrefillDequantBytesPerSuper(dt)
	wantY := out * in * 2
	if wb.n < wantW || dst.n < wantY {
		return fmt.Errorf("cudaV41PrefillDequant: buffer too small (weights %d<%d or fp16 %d<%d)", wb.n, wantW, dst.n, wantY)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := C.fcuda_v41_prefill_dequant_fp16(C.int(fmtCode), (*C.uint8_t)(wb.ptr), (*C.uint16_t)(dst.ptr), C.int(out), C.int(in))
	if rc != 0 {
		return fmt.Errorf("cudaV41PrefillDequant: launch failed (code %d)", int(rc))
	}
	return nil
}
