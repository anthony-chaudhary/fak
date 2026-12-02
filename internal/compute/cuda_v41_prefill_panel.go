//go:build cuda && cgo

package compute

import "fmt"

// cuda_v41_prefill_panel.go -- the CUDA backend for the batched DeepSeek-V4.1
// routed-expert prefill panel (compute.V41PrefillExpertPanelBackend, seam
// internal/model/v41_prefill_expert_panel.go).
//
// The first working path reuses the resident i-quant warp-per-row GEMV
// (cudaIQGEMV, cuda/iq_gemv.cuh) with P = rows: Y[rows,out] = X[rows,in] @
// W[out,in]^T, decoding the verbatim super-blocks on device and accumulating in
// F32. One dispatch covers a whole expert panel; the weight bytes stay in VRAM
// as uploaded. Dequantize-to-fp16 plus cublasGemmEx, and per-ubatch staged
// upload on a copy stream, are NOT in this file yet.
//
// Qualification is deliberately withheld: V41PrefillExpertPanelQualified
// returns false, so the model seam keeps the per-row stream byte-for-byte
// until a witnessed qualification flips it. Supports refuses dtypes outside
// the census slate (IQ1_M, IQ2_XXS, IQ2_XS), any row count above the kernel's
// token ceiling, and any weight that is not a resident CUDA buffer.

// cudaV41PrefillPanelDtype reports whether the batched panel kernel has a
// dequant arm for dt. It is the production DS4.1 routed-expert slate.
func cudaV41PrefillPanelDtype(dt Dtype) bool {
	switch dt {
	case IQ1_M, IQ2_XXS, IQ2_XS:
		return true
	}
	return false
}

// V41PrefillExpertPanelQualified withholds serving admission. A CUDA build
// implements the panel methods but does not yet qualify them for serving.
func (c *cudaBackend) V41PrefillExpertPanelQualified() bool { return false }

// SupportsV41PrefillExpertPanel admits a resident row-major 2-D IQ1_M/IQ2_XXS/
// IQ2_XS weight with in % 256 == 0 for 2 through min(V41PrefillExpertPanelMaxRows,
// cudaIQGEMVMaxTokens) rows. It does not lock cudaMu: it reads only the tensor
// header and the buffer's static type.
func (c *cudaBackend) SupportsV41PrefillExpertPanel(weight Tensor, rows int) bool {
	if !cudaV41PrefillPanelDtype(weight.Dtype) || weight.Layout != RowMajor || len(weight.Shape) != 2 {
		return false
	}
	if rows < 2 || rows > V41PrefillExpertPanelMaxRows || rows > cudaIQGEMVMaxTokens {
		return false
	}
	out, in := weight.Shape[0], weight.Shape[1]
	if out <= 0 || in <= 0 || in%rawIQSuper != 0 {
		return false
	}
	_, resident := weight.buf.(*cudaBuf)
	return resident
}

// V41PrefillExpertPanel contracts rows activation rows through one resident
// expert projection in one device dispatch and returns a caller-owned flat F32
// [rows*out] tensor. Geometry is checked before the device lock. A selected
// device failure panics through cudaIQGEMV, matching MatMul's fatal path; it is
// never replayed on the host.
func (c *cudaBackend) V41PrefillExpertPanel(weight, input Tensor, rows int) (Tensor, error) {
	plan, err := validateV41PrefillExpertPanel(weight, input, rows)
	if err != nil {
		return Tensor{}, err
	}
	if !c.SupportsV41PrefillExpertPanel(weight, rows) {
		return Tensor{}, fmt.Errorf("compute: cuda V4.1 prefill expert panel does not admit dtype %s rows=%d", weight.Dtype, rows)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	wb := c.cudaBufForSubmit(weight)
	y, _ := c.devTr([]int{plan.Rows * plan.Out}, F32)
	cudaIQGEMV(weight.Dtype, wb, c.cf(input), c.cf(y), plan.Out, plan.In, plan.Rows)
	return y, nil
}
