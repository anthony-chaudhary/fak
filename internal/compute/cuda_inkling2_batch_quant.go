//go:build cuda && cgo

package compute

// #include "cuda_inkling2_kernels.h"
import "C"

import (
	"fmt"
	"unsafe"
)

var _ Inkling2BatchCombineConvDevice = (*cudaBackend)(nil)
var _ Inkling2BatchQuantKVDevice = (*cudaBackend)(nil)

func (c *cudaBackend) Ink2BCombineConv(down, wts Ink2Ref, k int, w, hist, out, resid Ink2Ref, n, kn int, norm float32, st Ink2SeqStrides, rows int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	sp := ink2Strides(st)
	defer C.free(unsafe.Pointer(sp))
	return ink2Status("combine conv seq", C.fcuda_ink2_combine_conv_seq(c.ink2F(down), c.ink2F(wts), C.int(k), c.ink2F(w),
		c.ink2F(hist), c.ink2F(out), c.ink2F(resid), C.int(n), C.int(kn), C.float(norm), sp, C.int(rows)))
}

func (c *cudaBackend) Ink2BQKVPostFP8(q, r, k, v, qclip, rclip, kcache, vcache, kscale, vscale, overflow, meta Ink2Ref, p Ink2AttnParams, cap int, cv *Ink2KVConv, st Ink2SeqStrides, n int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var conv **C.float
	var kNorm, vNorm C.float
	var kn C.int
	if cv != nil {
		ptrs := (*[6]*C.float)(C.malloc(C.size_t(6 * unsafe.Sizeof(uintptr(0)))))
		defer C.free(unsafe.Pointer(ptrs))
		ptrs[0], ptrs[1], ptrs[2] = c.ink2F(cv.KW), c.ink2F(cv.VW), c.ink2F(cv.KDyn)
		ptrs[3], ptrs[4], ptrs[5] = c.ink2F(cv.VDyn), c.ink2F(cv.KHist), c.ink2F(cv.VHist)
		conv = (**C.float)(unsafe.Pointer(ptrs))
		kNorm, vNorm, kn = C.float(cv.KNorm), C.float(cv.VNorm), C.int(cv.Kn)
	}
	sp := ink2Strides(st)
	defer C.free(unsafe.Pointer(sp))
	return ink2Status("qkv post fp8 seq", C.fcuda_ink2_qkv_post_fp8_seq(c.ink2F(q), c.ink2F(r), c.ink2F(k), c.ink2F(v), c.ink2F(qclip), c.ink2F(rclip),
		(*C.uint8_t)(c.ink2Ptr(kcache)), (*C.uint8_t)(c.ink2Ptr(vcache)), c.ink2F(kscale), c.ink2F(vscale), c.ink2I(overflow),
		c.ink2F(meta), C.int(p.Heads), C.int(p.KVHeads), C.int(p.HeadDim), C.int(p.RelLen),
		C.float(p.QKClip), C.float(p.RelClip), C.float(p.Eps), ink2Bool(p.Global), C.float(p.Alpha), C.float(p.Floor), C.int(cap),
		conv, kNorm, vNorm, kn, sp, C.int(n)))
}

func (c *cudaBackend) Ink2BAttendFP8(q, r, sinks, relBias, kcache, vcache, kscale, vscale, scores, out, meta Ink2Ref, p Ink2AttnParams, extent, window, cap int, st Ink2SeqStrides, n int) error {
	if st.Scores%2 != 0 || scores.Off%2 != 0 {
		return fmt.Errorf("cuda inkling2 attend fp8 seq: scores offset %d stride %d not float64-aligned", scores.Off, st.Scores)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	sp := ink2Strides(st)
	defer C.free(unsafe.Pointer(sp))
	return ink2Status("attend fp8 seq", C.fcuda_ink2_attend_fp8_seq(c.ink2F(q), c.ink2F(r), c.ink2F(sinks), c.ink2F(relBias),
		(*C.uint8_t)(c.ink2Ptr(kcache)), (*C.uint8_t)(c.ink2Ptr(vcache)), c.ink2F(kscale), c.ink2F(vscale),
		(*C.double)(c.ink2Ptr(scores)), c.ink2F(out), c.ink2F(meta), C.int(p.Heads), C.int(p.KVHeads),
		C.int(p.HeadDim), C.int(p.RelLen), C.int(extent), C.int(window), C.int(cap), C.float(p.Scale), sp, C.int(n)))
}

func (c *cudaBackend) Ink2BQKVPostNVFP4(q, r, k, v, qclip, rclip, kcache, vcache, kscale, vscale, overflow, meta Ink2Ref, p Ink2AttnParams, cap int, cv *Ink2KVConv, st Ink2SeqStrides, n int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var conv **C.float
	var kNorm, vNorm C.float
	var kn C.int
	if cv != nil {
		ptrs := (*[6]*C.float)(C.malloc(C.size_t(6 * unsafe.Sizeof(uintptr(0)))))
		defer C.free(unsafe.Pointer(ptrs))
		ptrs[0], ptrs[1], ptrs[2] = c.ink2F(cv.KW), c.ink2F(cv.VW), c.ink2F(cv.KDyn)
		ptrs[3], ptrs[4], ptrs[5] = c.ink2F(cv.VDyn), c.ink2F(cv.KHist), c.ink2F(cv.VHist)
		conv = (**C.float)(unsafe.Pointer(ptrs))
		kNorm, vNorm, kn = C.float(cv.KNorm), C.float(cv.VNorm), C.int(cv.Kn)
	}
	sp := ink2Strides(st)
	defer C.free(unsafe.Pointer(sp))
	return ink2Status("qkv post nvfp4 seq", C.fcuda_ink2_qkv_post_nvfp4_seq(c.ink2F(q), c.ink2F(r), c.ink2F(k), c.ink2F(v), c.ink2F(qclip), c.ink2F(rclip),
		(*C.uint8_t)(c.ink2Ptr(kcache)), (*C.uint8_t)(c.ink2Ptr(vcache)), (*C.uint8_t)(c.ink2Ptr(kscale)), (*C.uint8_t)(c.ink2Ptr(vscale)), c.ink2I(overflow),
		c.ink2F(meta), C.int(p.Heads), C.int(p.KVHeads), C.int(p.HeadDim), C.int(p.RelLen),
		C.float(p.QKClip), C.float(p.RelClip), C.float(p.Eps), ink2Bool(p.Global), C.float(p.Alpha), C.float(p.Floor), C.int(cap),
		conv, kNorm, vNorm, kn, sp, C.int(n)))
}

func (c *cudaBackend) Ink2BAttendNVFP4(q, r, sinks, relBias, kcache, vcache, kscale, vscale, scores, out, meta Ink2Ref, p Ink2AttnParams, extent, window, cap int, st Ink2SeqStrides, n int) error {
	if st.Scores%2 != 0 || scores.Off%2 != 0 {
		return fmt.Errorf("cuda inkling2 attend nvfp4 seq: scores offset %d stride %d not float64-aligned", scores.Off, st.Scores)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	sp := ink2Strides(st)
	defer C.free(unsafe.Pointer(sp))
	return ink2Status("attend nvfp4 seq", C.fcuda_ink2_attend_nvfp4_seq(c.ink2F(q), c.ink2F(r), c.ink2F(sinks), c.ink2F(relBias),
		(*C.uint8_t)(c.ink2Ptr(kcache)), (*C.uint8_t)(c.ink2Ptr(vcache)), (*C.uint8_t)(c.ink2Ptr(kscale)), (*C.uint8_t)(c.ink2Ptr(vscale)),
		(*C.double)(c.ink2Ptr(scores)), c.ink2F(out), c.ink2F(meta), C.int(p.Heads), C.int(p.KVHeads),
		C.int(p.HeadDim), C.int(p.RelLen), C.int(extent), C.int(window), C.int(cap), C.float(p.Scale), sp, C.int(n)))
}
