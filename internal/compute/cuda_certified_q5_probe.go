//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
extern int fcuda_certified_q5_dump_q8_1(const float *x, void *out, int in, int p);
extern int fcuda_qwen35_iq2_sequence_fence(void);
*/
import "C"

import "fmt"

func (c *cudaBackend) Ink2CertifiedQ5Approx(w Tensor, x, y Ink2Ref, rows int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if !cudaQ56KMMQQualification || w.Dtype != Q5_K || len(w.Shape) != 2 {
		return fmt.Errorf("certified Q5 probe requires the qualified Q5_K MMQ archive")
	}
	wb := c.cudaBufForSubmit(w)
	return ink2Status("certified Q5 probe", C.fcuda_q56k_mmq_matmul_checked_f32(
		(*C.uint8_t)(wb.ptr), c.ink2F(x), c.ink2F(y), C.int(w.Shape[0]), C.int(w.Shape[1]), C.int(rows), 5))
}

func (c *cudaBackend) Ink2CertifiedQ5Metadata(x, dst Ink2Ref, in, rows int) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return ink2Status("certified Q5 DS4 copy", C.fcuda_certified_q5_dump_q8_1(
		c.ink2F(x), c.ink2Ptr(dst), C.int(in), C.int(rows)))
}

func (c *cudaBackend) Ink2CertifiedQ5Fence() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return ink2Status("certified Q5 probe fence", C.fcuda_qwen35_iq2_sequence_fence())
}
