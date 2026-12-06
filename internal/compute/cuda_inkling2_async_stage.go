//go:build cuda && cgo

package compute

/* #include "cuda_backend.h" */
import "C"

import (
	"fmt"
	"unsafe"
)

func (c *cudaBackend) Inkling2AsyncStageH2D(dst Tensor, src []float32) error {
	if len(src) == 0 {
		return fmt.Errorf("compute: inkling2 async stage empty src")
	}
	db, ok := dst.buf.(*cudaBuf)
	if !ok || db == nil || db.ptr == nil {
		return fmt.Errorf("compute: inkling2 async stage invalid dst")
	}
	nbytes := C.size_t(len(src) * 4)
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_ink2_stage_h2d_async(db.ptr, unsafe.Pointer(&src[0]), nbytes); rc != 0 {
		return fmt.Errorf("compute: fcuda_ink2_stage_h2d_async failed (code %d)", int(rc))
	}
	return nil
}

func Inkling2AsyncStageStats() (copies, handoffs uint64) {
	var c, h C.uint64_t
	C.fcuda_ink2_stage_stats(&c, &h)
	return uint64(c), uint64(h)
}
