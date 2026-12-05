//go:build fak_cuda_capture_once_device_witness && (!cuda || !cgo || !fak_cuda_capture_once_qualification)

package model

import "testing"

func TestCUDAGraphOnceRequiredDenseModel(t *testing.T) {
	t.Fatal("capture-once required-device witness requires CGO_ENABLED=1 and cuda,fak_cuda_capture_once_qualification build tags; no skip or CPU fallback")
}
