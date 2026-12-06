//go:build !cuda || !cgo

package compute

import (
	"context"
	"errors"
)

var errCUDAHotReloadUnsupported = errors.New("cuda hot reload requires a -tags cuda build")

func HotReloadCUDAKernel(_ context.Context, req CUDAHotReloadRequest) (CUDAHotReloadReceipt, error) {
	return CUDAHotReloadReceipt{
		Op:     req.Op,
		Status: "rejected",
		Reason: errCUDAHotReloadUnsupported.Error(),
	}, errCUDAHotReloadUnsupported
}

func HotReloadCUDABatch(_ context.Context, req CUDAHotReloadBatchRequest) (CUDAHotReloadBatchReceipt, error) {
	return CUDAHotReloadBatchReceipt{
		Op:          req.Op,
		WinnerIndex: -1,
	}, errCUDAHotReloadUnsupported
}

func RollbackCUDAKernel(_ context.Context, op string, _ int) (CUDAHotReloadReceipt, error) {
	return CUDAHotReloadReceipt{
		Op:     op,
		Status: "rejected",
		Reason: errCUDAHotReloadUnsupported.Error(),
	}, errCUDAHotReloadUnsupported
}

func CUDAHotReloadStatus() (bool, []CUDAHotReloadSlotStatus) {
	slots := make([]CUDAHotReloadSlotStatus, 0, len(cudaHROpNames))
	for _, name := range cudaHROpNames {
		slots = append(slots, CUDAHotReloadSlotStatus{
			Op:     name,
			Symbol: "builtin",
		})
	}
	return false, slots
}
