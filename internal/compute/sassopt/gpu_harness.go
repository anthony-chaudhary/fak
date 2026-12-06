//go:build !(cuda && cgo)

package sassopt

import "context"

type GPUABBAHarness struct {
	DeviceOrdinal int
	WarmupIters   int
	TimedIters    int
}

func NewGPUABBAHarness(deviceOrdinal, warmupIters, timedIters int) *GPUABBAHarness {
	return &GPUABBAHarness{
		DeviceOrdinal: deviceOrdinal,
		WarmupIters:   warmupIters,
		TimedIters:    timedIters,
	}
}

func (h *GPUABBAHarness) Available() bool {
	return false
}

func (h *GPUABBAHarness) Measure(ctx context.Context, _ []byte, _ string) (TimingSample, error) {
	if err := ctx.Err(); err != nil {
		return TimingSample{}, err
	}
	return TimingSample{}, ErrNoCUDAGPU
}
