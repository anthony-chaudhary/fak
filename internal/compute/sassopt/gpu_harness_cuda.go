//go:build cuda && cgo

package sassopt

import (
	"context"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute/cubinelf"
)

type GPUKernelLauncher func(ctx context.Context, cubin []byte, kernelName string, warmupIters, timedIters int) (float64, string, error)

type GPUABBAHarness struct {
	DeviceOrdinal int
	WarmupIters   int
	TimedIters    int
	ExpectedSM    uint32
	Launcher      GPUKernelLauncher
}

func NewGPUABBAHarness(deviceOrdinal, warmupIters, timedIters int) *GPUABBAHarness {
	return &GPUABBAHarness{
		DeviceOrdinal: deviceOrdinal,
		WarmupIters:   warmupIters,
		TimedIters:    timedIters,
	}
}

func (h *GPUABBAHarness) Available() bool {
	return h != nil && h.Launcher != nil
}

func (h *GPUABBAHarness) Measure(ctx context.Context, cubin []byte, kernelName string) (TimingSample, error) {
	if err := ctx.Err(); err != nil {
		return TimingSample{}, err
	}
	if !h.Available() {
		return TimingSample{}, ErrNoCUDAGPU
	}
	proof, err := cubinelf.ValidateCubinBytes(cubin, kernelName, h.ExpectedSM)
	if err != nil {
		return TimingSample{}, fmt.Errorf("sassopt: pre-launch cubin validation: %w", err)
	}
	warmup := h.WarmupIters
	if warmup <= 0 {
		warmup = 5
	}
	timed := h.TimedIters
	if timed <= 0 {
		timed = 50
	}
	ns, witness, err := h.Launcher(ctx, cubin, proof.KernelName, warmup, timed)
	if err != nil {
		return TimingSample{}, err
	}
	if witness == "" {
		witness = fmt.Sprintf("cuda-dev%d:%s", h.DeviceOrdinal, proof.String())
	}
	return TimingSample{
		DurationNS: ns,
		Witness:    witness,
	}, nil
}
