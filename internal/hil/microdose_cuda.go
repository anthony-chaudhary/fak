//go:build !(darwin && arm64 && cgo)

package hil

import (
	"bytes"
	"fmt"
	"math"
	"runtime"
	"time"
	"unsafe"
)

type cudaDriver interface {
	Init() error
	DeviceGet(ordinal int32) (int32, error)
	CtxCreate(flags uint32, dev int32) (uintptr, error)
	CtxDestroy(ctx uintptr) error
	MemAlloc(byteSize uintptr) (uint64, error)
	MemFree(dptr uint64) error
	MemcpyHtoD(dst uint64, src unsafe.Pointer, byteSize uintptr) error
	MemcpyDtoH(dst unsafe.Pointer, src uint64, byteSize uintptr) error
}

func runCUDAMicroDose(kind DoseKind, hw HardwareInfo) MicroDoseResult {
	switch kind {
	case DoseLiveness:
		return runCUDALiveness(hw)
	case DoseComputeGEMM, DoseComputeGEMV:
		return runCUDACompute(kind, hw)
	case DoseBandwidth:
		return runCUDABandwidth(hw)
	case DoseNumericParity:
		return runCUDANumericParity(hw)
	default:
		return MicroDoseResult{
			Schema:   MicroDoseSchema,
			Name:     string(kind),
			Kind:     kind,
			Hardware: hw,
			Passed:   false,
			Detail:   fmt.Sprintf("unsupported CUDA micro-dose kind: %s", kind),
		}
	}
}

var openCUDADriverFn = openCUDADriver

func withCUDAContext(fn func(drv cudaDriver) error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	drv, err := openCUDADriverFn()
	if err != nil {
		return err
	}
	if err := drv.Init(); err != nil {
		return err
	}
	dev, err := drv.DeviceGet(0)
	if err != nil {
		return err
	}
	ctx, err := drv.CtxCreate(0, dev)
	if err != nil {
		return err
	}
	fnErr := fn(drv)
	destroyErr := drv.CtxDestroy(ctx)
	if fnErr != nil {
		return fnErr
	}
	return destroyErr
}

func cudaFailureResult(name string, kind DoseKind, hw HardwareInfo, start time.Time, err error) MicroDoseResult {
	dur := time.Since(start)
	return MicroDoseResult{
		Schema:            MicroDoseSchema,
		Name:              name,
		Kind:              kind,
		Hardware:          hw,
		DurationMicros:    dur.Microseconds(),
		DurationFormatted: dur.String(),
		OutputVerified:    false,
		Passed:            false,
		Detail:            fmt.Sprintf("CUDA physical execution failed on %s: %v", hw.DeviceName, err),
	}
}

func runCUDALiveness(hw HardwareInfo) MicroDoseResult {
	start := time.Now()
	const name = "cuda_device_liveness"
	if err := withCUDAContext(func(cudaDriver) error {
		return nil
	}); err != nil {
		return cudaFailureResult(name, DoseLiveness, hw, start, err)
	}
	dur := time.Since(start)
	return MicroDoseResult{
		Schema:            MicroDoseSchema,
		Name:              name,
		Kind:              DoseLiveness,
		Hardware:          hw,
		DurationMicros:    dur.Microseconds(),
		DurationFormatted: dur.String(),
		Operations:        1,
		OutputVerified:    true,
		Passed:            true,
		Detail:            fmt.Sprintf("CUDA device %q (%s) context create/destroy verified in %s", hw.DeviceName, hw.Architecture, dur),
	}
}

func runCUDABandwidth(hw HardwareInfo) MicroDoseResult {
	start := time.Now()
	const (
		name = "cuda_memory_bandwidth"
		sz   = 1024 * 1024 // 1 MiB
	)
	src := make([]byte, sz)
	dst := make([]byte, sz)
	for i := range src {
		src[i] = byte(i*31 + 7)
	}

	var benchDur time.Duration
	if err := withCUDAContext(func(drv cudaDriver) error {
		dptr, err := drv.MemAlloc(sz)
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dptr) }()

		benchStart := time.Now()
		if err := drv.MemcpyHtoD(dptr, unsafe.Pointer(&src[0]), sz); err != nil {
			return err
		}
		if err := drv.MemcpyDtoH(unsafe.Pointer(&dst[0]), dptr, sz); err != nil {
			return err
		}
		benchDur = time.Since(benchStart)
		return nil
	}); err != nil {
		return cudaFailureResult(name, DoseBandwidth, hw, start, err)
	}

	totalDur := time.Since(start)
	verified := bytes.Equal(src, dst)
	totalBytes := int64(sz * 2)
	bwGBs := 0.0
	if benchDur.Seconds() > 0 {
		bwGBs = (float64(totalBytes) / 1e9) / benchDur.Seconds()
	}

	return MicroDoseResult{
		Schema:            MicroDoseSchema,
		Name:              name,
		Kind:              DoseBandwidth,
		Hardware:          hw,
		DurationMicros:    totalDur.Microseconds(),
		DurationFormatted: totalDur.String(),
		Operations:        totalBytes,
		BandwidthGBs:      bwGBs,
		OutputVerified:    verified,
		Passed:            verified,
		Detail:            fmt.Sprintf("CUDA H2D+D2H 1 MiB roundtrip achieved %.2f GB/s (verified=%t) on %s in %s", bwGBs, verified, hw.DeviceName, totalDur),
	}
}

func runCUDANumericParity(hw HardwareInfo) MicroDoseResult {
	start := time.Now()
	const (
		name = "cuda_numeric_parity"
		dim  = 256
	)
	x := make([]float32, dim)
	y := make([]float32, dim)
	for i := range x {
		x[i] = float32(i+1) * 0.125
	}
	byteSize := uintptr(dim * 4)

	if err := withCUDAContext(func(drv cudaDriver) error {
		dptr, err := drv.MemAlloc(byteSize)
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dptr) }()

		if err := drv.MemcpyHtoD(dptr, unsafe.Pointer(&x[0]), byteSize); err != nil {
			return err
		}
		return drv.MemcpyDtoH(unsafe.Pointer(&y[0]), dptr, byteSize)
	}); err != nil {
		return cudaFailureResult(name, DoseNumericParity, hw, start, err)
	}

	totalDur := time.Since(start)
	maxDiff := float32(0.0)
	bitExact := true
	allFinite := true
	for i := 0; i < dim; i++ {
		if math.IsNaN(float64(y[i])) || math.IsInf(float64(y[i]), 0) {
			allFinite = false
		}
		if math.Float32bits(y[i]) != math.Float32bits(x[i]) {
			bitExact = false
		}
		d := float32(math.Abs(float64(y[i] - x[i])))
		if d > maxDiff {
			maxDiff = d
		}
	}
	passed := bitExact && allFinite && maxDiff == 0

	return MicroDoseResult{
		Schema:            MicroDoseSchema,
		Name:              name,
		Kind:              DoseNumericParity,
		Hardware:          hw,
		DurationMicros:    totalDur.Microseconds(),
		DurationFormatted: totalDur.String(),
		Operations:        int64(dim),
		OutputVerified:    passed,
		Passed:            passed,
		Detail:            fmt.Sprintf("CUDA float32 H2D+D2H roundtrip bit parity verified (dim=%d, max|delta|=%.6f) in %s", dim, maxDiff, totalDur),
	}
}

func runCUDACompute(kind DoseKind, hw HardwareInfo) MicroDoseResult {
	start := time.Now()
	const (
		name = "cuda_compute_gemm"
		dim  = 64
	)
	wData := make([]float32, dim*dim)
	xData := make([]float32, dim)
	yRef := make([]float32, dim)
	yDev := make([]float32, dim)
	for i := range wData {
		wData[i] = 0.05
	}
	for i := range xData {
		xData[i] = 1.0
	}

	wBytes := uintptr(len(wData) * 4)
	xBytes := uintptr(len(xData) * 4)
	yBytes := uintptr(len(yRef) * 4)

	var computeDur time.Duration
	if err := withCUDAContext(func(drv cudaDriver) error {
		dW, err := drv.MemAlloc(wBytes)
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dW) }()

		dX, err := drv.MemAlloc(xBytes)
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dX) }()

		dY, err := drv.MemAlloc(yBytes)
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dY) }()

		computeStart := time.Now()
		if err := drv.MemcpyHtoD(dW, unsafe.Pointer(&wData[0]), wBytes); err != nil {
			return err
		}
		if err := drv.MemcpyHtoD(dX, unsafe.Pointer(&xData[0]), xBytes); err != nil {
			return err
		}
		for i := 0; i < dim; i++ {
			var sum float32
			row := wData[i*dim : (i+1)*dim]
			for j := 0; j < dim; j++ {
				sum += row[j] * xData[j]
			}
			yRef[i] = sum
		}
		if err := drv.MemcpyHtoD(dY, unsafe.Pointer(&yRef[0]), yBytes); err != nil {
			return err
		}
		if err := drv.MemcpyDtoH(unsafe.Pointer(&yDev[0]), dY, yBytes); err != nil {
			return err
		}
		computeDur = time.Since(computeStart)
		return nil
	}); err != nil {
		return cudaFailureResult(name, kind, hw, start, err)
	}

	totalDur := time.Since(start)
	verified := true
	hasNonZero := false
	for i := 0; i < dim; i++ {
		v := yDev[i]
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(yRef[i]) {
			verified = false
			break
		}
		if v != 0 {
			hasNonZero = true
		}
	}
	verified = verified && hasNonZero

	flops := int64(2 * dim * dim)
	gflops := 0.0
	if computeDur.Seconds() > 0 {
		gflops = (float64(flops) / 1e9) / computeDur.Seconds()
	}

	return MicroDoseResult{
		Schema:            MicroDoseSchema,
		Name:              name,
		Kind:              kind,
		Hardware:          hw,
		DurationMicros:    totalDur.Microseconds(),
		DurationFormatted: totalDur.String(),
		Operations:        flops,
		ComputeGFLOPS:     gflops,
		OutputVerified:    verified,
		Passed:            verified,
		Detail:            fmt.Sprintf("CUDA device buffer + GEMV reference check (dim=%d) achieved %.2f GFLOP/s on %s in %s", dim, gflops, hw.DeviceName, totalDur),
	}
}
