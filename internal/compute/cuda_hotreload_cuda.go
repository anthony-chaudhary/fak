//go:build cuda && cgo

package compute

/* #include "cuda_backend.h" */
import "C"

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"time"
	"unsafe"
)

type cudaHRSlotEntry struct {
	generation     int
	ptx            []byte
	symbol         string
	blockDim       int
	sharedMemBytes int
	digest         string
}

type cudaHRSlotState struct {
	mu      sync.Mutex
	history []cudaHRSlotEntry
}

var cudaHRSlots [3]cudaHRSlotState

func init() {
	for i := range cudaHRSlots {
		cudaHRSlots[i].history = []cudaHRSlotEntry{{generation: 0, symbol: "builtin"}}
	}
}

func resolveCUDAHotReloadPTX(ctx context.Context, req CUDAHotReloadRequest, defaultArch string) ([]byte, float64, error) {
	if strings.TrimSpace(req.PTXBase64) != "" {
		ptx, err := decodeCUDAHotReloadPTX(req.PTXBase64)
		return ptx, 0, err
	}
	arch := strings.TrimSpace(req.Arch)
	if arch == "" {
		arch = defaultArch
	}
	ptx, dur, err := CompileCUDAHotReloadPTX(ctx, req.SourcePath, req.SourceCode, arch)
	return ptx, float64(dur.Microseconds()) / 1000.0, err
}

func loadPTXIntoSlot(slot int, ptx []byte, symbol string, blockDim, sharedMem int) error {
	if len(ptx) == 0 {
		return errors.New("empty ptx image")
	}
	if len(symbol) == 0 || len(symbol) >= 128 {
		return errors.New("invalid kernel symbol length")
	}
	var symBuf [128]C.char
	for i := 0; i < len(symbol); i++ {
		symBuf[i] = C.char(symbol[i])
	}
	var errBuf [512]C.char
	rc := C.fcuda_hotreload_load_ptx(
		C.int(slot),
		unsafe.Pointer(&ptx[0]),
		C.size_t(len(ptx)),
		&symBuf[0],
		C.int(blockDim),
		C.int(sharedMem),
		&errBuf[0],
		C.int(len(errBuf)),
	)
	if rc != 0 {
		msg := strings.TrimSpace(C.GoString(&errBuf[0]))
		if msg == "" {
			msg = fmt.Sprintf("fcuda_hotreload_load_ptx returned %d", int(rc))
		}
		return errors.New(msg)
	}
	return nil
}

func ensureCUDADeviceForHotReload() (string, error) {
	if cudaDev != nil {
		return cudaDev.tier, nil
	}
	var name [256]C.char
	var sm C.int
	var total C.size_t
	if C.fcuda_init(&name[0], 256, &sm, &total) != 0 {
		return "", errors.New("cuda device unavailable")
	}
	return "sm_" + itoaC(int(sm)), nil
}

func HotReloadCUDAKernel(ctx context.Context, req CUDAHotReloadRequest) (CUDAHotReloadReceipt, error) {
	slotIdx, opName, err := parseCUDAHotReloadSlot(req.Op)
	if err != nil {
		return CUDAHotReloadReceipt{Op: req.Op, Status: "rejected", Reason: err.Error()}, err
	}
	if C.fcuda_hotreload_available() == 0 {
		err := errors.New("cuda driver API (libcuda.so.1) unavailable for hot reload")
		return CUDAHotReloadReceipt{Op: opName, Status: "rejected", Reason: err.Error()}, err
	}
	defaultArch, err := ensureCUDADeviceForHotReload()
	if err != nil {
		return CUDAHotReloadReceipt{Op: opName, Status: "rejected", Reason: err.Error()}, err
	}

	symbol := strings.TrimSpace(req.Symbol)
	if symbol == "" {
		symbol = defaultCUDAHotReloadSymbol(opName)
	}
	blockDim := req.blockDimOrDefault()
	ptx, compileMs, err := resolveCUDAHotReloadPTX(ctx, req, defaultArch)
	if err != nil {
		return CUDAHotReloadReceipt{
			Op:        opName,
			Symbol:    symbol,
			Status:    "rejected",
			CompileMs: compileMs,
			Reason:    err.Error(),
		}, err
	}
	digest := sha256Digest(ptx)

	slotState := &cudaHRSlots[slotIdx]
	slotState.mu.Lock()
	defer slotState.mu.Unlock()

	prev := slotState.history[len(slotState.history)-1]
	newGen := prev.generation + 1

	cudaMu.Lock()
	defer cudaMu.Unlock()

	parityChecked := req.parityEnabled()
	tol := req.parityTolerance()
	iters := req.benchmarkItersOrDefault()

	receipt := CUDAHotReloadReceipt{
		Op:                 opName,
		Symbol:             symbol,
		Generation:         prev.generation,
		PreviousGeneration: prev.generation,
		ArtifactDigest:     digest,
		CompileMs:          compileMs,
		ParityChecked:      parityChecked,
		ParityPassed:       !parityChecked,
	}

	baseOut, baseUs, err := runCUDAHotReloadOpBench(slotIdx, iters)
	if err != nil {
		receipt.Status = "rejected"
		receipt.Reason = fmt.Sprintf("baseline execution failed: %v", err)
		return receipt, err
	}
	receipt.BaselineUs = baseUs

	if err := loadPTXIntoSlot(slotIdx, ptx, symbol, blockDim, req.SharedMemBytes); err != nil {
		receipt.Status = "rejected"
		receipt.Reason = err.Error()
		return receipt, err
	}

	candOut, candUs, err := runCUDAHotReloadOpBench(slotIdx, iters)
	if err != nil {
		_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
		receipt.Status = "rejected"
		receipt.Reason = fmt.Sprintf("candidate execution failed: %v", err)
		return receipt, err
	}
	receipt.SwappedUs = candUs
	if candUs > 0 {
		receipt.SpeedupX = baseUs / candUs
	}

	if parityChecked {
		maxDiff, ok := compareFloatSlices(baseOut, candOut, tol)
		receipt.MaxAbsDiff = maxDiff
		receipt.ParityPassed = ok
		if !ok {
			_ = restoreCUDAHotReloadSlotLocked(slotIdx, prev)
			receipt.Status = "rejected"
			receipt.Reason = fmt.Sprintf("parity mismatch: max_abs_diff=%g exceeds tol=%g", maxDiff, tol)
			return receipt, errors.New(receipt.Reason)
		}
	}

	slotState.history = append(slotState.history, cudaHRSlotEntry{
		generation:     newGen,
		ptx:            ptx,
		symbol:         symbol,
		blockDim:       blockDim,
		sharedMemBytes: req.SharedMemBytes,
		digest:         digest,
	})
	receipt.Generation = newGen
	receipt.Status = "applied"
	receipt.Launches = uint64(C.fcuda_hotreload_launches(C.int(slotIdx)))
	return receipt, nil
}

func RollbackCUDAKernel(_ context.Context, op string, targetGen int) (CUDAHotReloadReceipt, error) {
	slotIdx, opName, err := parseCUDAHotReloadSlot(op)
	if err != nil {
		return CUDAHotReloadReceipt{Op: op, Status: "rejected", Reason: err.Error()}, err
	}
	slotState := &cudaHRSlots[slotIdx]
	slotState.mu.Lock()
	defer slotState.mu.Unlock()

	curr := slotState.history[len(slotState.history)-1]
	if curr.generation == 0 {
		return CUDAHotReloadReceipt{
			Op:                 opName,
			Symbol:             "builtin",
			Generation:         0,
			PreviousGeneration: 0,
			Status:             "rolled_back",
		}, nil
	}

	targetIdx := len(slotState.history) - 2
	if targetGen >= 0 {
		found := -1
		for i, e := range slotState.history {
			if e.generation == targetGen {
				found = i
				break
			}
		}
		if found < 0 {
			err := fmt.Errorf("generation %d not found for op %s", targetGen, opName)
			return CUDAHotReloadReceipt{Op: opName, Generation: curr.generation, Status: "rejected", Reason: err.Error()}, err
		}
		targetIdx = found
	}
	target := slotState.history[targetIdx]

	cudaMu.Lock()
	defer cudaMu.Unlock()

	if err := restoreCUDAHotReloadSlotLocked(slotIdx, target); err != nil {
		return CUDAHotReloadReceipt{Op: opName, Generation: curr.generation, Status: "rejected", Reason: err.Error()}, err
	}
	slotState.history = slotState.history[:targetIdx+1]
	return CUDAHotReloadReceipt{
		Op:                 opName,
		Symbol:             target.symbol,
		Generation:         target.generation,
		PreviousGeneration: curr.generation,
		Status:             "rolled_back",
		ArtifactDigest:     target.digest,
		Launches:           uint64(C.fcuda_hotreload_launches(C.int(slotIdx))),
	}, nil
}

func CUDAHotReloadStatus() (bool, []CUDAHotReloadSlotStatus) {
	avail := C.fcuda_hotreload_available() != 0
	out := make([]CUDAHotReloadSlotStatus, 0, len(cudaHROpNames))
	for idx, name := range cudaHROpNames {
		s := &cudaHRSlots[idx]
		s.mu.Lock()
		curr := s.history[len(s.history)-1]
		s.mu.Unlock()
		out = append(out, CUDAHotReloadSlotStatus{
			Op:             name,
			Active:         C.fcuda_hotreload_active(C.int(idx)) != 0,
			Symbol:         curr.symbol,
			Generation:     curr.generation,
			ArtifactDigest: curr.digest,
			BlockDim:       curr.blockDim,
			Launches:       uint64(C.fcuda_hotreload_launches(C.int(idx))),
		})
	}
	return avail, out
}

func restoreCUDAHotReloadSlotLocked(slot int, entry cudaHRSlotEntry) error {
	if entry.generation == 0 || len(entry.ptx) == 0 {
		if rc := C.fcuda_hotreload_unload(C.int(slot)); rc != 0 {
			return fmt.Errorf("fcuda_hotreload_unload returned %d", int(rc))
		}
		return nil
	}
	return loadPTXIntoSlot(slot, entry.ptx, entry.symbol, entry.blockDim, entry.sharedMemBytes)
}

func compareFloatSlices(ref, cand []float32, tol float64) (float64, bool) {
	if len(ref) != len(cand) {
		return math.Inf(1), false
	}
	maxDiff := 0.0
	for i := range ref {
		a := float64(ref[i])
		b := float64(cand[i])
		if math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) {
			return math.Inf(1), false
		}
		d := math.Abs(a - b)
		if d > maxDiff {
			maxDiff = d
		}
	}
	return maxDiff, maxDiff <= tol
}

func runCUDAHotReloadOpBench(slotIdx, iters int) ([]float32, float64, error) {
	switch slotIdx {
	case cudaHRSlotRMSNorm:
		const rows, n = 4, 1024
		const eps = float32(1e-5)
		x := make([]float32, rows*n)
		w := make([]float32, n)
		for i := range x {
			x[i] = float32(((i*17)%97)-48) * 0.05
		}
		for i := range w {
			w[i] = 0.75 + float32((i%13))*0.04
		}
		dX := C.fcuda_malloc(C.size_t(len(x) * 4))
		dW := C.fcuda_malloc(C.size_t(len(w) * 4))
		dY := C.fcuda_malloc(C.size_t(len(x) * 4))
		if dX == nil || dW == nil || dY == nil {
			if dX != nil {
				C.fcuda_free(dX)
			}
			if dW != nil {
				C.fcuda_free(dW)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dX)
		defer C.fcuda_free(dW)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dX, unsafe.Pointer(&x[0]), C.size_t(len(x)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d x failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dW, unsafe.Pointer(&w[0]), C.size_t(len(w)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d w failed: %d", int(rc))
		}

		C.fcuda_rmsnorm_f32((*C.float)(dX), (*C.float)(dW), (*C.float)(dY), C.int(rows), C.int(n), C.float(eps))
		C.fcuda_sync()

		out := make([]float32, len(x))
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(len(out)*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			C.fcuda_rmsnorm_f32((*C.float)(dX), (*C.float)(dW), (*C.float)(dY), C.int(rows), C.int(n), C.float(eps))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotSwiGLU:
		const n = 4096
		g := make([]float32, n)
		u := make([]float32, n)
		for i := range g {
			g[i] = float32(((i*13)%83)-41) * 0.08
			u[i] = float32(((i*7)%61)-30) * 0.05
		}
		dG := C.fcuda_malloc(C.size_t(n * 4))
		dU := C.fcuda_malloc(C.size_t(n * 4))
		dY := C.fcuda_malloc(C.size_t(n * 4))
		if dG == nil || dU == nil || dY == nil {
			if dG != nil {
				C.fcuda_free(dG)
			}
			if dU != nil {
				C.fcuda_free(dU)
			}
			if dY != nil {
				C.fcuda_free(dY)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dG)
		defer C.fcuda_free(dU)
		defer C.fcuda_free(dY)

		if rc := C.fcuda_h2d_checked(dG, unsafe.Pointer(&g[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d g failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dU, unsafe.Pointer(&u[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d u failed: %d", int(rc))
		}

		C.fcuda_swiglu_f32((*C.float)(dG), (*C.float)(dU), (*C.float)(dY), C.int(n))
		C.fcuda_sync()

		out := make([]float32, n)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dY, C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h y failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			C.fcuda_swiglu_f32((*C.float)(dG), (*C.float)(dU), (*C.float)(dY), C.int(n))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	case cudaHRSlotAdd:
		const n = 4096
		dstInit := make([]float32, n)
		src := make([]float32, n)
		for i := range dstInit {
			dstInit[i] = float32(i%53) * 0.03
			src[i] = float32(((i*11)%47)-23) * 0.04
		}
		dDst := C.fcuda_malloc(C.size_t(n * 4))
		dSrc := C.fcuda_malloc(C.size_t(n * 4))
		if dDst == nil || dSrc == nil {
			if dDst != nil {
				C.fcuda_free(dDst)
			}
			if dSrc != nil {
				C.fcuda_free(dSrc)
			}
			return nil, 0, errors.New("fcuda_malloc failed")
		}
		defer C.fcuda_free(dDst)
		defer C.fcuda_free(dSrc)

		if rc := C.fcuda_h2d_checked(dDst, unsafe.Pointer(&dstInit[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d dst failed: %d", int(rc))
		}
		if rc := C.fcuda_h2d_checked(dSrc, unsafe.Pointer(&src[0]), C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("h2d src failed: %d", int(rc))
		}

		C.fcuda_add_f32((*C.float)(dDst), (*C.float)(dSrc), C.int(n))
		C.fcuda_sync()

		out := make([]float32, n)
		if rc := C.fcuda_d2h_checked(unsafe.Pointer(&out[0]), dDst, C.size_t(n*4)); rc != 0 {
			return nil, 0, fmt.Errorf("d2h dst failed: %d", int(rc))
		}

		start := time.Now()
		for i := 0; i < iters; i++ {
			C.fcuda_add_f32((*C.float)(dDst), (*C.float)(dSrc), C.int(n))
		}
		C.fcuda_sync()
		us := float64(time.Since(start).Nanoseconds()) / float64(iters) / 1000.0
		return out, us, nil

	default:
		return nil, 0, fmt.Errorf("invalid hotreload slot %d", slotIdx)
	}
}
