//go:build cuda && cgo

package compute

import (
	"context"
	"math"
	"runtime"
	"testing"
	"time"
)

func TestCUDAHotReloadLivePTXParityAndRollback(t *testing.T) {
	ctx := context.Background()
	avail, _ := CUDAHotReloadStatus()
	if !avail {
		t.Skip("CUDA driver API unavailable on this host")
	}

	goodKernel := `
extern "C" __global__ void k_rmsnorm(const float *X, const float *W, float *Y, int rows, int n, float eps) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float *x = X + (size_t)r * n;
  float *y = Y + (size_t)r * n;
  __shared__ float red[256];
  float local = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) local += x[i] * x[i];
  red[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * inv * W[i];
}
`
	rec, err := HotReloadCUDAKernel(ctx, CUDAHotReloadRequest{
		Op:         "rmsnorm",
		SourceCode: goodKernel,
		Symbol:     "k_rmsnorm",
		BlockDim:   256,
	})
	if err != nil {
		t.Fatalf("HotReloadCUDAKernel good: %v (reason=%s)", err, rec.Reason)
	}
	if rec.Status != "applied" || !rec.ParityPassed || rec.MaxAbsDiff > 1e-4 || rec.Launches == 0 {
		t.Fatalf("unexpected good receipt: %+v", rec)
	}

	badKernel := `
extern "C" __global__ void k_rmsnorm(const float *X, const float *W, float *Y, int rows, int n, float eps) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float *x = X + (size_t)r * n;
  float *y = Y + (size_t)r * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * 2.0f * W[i];
}
`
	badRec, err := HotReloadCUDAKernel(ctx, CUDAHotReloadRequest{
		Op:         "rmsnorm",
		SourceCode: badKernel,
		Symbol:     "k_rmsnorm",
		BlockDim:   256,
	})
	if err == nil || badRec.Status != "rejected" || badRec.ParityPassed {
		t.Fatalf("expected bad kernel rejection, got rec=%+v err=%v", badRec, err)
	}

	rb, err := RollbackCUDAKernel(ctx, "rmsnorm", 0)
	if err != nil {
		t.Fatalf("RollbackCUDAKernel: %v", err)
	}
	if rb.Status != "rolled_back" || rb.Generation != 0 {
		t.Fatalf("unexpected rollback receipt: %+v", rb)
	}
}

func TestCUDAHotReloadNVRTC(t *testing.T) {
	ctx := context.Background()
	avail, _ := CUDAHotReloadStatus()
	if !avail {
		t.Skip("CUDA driver API unavailable on this host")
	}
	t.Setenv("FAK_PTX_CACHE_DIR", t.TempDir())

	warmSrc := `
extern "C" __global__ void k_add(const float *A, const float *B, float *C, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) C[i] = A[i] + B[i];
}
`
	ptxWarm, err := compilePTXViaNVRTC([]byte(warmSrc), "sm_120")
	if err != nil {
		t.Fatalf("compilePTXViaNVRTC warm: %v", err)
	}
	if len(ptxWarm) == 0 {
		t.Fatalf("compilePTXViaNVRTC returned empty PTX")
	}

	src := `
extern "C" __global__ void k_rmsnorm(const float *X, const float *W, float *Y, int rows, int n, float eps) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float *x = X + (size_t)r * n;
  float *y = Y + (size_t)r * n;
  __shared__ float red[256];
  float local = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) local += x[i] * x[i];
  red[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * inv * W[i];
}
`
	ptxCompileCacheMu.Lock()
	clear(ptxCompileCache)
	ptxCompileLRU.Init()
	ptxCompileCacheMu.Unlock()

	ptx, dur, err := CompileCUDAHotReloadPTX(ctx, "", src, "sm_120")
	if err != nil {
		t.Fatalf("CompileCUDAHotReloadPTX NVRTC: %v", err)
	}
	if len(ptx) == 0 {
		t.Fatalf("CompileCUDAHotReloadPTX returned empty PTX")
	}
	t.Logf("NVRTC cold compile sm_120: %v (%d bytes PTX)", dur, len(ptx))
	if dur >= 30*time.Millisecond {
		t.Fatalf("NVRTC cold compile latency %v >= 30ms", dur)
	}

	rec, err := HotReloadCUDAKernel(ctx, CUDAHotReloadRequest{
		Op:         "rmsnorm",
		SourceCode: src,
		Symbol:     "k_rmsnorm",
		Arch:       "sm_120",
		BlockDim:   256,
	})
	if err != nil {
		t.Fatalf("HotReloadCUDAKernel NVRTC: %v (reason=%s)", err, rec.Reason)
	}
	if rec.Status != "applied" || !rec.ParityPassed || rec.MaxAbsDiff > 1e-4 {
		t.Fatalf("unexpected NVRTC reload receipt: %+v", rec)
	}
	if _, err := RollbackCUDAKernel(ctx, "rmsnorm", 0); err != nil {
		t.Fatalf("RollbackCUDAKernel: %v", err)
	}
}

func TestCUDAHotReloadGraphRecapture(t *testing.T) {
	ctx := context.Background()
	avail, _ := CUDAHotReloadStatus()
	if !avail {
		t.Skip("CUDA driver API unavailable on this host")
	}
	gr := cudaOrSkip(t)
	be := gr
	restoreGraph := withGraphEnabled(true)
	defer restoreGraph()
	defer func() {
		_, _ = RollbackCUDAKernel(ctx, "rmsnorm", 0)
	}()

	const rows, n = 4, 256
	xData := make([]float32, rows*n)
	wData := make([]float32, n)
	for i := range xData {
		xData[i] = float32((i%17)-8) * 0.125
	}
	for i := range wData {
		wData[i] = 1.0 + float32(i%7)*0.05
	}
	xDev := be.Upload(NewF32(Default(), []int{rows, n}, xData), F32)
	wDev := be.Upload(NewF32(Default(), []int{n}, wData), F32)
	defer be.Recycle()

	runGraphStep := func() []float32 {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		_ = be.RMSNorm(xDev, wDev, 1e-5)
		be.Recycle()
		captured := gr.GraphBegin()
		if !captured {
			t.Fatalf("GraphBegin returned false")
		}
		out := be.RMSNorm(xDev, wDev, 1e-5)
		gr.GraphEndLaunch()
		res := append([]float32(nil), be.Read(out)...)
		be.Recycle()
		return res
	}

	baseOut := runGraphStep()

	kernelSrc := `
extern "C" __global__ void k_rmsnorm(const float *X, const float *W, float *Y, int rows, int n, float eps) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float *x = X + (size_t)r * n;
  float *y = Y + (size_t)r * n;
  __shared__ float red[256];
  float local = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) local += x[i] * x[i];
  red[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * inv * W[i];
}
`
	rec, err := HotReloadCUDAKernel(ctx, CUDAHotReloadRequest{
		Op:         "rmsnorm",
		SourceCode: kernelSrc,
		Symbol:     "k_rmsnorm",
		BlockDim:   256,
	})
	if err != nil || rec.Status != "applied" {
		t.Fatalf("HotReloadCUDAKernel: rec=%+v err=%v", rec, err)
	}

	launchesBefore := rec.Launches
	swappedOut := runGraphStep()
	_, statuses := CUDAHotReloadStatus()
	launchesAfter := statuses[cudaHRSlotRMSNorm].Launches
	if launchesAfter <= launchesBefore {
		t.Fatalf("expected recaptured graph to launch hot-reloaded kernel: before=%d after=%d", launchesBefore, launchesAfter)
	}
	for i := range baseOut {
		if d := math.Abs(float64(baseOut[i] - swappedOut[i])); d > 1e-4 {
			t.Fatalf("swapped graph output[%d] diff=%g > 1e-4", i, d)
		}
	}

	rb, err := RollbackCUDAKernel(ctx, "rmsnorm", 0)
	if err != nil || rb.Status != "rolled_back" {
		t.Fatalf("RollbackCUDAKernel: rec=%+v err=%v", rb, err)
	}
	launchesAtRB := rb.Launches
	rolledBackOut := runGraphStep()
	_, statusesAfterRB := CUDAHotReloadStatus()
	if statusesAfterRB[cudaHRSlotRMSNorm].Launches != launchesAtRB {
		t.Fatalf("expected rollback graph recapture to use builtin kernel: atRB=%d after=%d", launchesAtRB, statusesAfterRB[cudaHRSlotRMSNorm].Launches)
	}
	for i := range baseOut {
		if d := math.Abs(float64(baseOut[i] - rolledBackOut[i])); d > 1e-4 {
			t.Fatalf("rolled-back graph output[%d] diff=%g > 1e-4", i, d)
		}
	}
}
