//go:build cuda && cgo

package compute

import (
	"context"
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
