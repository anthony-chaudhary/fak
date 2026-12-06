//go:build cuda && cgo

package compute

import (
	"context"
	"testing"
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
