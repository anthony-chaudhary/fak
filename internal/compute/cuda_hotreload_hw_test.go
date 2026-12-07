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

	_, statusesBefore := CUDAHotReloadStatus()
	launchesBefore := statusesBefore[cudaHRSlotRMSNorm].LiveDecodeLaunches
	if launchesBefore != 0 {
		t.Fatalf("expected live_decode_launches == 0 immediately after commit, got %d", launchesBefore)
	}
	swappedOut := runGraphStep()
	_, statuses := CUDAHotReloadStatus()
	launchesAfter := statuses[cudaHRSlotRMSNorm].LiveDecodeLaunches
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

func runHotReloadSlotParityCase(t *testing.T, op, symbol string, blockDim int, goodSrc, badSrc string) {
	t.Helper()
	ctx := context.Background()
	avail, _ := CUDAHotReloadStatus()
	if !avail {
		t.Skip("CUDA driver API unavailable on this host")
	}
	defer func() {
		_, _ = RollbackCUDAKernel(ctx, op, 0)
	}()

	rec, err := HotReloadCUDAKernel(ctx, CUDAHotReloadRequest{
		Op:         op,
		SourceCode: goodSrc,
		Symbol:     symbol,
		BlockDim:   blockDim,
	})
	if err != nil {
		t.Fatalf("HotReloadCUDAKernel(%s) good: %v (reason=%s)", op, err, rec.Reason)
	}
	if rec.Status != "applied" || !rec.ParityPassed || rec.MaxAbsDiff > 1e-4 || rec.Launches == 0 {
		t.Fatalf("unexpected good %s receipt: %+v", op, rec)
	}
	slotIdx, _, err := parseCUDAHotReloadSlot(op)
	if err != nil {
		t.Fatalf("parseCUDAHotReloadSlot(%s): %v", op, err)
	}
	_, statuses := CUDAHotReloadStatus()
	if statuses[slotIdx].LiveDecodeLaunches != 0 {
		t.Fatalf("expected %s live_decode_launches == 0 immediately after commit, got %d", op, statuses[slotIdx].LiveDecodeLaunches)
	}

	badRec, err := HotReloadCUDAKernel(ctx, CUDAHotReloadRequest{
		Op:         op,
		SourceCode: badSrc,
		Symbol:     symbol,
		BlockDim:   blockDim,
	})
	if err == nil || badRec.Status != "rejected" || badRec.ParityPassed {
		t.Fatalf("expected bad %s rejection, got rec=%+v err=%v", op, badRec, err)
	}

	rb, err := RollbackCUDAKernel(ctx, op, 0)
	if err != nil {
		t.Fatalf("RollbackCUDAKernel(%s): %v", op, err)
	}
	if rb.Status != "rolled_back" || rb.Generation != 0 {
		t.Fatalf("unexpected %s rollback receipt: %+v", op, rb)
	}
}

func TestCUDAHotReloadDecodeSlotsParityAndRollback(t *testing.T) {
	runHotReloadSlotParityCase(t, "argmax", "k_argmax", 256, `
extern "C" __global__ void k_argmax(const float *L, int n, int *outIdx) {
  __shared__ float vals[256];
  __shared__ int idxs[256];
  int tid = threadIdx.x;
  float bv = -__int_as_float(0x7f800000);
  int bi = 0;
  bool has = false;
  for (int i = tid; i < n; i += blockDim.x) {
    float v = L[i];
    if (!has || v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
      has = true;
    }
  }
  vals[tid] = has ? bv : -__int_as_float(0x7f800000);
  idxs[tid] = has ? bi : n;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      float ov = vals[tid + s];
      int oi = idxs[tid + s];
      if (ov > vals[tid] || (ov == vals[tid] && oi < idxs[tid])) {
        vals[tid] = ov;
        idxs[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) *outIdx = idxs[0];
}
`, `
extern "C" __global__ void k_argmax(const float *L, int n, int *outIdx) {
  if (threadIdx.x == 0) *outIdx = (n > 1 ? 1 : 0);
}
`)

	runHotReloadSlotParityCase(t, "q4k_gemv", "k_q4k_gemv", 256, `
extern "C" __global__ void k_q4k_gemv(const unsigned char *Q4K, const float2 *coeff, const float *X, float *Y, int out, int in, int P) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int row_warp = warp & 3;
  int row = warp >> 2;
  int o = blockIdx.x * 2 + row;
  int t = blockIdx.y;
  bool active = o < out && t < P;
  int nsb = in / 256;
  const unsigned char *wrow = active ? Q4K + (size_t)o * nsb * 144 : Q4K;
  const float *xrow = active ? X + (size_t)t * in : X;
  float sum = 0.f;
  if (active) {
    for (int sb = row_warp; sb < nsb; sb += 4) {
      const unsigned char *q = wrow + (size_t)sb * 144 + 16;
      const float2 *cb = coeff + ((size_t)o * nsb + sb) * 8;
      const float *xb = xrow + (size_t)sb * 256;
      for (int group = 0; group < 8; group++) {
        int qi = (group >> 1) * 32 + lane;
        unsigned char packed = q[qi];
        int code = (group & 1) ? (packed >> 4) : (packed & 0x0f);
        float2 c = cb[group];
        float w = c.x * (float)code - c.y;
        sum = fmaf(w, xb[group * 32 + lane], sum);
      }
    }
  }
  for (int delta = 16; delta > 0; delta >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, delta);
  }
  __shared__ float sm[2][4];
  if (lane == 0) sm[row][row_warp] = sum;
  __syncthreads();
  if (active && row_warp == 0 && lane == 0) {
    Y[(size_t)t * out + o] = sm[row][0] + sm[row][1] + sm[row][2] + sm[row][3];
  }
}
`, `
extern "C" __global__ void k_q4k_gemv(const unsigned char *Q4K, const float2 *coeff, const float *X, float *Y, int out, int in, int P) {
  int o = blockIdx.x * 2 + (threadIdx.x >> 7);
  int t = blockIdx.y;
  if (o < out && t < P && (threadIdx.x & 127) == 0) Y[(size_t)t * out + o] = 0.f;
}
`)

	runHotReloadSlotParityCase(t, "q8_0_gemv", "k_q8_0_gemv", 256, `
extern "C" __global__ void k_q8_0_gemv(const signed char *W, const float *Wscale, const signed char *qX, const float *xScale, float *Y, int out, int in, int P, int block) {
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  int t = blockIdx.y;
  if (o >= out || t >= P) return;
  int nblk = in / block;
  const signed char *wrow = W + (size_t)o * in;
  const float *wsc = Wscale + (size_t)o * nblk;
  const signed char *xrow = qX + (size_t)t * in;
  const float *xsc = xScale + (size_t)t * nblk;
  float sum = 0.f;
  for (int b = lane; b < nblk; b += 32) {
    int acc = 0;
    for (int i = 0; i < block; ++i) {
      acc += (int)wrow[(size_t)b * block + i] * (int)xrow[(size_t)b * block + i];
    }
    sum += (float)acc * wsc[b] * xsc[b];
  }
  for (int delta = 16; delta > 0; delta >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, delta);
  }
  if (lane == 0) Y[(size_t)t * out + o] = sum;
}
`, `
extern "C" __global__ void k_q8_0_gemv(const signed char *W, const float *Wscale, const signed char *qX, const float *xScale, float *Y, int out, int in, int P, int block) {
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  int t = blockIdx.y;
  if (o < out && t < P && lane == 0) Y[(size_t)t * out + o] = 0.f;
}
`)

	runHotReloadSlotParityCase(t, "rope", "k_rope", 128, `
extern "C" __global__ void k_rope(float *X, int pos, int nHeads, int headDim, double theta, const int *position) {
  int half = headDim / 2;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nHeads * half) return;
  int h = t / half, j = t % half;
  double inv = 1.0 / pow(theta, (double)(2 * j) / (double)headDim);
  double a = (double)pos * inv;
  float c = (float)cos(a), s = (float)sin(a);
  float *hv = X + (size_t)h * headDim;
  float x0 = hv[j], x1 = hv[j + half];
  hv[j] = x0 * c - x1 * s;
  hv[j + half] = x1 * c + x0 * s;
}
`, `
extern "C" __global__ void k_rope(float *X, int pos, int nHeads, int headDim, double theta, const int *position) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < nHeads * (headDim / 2)) X[t] = 0.f;
}
`)

	runHotReloadSlotParityCase(t, "flash_attention", "k_flash_attention", 128, `
extern "C" __global__ void k_flash_attention(const float *Q, const float *K, const float *V, float *Out, int nPos, int nH, int nKV, int hd, float scale, const int *position) {
  int h = blockIdx.x;
  if (h >= nH) return;
  int bdim = blockDim.x;
  int grp = nH / nKV;
  int kvh = h / grp;
  int w = nKV * hd;
  const float *qh = Q + (size_t)h * hd;
  extern __shared__ float smem[];
  float *qs = smem;
  float *red = smem + hd;
  int tid = threadIdx.x;
  for (int d = tid; d < hd; d += bdim) qs[d] = qh[d];
  __syncthreads();
  float m = -__int_as_float(0x7f800000);
  float l = 0.f;
  float acc[8];
  for (int k = 0; k < 8; k++) acc[k] = 0.f;
  for (int j = 0; j < nPos; j++) {
    const float *kj = K + (size_t)j * w + (size_t)kvh * hd;
    float partial = 0.f;
    for (int d = tid; d < hd; d += bdim) partial += qs[d] * kj[d];
    red[tid] = partial;
    __syncthreads();
    for (int s = bdim / 2; s > 0; s >>= 1) {
      if (tid < s) red[tid] += red[tid + s];
      __syncthreads();
    }
    float sc = red[0] * scale;
    __syncthreads();
    float mNew = fmaxf(m, sc);
    float corr = expf(m - mNew);
    float p = expf(sc - mNew);
    l = l * corr + p;
    const float *vj = V + (size_t)j * w + (size_t)kvh * hd;
    int k = 0;
    for (int d = tid; d < hd; d += bdim, k++) acc[k] = acc[k] * corr + p * vj[d];
    m = mNew;
  }
  float invL = l > 0.f ? 1.f / l : 0.f;
  int k = 0;
  for (int d = tid; d < hd; d += bdim, k++) Out[(size_t)h * hd + d] = acc[k] * invL;
}
`, `
extern "C" __global__ void k_flash_attention(const float *Q, const float *K, const float *V, float *Out, int nPos, int nH, int nKV, int hd, float scale, const int *position) {
  int h = blockIdx.x;
  if (h >= nH) return;
  for (int d = threadIdx.x; d < hd; d += blockDim.x) Out[(size_t)h * hd + d] = 0.f;
}
`)

	runHotReloadSlotParityCase(t, "q4k_mmvq", "k_q4k_mmvq", 128, `
static __device__ __forceinline__ float f16_to_f32(unsigned short h) {
  unsigned int s = (unsigned int)(h & 0x8000u) << 16;
  unsigned int e = (h >> 10) & 0x1fu;
  unsigned int m = h & 0x03ffu;
  if (e == 0u) {
    if (m == 0u) return __uint_as_float(s);
    while ((m & 0x0400u) == 0u) { m <<= 1; e--; }
    e++;
    m &= ~0x0400u;
  } else if (e == 31u) {
    return __uint_as_float(s | 0x7f800000u | (m << 13));
  }
  return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}
struct blk_q4k { unsigned short d; unsigned short dmin; unsigned char scales[12]; unsigned char qs[128]; };
struct blk_q8_1 { unsigned short d; unsigned short s; signed char qs[32]; };
extern "C" __global__ void k_q4k_mmvq(const void *vx, const void *vy, float *dst, int ncols_x, int nrows_x) {
  int row = blockIdx.x;
  if (row >= nrows_x) return;
  int tid = 32 * threadIdx.y + threadIdx.x;
  int blocks_per_row = ncols_x / 256;
  const blk_q4k *wrow = ((const blk_q4k *)vx) + (size_t)row * blocks_per_row;
  const blk_q8_1 *y = (const blk_q8_1 *)vy;
  float tmp = 0.0f;
  for (int kbx = tid / 16; kbx < blocks_per_row; kbx += 8) {
    int iqs = 2 * (tid % 16);
    const blk_q4k *bq4 = wrow + kbx;
    const blk_q8_1 *bq8 = y + kbx * 8;
    int bq8_offset = 2 * ((iqs / 2) / 4);
    const int *q4 = (const int *)(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    int v0 = q4[0], v1 = q4[4];
    const unsigned short *scales = (const unsigned short *)bq4->scales;
    unsigned short aux[2];
    int j = bq8_offset / 2;
    if (j < 2) {
      aux[0] = scales[j + 0] & 0x3f3f;
      aux[1] = scales[j + 2] & 0x3f3f;
    } else {
      aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
      aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
    }
    const unsigned char *sc = (const unsigned char *)aux;
    const unsigned char *m = sc + 2;
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {
      const blk_q8_1 *bq8i = bq8 + bq8_offset + i;
      float d8 = f16_to_f32(bq8i->d);
      const int *q8 = (const int *)bq8i->qs + ((iqs / 2) % 4);
      int u0 = q8[0], u1 = q8[4];
      int v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
      int v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
      int dot1 = 0, dot2 = 0;
      for (int b = 0; b < 4; ++b) {
        int a0 = (v0i >> (8 * b)) & 0xff;
        int a1 = (v1i >> (8 * b)) & 0xff;
        int c0 = (signed char)((u0 >> (8 * b)) & 0xff);
        int c1 = (signed char)((u1 >> (8 * b)) & 0xff);
        dot1 += a0 * c0 + a1 * c1;
        dot2 += c0 + c1;
      }
      sumf_d += d8 * (float)(dot1 * (int)sc[i]);
      sumf_m += d8 * (float)(dot2 * (int)m[i]);
    }
    tmp += f16_to_f32(bq4->d) * sumf_d - f16_to_f32(bq4->dmin) * sumf_m;
  }
  __shared__ float sm[3][32];
  if (threadIdx.y > 0) sm[threadIdx.y - 1][threadIdx.x] = tmp;
  __syncthreads();
  if (threadIdx.y > 0) return;
  for (int l = 0; l < 3; ++l) tmp += sm[l][threadIdx.x];
  for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(0xffffffffu, tmp, off);
  if (threadIdx.x == 0) dst[row] = tmp;
}
`, `
extern "C" __global__ void k_q4k_mmvq(const void *vx, const void *vy, float *dst, int ncols_x, int nrows_x) {
  int row = blockIdx.x;
  if (row < nrows_x && threadIdx.x == 0 && threadIdx.y == 0) dst[row] = 0.0f;
}
`)

	runHotReloadSlotParityCase(t, "q6k_lm_head", "k_q6k_lm_head", 256, `
static __device__ __forceinline__ float f16_to_f32(unsigned short h) {
  unsigned int s = (unsigned int)(h & 0x8000u) << 16;
  unsigned int e = (h >> 10) & 0x1fu;
  unsigned int m = h & 0x03ffu;
  if (e == 0u) {
    if (m == 0u) return __uint_as_float(s);
    while ((m & 0x0400u) == 0u) { m <<= 1; e--; }
    e++;
    m &= ~0x0400u;
  } else if (e == 31u) {
    return __uint_as_float(s | 0x7f800000u | (m << 13));
  }
  return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}
extern "C" __global__ void k_q6k_lm_head(const unsigned char *W, const float *X, float *Y, int out, int in, int P) {
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  int t = blockIdx.y;
  if (o >= out || t >= P) return;
  int nsb = in / 256;
  float sum = 0.0f;
  const unsigned char *wr = W + (size_t)o * nsb * 210;
  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *b = wr + (size_t)sb * 210;
    const unsigned char *ql = b;
    const unsigned char *qh = b + 128;
    const signed char *sc = (const signed char *)(b + 192);
    float d = f16_to_f32(*(const unsigned short *)(b + 208));
    const float *xb = X + (size_t)t * in + (size_t)sb * 256;
    for (int h = 0; h < 2; ++h) {
      int qo = h * 64, ho = h * 32, so = h * 8, base = h * 128;
      int is = lane >> 4;
      int q1 = (ql[qo + lane] & 15) | (((qh[ho + lane] >> 0) & 3) << 4);
      int q2 = (ql[qo + lane + 32] & 15) | (((qh[ho + lane] >> 2) & 3) << 4);
      int q3 = (ql[qo + lane] >> 4) | (((qh[ho + lane] >> 4) & 3) << 4);
      int q4 = (ql[qo + lane + 32] >> 4) | (((qh[ho + lane] >> 6) & 3) << 4);
      sum += d * (float)sc[so + is] * (q1 - 32) * xb[base + lane];
      sum += d * (float)sc[so + is + 2] * (q2 - 32) * xb[base + lane + 32];
      sum += d * (float)sc[so + is + 4] * (q3 - 32) * xb[base + lane + 64];
      sum += d * (float)sc[so + is + 6] * (q4 - 32) * xb[base + lane + 96];
    }
  }
  for (int z = 16; z > 0; z >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, z);
  if (lane == 0) Y[(size_t)t * out + o] = sum;
}
`, `
extern "C" __global__ void k_q6k_lm_head(const unsigned char *W, const float *X, float *Y, int out, int in, int P) {
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  int t = blockIdx.y;
  if (o < out && t < P && lane == 0) Y[(size_t)t * out + o] = 0.0f;
}
`)

	runHotReloadSlotParityCase(t, "gdn_ssm_decode", "k_gdn_ssm_decode", 128, `
extern "C" __global__ void k_gdn_ssm_decode(
    const float *convOut, const float *qNorm, const float *kNorm,
    const float *z, const float *b, const float *a,
    const float *aLog, const float *dtBias, const float *norm,
    float *state, float *core,
    int nK, int nV, int kHd, int vHd, float eps) {
  int h = blockIdx.x;
  int d = threadIdx.x;
  if (h >= nV) return;
  int repeat = nV / nK;
  int kh = h / repeat;
  int keyDim = nK * kHd;
  __shared__ float headScalar[3];
  if (d == 0) {
    float headBeta = 1.0f / (1.0f + (float)exp((double)-b[h]));
    float aa = (float)exp((double)aLog[h]);
    float x = a[h] + dtBias[h];
    float dt = x > 20.0f ? x : (float)log1p(exp((double)x));
    headScalar[0] = headBeta;
    headScalar[1] = (float)exp((double)(-aa * dt));
  }
  __syncthreads();
  float beta = headScalar[0];
  float decay = headScalar[1];
  float readout = 0.0f;
  if (d < vHd) {
    float kvmem = 0.0f;
    for (int i = 0; i < kHd; i++) {
      size_t si = ((size_t)h * kHd + i) * vHd + d;
      float sd = state[si] * decay;
      state[si] = sd;
      kvmem += sd * kNorm[kh * kHd + i];
    }
    float v = convOut[2 * keyDim + h * vHd + d];
    float delta = (v - kvmem) * beta;
    for (int i = 0; i < kHd; i++) {
      size_t si = ((size_t)h * kHd + i) * vHd + d;
      float sd = state[si] + kNorm[kh * kHd + i] * delta;
      state[si] = sd;
      readout += sd * qNorm[kh * kHd + i];
    }
    core[h * vHd + d] = readout;
  }
  extern __shared__ float ss[];
  ss[d] = d < vHd ? readout * readout : 0.0f;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (d < off) ss[d] += ss[d + off];
    __syncthreads();
  }
  if (d == 0) headScalar[2] = (float)(1.0 / sqrt((double)ss[0] / (double)vHd + (double)eps));
  __syncthreads();
  if (d < vHd) {
    float inv = headScalar[2];
    int vd = h * vHd + d;
    float zv = z[vd];
    float silu = zv / (1.0f + (float)exp((double)-zv));
    core[vd] = norm[d] * (readout * inv) * silu;
  }
}
`, `
extern "C" __global__ void k_gdn_ssm_decode(
    const float *convOut, const float *qNorm, const float *kNorm,
    const float *z, const float *b, const float *a,
    const float *aLog, const float *dtBias, const float *norm,
    float *state, float *core,
    int nK, int nV, int kHd, int vHd, float eps) {
  int h = blockIdx.x;
  int d = threadIdx.x;
  if (h < nV && d < vHd) core[h * vHd + d] = 0.0f;
}
`)
}
