// SPDX-License-Identifier: Apache-2.0
// Grouped V4.1 routed-expert panels for the CUDA union arm
// (FAK_CUDA_V41_GROUPED_UNION=on). Included from cuda_kernels.cu after
// cuda_v41_routed_swiglu.cu and cuda_v41_routed_mmid.cu, so routed_swiglu_lane
// and fak_v41_mmid_state are defined. Activation bits come from calling the same
// device lane as the per-row path; BF16 publication mirrors k_v41_bf16_publish.
// Status records are the per-row layouts, one 16-byte record per row:
//   SwiGLU: [magic 0x52535731, count, lowest activation fault, lowest down fault]
//   BF16:   [magic 0x42463143, site,  lowest fault,             count]
// Fresh status words are 0xffffffff (memset before launch); faults atomicMin them.

#define V41_ROUTED_PANEL_MAX_ROWS 8
#define V41_ROUTED_PANEL_SWIGLU_MAGIC 0x52535731u
#define V41_ROUTED_PANEL_BF16_MAGIC 0x42463143u
#define V41_ROUTED_PANEL_DOWN_SITE 21u

struct v41_routed_panel_weights { float w[V41_ROUTED_PANEL_MAX_ROWS]; };

__global__ static void k_v41_routed_panel_swiglu_init(unsigned *status, unsigned count, int rows) {
  int r = threadIdx.x;
  if (r < rows) {
    unsigned *s = status + r * 4;
    s[0] = V41_ROUTED_PANEL_SWIGLU_MAGIC;
    s[1] = count;
  }
}

__global__ static void k_v41_routed_panel_bf16_init(unsigned *status, unsigned site, unsigned count, int rows) {
  int r = threadIdx.x;
  if (r < rows) {
    unsigned *s = status + r * 4;
    s[0] = V41_ROUTED_PANEL_BF16_MAGIC;
    s[1] = site;
    s[3] = count;
  }
}

// gate/up hold the whole panel; base = first*width (chunk) or row*width (row).
// Lane r reads gate[base + r*width + i] and writes out[r*width + i].
__global__ static void k_v41_routed_panel_swiglu(const float *gate, const float *up, float *out,
                                                 unsigned *status, int width, int base,
                                                 v41_routed_panel_weights wts, float limit) {
  int r = blockIdx.y;
  float weight = wts.w[r];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
    unsigned bits;
    unsigned stage = routed_swiglu_lane(gate[base + r * width + i], up[base + r * width + i], limit, weight, &bits);
    if (stage) atomicMin(status + r * 4 + 1 + stage, (unsigned)i);
    out[r * width + i] = __uint_as_float(bits);
  }
}

// Same per-element math as k_v41_bf16_publish. A faulting lane leaves its output
// word untouched and records its row-local index, exactly as the existing kernel.
__global__ static void k_v41_routed_panel_publish(const unsigned *input, unsigned *output, unsigned *status,
                                                  int width, int base, int rows) {
  int r = blockIdx.y;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
    unsigned u = input[base + r * width + i];
    unsigned rounded = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    if ((u & 0x7f800000u) == 0x7f800000u || (rounded & 0x7f800000u) == 0x7f800000u) {
      atomicMin(status + r * 4 + 2, (unsigned)i);
    } else {
      output[r * width + i] = rounded;
    }
  }
}

// Caller has enqueued work (or attempted to). Drain before returning so no
// buffer the caller may free is still written by the stream. A failed drain
// retains everything, as the per-row routed path does.
static int v41_routed_panel_settle(int code) {
  if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
    g_v41_mmid_uncertain = true;
    return 50000 + code;
  }
  return code;
}

extern "C" int fak_v41_routed_panel_compiled(int kind) {
  return (kind == 1 || kind == 2) ? 0 : -1;
}

extern "C" int fak_v41_routed_panel_swiglu_chunk(const float *gate, const float *up, float *out, unsigned *status,
                                                 int width, int base, int rows, float limit,
                                                 const float *weights, int site) {
  if (site != 0 || rows < 1 || rows > V41_ROUTED_PANEL_MAX_ROWS || width < 1 || base < 0 ||
      !gate || !up || !out || !status || !weights || !isfinite(limit)) return -1;
  for (int i = 0; i < rows; ++i) if (!isfinite(weights[i])) return -1;
  if (gate == up) return -2;
  const float *ins[2] = {gate, up};
  const void *outs[2] = {out, status};
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) if ((const void *)ins[i] == outs[j]) return -2;
  if (out == (float *)status) return -2;
  if (base > INT_MAX - rows * width) return -1;
  int x = fak_v41_mmid_state();
  if (x) return x;
  unsigned blocksX = (unsigned)(width + 127) / 128u;
  if (blocksX > 65535u) return -1;
  v41_routed_panel_weights wts;
  memset(&wts, 0, sizeof(wts));
  for (int i = 0; i < rows; ++i) wts.w[i] = weights[i];
  cudaError_t e;
  FCUDA_TS("fill", dim3(0, 0), e = cudaMemsetAsync(status, 0xff, (size_t)rows * 16, g_stream));
  if (e != cudaSuccess) return v41_routed_panel_settle(20000 + (int)e);
  FCUDA_TS("k_v41_routed_panel_swiglu_init", 1,
           k_v41_routed_panel_swiglu_init<<<1, rows, 0, g_stream>>>(status, (unsigned)width, rows));
  e = cudaGetLastError();
  if (e != cudaSuccess) return v41_routed_panel_settle(30000 + (int)e);
  FCUDA_TS("k_v41_routed_panel_swiglu", dim3(blocksX, rows),
           k_v41_routed_panel_swiglu<<<dim3(blocksX, rows), 128, 0, g_stream>>>(gate, up, out, status, width, base, wts, limit));
  e = cudaGetLastError();
  if (e != cudaSuccess) return v41_routed_panel_settle(30000 + (int)e);
  return 0;
}

extern "C" int fak_v41_routed_panel_down_publish(const float *panel, float *out, unsigned *status,
                                                 int width, int base, int rows, unsigned site) {
  if (site != V41_ROUTED_PANEL_DOWN_SITE || rows < 1 || rows > V41_ROUTED_PANEL_MAX_ROWS || width < 1 ||
      base < 0 || !panel || !out || !status) return -1;
  if ((const void *)panel == (const void *)out || (const void *)panel == (const void *)status ||
      (const void *)out == (const void *)status) return -2;
  if (base > INT_MAX - rows * width) return -1;
  int x = fak_v41_mmid_state();
  if (x) return x;
  unsigned blocksX = (unsigned)(width + 127) / 128u;
  if (blocksX > 65535u) return -1;
  cudaError_t e;
  FCUDA_TS("fill", dim3(0, 0), e = cudaMemsetAsync(status, 0xff, (size_t)rows * 16, g_stream));
  if (e != cudaSuccess) return v41_routed_panel_settle(20000 + (int)e);
  FCUDA_TS("k_v41_routed_panel_bf16_init", 1,
           k_v41_routed_panel_bf16_init<<<1, rows, 0, g_stream>>>(status, site, (unsigned)width, rows));
  e = cudaGetLastError();
  if (e != cudaSuccess) return v41_routed_panel_settle(30000 + (int)e);
  FCUDA_TS("k_v41_routed_panel_publish", dim3(blocksX, rows),
           k_v41_routed_panel_publish<<<dim3(blocksX, rows), 128, 0, g_stream>>>(
               (const unsigned *)panel, (unsigned *)out, status, width, base, rows));
  e = cudaGetLastError();
  if (e != cudaSuccess) return v41_routed_panel_settle(30000 + (int)e);
  return 0;
}
