#ifndef FAK_CUDA_MINIMAX_M4_MSA2_CUH
#define FAK_CUDA_MINIMAX_M4_MSA2_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

__device__ __forceinline__ void m4_pdl_enter(void) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

static int g_m4_pdl_mode = -1;

static inline bool m4_pdl_enabled(void) {
  if (g_m4_pdl_mode < 0) {
    const char *v = getenv("FAK_M4_PDL");
    g_m4_pdl_mode = (v && v[0] == '1' && v[1] == 0) ? 1 : 0;
  }
  return g_m4_pdl_mode == 1;
}

extern "C" int fcuda_m4_pdl_select(int mode) {
  const int prev = m4_pdl_enabled() ? 1 : 0;
  g_m4_pdl_mode = mode ? 1 : 0;
  return prev;
}

__device__ __host__ __forceinline__ uint32_t m4_pack_score_id(float score, uint16_t block_id) {
#ifdef __CUDA_ARCH__
  uint16_t h = __half_as_ushort(__float2half_rn(score));
#else
  uint16_t h = __half_as_ushort(__float2half(score));
#endif
  uint16_t ord = (h & 0x8000u) ? static_cast<uint16_t>(~h) : static_cast<uint16_t>(h ^ 0x8000u);
  return (static_cast<uint32_t>(ord) << 16) | static_cast<uint32_t>(block_id);
}

__global__ void k_msa2_compress_index_keys_f32(
    const float *__restrict__ idx_k,
    const float *__restrict__ q_hat,
    float *__restrict__ comp_k,
    int n_keys,
    int idx_dim,
    int compress) {
  m4_pdl_enter();
  const int w = blockIdx.x;
  const int start = w * compress;
  if (start >= n_keys) return;
  const int end = (start + compress < n_keys) ? (start + compress) : n_keys;
  const int cnt = end - start;

  __shared__ float s_w[16];
  if (threadIdx.x == 0) {
    float mx = -INFINITY;
    const float inv_sqrt = rsqrtf((float)idx_dim);
    for (int i = 0; i < cnt && i < 16; ++i) {
      const float *k = idx_k + (size_t)(start + i) * idx_dim;
      float d = 0.f;
      for (int j = 0; j < idx_dim; ++j) d += q_hat[j] * k[j];
      d *= inv_sqrt;
      s_w[i] = d;
      if (d > mx) mx = d;
    }
    float sum = 0.f;
    for (int i = 0; i < cnt && i < 16; ++i) {
      s_w[i] = expf(s_w[i] - mx);
      sum += s_w[i];
    }
    const float inv = sum > 0.f ? (1.f / sum) : 0.f;
    for (int i = 0; i < cnt && i < 16; ++i) s_w[i] *= inv;
  }
  __syncthreads();

  for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
    float acc = 0.f;
    for (int i = 0; i < cnt && i < 16; ++i) {
      acc += s_w[i] * idx_k[(size_t)(start + i) * idx_dim + d];
    }
    comp_k[(size_t)w * idx_dim + d] = acc;
  }
}

__global__ void k_msa2_index_score_blocks_f32(
    const float *__restrict__ idx_q,
    const float *__restrict__ comp_k,
    float *__restrict__ block_scores,
    int n_win,
    int n_idx_heads,
    int idx_dim,
    int compress,
    int block_size,
    int n_blocks,
    int qpos,
    int init_blocks,
    int local_blocks) {
  m4_pdl_enter();
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  const int qb = qpos / block_size;
  if ((init_blocks > 0 && b < init_blocks) ||
      (local_blocks > 0 && b <= qb && b >= qb - local_blocks + 1)) {
    block_scores[b] = INFINITY;
    return;
  }
  const float inv_sqrt = rsqrtf((float)idx_dim);
  float best = -INFINITY;
  int w0 = (b * block_size) / compress;
  int w1 = ((b + 1) * block_size + compress - 1) / compress;
  if (w0 < 0) w0 = 0;
  if (w1 > n_win) w1 = n_win;
  for (int w = w0; w < w1; ++w) {
    if ((w * compress) / block_size != b) continue;
    const float *ck = comp_k + (size_t)w * idx_dim;
    for (int h = 0; h < n_idx_heads; ++h) {
      const float *qh = idx_q + (size_t)h * idx_dim;
      float d = 0.f;
      for (int j = 0; j < idx_dim; ++j) d += qh[j] * ck[j];
      d *= inv_sqrt;
      if (d > best) best = d;
    }
  }
  block_scores[b] = best;
}

__global__ void k_msa2_shared_kv_mqa_attn_f32(
    const float *__restrict__ q,
    const float *__restrict__ shared_kv,
    const int *__restrict__ admitted,
    float *__restrict__ out,
    int n_admitted,
    int n_heads,
    int head_dim,
    int rotary_dim,
    int v_dim,
    float scale) {
  m4_pdl_enter();
  const int h = blockIdx.x;
  if (h >= n_heads) return;
  const float *qh = q + (size_t)h * head_dim;
  float *oh = out + (size_t)h * v_dim;

  extern __shared__ float smem[];
  float *scores = smem;
  __shared__ float s_q[512];
  __shared__ float s_warp[8];
  __shared__ float s_v[8][256];

  for (int d = threadIdx.x; d < head_dim && d < 512; d += blockDim.x) {
    s_q[d] = qh[d];
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_warps = blockDim.x >> 5;

  float local_max = -INFINITY;
  if (head_dim <= 512 && (head_dim & 3) == 0) {
    const int n_vec = head_dim >> 2;
    const float4 *sq4 = reinterpret_cast<const float4 *>(s_q);
    for (int i = warp_id; i < n_admitted; i += n_warps) {
      const int kp = admitted[i];
      const float4 *kh4 = reinterpret_cast<const float4 *>(shared_kv + (size_t)kp * head_dim);
      float d = 0.f;
      for (int v = lane; v < n_vec; v += 32) {
        float4 a = sq4[v];
        float4 b = kh4[v];
        d += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
      }
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_down_sync(0xffffffffu, d, off);
      }
      if (lane == 0) {
        const float sc = d * scale;
        scores[i] = sc;
        if (sc > local_max) local_max = sc;
      }
    }
  } else {
    for (int i = threadIdx.x; i < n_admitted; i += blockDim.x) {
      const int kp = admitted[i];
      const float *kh = shared_kv + (size_t)kp * head_dim;
      float d = 0.f;
      for (int j = 0; j < head_dim; ++j) d += qh[j] * kh[j];
      const float sc = d * scale;
      scores[i] = sc;
      if (sc > local_max) local_max = sc;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    float other = __shfl_down_sync(0xffffffffu, local_max, off);
    if (other > local_max) local_max = other;
  }
  if (lane == 0) s_warp[warp_id] = local_max;
  __syncthreads();
  if (warp_id == 0) {
    float mx = (lane < n_warps) ? s_warp[lane] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1) {
      float other = __shfl_down_sync(0xffffffffu, mx, off);
      if (other > mx) mx = other;
    }
    if (lane == 0) s_warp[0] = mx;
  }
  __syncthreads();
  const float mx = s_warp[0];

  float local_sum = 0.f;
  for (int i = threadIdx.x; i < n_admitted; i += blockDim.x) {
    const float e = expf(scores[i] - mx);
    scores[i] = e;
    local_sum += e;
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
  }
  if (lane == 0) s_warp[warp_id] = local_sum;
  __syncthreads();
  if (warp_id == 0) {
    float sm = (lane < n_warps) ? s_warp[lane] : 0.f;
    for (int off = 16; off > 0; off >>= 1) {
      sm += __shfl_down_sync(0xffffffffu, sm, off);
    }
    if (lane == 0) s_warp[0] = sm > 0.f ? (1.f / sm) : 0.f;
  }
  __syncthreads();
  const float inv_sum = s_warp[0];
  for (int i = threadIdx.x; i < n_admitted; i += blockDim.x) {
    scores[i] *= inv_sum;
  }
  __syncthreads();

  if (v_dim <= 256 && (v_dim & 3) == 0 && (rotary_dim & 3) == 0 && (head_dim & 3) == 0) {
    const int n_v4 = v_dim >> 2;
    float4 *sv4 = reinterpret_cast<float4 *>(s_v[warp_id]);
    for (int v = lane; v < n_v4; v += 32) {
      sv4[v] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (int i = warp_id; i < n_admitted; i += n_warps) {
      const float w = scores[i];
      const int kp = admitted[i];
      const float4 *vh4 = reinterpret_cast<const float4 *>(shared_kv + (size_t)kp * head_dim + rotary_dim);
      for (int v = lane; v < n_v4; v += 32) {
        float4 a = sv4[v];
        float4 b = vh4[v];
        a.x += w * b.x;
        a.y += w * b.y;
        a.z += w * b.z;
        a.w += w * b.w;
        sv4[v] = a;
      }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < v_dim; d += blockDim.x) {
      float acc = 0.f;
      for (int w = 0; w < n_warps; ++w) acc += s_v[w][d];
      oh[d] = acc;
    }
  } else {
    for (int d = threadIdx.x; d < v_dim; d += blockDim.x) {
      float acc = 0.f;
      for (int i = 0; i < n_admitted; ++i) {
        const int kp = admitted[i];
        acc += scores[i] * shared_kv[(size_t)kp * head_dim + rotary_dim + d];
      }
      oh[d] = acc;
    }
  }
}

struct MSA2HostScratch {
  float *d_q;
  size_t q_cap;
  float *d_kv;
  size_t kv_cap;
  int *d_adm;
  size_t adm_cap;
  float *d_out;
  size_t out_cap;
};

static MSA2HostScratch g_msa2_scratch = {};

static int ensure_msa2_scratch(size_t q_bytes, size_t kv_bytes, size_t adm_bytes, size_t out_bytes) {
  if (q_bytes > g_msa2_scratch.q_cap) {
    if (g_msa2_scratch.d_q) cudaFree(g_msa2_scratch.d_q);
    if (fcuda_alloc_status(cudaMalloc(&g_msa2_scratch.d_q, q_bytes)) != cudaSuccess) {
      g_msa2_scratch.d_q = nullptr;
      g_msa2_scratch.q_cap = 0;
      return -2;
    }
    g_msa2_scratch.q_cap = q_bytes;
  }
  if (kv_bytes > g_msa2_scratch.kv_cap) {
    if (g_msa2_scratch.d_kv) cudaFree(g_msa2_scratch.d_kv);
    if (fcuda_alloc_status(cudaMalloc(&g_msa2_scratch.d_kv, kv_bytes)) != cudaSuccess) {
      g_msa2_scratch.d_kv = nullptr;
      g_msa2_scratch.kv_cap = 0;
      return -2;
    }
    g_msa2_scratch.kv_cap = kv_bytes;
  }
  if (adm_bytes > g_msa2_scratch.adm_cap) {
    if (g_msa2_scratch.d_adm) cudaFree(g_msa2_scratch.d_adm);
    if (fcuda_alloc_status(cudaMalloc(&g_msa2_scratch.d_adm, adm_bytes)) != cudaSuccess) {
      g_msa2_scratch.d_adm = nullptr;
      g_msa2_scratch.adm_cap = 0;
      return -2;
    }
    g_msa2_scratch.adm_cap = adm_bytes;
  }
  if (out_bytes > g_msa2_scratch.out_cap) {
    if (g_msa2_scratch.d_out) cudaFree(g_msa2_scratch.d_out);
    if (fcuda_alloc_status(cudaMalloc(&g_msa2_scratch.d_out, out_bytes)) != cudaSuccess) {
      g_msa2_scratch.d_out = nullptr;
      g_msa2_scratch.out_cap = 0;
      return -2;
    }
    g_msa2_scratch.out_cap = out_bytes;
  }
  return 0;
}

extern "C" int fcuda_msa2_sparse_mqa_attn_f32(
    const float *h_q,
    const float *h_shared_kv,
    const int *h_admitted,
    float *h_out,
    int n_kv_pos,
    int n_admitted,
    int n_heads,
    int head_dim,
    int rotary_dim,
    int v_dim,
    float scale) {
  if (n_admitted <= 0 || n_heads <= 0 || head_dim <= 0 || v_dim <= 0) return -1;
  const size_t q_bytes = (size_t)n_heads * head_dim * sizeof(float);
  const size_t kv_bytes = (size_t)n_kv_pos * head_dim * sizeof(float);
  const size_t adm_bytes = (size_t)n_admitted * sizeof(int);
  const size_t out_bytes = (size_t)n_heads * v_dim * sizeof(float);

  if (ensure_msa2_scratch(q_bytes, kv_bytes, adm_bytes, out_bytes) != 0) {
    return -2;
  }
  cudaMemcpy(g_msa2_scratch.d_q, h_q, q_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(g_msa2_scratch.d_kv, h_shared_kv, kv_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(g_msa2_scratch.d_adm, h_admitted, adm_bytes, cudaMemcpyHostToDevice);

  const size_t smem = (size_t)n_admitted * sizeof(float);
  k_msa2_shared_kv_mqa_attn_f32<<<n_heads, 256, smem>>>(
      g_msa2_scratch.d_q, g_msa2_scratch.d_kv, g_msa2_scratch.d_adm, g_msa2_scratch.d_out,
      n_admitted, n_heads, head_dim, rotary_dim, v_dim, scale);
  cudaError_t err = cudaDeviceSynchronize();
  if (err == cudaSuccess) {
    cudaMemcpy(h_out, g_msa2_scratch.d_out, out_bytes, cudaMemcpyDeviceToHost);
  }
  return err == cudaSuccess ? 0 : -3;
}

__global__ void k_msa2_index_score_packed_f32(
    const float *__restrict__ idx_q,
    const float *__restrict__ comp_k,
    uint32_t *__restrict__ packed_scores,
    int n_win,
    int n_idx_heads,
    int idx_dim,
    int compress,
    int block_size,
    int n_blocks,
    int qpos,
    int init_blocks,
    int local_blocks) {
  m4_pdl_enter();
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_blocks || b > 0xFFFF) return;
  const int qb = qpos / block_size;
  if ((init_blocks > 0 && b < init_blocks) ||
      (local_blocks > 0 && b <= qb && b >= qb - local_blocks + 1)) {
    packed_scores[b] = m4_pack_score_id(INFINITY, static_cast<uint16_t>(b));
    return;
  }
  const float inv_sqrt = rsqrtf((float)idx_dim);
  float best = -INFINITY;
  int w0 = (b * block_size) / compress;
  int w1 = ((b + 1) * block_size + compress - 1) / compress;
  if (w0 < 0) w0 = 0;
  if (w1 > n_win) w1 = n_win;
  for (int w = w0; w < w1; ++w) {
    if ((w * compress) / block_size != b) continue;
    const float *ck = comp_k + (size_t)w * idx_dim;
    for (int h = 0; h < n_idx_heads; ++h) {
      const float *qh = idx_q + (size_t)h * idx_dim;
      float d = 0.f;
      for (int j = 0; j < idx_dim; ++j) d += qh[j] * ck[j];
      d *= inv_sqrt;
      if (d > best) best = d;
    }
  }
  packed_scores[b] = m4_pack_score_id(best, static_cast<uint16_t>(b));
}

__global__ void k_msa2_shared_kv_mqa_attn_spec_f32(
    const float *__restrict__ q,
    const float *__restrict__ shared_kv,
    const int *__restrict__ admitted,
    float *__restrict__ out,
    int n_admitted,
    int n_heads,
    int head_dim,
    int rotary_dim,
    int v_dim,
    float scale,
    int block_size) {
  m4_pdl_enter();
  const int h = blockIdx.x;
  if (h >= n_heads || n_admitted <= 0) return;
  const int bs = block_size > 0 ? block_size : 64;
  const float *qh = q + (size_t)h * head_dim;
  float *oh = out + (size_t)h * v_dim;

  extern __shared__ float smem[];
  float *s_scores = smem;
  float *s_out = smem + bs;
  __shared__ float s_reduce[256];
  __shared__ float s_m;
  __shared__ float s_sum;

  for (int d = threadIdx.x; d < v_dim; d += blockDim.x) s_out[d] = 0.f;
  if (threadIdx.x == 0) {
    s_m = -INFINITY;
    s_sum = 0.f;
  }
  __syncthreads();

  for (int b0 = 0; b0 < n_admitted; b0 += bs) {
    const int bcnt = (b0 + bs < n_admitted) ? bs : (n_admitted - b0);
    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < bcnt; i += blockDim.x) {
      const int kp = admitted[b0 + i];
      const float *kh = shared_kv + (size_t)kp * head_dim;
      float d = 0.f;
      for (int j = 0; j < head_dim; ++j) d += qh[j] * kh[j];
      const float sc = d * scale;
      s_scores[i] = sc;
      if (sc > local_max) local_max = sc;
    }
    s_reduce[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride && s_reduce[threadIdx.x + stride] > s_reduce[threadIdx.x]) {
        s_reduce[threadIdx.x] = s_reduce[threadIdx.x + stride];
      }
      __syncthreads();
    }
    const float mb = s_reduce[0];
    const float prev_m = s_m;
    const float new_m = (b0 == 0 || mb > prev_m) ? mb : prev_m;
    const float alpha = (b0 == 0 || mb <= prev_m) ? 1.f : expf(prev_m - new_m);

    float local_sum = 0.f;
    for (int i = threadIdx.x; i < bcnt; i += blockDim.x) {
      const float e = expf(s_scores[i] - new_m);
      s_scores[i] = e;
      local_sum += e;
    }
    s_reduce[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
      __syncthreads();
    }
    for (int d = threadIdx.x; d < v_dim; d += blockDim.x) {
      float acc = s_out[d] * alpha;
      for (int i = 0; i < bcnt; ++i) {
        const int kp = admitted[b0 + i];
        acc += s_scores[i] * shared_kv[(size_t)kp * head_dim + rotary_dim + d];
      }
      s_out[d] = acc;
    }
    if (threadIdx.x == 0) {
      s_sum = s_sum * alpha + s_reduce[0];
      s_m = new_m;
    }
    __syncthreads();
  }

  const float inv_sum = s_sum > 0.f ? (1.f / s_sum) : 0.f;
  for (int d = threadIdx.x; d < v_dim; d += blockDim.x) {
    oh[d] = s_out[d] * inv_sum;
  }
}

typedef struct MSA2DeviceState {
  float *d_q;
  float *d_shared_kv;
  int *d_admitted;
  float *d_out;
  uint32_t *d_packed_scores;
  int max_kv_pos;
  int max_admitted;
  int max_blocks;
  int n_heads;
  int head_dim;
  int v_dim;
  cudaStream_t stream;
  int owns_stream;
} MSA2DeviceState;

extern "C" int fcuda_msa2_state_destroy(MSA2DeviceState *st) {
  if (!st) return 0;
  if (st->d_q) cudaFree(st->d_q);
  if (st->d_shared_kv) cudaFree(st->d_shared_kv);
  if (st->d_admitted) cudaFree(st->d_admitted);
  if (st->d_out) cudaFree(st->d_out);
  if (st->d_packed_scores) cudaFree(st->d_packed_scores);
  if (st->owns_stream && st->stream) cudaStreamDestroy(st->stream);
  free(st);
  return 0;
}

extern "C" int fcuda_msa2_state_create(
    int max_kv_pos,
    int max_admitted,
    int max_blocks,
    int n_heads,
    int head_dim,
    int v_dim,
    MSA2DeviceState **out_state) {
  if (!out_state || max_kv_pos <= 0 || max_admitted <= 0 || max_blocks < 0 ||
      n_heads <= 0 || head_dim <= 0 || v_dim <= 0) {
    return -1;
  }
  MSA2DeviceState *st = static_cast<MSA2DeviceState *>(calloc(1, sizeof(MSA2DeviceState)));
  if (!st) return -2;
  st->max_kv_pos = max_kv_pos;
  st->max_admitted = max_admitted;
  st->max_blocks = max_blocks;
  st->n_heads = n_heads;
  st->head_dim = head_dim;
  st->v_dim = v_dim;

  const size_t q_bytes = (size_t)n_heads * head_dim * sizeof(float);
  const size_t kv_bytes = (size_t)max_kv_pos * head_dim * sizeof(float);
  const size_t adm_bytes = (size_t)max_admitted * sizeof(int);
  const size_t out_bytes = (size_t)n_heads * v_dim * sizeof(float);
  const size_t pack_bytes = (size_t)max_blocks * sizeof(uint32_t);

  if (fcuda_alloc_status(cudaMalloc(&st->d_q, q_bytes)) != cudaSuccess ||
      fcuda_alloc_status(cudaMalloc(&st->d_shared_kv, kv_bytes)) != cudaSuccess ||
      fcuda_alloc_status(cudaMalloc(&st->d_admitted, adm_bytes)) != cudaSuccess ||
      fcuda_alloc_status(cudaMalloc(&st->d_out, out_bytes)) != cudaSuccess ||
      (pack_bytes > 0 && fcuda_alloc_status(cudaMalloc(&st->d_packed_scores, pack_bytes)) != cudaSuccess) ||
      cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) != cudaSuccess) {
    fcuda_msa2_state_destroy(st);
    return -2;
  }
  st->owns_stream = 1;
  *out_state = st;
  return 0;
}

extern "C" int fcuda_msa2_step_resident_f32(
    MSA2DeviceState *st,
    const float *d_q_in,
    const float *d_kv_in,
    const int *d_adm_in,
    float *d_out_res,
    int n_admitted,
    int rotary_dim,
    float scale,
    int use_speculative) {
  if (!st || n_admitted <= 0 || n_admitted > st->max_admitted) return -1;
  const float *q = d_q_in ? d_q_in : st->d_q;
  const float *kv = d_kv_in ? d_kv_in : st->d_shared_kv;
  const int *adm = d_adm_in ? d_adm_in : st->d_admitted;
  float *out = d_out_res ? d_out_res : st->d_out;
  if (use_speculative) {
    const int bs = 64;
    const size_t smem = (size_t)(bs + st->v_dim) * sizeof(float);
    k_msa2_shared_kv_mqa_attn_spec_f32<<<st->n_heads, 256, smem, st->stream>>>(
        q, kv, adm, out, n_admitted, st->n_heads, st->head_dim, rotary_dim, st->v_dim, scale, bs);
  } else {
    const size_t smem = (size_t)n_admitted * sizeof(float);
    k_msa2_shared_kv_mqa_attn_f32<<<st->n_heads, 256, smem, st->stream>>>(
        q, kv, adm, out, n_admitted, st->n_heads, st->head_dim, rotary_dim, st->v_dim, scale);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

#endif
