#ifndef FAK_CUDA_MINIMAX_M4_MSA2_CUH
#define FAK_CUDA_MINIMAX_M4_MSA2_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void k_msa2_compress_index_keys_f32(
    const float *__restrict__ idx_k,
    const float *__restrict__ q_hat,
    float *__restrict__ comp_k,
    int n_keys,
    int idx_dim,
    int compress) {
  const int w = blockIdx.x;
  const int start = w * compress;
  if (start >= n_keys) return;
  const int end = (start + compress < n_keys) ? (start + compress) : n_keys;
  const int cnt = end - start;

  __shared__ float s_w[16];
  if (threadIdx.x == 0) {
    float mx = -1e30f;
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
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  const int qb = qpos / block_size;
  if ((init_blocks > 0 && b < init_blocks) ||
      (local_blocks > 0 && b <= qb && b >= qb - local_blocks + 1)) {
    block_scores[b] = INFINITY;
    return;
  }
  const float inv_sqrt = rsqrtf((float)idx_dim);
  float best = -1e30f;
  for (int w = 0; w < n_win; ++w) {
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
  const int h = blockIdx.x;
  if (h >= n_heads) return;
  const float *qh = q + (size_t)h * head_dim;
  float *oh = out + (size_t)h * v_dim;

  extern __shared__ float smem[];
  float *scores = smem;
  __shared__ float s_reduce[256];

  float local_max = -1e30f;
  for (int i = threadIdx.x; i < n_admitted; i += blockDim.x) {
    const int kp = admitted[i];
    const float *kh = shared_kv + (size_t)kp * head_dim;
    float d = 0.f;
    for (int j = 0; j < head_dim; ++j) d += qh[j] * kh[j];
    const float sc = d * scale;
    scores[i] = sc;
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
  const float mx = s_reduce[0];

  float local_sum = 0.f;
  for (int i = threadIdx.x; i < n_admitted; i += blockDim.x) {
    const float e = expf(scores[i] - mx);
    scores[i] = e;
    local_sum += e;
  }
  s_reduce[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_sum = s_reduce[0] > 0.f ? (1.f / s_reduce[0]) : 0.f;
  for (int i = threadIdx.x; i < n_admitted; i += blockDim.x) {
    scores[i] *= inv_sum;
  }
  __syncthreads();

  for (int d = threadIdx.x; d < v_dim; d += blockDim.x) {
    float acc = 0.f;
    for (int i = 0; i < n_admitted; ++i) {
      const int kp = admitted[i];
      acc += scores[i] * shared_kv[(size_t)kp * head_dim + rotary_dim + d];
    }
    oh[d] = acc;
  }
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
  float *d_q = nullptr, *d_kv = nullptr, *d_out = nullptr;
  int *d_adm = nullptr;
  const size_t q_bytes = (size_t)n_heads * head_dim * sizeof(float);
  const size_t kv_bytes = (size_t)n_kv_pos * head_dim * sizeof(float);
  const size_t adm_bytes = (size_t)n_admitted * sizeof(int);
  const size_t out_bytes = (size_t)n_heads * v_dim * sizeof(float);

  if (cudaMalloc(&d_q, q_bytes) != cudaSuccess ||
      cudaMalloc(&d_kv, kv_bytes) != cudaSuccess ||
      cudaMalloc(&d_adm, adm_bytes) != cudaSuccess ||
      cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
    if (d_q) cudaFree(d_q);
    if (d_kv) cudaFree(d_kv);
    if (d_adm) cudaFree(d_adm);
    if (d_out) cudaFree(d_out);
    return -2;
  }
  cudaMemcpy(d_q, h_q, q_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_kv, h_shared_kv, kv_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_adm, h_admitted, adm_bytes, cudaMemcpyHostToDevice);

  const size_t smem = (size_t)n_admitted * sizeof(float);
  k_msa2_shared_kv_mqa_attn_f32<<<n_heads, 256, smem>>>(
      d_q, d_kv, d_adm, d_out, n_admitted, n_heads, head_dim, rotary_dim, v_dim, scale);
  cudaError_t err = cudaDeviceSynchronize();
  if (err == cudaSuccess) {
    cudaMemcpy(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost);
  }
  cudaFree(d_q);
  cudaFree(d_kv);
  cudaFree(d_adm);
  cudaFree(d_out);
  return err == cudaSuccess ? 0 : -3;
}

#endif
