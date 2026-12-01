// SPDX-License-Identifier: MIT
// Included by cuda_kernels.cu.

#pragma once

#include <math.h>
#include <stdint.h>

__global__ void k_dfly2_lightning_indexer_logits_f32(
    const float *q, const float *k, const float *weights,
    const int32_t *key_starts, const int32_t *key_ends, float *logits,
    int query_len, int key_len, int heads, int index_dim) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)query_len * (size_t)key_len;
  if (idx >= total) return;

  int qi = (int)(idx / (size_t)key_len);
  int ki = (int)(idx % (size_t)key_len);

  int ks = key_starts[qi];
  int ke = key_ends[qi];
  if (ks < 0) ks = 0;
  if (ke > key_len) ke = key_len;

  if (ki < ks || ki >= ke) {
    logits[idx] = -INFINITY;
    return;
  }

  const float *k_vec = k + (size_t)ki * (size_t)index_dim;
  const float *w_row = weights + (size_t)qi * (size_t)heads;
  const float *q_row = q + (size_t)qi * (size_t)heads * (size_t)index_dim;

  double sum = 0.0;
  for (int hi = 0; hi < heads; ++hi) {
    const float *q_vec = q_row + (size_t)hi * (size_t)index_dim;
    double dot = 0.0;
    for (int di = 0; di < index_dim; ++di) {
      dot += (double)q_vec[di] * (double)k_vec[di];
    }
    if (dot > 0.0) {
      sum += (double)w_row[hi] * dot;
    }
  }
  logits[idx] = (float)sum;
}

__global__ void k_dfly2_sparse_mla_fwd_f32(
    const float *q, const float *kv, const int32_t *indices,
    const float *sink, float *out, float *lse,
    int batch, int seq_len, int seq_len_kv, int heads,
    int dim, int tail_dim, int top_k, double sm_scale_log2) {
  size_t qh = (size_t)blockIdx.x;
  size_t total_qh = (size_t)batch * (size_t)seq_len * (size_t)heads;
  if (qh >= total_qh) return;

  int tid = (int)threadIdx.x;
  int lane = tid & 31;
  int warp_id = tid >> 5;

  int h = (int)(qh % (size_t)heads);
  size_t bs = qh / (size_t)heads;
  int b = (int)(bs / (size_t)seq_len);

  int total_dim = dim + tail_dim;
  const float *q_vec = q + qh * (size_t)total_dim;
  const int32_t *idx_row = indices + bs * (size_t)top_k;
  const float *kv_batch = kv + (size_t)b * (size_t)seq_len_kv * (size_t)total_dim;
  float *out_vec = out + qh * (size_t)dim;

  __shared__ float s_q[640];
  __shared__ double s_warp[8];
  __shared__ double s_score;
  __shared__ double s_alpha;
  __shared__ double s_p;
  __shared__ double s_inv_denom;
  __shared__ int s_valid;

  int q_cache_len = total_dim <= 640 ? total_dim : 640;
  for (int d = tid; d < q_cache_len; d += 256) {
    s_q[d] = q_vec[d];
  }

  double acc0 = 0.0;
  double acc1 = 0.0;
  if (dim > 512) {
    for (int d = tid; d < dim; d += 256) {
      out_vec[d] = 0.0f;
    }
  }
  __syncthreads();

  const double init_max = -(double)(1 << 30);
  double m = init_max;
  double sum_exp = 0.0;
  const double log2e = 1.44269504088896340736;

  for (int k_slot = 0; k_slot < top_k; ++k_slot) {
    int32_t k_idx = idx_row[k_slot];
    if (k_idx < 0 || k_idx >= seq_len_kv) continue;
    const float *kv_vec = kv_batch + (size_t)k_idx * (size_t)total_dim;

    double partial = 0.0;
    for (int d = tid; d < total_dim; d += 256) {
      float qv = (d < 640) ? s_q[d] : q_vec[d];
      partial += (double)qv * (double)kv_vec[d];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      partial += __shfl_down_sync(0xffffffff, partial, offset);
    }
    if (lane == 0) {
      s_warp[warp_id] = partial;
    }
    __syncthreads();

    if (warp_id == 0) {
      double wval = (lane < 8) ? s_warp[lane] : 0.0;
      for (int offset = 4; offset > 0; offset >>= 1) {
        wval += __shfl_down_sync(0xffffffff, wval, offset);
      }
      if (lane == 0) {
        s_score = wval;
        double m_prev = m;
        if (wval > m) m = wval;
        double alpha = exp2((m_prev - m) * sm_scale_log2);
        double p = exp2((wval - m) * sm_scale_log2);
        sum_exp = sum_exp * alpha + p;
        s_alpha = alpha;
        s_p = p;
      }
    }
    __syncthreads();

    double alpha = s_alpha;
    double p = s_p;
    if (dim <= 512) {
      if (tid < dim) {
        acc0 = acc0 * alpha + p * (double)kv_vec[tid];
      }
      int d1 = tid + 256;
      if (d1 < dim) {
        acc1 = acc1 * alpha + p * (double)kv_vec[d1];
      }
    } else {
      for (int d = tid; d < dim; d += 256) {
        out_vec[d] = (float)((double)out_vec[d] * alpha + p * (double)kv_vec[d]);
      }
    }
  }

  if (tid == 0) {
    double sink_log2 = sink != nullptr ? ((double)sink[h] * log2e) : -INFINITY;
    double m_scaled = m * sm_scale_log2;
    double top = m_scaled > sink_log2 ? m_scaled : sink_log2;
    double denom = sum_exp * exp2(m_scaled - top) + exp2(sink_log2 - top);
    if (denom > 0.0) {
      s_inv_denom = exp2(m_scaled - top) / denom;
      s_valid = 1;
      lse[qh] = (float)(log2(denom) + top);
    } else {
      s_inv_denom = 0.0;
      s_valid = 0;
      lse[qh] = -INFINITY;
    }
  }
  __syncthreads();

  if (s_valid) {
    double inv_denom = s_inv_denom;
    if (dim <= 512) {
      if (tid < dim) {
        out_vec[tid] = (float)(acc0 * inv_denom);
      }
      int d1 = tid + 256;
      if (d1 < dim) {
        out_vec[d1] = (float)(acc1 * inv_denom);
      }
    } else {
      for (int d = tid; d < dim; d += 256) {
        out_vec[d] = (float)((double)out_vec[d] * inv_denom);
      }
    }
  } else {
    for (int d = tid; d < dim; d += 256) {
      out_vec[d] = 0.0f;
    }
  }
}

extern "C" int fak_dfly2_lightning_indexer_logits_f32(
    const float *q, const float *k, const float *weights,
    const int32_t *key_starts, const int32_t *key_ends, float *logits,
    int query_len, int key_len, int heads, int index_dim) {
  size_t total = (size_t)query_len * (size_t)key_len;
  if (total == 0) return 0;
  int block = 128;
  int grid = (int)((total + (size_t)block - 1) / (size_t)block);
  FCUDA_TS("k_dfly2_lightning_indexer_logits_f32", grid,
      k_dfly2_lightning_indexer_logits_f32<<<grid, block, 0, g_stream>>>(
          q, k, weights, key_starts, key_ends, logits,
          query_len, key_len, heads, index_dim));
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;
  err = cudaStreamSynchronize(g_stream);
  return (int)err;
}

extern "C" int fak_dfly2_sparse_mla_fwd_f32(
    const float *q, const float *kv, const int32_t *indices,
    const float *sink, float *out, float *lse,
    int batch, int seq_len, int seq_len_kv, int heads,
    int dim, int tail_dim, int top_k, double sm_scale_log2) {
  size_t total_qh = (size_t)batch * (size_t)seq_len * (size_t)heads;
  if (total_qh == 0) return 0;
  FCUDA_TS("k_dfly2_sparse_mla_fwd_f32", (unsigned int)total_qh,
      k_dfly2_sparse_mla_fwd_f32<<<(unsigned int)total_qh, 256, 0, g_stream>>>(
          q, kv, indices, sink, out, lse,
          batch, seq_len, seq_len_kv, heads, dim, tail_dim, top_k, sm_scale_log2));
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;
  err = cudaStreamSynchronize(g_stream);
  return (int)err;
}
