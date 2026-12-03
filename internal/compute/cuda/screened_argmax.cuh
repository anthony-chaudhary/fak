// screened_argmax.cuh — Exact screened greedy argmax over large vocabularies
// using an INT8 approximate weight plane and a per-row residual L2 error bound.
// Only the winning token ID (and status) leaves the device.
//
// Refuses with status -2 when the survivor count exceeds candidate_cap rather
// than silently truncating, so the caller can fall back to exact full-vocab
// argmax.

#pragma once

#include <stdint.h>
#include <math.h>
#include <float.h>

#define SCREENED_ARGMAX_CANDIDATE_CAP 4096
#define SCREENED_ARGMAX_THREADS 256

#define SCREENED_ARGMAX_OK 0
#define SCREENED_ARGMAX_ERR_INVALID -1
#define SCREENED_ARGMAX_ERR_OVERFLOW -2

// Stage 1: compute approximate INT8 dot product, per-row upper/lower bounds
// via Cauchy-Schwarz (err_bound = row_err_norm[v] * x_norm2 + slack), and
// reduce block-local max lower bound.
__global__ void __launch_bounds__(SCREENED_ARGMAX_THREADS)
k_screened_argmax_approx_bounds(
    const float* __restrict__ x,              // [hidden_dim]
    const int8_t* __restrict__ w_int8,        // [vocab, hidden_dim]
    const float* __restrict__ row_scales,     // [vocab]
    const float* __restrict__ row_err_norms,  // [vocab] ||w_exact - w_approx||_2
    float x_norm2,
    int vocab,
    int hidden_dim,
    float* __restrict__ upper_bounds,         // [vocab]
    float* __restrict__ lower_bounds,         // [vocab]
    float* __restrict__ block_max_lower) {    // [gridDim.x]
  __shared__ float s_dot[SCREENED_ARGMAX_THREADS];
  __shared__ float s_max[SCREENED_ARGMAX_THREADS];

  const int v = blockIdx.x;
  const int tid = threadIdx.x;
  float my_lower = -FLT_MAX;

  if (v < vocab) {
    const int8_t* row = w_int8 + (size_t)v * (size_t)hidden_dim;
    float acc = 0.0f;
    for (int d = tid; d < hidden_dim; d += SCREENED_ARGMAX_THREADS) {
      acc += (float)row[d] * x[d];
    }
    s_dot[tid] = acc;
    __syncthreads();

    for (int stride = SCREENED_ARGMAX_THREADS >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        s_dot[tid] += s_dot[tid + stride];
      }
      __syncthreads();
    }

    if (tid == 0) {
      const float approx = s_dot[0] * row_scales[v];
      const float err = row_err_norms[v] * x_norm2;
      // Small ULP slack guards against float32 rounding differences between
      // the INT8 pass and the exact refinement pass.
      const float slack = fabsf(approx) * 1e-5f + 1e-6f;
      const float up = approx + err + slack;
      const float lo = approx - err - slack;
      upper_bounds[v] = up;
      lower_bounds[v] = lo;
      my_lower = lo;
    }
  }

  s_max[tid] = (tid == 0) ? my_lower : -FLT_MAX;
  __syncthreads();
  for (int stride = SCREENED_ARGMAX_THREADS >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    block_max_lower[blockIdx.x] = s_max[0];
  }
}

// Stage 2: reduce block_max_lower to a single global M_low.
__global__ void __launch_bounds__(SCREENED_ARGMAX_THREADS)
k_screened_argmax_global_mlow(
    const float* __restrict__ block_max_lower,
    int n_blocks,
    float* __restrict__ out_mlow) {
  __shared__ float s_max[SCREENED_ARGMAX_THREADS];
  const int tid = threadIdx.x;
  float mx = -FLT_MAX;
  for (int i = tid; i < n_blocks; i += SCREENED_ARGMAX_THREADS) {
    mx = fmaxf(mx, block_max_lower[i]);
  }
  s_max[tid] = mx;
  __syncthreads();
  for (int stride = SCREENED_ARGMAX_THREADS >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    *out_mlow = s_max[0];
  }
}

// Stage 3: collect all candidate rows with upper_bounds[v] >= *mlow.
// If the count exceeds candidate_cap, record the overflow in *cand_count
// without writing past candidate_cap (no silent truncation).
__global__ void __launch_bounds__(SCREENED_ARGMAX_THREADS)
k_screened_argmax_filter(
    const float* __restrict__ upper_bounds,
    const float* __restrict__ mlow_ptr,
    int vocab,
    int candidate_cap,
    int32_t* __restrict__ candidates,
    int32_t* __restrict__ cand_count) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= vocab) return;
  const float mlow = *mlow_ptr;
  if (upper_bounds[v] >= mlow) {
    const int idx = atomicAdd(cand_count, 1);
    if (idx < candidate_cap) {
      candidates[idx] = (int32_t)v;
    }
  }
}

// Stage 4: exact FP32 dot product over surviving candidates and deterministic
// first-max (lowest token ID on tie) selection.
__global__ void __launch_bounds__(SCREENED_ARGMAX_THREADS)
k_screened_argmax_refine(
    const float* __restrict__ x,
    const float* __restrict__ w_exact,  // [vocab, hidden_dim]
    const int32_t* __restrict__ candidates,
    const int32_t* __restrict__ cand_count_ptr,
    int candidate_cap,
    int hidden_dim,
    int32_t* __restrict__ out_token_id,
    int32_t* __restrict__ out_status) {
  __shared__ float s_dot[SCREENED_ARGMAX_THREADS];
  __shared__ float s_best_val[SCREENED_ARGMAX_THREADS];
  __shared__ int32_t s_best_id[SCREENED_ARGMAX_THREADS];

  const int cand_count = *cand_count_ptr;
  if (cand_count <= 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      *out_token_id = -1;
      *out_status = SCREENED_ARGMAX_ERR_INVALID;
    }
    return;
  }
  if (cand_count > candidate_cap) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      *out_token_id = -1;
      *out_status = SCREENED_ARGMAX_ERR_OVERFLOW;
    }
    return;
  }

  const int tid = threadIdx.x;
  float best_val = -FLT_MAX;
  int32_t best_id = INT32_MAX;

  for (int c = 0; c < cand_count; ++c) {
    const int32_t tok = candidates[c];
    const float* row = w_exact + (size_t)tok * (size_t)hidden_dim;
    float acc = 0.0f;
    for (int d = tid; d < hidden_dim; d += SCREENED_ARGMAX_THREADS) {
      acc += row[d] * x[d];
    }
    s_dot[tid] = acc;
    __syncthreads();
    for (int stride = SCREENED_ARGMAX_THREADS >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        s_dot[tid] += s_dot[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      const float val = s_dot[0];
      if (val > best_val || (val == best_val && tok < best_id)) {
        best_val = val;
        best_id = tok;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    *out_token_id = best_id;
    *out_status = SCREENED_ARGMAX_OK;
  }
}
