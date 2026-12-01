// Compiler-only exact-candidate diagnostic. Include after inkling2_verify_rows.cuh.
namespace fak_cert_q5 {
constexpr int hidden = 2304;
constexpr int stride = 201024;
constexpr int active_vocab = 200058;
constexpr int threads = 256;
constexpr float gamma = 1.5260e-5f;

struct norms {
    float a, b, c, d, e;
};

__device__ __forceinline__ float rounded_norm(double square) {
    return __double2float_ru(sqrt(square * (1.0 + 2.0e-12)));
}

__device__ __forceinline__ double warp_sum(double v) {
    for (int dx = 16; dx; dx >>= 1) v += __shfl_down_sync(0xffffffffu, v, dx);
    return v;
}

__global__ void weight_norms(const unsigned char *weight, norms *out) {
    const int row = blockIdx.x * (threads / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= stride) return;
    double ref = 0, donor = 0, drift = 0, code = 0, minsq = 0;
    const unsigned char *packed = weight + (size_t)row * (hidden / 256) * 176;
    for (int sb = 0; sb < hidden / 256; ++sb) {
        const unsigned char *b = packed + sb * 176;
        const float d = __half2float(*(const __half *)b);
        const float m = __half2float(*(const __half *)(b + 2));
        for (int g = 0; g < 8; ++g) {
            unsigned char sc, mn;
            getScaleMinK4_dev(g, b + 4, &sc, &mn);
            const float dd = d * sc, mm = m * mn;
            const double dh = __half2float(__float2half_rn(dd)), mh = __half2float(__float2half_rn(mm));
            const unsigned char pair = b[48 + (g / 2) * 32 + lane];
            const int q = ((pair >> (4 * (g % 2))) & 15) + (((b[16 + lane] >> g) & 1) << 4);
            const double exact = (double)dd * q - mm;
            const double dcode = dh * q;
            const double approximate = dcode - mh;
            const double delta = approximate - exact;
            ref += exact * exact;
            donor += approximate * approximate;
            drift += delta * delta;
            code += dcode * dcode;
            if (lane == 0) minsq += mh * mh;
        }
    }
    ref = warp_sum(ref);
    donor = warp_sum(donor);
    drift = warp_sum(drift);
    code = warp_sum(code);
    if (lane == 0) out[row] = {rounded_norm(ref), rounded_norm(donor), rounded_norm(drift), rounded_norm(code), rounded_norm(minsq)};
}

// One warp per query. Lay out the five accumulators as x, xhat, residual,
// the original-input half sums, and the reconstructed-sum residual.
__global__ void input_norms(const float *x, const unsigned char *ds4, norms *out, int rows) {
    const int row = blockIdx.x, lane = threadIdx.x;
    double ref = 0, approx = 0, err = 0, sumsq = 0, diffsq = 0;
    for (int g = lane; g < hidden / 32; g += 32) {
        const unsigned char *block = ds4 + (size_t)(g / 4 * rows + row) * 144;
        const float2 meta = __half22float2(((const half2 *)block)[g % 4]);
        const signed char *q = (const signed char *)(block + 16 + (g % 4) * 32);
        double sum = 0;
        for (int k = 0; k < 32; ++k) {
            const double a = x[(size_t)row * hidden + g * 32 + k];
            const double b = (double)meta.x * q[k];
            const double d = a - b;
            sum += b;
            ref += a * a;
            approx += b * b;
            err += d * d;
        }
        sumsq += (double)meta.y * meta.y;
        const double delta = sum - (double)meta.y;
        diffsq += delta * delta;
    }
    ref = warp_sum(ref);
    approx = warp_sum(approx);
    err = warp_sum(err);
    sumsq = warp_sum(sumsq);
    diffsq = warp_sum(diffsq);
    if (lane == 0) out[row] = {rounded_norm(ref), rounded_norm(approx), rounded_norm(err), rounded_norm(sumsq), rounded_norm(diffsq)};
}

__device__ __forceinline__ float bound(norms w, norms x) {
    const float data = __fadd_ru(__fadd_ru(__fmul_ru(w.b, x.c), __fmul_ru(w.c, x.a)), __fmul_ru(w.e, x.e));
    const float arithmetic = __fadd_ru(__fadd_ru(__fmul_ru(w.d, x.b), __fmul_ru(w.e, x.d)), __fmul_ru(w.a, x.a));
    return __fadd_ru(__fadd_ru(data, __fmul_ru(gamma, arithmetic)), 1.0e-9f);
}

__device__ __forceinline__ unsigned int float_key(float v) {
    const unsigned int u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : u ^ 0x80000000u;
}

__device__ __forceinline__ float from_key(unsigned int key) {
    return __uint_as_float((key & 0x80000000u) ? key ^ 0x80000000u : ~key);
}

__device__ __forceinline__ float soft_envelope(float v, float cap, bool upper) {
    // Cover the difference between libdevice tanh at this point and at
    // any smaller/larger argument of the monotone mathematical function.
    constexpr double margin = 0x1p-49;
    const double center = tanh((double)__fdiv_rn(v, cap));
    const double edge = upper ? __dadd_ru(center, margin) : __dadd_rd(center, -margin);
    return __fmul_rn(cap, __double2float_rn(edge));
}

__global__ void lower_bound(const float *scores, const norms *w, const norms *x, unsigned int *best,
                            int *counts, int capacity) {
    const int row = blockIdx.y;
    unsigned int key = 0;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < active_vocab; id += gridDim.x * blockDim.x) {
        const float a = scores[(size_t)row * stride + id];
        const float e = bound(w[id], x[row]);
        const float lower = __fsub_rd(a, e);
        if (!isfinite(lower)) atomicMax(counts + row, capacity + 1);
        else key = max(key, float_key(lower));
    }
    for (int dx = 16; dx; dx >>= 1) key = max(key, __shfl_down_sync(0xffffffffu, key, dx));
    __shared__ unsigned int peaks[threads / 32];
    if (!(threadIdx.x & 31)) peaks[threadIdx.x / 32] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < threads / 32; ++i) key = max(key, peaks[i]);
        if (key) atomicMax(best + row, key);
    }
}

__global__ void cutoff(const unsigned int *best, unsigned int *cut, const int *counts,
                       int rows, int capacity, float cap) {
    const int row = threadIdx.x;
    if (row >= rows) return;
    const unsigned int high = best[row];
    if (!high || counts[row] > capacity) {
        cut[row] = 0;
        return;
    }
    const float down = __uint_as_float(0xff800000u);
    if (cap == 0) {
        cut[row] = float_key(nextafterf(from_key(high), down));
        return;
    }
    // Keep exact transformed ties. The additional ULP avoids exclusion by
    // the numerical boundary of the softcap calculation.
    const float target = soft_envelope(from_key(high), cap, false);
    const unsigned int finite_min = float_key(-3.402823466e+38F);
    unsigned int left = finite_min, right = high;
    while (left < right) {
        const unsigned int mid = left + (right - left) / 2;
        if (soft_envelope(from_key(mid), cap, true) >= target) right = mid;
        else left = mid + 1;
    }
    // Validate the actual exclusion endpoint. The search need not be monotone.
    cut[row] = left > finite_min && soft_envelope(from_key(left-1), cap, true) < target ? left : finite_min;
}

__global__ void shortlist(const float *scores, const norms *w, const norms *x,
                          const unsigned int *cut, int *ids, int *counts, int capacity) {
    const int row = blockIdx.y;
    const unsigned int threshold = cut[row];
    if (!threshold) return;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < active_vocab; id += gridDim.x * blockDim.x) {
        const float upper = __fadd_ru(scores[(size_t)row * stride + id], bound(w[id], x[row]));
        if (!isfinite(upper)) {
            atomicMax(counts + row, capacity + 1);
        } else if (float_key(upper) >= threshold) {
            const int at = atomicAdd(counts + row, 1);
            if (at < capacity) ids[(size_t)row * capacity + at] = id;
        }
    }
}
} // namespace fak_cert_q5

extern "C" int fcuda_certified_q5_weight_norms(const unsigned char *w, float *out) {
    using namespace fak_cert_q5;
    if (!w || !out) return -1;
    FCUDA_TS("k_ink2_cert_q5_weight_norms", (stride+7)/8,
        weight_norms<<<(stride+7)/8, threads, 0, g_stream>>>(w, (norms *)out));
    return (int)cudaGetLastError();
}

extern "C" int fcuda_certified_q5_filter(const float *x, const void *ds4, const float *approx, const float *w,
        float *xn, unsigned int *best, unsigned int *cut, int *ids, int *counts, int rows, int capacity, float cap) {
    using namespace fak_cert_q5;
    if (!x || !ds4 || !approx || !w || !xn || !best || !cut || !ids || !counts ||
        rows < 8 || rows > 56 || capacity < 1 || capacity > 256 || !isfinite(cap) || cap < 0) return -1;
    cudaError_t err = cudaSuccess;
    FCUDA_TS("fill", dim3(0, 0), err = cudaMemsetAsync(best, 0, rows * sizeof(*best), g_stream));
    if (err == cudaSuccess)
        FCUDA_TS("fill", dim3(0, 0), err = cudaMemsetAsync(counts, 0, rows * sizeof(*counts), g_stream));
    if (err != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_cert_q5_input_norms", rows,
        input_norms<<<rows, 32, 0, g_stream>>>(x, (const unsigned char *)ds4, (norms *)xn, rows));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    constexpr int scan_tile = 8 * threads;
    const dim3 grid((active_vocab + scan_tile - 1) / scan_tile, rows, 1);
    FCUDA_TS("k_ink2_cert_q5_lower_bound", grid,
        lower_bound<<<grid, threads, 0, g_stream>>>(approx, (const norms *)w, (const norms *)xn, best, counts, capacity));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_cert_q5_cutoff", 1,
        cutoff<<<1, 64, 0, g_stream>>>(best, cut, counts, rows, capacity, cap));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_cert_q5_shortlist", grid,
        shortlist<<<grid, threads, 0, g_stream>>>(approx, (const norms *)w, (norms *)xn, cut, ids, counts, capacity));
    return (int)cudaGetLastError();
}
