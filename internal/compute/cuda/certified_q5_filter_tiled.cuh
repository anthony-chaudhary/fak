// Compiler-only diagnostic. Include after certified_q5_filter.cuh.
namespace fak_cert_q5 {
constexpr int tile_width = 8 * threads;
constexpr int tile_count = (active_vocab + tile_width - 1) / tile_width;

__device__ __forceinline__ unsigned int warp_max_key(unsigned int key) {
    for (int dx = 16; dx; dx >>= 1) key = max(key, __shfl_down_sync(0xffffffffu, key, dx));
    return key;
}

__global__ void tiled_bounds(const float *scores, const norms *w, const norms *x, unsigned int *best,
                             unsigned int *tileMax, int *counts, int capacity) {
    const int row = blockIdx.y, tile = blockIdx.x;
    const int start = tile * tile_width, end = min(start + tile_width, active_vocab);
    const norms input = x[row];
    unsigned int lo = 0, hi = 0, invalid = 0;
    for (int id = start + threadIdx.x; id < end; id += threads) {
        const float a = scores[(size_t)row * stride + id], b = bound(w[id], input);
        const float lower = __fsub_rd(a, b), upper = __fadd_ru(a, b);
        if (!isfinite(lower) || !isfinite(upper)) {
            invalid = 1;
        } else {
            lo = max(lo, float_key(lower));
            hi = max(hi, float_key(upper));
        }
    }
    lo = warp_max_key(lo);
    hi = warp_max_key(hi);
    invalid = warp_max_key(invalid);
    constexpr int warps = threads / 32;
    __shared__ unsigned int minima[warps], maxima[warps], invalids[warps];
    if (!(threadIdx.x & 31)) {
        const int i = threadIdx.x / 32;
        minima[i] = lo;
        maxima[i] = hi;
        invalids[i] = invalid;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < warps; ++i) {
            lo = max(lo, minima[i]);
            hi = max(hi, maxima[i]);
            invalid |= invalids[i];
        }
        tileMax[row * tile_count + tile] = hi;
        if (invalid) atomicMax(counts + row, capacity + 1);
        if (lo) atomicMax(best + row, lo);
    }
}

__global__ void tiled_shortlist(const float *scores, const norms *w, const norms *x,
                                const unsigned int *cut, const unsigned int *tileMax,
                                int *ids, int *counts, int capacity) {
    const int row = blockIdx.y, tile = blockIdx.x;
    const unsigned int cutoff = cut[row];
    if (!cutoff || tileMax[row * tile_count + tile] < cutoff) return;
    const int start = tile * tile_width, end = min(start + tile_width, active_vocab);
    const norms input = x[row];
    for (int offset = 0; offset < tile_width; offset += threads) {
        const int id = start + offset + threadIdx.x;
        bool keep = false;
        if (id < end) {
            const float upper = __fadd_ru(scores[(size_t)row * stride + id], bound(w[id], input));
            keep = float_key(upper) >= cutoff;
        }
        const unsigned int mask = __ballot_sync(0xffffffffu, keep);
        if (!mask) continue;
        const int lead = __ffs(mask) - 1, lane = threadIdx.x & 31;
        int base = lane == lead ? atomicAdd(counts + row, __popc(mask)) : 0;
        base = __shfl_sync(0xffffffffu, base, lead);
        if (keep) {
            const int index = base + __popc(mask & ((1u << lane) - 1));
            if (index < capacity) ids[(size_t)row * capacity + index] = id;
        }
    }
}
} // namespace fak_cert_q5

extern "C" int fcuda_certified_q5_filter_tiled(const float *x, const void *ds4, const float *approx, const float *w,
        float *xn, unsigned int *best, unsigned int *cut, unsigned int *tileMax,
        int *ids, int *counts, int rows, int capacity, float cap) {
    using namespace fak_cert_q5;
    if (!x || !ds4 || !approx || !w || !xn || !best || !cut || !tileMax || !ids || !counts ||
        rows < 8 || rows > 56 || capacity < 1 || capacity > 256 || !isfinite(cap) || cap < 0) return -1;
    cudaError_t err = cudaSuccess;
    FCUDA_TS("fill", dim3(0, 0), err = cudaMemsetAsync(best, 0, rows * sizeof(*best), g_stream));
    if (err == cudaSuccess)
        FCUDA_TS("fill", dim3(0, 0), err = cudaMemsetAsync(counts, 0, rows * sizeof(*counts), g_stream));
    if (err != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_cert_q5_input_norms", rows,
        input_norms<<<rows, 32, 0, g_stream>>>(x, (const unsigned char *)ds4, (norms *)xn, rows));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    const dim3 grid(tile_count, rows, 1);
    FCUDA_TS("k_ink2_cert_q5_tiled_bounds", grid,
        tiled_bounds<<<grid, threads, 0, g_stream>>>(approx, (const norms *)w, (const norms *)xn, best, tileMax, counts, capacity));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_cert_q5_cutoff", 1,
        cutoff<<<1, 64, 0, g_stream>>>(best, cut, counts, rows, capacity, cap));
    if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
    FCUDA_TS("k_ink2_cert_q5_tiled_shortlist", grid,
        tiled_shortlist<<<grid, threads, 0, g_stream>>>(approx, (const norms *)w, (const norms *)xn, cut, tileMax, ids, counts, capacity));
    return (int)cudaGetLastError();
}
