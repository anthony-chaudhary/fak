// Compiler-only diagnostic. Include after q56k_mmq.cuh.
#include "certified_q5_prepared.h"

namespace fak_cert_q5_prepared {
using namespace fak_q56k_mmq;
constexpr int vocab = 201024, hidden = 2304;

template <int J, bool fallback>
int reserve(device_info &device) {
    if (device.smem_raised[fallback][J]) return 0;
    auto rc = cudaFuncSetAttribute(mul_mat_q<5,J,fallback>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)nbytes_shared(J));
    if (rc == cudaSuccess) device.smem_raised[fallback][J] = true;
    return (int)rc;
}

template <int J, bool fallback>
int multiply(const unsigned char *w, const float *x, float *y, void *activation,
             float *fixup, const fak_certified_q5_prepared &plan) {
    auto rc = cudaSuccess;
    FCUDA_TS("fill", dim3(0, 0), rc = cudaMemsetAsync(activation, 0, plan.activation_bytes, g_stream));
    if (rc != cudaSuccess) return (int)rc;
    constexpr int padded = FAK_Q56K_MMQ_PAD(hidden, MATRIX_ROW_PADDING);
    const int p = plan.rows;
    const dim3 qgrid(p, padded / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ), 1);
    FCUDA_TS("k_ink2_cert_q5_quantize", qgrid,
        quantize_mmq_q8_1<5><<<qgrid, CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 0, g_stream>>>
            (x, activation, hidden, hidden, padded, p));
    if ((rc = cudaGetLastError()) != cudaSuccess) return (int)rc;
    const uint3 kb = init_fastdiv_values(hidden / QK_K);
    const uint3 nx = init_fastdiv_values((p + J - 1) / J);
    const dim3 grid(plan.blocks, 1, 1), block(warp_size, nwarps, 1);
    FCUDA_TS("k_ink2_cert_q5_mul_mat_q", grid,
        mul_mat_q<5,J,fallback><<<grid, block, nbytes_shared(J), g_stream>>>
            ((const char *)w, (const int *)activation, y, fixup, kb, vocab, p,
             hidden / QK_K, p, vocab, nx));
    if ((rc = cudaGetLastError()) != cudaSuccess) return (int)rc;
    if (plan.fixup_bytes) {
        const dim3 fgrid(plan.blocks, I / warp_size, 1), fblock(warp_size, nwarps / 2, 1);
        FCUDA_TS("k_ink2_cert_q5_mul_mat_q_stream_k_fixup", fgrid,
            mul_mat_q_stream_k_fixup<J,fallback><<<fgrid, fblock, 0, g_stream>>>
                (y, fixup, kb, vocab, p, vocab, nx));
    }
    return (int)cudaGetLastError();
}

#define FAK_CERT_Q5_TILES(M) M(8) M(16) M(24) M(32) M(40) M(48) M(64) M(80) M(96) M(112) M(128)

template <bool fallback>
int reserve_tile(device_info &info, int tile) {
    switch (tile) {
#define FAK_CERT_Q5_RESERVE(J) case J: return reserve<J,fallback>(info);
        FAK_CERT_Q5_TILES(FAK_CERT_Q5_RESERVE)
#undef FAK_CERT_Q5_RESERVE
        default: return -75705;
    }
}

template <bool fallback>
int launch_tile(const unsigned char *w, const float *x, float *y, void *activation,
                float *fixup, const fak_certified_q5_prepared &plan) {
    switch (plan.tile) {
#define FAK_CERT_Q5_LAUNCH(J) case J: return multiply<J,fallback>(w, x, y, activation, fixup, plan);
        FAK_CERT_Q5_TILES(FAK_CERT_Q5_LAUNCH)
#undef FAK_CERT_Q5_LAUNCH
        default: return -75705;
    }
}
#undef FAK_CERT_Q5_TILES
} // namespace fak_cert_q5_prepared

extern "C" int fcuda_certified_q5_prepare(int rows, fak_certified_q5_prepared *out) {
    using namespace fak_cert_q5_prepared;
    if (!out || rows < 8 || rows > 56) return -75701;
    device_info *device = nullptr;
    launch_plan p{};
    int rc = device_state<5>(device);
    if (rc) return rc;
    rc = plan_geometry(vocab, hidden, rows, *device, p);
    if (rc) return rc;
    rc = p.fallback ? reserve_tile<true>(*device, p.J) : reserve_tile<false>(*device, p.J);
    if (!rc) *out = {p.activation_bytes, p.fixup_bytes, rows, p.J, p.blocks, p.fallback};
    return rc;
}

extern "C" int fcuda_certified_q5_prepared_multiply(const unsigned char *w, const float *x, float *y,
        void *activation, float *fixup, const fak_certified_q5_prepared *plan) {
    using namespace fak_cert_q5_prepared;
    if (!g_stream || v41_candidates_stream_uncertain() || g_q4k_qkv_async_pending || !plan ||
        !w || !x || !y || !activation || (plan->fixup_bytes && !fixup) ||
        plan->rows < 8 || plan->rows > 56 || !plan->activation_bytes || !plan->blocks) return -75701;
    return plan->fallback ? launch_tile<true>(w, x, y, activation, fixup, *plan)
                          : launch_tile<false>(w, x, y, activation, fixup, *plan);
}
