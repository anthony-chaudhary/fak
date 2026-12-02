//go:build cuda || fak_hostiq_cgo

/*
 * hostiq kernels. See hostiq.h for the contract.
 *
 * Exact path: every float operation mirrors the Go reference in ref.go, in the
 * same order. Dequantization is one multiply per weight (db * value) and the dot
 * keeps eight lane accumulators with separate multiply and add (no FMA), combined
 * as ((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7)), which is the mathx.FDot order.
 *
 * Q8K path: the integer group sums are exact, and the per-block float scale is
 * applied in a fixed order shared with ref.go (see refQ8KRow).
 */
#include "hostiq.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define HOSTIQ_X86 1
#include <immintrin.h>
#else
#define HOSTIQ_X86 0
#endif

static uint64_t G2XXS[256];
static uint64_t G2XS[512];
static uint64_t G1S[2048];
static uint8_t KSIGNS[128];
/* SIGN8[m][j] is -1 when bit j of mask m is set, else +1. */
static int8_t SIGN8[256][8];

void hostiq_load_tables(const uint64_t *g2xxs, const uint64_t *g2xs, const uint64_t *g1s, const uint8_t *ksigns) {
	memcpy(G2XXS, g2xxs, sizeof(G2XXS));
	memcpy(G2XS, g2xs, sizeof(G2XS));
	memcpy(G1S, g1s, sizeof(G1S));
	memcpy(KSIGNS, ksigns, sizeof(KSIGNS));
	for (int m = 0; m < 256; m++) {
		for (int j = 0; j < 8; j++) {
			SIGN8[m][j] = ((m >> j) & 1) ? -1 : 1;
		}
	}
}

int hostiq_have_avx2(void) {
#if HOSTIQ_X86 && (defined(__GNUC__) || defined(__clang__))
	__builtin_cpu_init();
	return __builtin_cpu_supports("avx2") ? 1 : 0;
#else
	return 0;
#endif
}

/* f16 bits to f32, exact for every finite input (subnormals included). */
static float f16_to_f32(uint16_t h) {
	uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
	uint32_t exp = (h >> 10) & 0x1fu;
	uint32_t mant = h & 0x3ffu;
	uint32_t bits;
	float out;
	if (exp == 0) {
		out = (float)mant * (1.0f / 16777216.0f); /* mant * 2^-24 */
		memcpy(&bits, &out, sizeof bits);
		bits |= sign;
	} else if (exp == 31) {
		bits = sign | 0x7f800000u | (mant << 13);
	} else {
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}
	memcpy(&out, &bits, sizeof out);
	return out;
}

static uint32_t u32le(const uint8_t *p) {
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t u16le(const uint8_t *p) {
	return (uint16_t)(p[0] | (p[1] << 8));
}

static int block_bytes(int fmt) {
	switch (fmt) {
	case HOSTIQ_IQ2XXS:
		return 66;
	case HOSTIQ_IQ2XS:
		return 74;
	default:
		return 56;
	}
}

/* ---- exact path: dequantize one 256-weight block, Go dequant op order ---- */

static void dequant_iq2xxs(const uint8_t *b, float *out) {
	float d = f16_to_f32(u16le(b));
	const uint8_t *qs = b + 2;
	for (int ib32 = 0; ib32 < 8; ib32++) {
		uint32_t aux0 = u32le(qs + 8 * ib32);
		uint32_t aux1 = u32le(qs + 8 * ib32 + 4);
		float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
		for (int l = 0; l < 4; l++) {
			uint64_t grid = G2XXS[(aux0 >> (8 * l)) & 0xffu];
			uint8_t signs = KSIGNS[(aux1 >> (7 * l)) & 127u];
			for (int j = 0; j < 8; j++) {
				float value = (float)(uint8_t)(grid >> (8 * j));
				if (signs & (1u << j)) {
					value = -value;
				}
				out[ib32 * 32 + l * 8 + j] = db * value;
			}
		}
	}
}

static void dequant_iq2xs(const uint8_t *b, float *out) {
	float d = f16_to_f32(u16le(b));
	const uint8_t *qs = b + 2;
	const uint8_t *scales = b + 66;
	for (int ib32 = 0; ib32 < 8; ib32++) {
		float db[2];
		db[0] = d * (0.5f + (float)(scales[ib32] & 0x0f)) * 0.25f;
		db[1] = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
		for (int l = 0; l < 4; l++) {
			uint16_t q = u16le(qs + 2 * (4 * ib32 + l));
			uint64_t grid = G2XS[q & 511u];
			uint8_t signs = KSIGNS[q >> 9];
			for (int j = 0; j < 8; j++) {
				float value = (float)(uint8_t)(grid >> (8 * j));
				if (signs & (1u << j)) {
					value = -value;
				}
				out[ib32 * 32 + l * 8 + j] = db[l / 2] * value;
			}
		}
	}
}

static void dequant_iq1m(const uint8_t *b, float *out) {
	const uint8_t *qs = b;
	const uint8_t *qh = b + 32;
	const uint8_t *scales = b + 48;
	uint16_t sc[4];
	for (int k = 0; k < 4; k++) {
		sc[k] = u16le(scales + 2 * k);
	}
	uint16_t scaleBits = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
	float d = f16_to_f32(scaleBits);
	for (int ib32 = 0; ib32 < 8; ib32++) {
		uint16_t scaleWord = sc[ib32 / 2];
		int shift = 6 * (ib32 % 2);
		float dl[2];
		dl[0] = d * (float)(2 * ((scaleWord >> (shift + 0)) & 7) + 1);
		dl[1] = d * (float)(2 * ((scaleWord >> (shift + 3)) & 7) + 1);
		uint8_t high0 = qh[2 * ib32];
		uint8_t high1 = qh[2 * ib32 + 1];
		uint16_t index[4];
		index[0] = (uint16_t)(qs[4 * ib32 + 0] | ((high0 << 8) & 0x700));
		index[1] = (uint16_t)(qs[4 * ib32 + 1] | ((high0 << 4) & 0x700));
		index[2] = (uint16_t)(qs[4 * ib32 + 2] | ((high1 << 8) & 0x700));
		index[3] = (uint16_t)(qs[4 * ib32 + 3] | ((high1 << 4) & 0x700));
		float delta[4] = {0.125f, 0.125f, 0.125f, 0.125f};
		if (high0 & 0x08) delta[0] = -delta[0];
		if (high0 & 0x80) delta[1] = -delta[1];
		if (high1 & 0x08) delta[2] = -delta[2];
		if (high1 & 0x80) delta[3] = -delta[3];
		for (int l = 0; l < 4; l++) {
			uint64_t grid = G1S[index[l]];
			for (int j = 0; j < 8; j++) {
				float value = (float)(int8_t)(uint8_t)(grid >> (8 * j));
				out[ib32 * 32 + l * 8 + j] = dl[l / 2] * (value + delta[l]);
			}
		}
	}
}

static void dequant_block(int fmt, const uint8_t *b, float *out) {
	switch (fmt) {
	case HOSTIQ_IQ2XXS:
		dequant_iq2xxs(b, out);
		break;
	case HOSTIQ_IQ2XS:
		dequant_iq2xs(b, out);
		break;
	default:
		dequant_iq1m(b, out);
		break;
	}
}

/* Eight lanes combined in the FDot order. */
static float combine8(const float *s) {
	return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

static float exact_row_scalar(int fmt, const uint8_t *row, int64_t nblk, const float *x) {
	float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	float w[256];
	int bb = block_bytes(fmt);
	for (int64_t blk = 0; blk < nblk; blk++) {
		dequant_block(fmt, row + blk * bb, w);
		const float *xb = x + blk * 256;
		for (int e = 0; e < 256; e += 8) {
			for (int j = 0; j < 8; j++) {
				s[j] = s[j] + w[e + j] * xb[e + j];
			}
		}
	}
	return combine8(s);
}

#if HOSTIQ_X86
__attribute__((target("avx2"))) static float exact_row_avx2(int fmt, const uint8_t *row, int64_t nblk, const float *x) {
	__m256 acc = _mm256_setzero_ps();
	float w[256] __attribute__((aligned(32)));
	int bb = block_bytes(fmt);
	for (int64_t blk = 0; blk < nblk; blk++) {
		dequant_block(fmt, row + blk * bb, w);
		const float *xb = x + blk * 256;
		for (int e = 0; e < 256; e += 8) {
			__m256 p = _mm256_mul_ps(_mm256_load_ps(w + e), _mm256_loadu_ps(xb + e));
			acc = _mm256_add_ps(acc, p);
		}
	}
	float s[8] __attribute__((aligned(32)));
	_mm256_store_ps(s, acc);
	return combine8(s);
}
#endif

void hostiq_exact_rows(int fmt, int avx2, const uint8_t *raw, int64_t row_bytes, int64_t nblk,
                       const float *x, int64_t lo, int64_t hi, float *y) {
	for (int64_t o = lo; o < hi; o++) {
		const uint8_t *row = raw + o * row_bytes;
#if HOSTIQ_X86
		if (avx2) {
			y[o - lo] = exact_row_avx2(fmt, row, nblk, x);
			continue;
		}
#endif
		(void)avx2;
		y[o - lo] = exact_row_scalar(fmt, row, nblk, x);
	}
}

/* ---- q8_K path: integer group sums with per-group weights ---- */

/* Dot of 8 magnitudes (unsigned, from a grid) with signs given by a +-1 vector,
 * against 8 int8 activations. Scalar reference of the AVX2 path below. */
static int32_t gdot_mag_sign_scalar(uint64_t mag, const int8_t *sg, const int8_t *q) {
	int32_t s = 0;
	for (int j = 0; j < 8; j++) {
		s += (int32_t)(uint8_t)(mag >> (8 * j)) * (int32_t)sg[j] * (int32_t)q[j];
	}
	return s;
}

/* Dot of 8 signed int8 weights against 8 int8 activations. */
static int32_t gdot_signed_scalar(uint64_t wbytes, const int8_t *q) {
	int32_t s = 0;
	for (int j = 0; j < 8; j++) {
		s += (int32_t)(int8_t)(uint8_t)(wbytes >> (8 * j)) * (int32_t)q[j];
	}
	return s;
}

#if HOSTIQ_X86
__attribute__((target("avx2"))) static int32_t hsum_epi32_128(__m128i v) {
	v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
	v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
	return _mm_cvtsi128_si32(v);
}

__attribute__((target("avx2"))) static int32_t gdot_mag_sign_avx2(uint64_t mag, const int8_t *sg, const int8_t *q) {
	__m128i g = _mm_cvtsi64_si128((long long)mag);
	__m128i sv = _mm_loadl_epi64((const __m128i *)sg);
	__m128i qv = _mm_loadl_epi64((const __m128i *)q);
	__m128i qs = _mm_sign_epi8(qv, sv);
	__m128i p16 = _mm_maddubs_epi16(g, qs);
	__m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
	return hsum_epi32_128(p32);
}

__attribute__((target("avx2"))) static int32_t gdot_signed_avx2(uint64_t wbytes, const int8_t *q) {
	__m128i w = _mm_cvtsi64_si128((long long)wbytes);
	__m128i qv = _mm_loadl_epi64((const __m128i *)q);
	__m128i ga = _mm_abs_epi8(w);
	__m128i qs = _mm_sign_epi8(qv, w);
	__m128i p16 = _mm_maddubs_epi16(ga, qs);
	__m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
	return hsum_epi32_128(p32);
}
#endif

/* Each block contributes d_w * d_a * (integer weighted sum) to the row dot, in
 * the fixed order: IQ2 families (d_w * d_a) * 0.125 * isum; IQ1_M
 * (d_w * d_a) * (isum1 + 0.125 * isum2). ref.go repeats this order exactly. */
static float q8k_row(int fmt, int avx2, const uint8_t *row, int64_t nblk, const hostiq_q8k *q) {
	float acc = 0.0f;
	int bb = block_bytes(fmt);
	for (int64_t blk = 0; blk < nblk; blk++) {
		const uint8_t *b = row + blk * bb;
		const hostiq_q8k *a = q + blk;
		const int8_t *qa = a->qs;
		if (fmt == HOSTIQ_IQ2XXS) {
			float dw = f16_to_f32(u16le(b));
			const uint8_t *qs = b + 2;
			int32_t isum = 0;
			for (int ib32 = 0; ib32 < 8; ib32++) {
				uint32_t aux1 = u32le(qs + 8 * ib32 + 4);
				uint32_t aux0 = u32le(qs + 8 * ib32);
				int32_t sub = 0;
				for (int l = 0; l < 4; l++) {
					uint64_t mag = G2XXS[(aux0 >> (8 * l)) & 0xffu];
					const int8_t *sg = SIGN8[KSIGNS[(aux1 >> (7 * l)) & 127u]];
					const int8_t *qq = qa + ib32 * 32 + l * 8;
#if HOSTIQ_X86
					sub += avx2 ? gdot_mag_sign_avx2(mag, sg, qq) : gdot_mag_sign_scalar(mag, sg, qq);
#else
					(void)avx2;
					sub += gdot_mag_sign_scalar(mag, sg, qq);
#endif
				}
				isum += (int32_t)(2 * (aux1 >> 28) + 1) * sub;
			}
			acc += dw * a->d * 0.125f * (float)isum;
		} else if (fmt == HOSTIQ_IQ2XS) {
			float dw = f16_to_f32(u16le(b));
			const uint8_t *qs = b + 2;
			const uint8_t *scales = b + 66;
			int32_t isum = 0;
			for (int ib32 = 0; ib32 < 8; ib32++) {
				for (int l = 0; l < 4; l++) {
					uint16_t qv = u16le(qs + 2 * (4 * ib32 + l));
					uint64_t mag = G2XS[qv & 511u];
					const int8_t *sg = SIGN8[KSIGNS[qv >> 9]];
					const int8_t *qq = qa + ib32 * 32 + l * 8;
					int32_t sub;
#if HOSTIQ_X86
					sub = avx2 ? gdot_mag_sign_avx2(mag, sg, qq) : gdot_mag_sign_scalar(mag, sg, qq);
#else
					(void)avx2;
					sub = gdot_mag_sign_scalar(mag, sg, qq);
#endif
					/* Groups l=0,1 use the low scale nibble, l=2,3 the high nibble. */
					int32_t wgt = (l / 2 == 0) ? 2 * (int32_t)(scales[ib32] & 0x0f) + 1 : 2 * (int32_t)(scales[ib32] >> 4) + 1;
					isum += wgt * sub;
				}
			}
			acc += dw * a->d * 0.125f * (float)isum;
		} else {
			/* IQ1_M: the super-block scale is spread over the scale nibbles. */
			const uint8_t *qs = b;
			const uint8_t *qh = b + 32;
			const uint8_t *scales = b + 48;
			uint16_t sc[4];
			for (int k = 0; k < 4; k++) {
				sc[k] = u16le(scales + 2 * k);
			}
			uint16_t scaleBits = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
			float dw = f16_to_f32(scaleBits);
			int32_t isum1 = 0, isum2 = 0;
			for (int ib32 = 0; ib32 < 8; ib32++) {
				uint16_t scaleWord = sc[ib32 / 2];
				int shift = 6 * (ib32 % 2);
				int32_t wsel[2];
				wsel[0] = 2 * (int32_t)((scaleWord >> (shift + 0)) & 7) + 1;
				wsel[1] = 2 * (int32_t)((scaleWord >> (shift + 3)) & 7) + 1;
				uint8_t high0 = qh[2 * ib32];
				uint8_t high1 = qh[2 * ib32 + 1];
				uint16_t index[4];
				index[0] = (uint16_t)(qs[4 * ib32 + 0] | ((high0 << 8) & 0x700));
				index[1] = (uint16_t)(qs[4 * ib32 + 1] | ((high0 << 4) & 0x700));
				index[2] = (uint16_t)(qs[4 * ib32 + 2] | ((high1 << 8) & 0x700));
				index[3] = (uint16_t)(qs[4 * ib32 + 3] | ((high1 << 4) & 0x700));
				int32_t dsign[4] = {1, 1, 1, 1};
				if (high0 & 0x08) dsign[0] = -1;
				if (high0 & 0x80) dsign[1] = -1;
				if (high1 & 0x08) dsign[2] = -1;
				if (high1 & 0x80) dsign[3] = -1;
				for (int l = 0; l < 4; l++) {
					uint64_t wbytes = G1S[index[l]];
					const int8_t *qq = qa + ib32 * 32 + l * 8;
					int32_t g, qsum = 0;
					for (int j = 0; j < 8; j++) {
						qsum += (int32_t)qq[j];
					}
#if HOSTIQ_X86
					g = avx2 ? gdot_signed_avx2(wbytes, qq) : gdot_signed_scalar(wbytes, qq);
#else
					(void)avx2;
					g = gdot_signed_scalar(wbytes, qq);
#endif
					int32_t wgt = wsel[l / 2];
					isum1 += wgt * g;
					isum2 += wgt * dsign[l] * qsum;
				}
			}
			acc += dw * a->d * ((float)isum1 + 0.125f * (float)isum2);
		}
	}
	return acc;
}

#if HOSTIQ_X86
/* IQ2_XXS q8_K row, AVX2 over whole 32-weight sub-blocks. The four groups of a
 * sub-block fill one 256-bit vector: magnitudes from the grid, signs from SIGN8,
 * activations sign-applied, then one maddubs/madd. Integer sums are exact, so this
 * returns the same bits as q8k_row for every row. */
__attribute__((target("avx2"))) static float q8k_row_iq2xxs_avx2(const uint8_t *row, int64_t nblk, const hostiq_q8k *q) {
	const __m256i ones16 = _mm256_set1_epi16(1);
	float acc = 0.0f;
	for (int64_t blk = 0; blk < nblk; blk++) {
		const uint8_t *b = row + blk * 66;
		const hostiq_q8k *a = q + blk;
		float dw = f16_to_f32(u16le(b));
		const uint8_t *qs = b + 2;
		__m256i vacc = _mm256_setzero_si256();
		for (int ib32 = 0; ib32 < 8; ib32++) {
			uint32_t aux0 = u32le(qs + 8 * ib32);
			uint32_t aux1 = u32le(qs + 8 * ib32 + 4);
			int64_t mags[4], sgs[4];
			for (int l = 0; l < 4; l++) {
				mags[l] = (int64_t)G2XXS[(aux0 >> (8 * l)) & 0xffu];
				memcpy(&sgs[l], SIGN8[KSIGNS[(aux1 >> (7 * l)) & 127u]], 8);
			}
			__m256i mv = _mm256_set_epi64x(mags[3], mags[2], mags[1], mags[0]);
			__m256i sv = _mm256_set_epi64x(sgs[3], sgs[2], sgs[1], sgs[0]);
			__m256i qv = _mm256_loadu_si256((const __m256i *)(a->qs + ib32 * 32));
			__m256i qsg = _mm256_sign_epi8(qv, sv);
			__m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mv, qsg), ones16);
			vacc = _mm256_add_epi32(vacc, _mm256_mullo_epi32(p32, _mm256_set1_epi32((int32_t)(2 * (aux1 >> 28) + 1))));
		}
		int32_t isum = hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(vacc), _mm256_extracti128_si256(vacc, 1)));
		acc += dw * a->d * 0.125f * (float)isum;
	}
	return acc;
}
#endif

#if HOSTIQ_X86
/* IQ2_XS q8_K row, AVX2 over whole 32-weight sub-blocks. Same layout as the IQ2_XXS
 * kernel. Groups l=0,1 carry the low scale nibble and l=2,3 the high nibble, so lanes
 * 0-3 of the group products take one weight and lanes 4-7 the other. Integer sums
 * are exact, so the output bits match q8k_row. */
__attribute__((target("avx2"))) static float q8k_row_iq2xs_avx2(const uint8_t *row, int64_t nblk, const hostiq_q8k *q) {
	const __m256i ones16 = _mm256_set1_epi16(1);
	float acc = 0.0f;
	for (int64_t blk = 0; blk < nblk; blk++) {
		const uint8_t *b = row + blk * 74;
		const hostiq_q8k *a = q + blk;
		float dw = f16_to_f32(u16le(b));
		const uint8_t *qs = b + 2;
		const uint8_t *scales = b + 66;
		__m256i vacc = _mm256_setzero_si256();
		for (int ib32 = 0; ib32 < 8; ib32++) {
			int64_t mags[4], sgs[4];
			for (int l = 0; l < 4; l++) {
				uint16_t qv = u16le(qs + 2 * (4 * ib32 + l));
				mags[l] = (int64_t)G2XS[qv & 511u];
				memcpy(&sgs[l], SIGN8[KSIGNS[qv >> 9]], 8);
			}
			__m256i mv = _mm256_set_epi64x(mags[3], mags[2], mags[1], mags[0]);
			__m256i sv = _mm256_set_epi64x(sgs[3], sgs[2], sgs[1], sgs[0]);
			__m256i qv = _mm256_loadu_si256((const __m256i *)(a->qs + ib32 * 32));
			__m256i qsg = _mm256_sign_epi8(qv, sv);
			__m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(mv, qsg), ones16);
			int32_t wlo = 2 * (int32_t)(scales[ib32] & 0x0f) + 1;
			int32_t whi = 2 * (int32_t)(scales[ib32] >> 4) + 1;
			__m256i wv = _mm256_set_epi32(whi, whi, whi, whi, wlo, wlo, wlo, wlo);
			vacc = _mm256_add_epi32(vacc, _mm256_mullo_epi32(p32, wv));
		}
		int32_t isum = hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(vacc), _mm256_extracti128_si256(vacc, 1)));
		acc += dw * a->d * 0.125f * (float)isum;
	}
	return acc;
}
#endif

/* ---- AVX-512 VNNI and whole-sub-block AVX2 IQ1_M (q8_K path) ----
 *
 * Each kernel computes the same integer group sums as the scalar path, so the
 * per-block float update (the same expression as q8k_row) gives the same bits.
 * vpdpbusd needs an unsigned first operand, so the magnitude side is the unsigned
 * grid (IQ2: grid bytes; IQ1_M: |w| from the signed grid) and the sign is applied
 * to the activations with a byte mask built from KSIGNS (IQ2) or the sign bits of
 * the grid bytes (IQ1_M). */
#if HOSTIQ_X86
#define HOSTIQ_VNNI __attribute__((target("avx2,avx512f,avx512bw,avx512vl,avx512vnni")))
#define HOSTIQ_PREFETCH_DIST 2

int hostiq_have_avx512vnni(void) {
#if defined(__GNUC__) || defined(__clang__)
	__builtin_cpu_init();
	return (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
		__builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni"))
		? 1
		: 0;
#else
	return 0;
#endif
}

HOSTIQ_VNNI static inline int32_t hsum512_epi32(__m512i v) {
	__m256i s = _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
	return hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)));
}

HOSTIQ_VNNI static inline void prefetch_block(const uint8_t *row, int64_t blk, int64_t nblk, int bb) {
	if (blk + HOSTIQ_PREFETCH_DIST < nblk) {
		const uint8_t *p = row + (blk + HOSTIQ_PREFETCH_DIST) * bb;
		__builtin_prefetch(p, 0, 0);
		__builtin_prefetch(p + 64, 0, 0);
	}
}

/* IQ2_XXS and IQ2_XS: two 32-weight sub-blocks per 512-bit step. Lane i of the
 * int32 vector covers bytes 4i..4i+3, that is group i/2 of the pair. */
HOSTIQ_VNNI static float q8k_row_iq2_vnni(int fmt, const uint8_t *row, int64_t nblk, const hostiq_q8k *q) {
	const int bb = block_bytes(fmt);
	const __m512i zero = _mm512_setzero_si512();
	float acc = 0.0f;
	for (int64_t blk = 0; blk < nblk; blk++) {
		prefetch_block(row, blk, nblk, bb);
		const uint8_t *b = row + blk * bb;
		const hostiq_q8k *a = q + blk;
		const float dw = f16_to_f32(u16le(b));
		const uint8_t *qs = b + 2;
		__m512i vacc = zero;
		for (int ib32 = 0; ib32 < 8; ib32 += 2) {
			int64_t mags[8] __attribute__((aligned(64)));
			int32_t wl[16] __attribute__((aligned(64)));
			uint64_t neg = 0;
			for (int s = 0; s < 2; s++) {
				const int ib = ib32 + s;
				if (fmt == HOSTIQ_IQ2XXS) {
					const uint32_t aux0 = u32le(qs + 8 * ib);
					const uint32_t aux1 = u32le(qs + 8 * ib + 4);
					const int32_t w = 2 * (int32_t)(aux1 >> 28) + 1;
					for (int l = 0; l < 4; l++) {
						mags[4 * s + l] = (int64_t)G2XXS[(aux0 >> (8 * l)) & 0xffu];
						neg |= (uint64_t)KSIGNS[(aux1 >> (7 * l)) & 127u] << (8 * (4 * s + l));
					}
					for (int i = 0; i < 8; i++) {
						wl[8 * s + i] = w;
					}
				} else {
					const uint8_t *scales = b + 66;
					const int32_t wlo = 2 * (int32_t)(scales[ib] & 0x0f) + 1;
					const int32_t whi = 2 * (int32_t)(scales[ib] >> 4) + 1;
					for (int l = 0; l < 4; l++) {
						const uint16_t qv = u16le(qs + 2 * (4 * ib + l));
						mags[4 * s + l] = (int64_t)G2XS[qv & 511u];
						neg |= (uint64_t)KSIGNS[qv >> 9] << (8 * (4 * s + l));
					}
					for (int i = 0; i < 4; i++) {
						wl[8 * s + i] = wlo;
						wl[8 * s + 4 + i] = whi;
					}
				}
			}
			const __m512i mv = _mm512_loadu_si512((const void *)mags);
			const __m512i qv = _mm512_loadu_si512((const void *)(a->qs + ib32 * 32));
			const __m512i qsg = _mm512_mask_sub_epi8(qv, (__mmask64)neg, zero, qv);
			const __m512i p = _mm512_dpbusd_epi32(zero, mv, qsg);
			vacc = _mm512_add_epi32(vacc, _mm512_mullo_epi32(p, _mm512_load_si512((const void *)wl)));
		}
		const int32_t isum = hsum512_epi32(vacc);
		acc += dw * a->d * 0.125f * (float)isum;
	}
	return acc;
}

/* IQ2_XXS, 256-bit VNNI: one 32-weight sub-block per step. vpdpbusd fuses the
 * maddubs/madd pair of the AVX2 kernel into one instruction. Integer sums are exact. */
__attribute__((target("avx2,avx512f,avx512bw,avx512vl,avx512vnni"))) static float q8k_row_iq2xxs_vnni256(const uint8_t *row, int64_t nblk, const hostiq_q8k *q) {
	const __m256i zero = _mm256_setzero_si256();
	float acc = 0.0f;
	for (int64_t blk = 0; blk < nblk; blk++) {
		prefetch_block(row, blk, nblk, 66);
		const uint8_t *b = row + blk * 66;
		const hostiq_q8k *a = q + blk;
		const float dw = f16_to_f32(u16le(b));
		const uint8_t *qs = b + 2;
		__m256i vacc = zero;
		for (int ib32 = 0; ib32 < 8; ib32++) {
			const uint32_t aux0 = u32le(qs + 8 * ib32);
			const uint32_t aux1 = u32le(qs + 8 * ib32 + 4);
			int64_t mags[4] __attribute__((aligned(32)));
			uint64_t neg = 0;
			for (int l = 0; l < 4; l++) {
				mags[l] = (int64_t)G2XXS[(aux0 >> (8 * l)) & 0xffu];
				neg |= (uint64_t)KSIGNS[(aux1 >> (7 * l)) & 127u] << (8 * l);
			}
			const __m256i mv = _mm256_load_si256((const __m256i *)mags);
			const __m256i qv = _mm256_loadu_si256((const __m256i *)(a->qs + ib32 * 32));
			const __m256i qsg = _mm256_mask_sub_epi8(qv, (__mmask32)neg, zero, qv);
			const __m256i p = _mm256_dpbusd_epi32(zero, mv, qsg);
			vacc = _mm256_add_epi32(vacc, _mm256_mullo_epi32(p, _mm256_set1_epi32((int32_t)(2 * (aux1 >> 28) + 1))));
		}
		const int32_t isum = hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(vacc), _mm256_extracti128_si256(vacc, 1)));
		acc += dw * a->d * 0.125f * (float)isum;
	}
	return acc;
}

/* IQ1_M, AVX-512 VNNI, whole block. The 32 group indices, grid words, scale weights
 * and sign masks are built with vector ops instead of per-group scalar code, so a
 * block costs four gathers and a few dozen vector ops. Lanes: a 512-bit vector holds
 * 8 groups of 8 weights (qword j = group 8k+j) and 16 int32 dot lanes (lane 2j+h =
 * weights 4h..4h+3 of group j). The integer group sums are the same as the scalar
 * path (exact int32), so the float update below gives the same bits. */
static const int32_t IQ1M_WSEL_PICK[4][16] __attribute__((aligned(64))) = {
	{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3},
	{4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7},
	{8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11},
	{12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15},
};
/* Per 8-group chunk k: byte j of the shuffle selects qh[4k + j/2] (the group's high
 * bits byte); bytes 8..15 are zeroed. */
static const uint8_t IQ1M_QH_SHUF[4][16] __attribute__((aligned(16))) = {
	{0, 0, 1, 1, 2, 2, 3, 3, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
	{4, 4, 5, 5, 6, 6, 7, 7, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
	{8, 8, 9, 9, 10, 10, 11, 11, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
	{12, 12, 13, 13, 14, 14, 15, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
};
/* Group nibble shift: odd groups use the high nibble of their qh byte. */
static const int32_t IQ1M_NIB_SHIFT[8] __attribute__((aligned(32))) = {0, 4, 0, 4, 0, 4, 0, 4};
/* Scale field shift: 3-bit scale fields at bit 0, 3, 6, 9 of each 16-bit scale word. */
static const int32_t IQ1M_FIELD_SHIFT[16] __attribute__((aligned(64))) = {0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9};
/* Scale word of field lane i: word i/4. */
static const int32_t IQ1M_WORD_PICK[16] __attribute__((aligned(64))) = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
/* Dot lane to group: lane L belongs to group L/2 of the 8-group chunk. */
static const int32_t IQ1M_GROUP_PICK[16] __attribute__((aligned(64))) = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};

HOSTIQ_VNNI static float q8k_row_iq1m_vnni(const uint8_t *row, int64_t nblk, const hostiq_q8k *q) {
	const __m512i zero = _mm512_setzero_si512();
	const __m512i ones = _mm512_set1_epi8(1);
	const __m512i seven = _mm512_set1_epi32(7);
	const __m512i one32 = _mm512_set1_epi32(1);
	const __m256i nib_mask = _mm256_set1_epi32(0xf);
	const __m256i seven8 = _mm256_set1_epi32(7);
	const __m256i shift_nib = _mm256_load_si256((const __m256i *)IQ1M_NIB_SHIFT);
	const __m512i field_shift = _mm512_load_si512((const void *)IQ1M_FIELD_SHIFT);
	const __m512i word_pick = _mm512_load_si512((const void *)IQ1M_WORD_PICK);
	const __m512i group_pick = _mm512_load_si512((const void *)IQ1M_GROUP_PICK);
	const __m512i wsel_pick[4] = {
		_mm512_load_si512((const void *)IQ1M_WSEL_PICK[0]), _mm512_load_si512((const void *)IQ1M_WSEL_PICK[1]),
		_mm512_load_si512((const void *)IQ1M_WSEL_PICK[2]), _mm512_load_si512((const void *)IQ1M_WSEL_PICK[3]),
	};
	const __m128i qh_shuf[4] = {
		_mm_loadu_si128((const __m128i *)IQ1M_QH_SHUF[0]), _mm_loadu_si128((const __m128i *)IQ1M_QH_SHUF[1]),
		_mm_loadu_si128((const __m128i *)IQ1M_QH_SHUF[2]), _mm_loadu_si128((const __m128i *)IQ1M_QH_SHUF[3]),
	};
	float acc = 0.0f;
	for (int64_t blk = 0; blk < nblk; blk++) {
		prefetch_block(row, blk, nblk, 56);
		const uint8_t *b = row + blk * 56;
		const hostiq_q8k *a = q + blk;
		const uint8_t *scales = b + 48;
		uint16_t sc[4];
		for (int k = 0; k < 4; k++) {
			sc[k] = u16le(scales + 2 * k);
		}
		const uint16_t scaleBits = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
		const float dw = f16_to_f32(scaleBits);

		/* Scale fields for the 16 (sub-block, pair) slots: slot 2*ib+pair reads field
		 * pair of sub-block ib, at bit 6*(ib%2) + 3*pair of word sc[ib/2]. */
		const __m128i scv = _mm_setr_epi32(sc[0], sc[1], sc[2], sc[3]);
		const __m512i words = _mm512_permutexvar_epi32(word_pick, _mm512_castsi128_si512(scv));
		const __m512i fields = _mm512_and_si512(_mm512_srlv_epi32(words, field_shift), seven);
		const __m512i slot_w = _mm512_add_epi32(_mm512_slli_epi32(fields, 1), one32);

		__m512i v1 = zero, v2 = zero;
		for (int k = 0; k < 4; k++) {
			/* Group indices of groups 8k..8k+7: qs byte | (3 high bits of the nibble) << 8. */
			const __m256i qsv = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(b + 8 * k)));
			const __m256i qhv = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(b + 32)), qh_shuf[k]));
			const __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(qhv, shift_nib), nib_mask);
			const __m256i idx = _mm256_or_si256(qsv, _mm256_slli_epi32(_mm256_and_si256(nib, seven8), 8));
			const __m512i wv = _mm512_i32gather_epi64(idx, (const void *)G1S, 8);

			/* Sign of each group (bit 3 of its nibble): -1 or 0 per group, then per lane. */
			const __m256i sgn8 = _mm256_srai_epi32(_mm256_slli_epi32(nib, 28), 31);
			const __m512i sgn = _mm512_permutexvar_epi32(group_pick, _mm512_castsi256_si512(sgn8));
			const __m512i wsel = _mm512_permutexvar_epi32(wsel_pick[k], slot_w);
			const __m512i w2 = _mm512_sub_epi32(_mm512_xor_si512(wsel, sgn), sgn);

			const __m512i absw = _mm512_abs_epi8(wv);
			const __mmask64 negm = _mm512_movepi8_mask(wv);
			const __m512i qv = _mm512_loadu_si512((const void *)(a->qs + 64 * k));
			const __m512i qsg = _mm512_mask_sub_epi8(qv, negm, zero, qv);
			const __m512i gsum = _mm512_dpbusd_epi32(zero, absw, qsg);
			const __m512i qsum = _mm512_dpbusd_epi32(zero, ones, qv);
			v1 = _mm512_add_epi32(v1, _mm512_mullo_epi32(gsum, wsel));
			v2 = _mm512_add_epi32(v2, _mm512_mullo_epi32(qsum, w2));
		}
		const int32_t isum1 = hsum512_epi32(v1);
		const int32_t isum2 = hsum512_epi32(v2);
		acc += dw * a->d * ((float)isum1 + 0.125f * (float)isum2);
	}
	return acc;
}

/* IQ1_M, AVX2 whole sub-blocks: one 32-weight sub-block per step (256-bit). */
__attribute__((target("avx2"))) static float q8k_row_iq1m_avx2_sub(const uint8_t *row, int64_t nblk, const hostiq_q8k *q) {
	const __m256i ones8 = _mm256_set1_epi8(1);
	const __m256i ones16 = _mm256_set1_epi16(1);
	float acc = 0.0f;
	for (int64_t blk = 0; blk < nblk; blk++) {
		const uint8_t *b = row + blk * 56;
		const hostiq_q8k *a = q + blk;
		const uint8_t *qh = b + 32;
		const uint8_t *scales = b + 48;
		uint16_t sc[4];
		for (int k = 0; k < 4; k++) {
			sc[k] = u16le(scales + 2 * k);
		}
		const uint16_t scaleBits = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
		const float dw = f16_to_f32(scaleBits);
		__m256i v1 = _mm256_setzero_si256(), v2 = _mm256_setzero_si256();
		for (int ib = 0; ib < 8; ib++) {
			const uint16_t scaleWord = sc[ib / 2];
			const int shift = 6 * (ib % 2);
			const int32_t wsel[2] = {2 * (int32_t)((scaleWord >> (shift + 0)) & 7) + 1, 2 * (int32_t)((scaleWord >> (shift + 3)) & 7) + 1};
			const uint8_t high0 = qh[2 * ib];
			const uint8_t high1 = qh[2 * ib + 1];
			uint16_t index[4];
			index[0] = (uint16_t)(b[4 * ib + 0] | ((high0 << 8) & 0x700));
			index[1] = (uint16_t)(b[4 * ib + 1] | ((high0 << 4) & 0x700));
			index[2] = (uint16_t)(b[4 * ib + 2] | ((high1 << 8) & 0x700));
			index[3] = (uint16_t)(b[4 * ib + 3] | ((high1 << 4) & 0x700));
			const int32_t dsign[4] = {
				(high0 & 0x08) ? -1 : 1, (high0 & 0x80) ? -1 : 1, (high1 & 0x08) ? -1 : 1, (high1 & 0x80) ? -1 : 1};
			int32_t wl[8] __attribute__((aligned(32)));
			int32_t w2[8] __attribute__((aligned(32)));
			for (int l = 0; l < 4; l++) {
				wl[2 * l] = wsel[l / 2];
				wl[2 * l + 1] = wsel[l / 2];
				w2[2 * l] = wsel[l / 2] * dsign[l];
				w2[2 * l + 1] = wsel[l / 2] * dsign[l];
			}
			const __m256i wv = _mm256_set_epi64x((int64_t)G1S[index[3]], (int64_t)G1S[index[2]], (int64_t)G1S[index[1]], (int64_t)G1S[index[0]]);
			const __m256i qv = _mm256_loadu_si256((const __m256i *)(a->qs + ib * 32));
			const __m256i gsum = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(qv, wv)), ones16);
			const __m256i qsum = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, qv), ones16);
			v1 = _mm256_add_epi32(v1, _mm256_mullo_epi32(gsum, _mm256_load_si256((const __m256i *)wl)));
			v2 = _mm256_add_epi32(v2, _mm256_mullo_epi32(qsum, _mm256_load_si256((const __m256i *)w2)));
		}
		const int32_t isum1 = hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)));
		const int32_t isum2 = hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(v2), _mm256_extracti128_si256(v2, 1)));
		acc += dw * a->d * ((float)isum1 + 0.125f * (float)isum2);
	}
	return acc;
}
#else
/* Non-x86 builds have no AVX-512 VNNI path; the Go side calls this symbol from
 * every cgo build, so the stub is required to link. */
int hostiq_have_avx512vnni(void) { return 0; }
#endif

void hostiq_q8k_rows_isa(int fmt, int isa, const uint8_t *raw, int64_t row_bytes, int64_t nblk,
                         const hostiq_q8k *q, int64_t lo, int64_t hi, float *y) {
	for (int64_t o = lo; o < hi; o++) {
		const uint8_t *row = raw + o * row_bytes;
		float v;
#if HOSTIQ_X86
		if (isa == HOSTIQ_ISA_VNNI && fmt == HOSTIQ_IQ2XXS) {
			v = q8k_row_iq2xxs_vnni256(row, nblk, q);
		} else if (isa == HOSTIQ_ISA_VNNI && fmt != HOSTIQ_IQ1M) {
			v = q8k_row_iq2_vnni(fmt, row, nblk, q);
		} else if (isa == HOSTIQ_ISA_VNNI) {
			v = q8k_row_iq1m_vnni(row, nblk, q);
		} else if (isa == HOSTIQ_ISA_AVX2 && fmt == HOSTIQ_IQ2XXS) {
			v = q8k_row_iq2xxs_avx2(row, nblk, q);
		} else if (isa == HOSTIQ_ISA_AVX2 && fmt == HOSTIQ_IQ2XS) {
			v = q8k_row_iq2xs_avx2(row, nblk, q);
		} else if (isa == HOSTIQ_ISA_AVX2) {
			v = q8k_row_iq1m_avx2_sub(row, nblk, q);
		} else {
			v = q8k_row(fmt, 0, row, nblk, q);
		}
#else
		v = q8k_row(fmt, 0, row, nblk, q);
#endif
		y[o - lo] = v;
	}
}

void hostiq_q8k_rows(int fmt, int avx2, const uint8_t *raw, int64_t row_bytes, int64_t nblk,
                     const hostiq_q8k *q, int64_t lo, int64_t hi, float *y) {
	hostiq_q8k_rows_isa(fmt, avx2 ? HOSTIQ_ISA_AVX2 : HOSTIQ_ISA_SCALAR, raw, row_bytes, nblk, q, lo, hi, y);
}

/* q8c expf and SwiGLU: the same float32 operations, in the same order, as
 * v41q8c_expf and the SwiGLU line of k_v41q8c_gate_up (cuda/v41_q8c_mmid.cuh) and
 * hostiq.SwiGLU in swiglu_q8c.go. No FMA: the build sets no -mfma. */
static float q8c_expf_scalar(float x) {
	const float log2e = 1.44269504f;
	const float ln2hi = 0.693145751953125f;
	const float ln2lo = 1.42860682e-6f;
	float t, n, r, p;
	int ni, e1, e2;
	union { uint32_t u; float f; } s1, s2;
	if (x != x) return x;
	if (x >= 88.0f) { union { uint32_t u; float f; } inf; inf.u = 0x7f800000u; return inf.f; }
	if (x <= -87.0f) return 0.0f;
	t = x * log2e;
	n = rintf(t);
	r = x - n * ln2hi;
	r = r - n * ln2lo;
	p = 1.98412698e-4f;
	p = p * r + 1.38888889e-3f;
	p = p * r + 8.33333333e-3f;
	p = p * r + 4.16666667e-2f;
	p = p * r + 1.66666667e-1f;
	p = p * r + 0.5f;
	p = p * r + 1.0f;
	p = p * r + 1.0f;
	ni = (int)n;
	e1 = ni / 2;
	e2 = ni - e1;
	s1.u = (uint32_t)(e1 + 127) << 23;
	s2.u = (uint32_t)(e2 + 127) << 23;
	return (p * s1.f) * s2.f;
}

float hostiq_q8c_expf(float x) { return q8c_expf_scalar(x); }

float hostiq_q8c_swiglu(float g, float u) {
	float s = g / (1.0f + q8c_expf_scalar(-g));
	return s * u;
}
