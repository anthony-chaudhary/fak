package compute

import (
	"context"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestCUDAG4PromotedKernelSourceContracts(t *testing.T) {
	rmsSrc := readCUDASource(t, "cuda/transformer_ops.cuh")
	rmsBody := cudaFunctionBody(t, rmsSrc, "k_rmsnorm")
	for _, needle := range []string{
		"if (r >= rows || n <= 0) return;",
		"__shfl_xor_sync(0xffffffffu,",
		"__shared__ float warp_sums[32];",
		"((n & 3) == 0)",
		"const float4 *x4 = (const float4 *)x;",
		"rsqrtf(total / (float)n + eps)",
	} {
		if !strings.Contains(rmsBody, needle) {
			t.Fatalf("k_rmsnorm missing %q", needle)
		}
	}
	if strings.Contains(rmsBody, "__restrict__") {
		t.Fatal("k_rmsnorm must not use __restrict__ on potentially aliasing in-place X/Y")
	}

	quantSrc := readCUDASource(t, "cuda/quant_matmul.cuh")
	q8GemmBody := cudaFunctionBody(t, quantSrc, "k_q8_gemm")
	for _, needle := range []string{
		"if (o >= out || t >= P || block <= 0) return;",
		"for (; b + 32 < nblk; b += 64)",
		"const int4 *wb0",
		"sum += (float)acc0 * ws0 * xs0;",
		"(((block & 3) == 0) && ((((uintptr_t)wbc | (uintptr_t)xbc) & 3u) == 0u))",
		"acc += (int)wbc[i] * (int)xbc[i];",
	} {
		if !strings.Contains(q8GemmBody, needle) {
			t.Fatalf("k_q8_gemm missing %q", needle)
		}
	}

	q8F32XBody := cudaFunctionBody(t, quantSrc, "k_q8_gemm_f32x")
	for _, needle := range []string{
		"if (o >= out || t >= P || block <= 0) return;",
		"int in_vec = in & ~127;",
		"float4 x4 = ((const float4 *)(xrow + (size_t)k))[lane];",
		"wsc[(k >> 5) + lane_blk]",
		"for (int i = k + lane; i < in; i += 32)",
	} {
		if !strings.Contains(q8F32XBody, needle) {
			t.Fatalf("k_q8_gemm_f32x missing %q", needle)
		}
	}

	q8EntryBody := cudaFunctionBody(t, quantSrc, "fcuda_q8_matmul_f32")
	for _, needle := range []string{
		"fcuda_hotreload_try_q8_0_mmq_prefill(",
		`FCUDA_TS("k_q8_gemm_f32x"`,
		"fcuda_q8_matmul_rows_f32(",
		"q8_dequant_sgemm(",
	} {
		if !strings.Contains(q8EntryBody, needle) {
			t.Fatalf("fcuda_q8_matmul_f32 missing %q", needle)
		}
	}

	q6kBody := cudaFunctionBody(t, quantSrc, "k_q6k_gemm")
	for _, needle := range []string{
		"if constexpr (token_tile == 1)",
		"__shared__ float4 sX4[2][64];",
		"bool active = (o < out) && (warp < warps);",
		"bool aligned2 = (((uintptr_t)W & 1u) == 0u);",
		"bool fast_x = (bdim >= 64) && (((uintptr_t)xrow & 15u) == 0u);",
		"q6k_load_sb(",
		"q6k_accum_sb(",
	} {
		if !strings.Contains(q6kBody, needle) {
			t.Fatalf("k_q6k_gemm missing %q", needle)
		}
	}

	cascSrc := readCUDASource(t, "cuda/inkling2_attend_cascade.cuh")
	if !strings.Contains(cascSrc, "#define INK2_CASCADE_TILE_P 8") {
		t.Fatal("inkling2_attend_cascade.cuh missing INK2_CASCADE_TILE_P 8")
	}
	for _, kname := range []string{
		"k_ink2_qkv_post_suffix",
		"k_ink2_attend_cascade_split",
		"k_ink2_attend_cascade_reduce",
	} {
		body := cudaFunctionBody(t, cascSrc, kname)
		open := strings.Index(body, "{")
		if open < 0 {
			t.Fatalf("%s missing opening brace", kname)
		}
		firstStmt := strings.TrimSpace(body[open+1:])
		if !strings.HasPrefix(firstStmt, "ink2_pdl_enter();") {
			t.Fatalf("%s must execute ink2_pdl_enter() as its first statement", kname)
		}
	}
	cascSplitBody := cudaFunctionBody(t, cascSrc, "k_ink2_attend_cascade_split")
	for _, needle := range []string{
		"if (qRem <= 4)",
		"ink2_casc_span_hd128(",
		"ink2_casc_span_hd256(",
		"ink2_casc_span_general(",
		"const int grp = heads / kvHeads;",
	} {
		if !strings.Contains(cascSplitBody, needle) {
			t.Fatalf("k_ink2_attend_cascade_split missing %q", needle)
		}
	}
	if strings.Contains(cascSplitBody, "double m0") || strings.Contains(cascSplitBody, "exp(m0") {
		t.Fatal("k_ink2_attend_cascade_split must not use FP64 exp in hot loop")
	}

	blockCommentRE := regexp.MustCompile(`/\*`)
	for _, rel := range []string{
		"cuda/inkling2_attend_cascade.cuh",
	} {
		if blockCommentRE.MatchString(readCUDASource(t, rel)) {
			t.Fatalf("%s contains prohibited block comment", rel)
		}
	}
}

func TestCUDACascadeAttendPartitionInvariants(t *testing.T) {
	for _, qRem := range []int{1, 2, 3, 4} {
		warpsPerSeq := 2
		if qRem == 1 {
			warpsPerSeq = 8
		} else if qRem == 2 {
			warpsPerSeq = 4
		}
		for _, nSplits := range []int{1, 16} {
			for _, tc := range []struct {
				prefLen, pos, window, prefCap, sufCap int
			}{
				{0, 0, 0, 1, 8},
				{0, 17, 0, 1, 8},
				{32, 31, 0, 32, 16},
				{64, 127, 0, 64, 64},
				{64, 127, 40, 64, 64},
				{512, 511, 0, 512, 64},
				{512, 611, 0, 512, 64},
				{1025, 1100, 128, 1025, 64},
				{1025, 1100, 2000, 1025, 64},
			} {
				first := 0
				if tc.window > 0 && tc.pos+1 > tc.window {
					first = tc.pos + 1 - tc.window
				}
				seen := make([]int, tc.pos+1)
				sinks := 0
				for sp := 0; sp < nSplits; sp++ {
					for lw := 0; lw < warpsPerSeq; lw++ {
						if sp == 0 && lw == 0 {
							sinks++
						}
						prefEnd := tc.prefLen
						if tc.pos+1 < prefEnd {
							prefEnd = tc.pos + 1
						}
						prefTot := prefEnd - first
						if prefTot < 0 {
							prefTot = 0
						}
						spPChunk := (prefTot + nSplits - 1) / nSplits
						spPStart := first + sp*spPChunk
						spPEnd := spPStart + spPChunk
						if spPEnd > prefEnd {
							spPEnd = prefEnd
						}
						spPrefN := spPEnd - spPStart
						if spPrefN < 0 {
							spPrefN = 0
						}
						wPChunk := (spPrefN + warpsPerSeq - 1) / warpsPerSeq
						ps := spPStart + lw*wPChunk
						pe := ps + wPChunk
						if pe > spPEnd {
							pe = spPEnd
						}
						if ps < pe {
							slot := ps % tc.prefCap
							for p := ps; p < pe; p++ {
								if slot != p%tc.prefCap {
									t.Fatalf("pref slot drift qRem=%d sp=%d lw=%d p=%d", qRem, sp, lw, p)
								}
								seen[p]++
								slot++
								if slot == tc.prefCap {
									slot = 0
								}
							}
						}
						sufStart := tc.prefLen
						if first > sufStart {
							sufStart = first
						}
						sufTot := tc.pos + 1 - sufStart
						if sufTot < 0 {
							sufTot = 0
						}
						spSChunk := (sufTot + nSplits - 1) / nSplits
						spSStart := sufStart + sp*spSChunk
						spSEnd := spSStart + spSChunk
						if spSEnd > tc.pos+1 {
							spSEnd = tc.pos + 1
						}
						spSufN := spSEnd - spSStart
						if spSufN < 0 {
							spSufN = 0
						}
						wSChunk := (spSufN + warpsPerSeq - 1) / warpsPerSeq
						ss := spSStart + lw*wSChunk
						se := ss + wSChunk
						if se > spSEnd {
							se = spSEnd
						}
						if ss < se {
							if ss < tc.prefLen {
								t.Fatalf("negative suffix offset ss=%d prefLen=%d", ss, tc.prefLen)
							}
							slot := (ss - tc.prefLen) % tc.sufCap
							for p := ss; p < se; p++ {
								if slot != (p-tc.prefLen)%tc.sufCap {
									t.Fatalf("suf slot drift qRem=%d sp=%d lw=%d p=%d", qRem, sp, lw, p)
								}
								seen[p]++
								slot++
								if slot == tc.sufCap {
									slot = 0
								}
							}
						}
					}
				}
				if sinks != 1 {
					t.Fatalf("sinks=%d want 1", sinks)
				}
				for p := 0; p <= tc.pos; p++ {
					want := 0
					if p >= first {
						want = 1
					}
					if seen[p] != want {
						t.Fatalf("qRem=%d nSplits=%d tc=%+v p=%d seen=%d want=%d", qRem, nSplits, tc, p, seen[p], want)
					}
				}
			}
		}
	}
}

func TestCUDAG4PromotedArithmeticHostWitness(t *testing.T) {
	compiler, err := exec.LookPath("c++")
	if err != nil {
		t.Skip("host C++ compiler unavailable")
	}
	dir := t.TempDir()
	srcPath := filepath.Join(dir, "witness.cpp")
	binPath := filepath.Join(dir, "witness")
	if runtime.GOOS == "windows" {
		binPath += ".exe"
	}
	if err := os.WriteFile(srcPath, []byte(g4PromotedHostWitnessCPP), 0o600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	if out, err := exec.CommandContext(ctx, compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", srcPath, "-o", binPath).CombinedOutput(); err != nil {
		t.Fatalf("compile host arithmetic witness: %v\n%s", err, out)
	}
	if out, err := exec.CommandContext(ctx, binPath).CombinedOutput(); err != nil {
		t.Fatalf("run host arithmetic witness: %v\n%s", err, out)
	}
	if math.IsNaN(0) {
		t.Fatal("unreachable")
	}
}

const g4PromotedHostWitnessCPP = `
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static inline int host_dp4a(int a, int b, int c) {
  int acc = c;
  for (int i = 0; i < 4; ++i) {
    int8_t av = (int8_t)((uint32_t)a >> (i * 8));
    int8_t bv = (int8_t)((uint32_t)b >> (i * 8));
    acc += (int)av * (int)bv;
  }
  return acc;
}

static void check_q8_gemm_bitexact() {
  for (int nblk : {1, 17, 31, 32, 33, 50, 64, 96, 129}) {
    const int in = nblk * 32;
    std::vector<signed char> w(in), x(in);
    std::vector<float> ws(nblk), xs(nblk);
    for (int i = 0; i < in; ++i) {
      w[i] = (signed char)(((i * 13) % 63) - 31);
      x[i] = (signed char)(((i * 17) % 53) - 26);
    }
    for (int b = 0; b < nblk; ++b) {
      ws[b] = 0.01f + (float)(b % 7) * 0.003f;
      xs[b] = 0.02f + (float)(b % 5) * 0.004f;
    }
    for (int lane = 0; lane < 32; ++lane) {
      float ref = 0.0f;
      for (int b = lane; b < nblk; b += 32) {
        int acc = 0;
        for (int i = 0; i < 8; ++i) {
          int wv, xv;
          std::memcpy(&wv, &w[b * 32 + i * 4], 4);
          std::memcpy(&xv, &x[b * 32 + i * 4], 4);
          acc = host_dp4a(wv, xv, acc);
        }
        ref += (float)acc * ws[b] * xs[b];
      }
      float opt = 0.0f;
      int b = lane;
      for (; b + 32 < nblk; b += 64) {
        int b1 = b + 32;
        int acc0 = 0, acc1 = 0;
        for (int i = 0; i < 8; ++i) {
          int wv, xv;
          std::memcpy(&wv, &w[b * 32 + i * 4], 4);
          std::memcpy(&xv, &x[b * 32 + i * 4], 4);
          acc0 = host_dp4a(wv, xv, acc0);
          std::memcpy(&wv, &w[b1 * 32 + i * 4], 4);
          std::memcpy(&xv, &x[b1 * 32 + i * 4], 4);
          acc1 = host_dp4a(wv, xv, acc1);
        }
        opt += (float)acc0 * ws[b] * xs[b];
        opt += (float)acc1 * ws[b1] * xs[b1];
      }
      for (; b < nblk; b += 32) {
        int acc = 0;
        for (int i = 0; i < 8; ++i) {
          int wv, xv;
          std::memcpy(&wv, &w[b * 32 + i * 4], 4);
          std::memcpy(&xv, &x[b * 32 + i * 4], 4);
          acc = host_dp4a(wv, xv, acc);
        }
        opt += (float)acc * ws[b] * xs[b];
      }
      uint32_t br, bo;
      std::memcpy(&br, &ref, 4);
      std::memcpy(&bo, &opt, 4);
      assert(br == bo);
    }
  }
}

static void check_q8_f32x_unpack_and_tail() {
  for (int in : {32, 64, 96, 128, 160, 224, 256, 384}) {
    const int nblk = in / 32;
    std::vector<signed char> w(in);
    std::vector<float> ws(nblk), x(in);
    for (int i = 0; i < in; ++i) {
      w[i] = (signed char)((i % 255) - 127);
      x[i] = (float)(((i * 19) % 41) - 20) * 0.03f;
    }
    w[0] = -128;
    w[1] = 127;
    w[2] = -1;
    w[3] = 0;
    for (int b = 0; b < nblk; ++b) ws[b] = 0.02f + (float)(b % 9) * 0.005f;
    double ref = 0.0;
    for (int i = 0; i < in; ++i) ref += (double)w[i] * (double)ws[i / 32] * (double)x[i];

    float warpSum = 0.0f;
    for (int lane = 0; lane < 32; ++lane) {
      float sum = 0.0f;
      int k = 0;
      int in_vec = in & ~127;
      int lane_blk = lane >> 3;
      for (; k < in_vec; k += 128) {
        uint32_t u4;
        std::memcpy(&u4, &w[k + lane * 4], 4);
        int w0 = (int)(signed char)(u4 & 0xffu);
        int w1 = (int)(signed char)((u4 >> 8) & 0xffu);
        int w2 = (int)(signed char)((u4 >> 16) & 0xffu);
        int w3 = (int)(signed char)(u4 >> 24);
        float dot = std::fma((float)w0, x[k + lane * 4 + 0],
                    std::fma((float)w1, x[k + lane * 4 + 1],
                    std::fma((float)w2, x[k + lane * 4 + 2], (float)w3 * x[k + lane * 4 + 3])));
        sum = std::fma(dot, ws[(k >> 5) + lane_blk], sum);
      }
      for (int i = k + lane; i < in; i += 32) {
        sum = std::fma((float)w[i] * ws[i / 32], x[i], sum);
      }
      warpSum += sum;
    }
    assert(std::fabs((double)warpSum - ref) < 1e-4);
  }
}

static void check_rmsnorm_odd_and_inplace() {
  for (int n : {1, 3, 4, 7, 16, 31, 32, 127, 128, 255, 256, 513}) {
    std::vector<float> x(n), w(n), y(n);
    for (int i = 0; i < n; ++i) {
      x[i] = (float)(((i * 17) % 97) - 48) * 0.05f;
      w[i] = 0.75f + (float)(i % 13) * 0.04f;
    }
    y = x;
    const float eps = 1e-5f;
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    double inv_ref = 1.0 / std::sqrt(ss / (double)n + (double)eps);
    float ss_f = 0.0f;
    for (int i = 0; i < n; ++i) ss_f = std::fma(y[i], y[i], ss_f);
    float inv = 1.0f / std::sqrt(ss_f / (float)n + eps);
    for (int i = 0; i < n; ++i) y[i] = y[i] * inv * w[i];
    for (int i = 0; i < n; ++i) {
      double want = (double)x[i] * inv_ref * (double)w[i];
      assert(std::fabs((double)y[i] - want) < 1e-5);
    }
  }
}

static void check_q6k_unpack_equivalence() {
  unsigned char blk[210];
  for (int i = 0; i < 192; ++i) blk[i] = (unsigned char)((i * 13 + 7) & 0xff);
  for (int i = 192; i < 208; ++i) blk[i] = (unsigned char)(int8_t)(((i % 15) - 7));
  blk[208] = 0x00;
  blk[209] = 0x3c;
  float x[256];
  for (int i = 0; i < 256; ++i) x[i] = (float)(((i * 11) % 47) - 23) * 0.02f;

  float ref_sum = 0.0f, opt_sum = 0.0f;
  const float d = 1.0f;
  for (int lane = 0; lane < 32; ++lane) {
    const unsigned char *ql = blk;
    const unsigned char *qh = blk + 128;
    const signed char *sc = (const signed char *)(blk + 192);
    for (int h = 0; h < 2; ++h) {
      int qo = h * 64, ho = h * 32, so = h * 8, base = h * 128, is = lane >> 4;
      int q1 = (ql[qo + lane] & 15) | (((qh[ho + lane] >> 0) & 3) << 4);
      int q2 = (ql[qo + lane + 32] & 15) | (((qh[ho + lane] >> 2) & 3) << 4);
      int q3 = (ql[qo + lane] >> 4) | (((qh[ho + lane] >> 4) & 3) << 4);
      int q4 = (ql[qo + lane + 32] >> 4) | (((qh[ho + lane] >> 6) & 3) << 4);
      ref_sum += d * (float)sc[so + is] * (q1 - 32) * x[base + lane];
      ref_sum += d * (float)sc[so + is + 2] * (q2 - 32) * x[base + lane + 32];
      ref_sum += d * (float)sc[so + is + 4] * (q3 - 32) * x[base + lane + 64];
      ref_sum += d * (float)sc[so + is + 6] * (q4 - 32) * x[base + lane + 96];
    }

    int is = lane >> 4;
    unsigned char ql0 = blk[lane], ql1 = blk[32 + lane], ql2 = blk[64 + lane], ql3 = blk[96 + lane];
    unsigned char qh0 = blk[128 + lane], qh1 = blk[160 + lane];
    const signed char *scp = (const signed char *)(blk + 192) + is;
    int q0 = ((int)(ql0 & 15u) | (((int)(qh0 & 3u)) << 4)) - 32;
    int q1 = ((int)(ql1 & 15u) | (((int)((qh0 >> 2) & 3u)) << 4)) - 32;
    int q2 = ((int)(ql0 >> 4) | (((int)((qh0 >> 4) & 3u)) << 4)) - 32;
    int q3 = ((int)(ql1 >> 4) | (((int)((qh0 >> 6) & 3u)) << 4)) - 32;
    int q4 = ((int)(ql2 & 15u) | (((int)(qh1 & 3u)) << 4)) - 32;
    int q5 = ((int)(ql3 & 15u) | (((int)((qh1 >> 2) & 3u)) << 4)) - 32;
    int q6 = ((int)(ql2 >> 4) | (((int)((qh1 >> 4) & 3u)) << 4)) - 32;
    int q7 = ((int)(ql3 >> 4) | (((int)((qh1 >> 6) & 3u)) << 4)) - 32;
    const float *sx = x + lane;
    opt_sum = std::fma((d * (float)scp[0]) * (float)q0, sx[0], opt_sum);
    opt_sum = std::fma((d * (float)scp[2]) * (float)q1, sx[32], opt_sum);
    opt_sum = std::fma((d * (float)scp[4]) * (float)q2, sx[64], opt_sum);
    opt_sum = std::fma((d * (float)scp[6]) * (float)q3, sx[96], opt_sum);
    opt_sum = std::fma((d * (float)scp[8]) * (float)q4, sx[128], opt_sum);
    opt_sum = std::fma((d * (float)scp[10]) * (float)q5, sx[160], opt_sum);
    opt_sum = std::fma((d * (float)scp[12]) * (float)q6, sx[192], opt_sum);
    opt_sum = std::fma((d * (float)scp[14]) * (float)q7, sx[224], opt_sum);
  }
  assert(std::fabs(ref_sum - opt_sum) < 1e-4f);
}

int main() {
  check_q8_gemm_bitexact();
  check_q8_f32x_unpack_and_tail();
  check_rmsnorm_odd_and_inplace();
  check_q6k_unpack_equivalence();
  return 0;
}
`
