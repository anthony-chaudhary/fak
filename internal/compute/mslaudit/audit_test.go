package mslaudit

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
)

func TestAuditFP64BannedAndWaiver(t *testing.T) {
	src := `
#include <metal_stdlib>
using namespace metal;

kernel void bad_fp64(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    double acc = (double)x[tid];
    y[tid] = (float)acc;
}
`
	t.Run("fails_without_waiver", func(t *testing.T) {
		rep := AuditSource(src, "bad_fp64.metal", AuditConfig{})
		if rep.Passed {
			t.Fatalf("expected audit failure on FP64")
		}
		if rep.ErrorCount != 1 {
			t.Fatalf("ErrorCount = %d, want 1", rep.ErrorCount)
		}
		if len(rep.Findings) != 1 || rep.Findings[0].RuleID != RuleFP64Banned {
			t.Fatalf("unexpected findings: %+v", rep.Findings)
		}
		f := rep.Findings[0]
		if f.Kernel != "bad_fp64" || f.LineNum != 11 || f.Severity != SeverityError {
			t.Fatalf("unexpected finding metadata: %+v", f)
		}
		raw, err := rep.JSON()
		if err != nil {
			t.Fatalf("JSON() failed: %v", err)
		}
		var decoded AuditReport
		if err := json.Unmarshal(raw, &decoded); err != nil {
			t.Fatalf("JSON round-trip failed: %v", err)
		}
		if decoded.SchemaVersion != ReportSchemaVersion || decoded.ErrorCount != 1 {
			t.Fatalf("decoded JSON mismatch: %+v", decoded)
		}
		if !strings.Contains(rep.FormatText(), "AGX_FP64_BANNED") {
			t.Fatalf("FormatText missing rule ID: %s", rep.FormatText())
		}
	})

	t.Run("waived_passes", func(t *testing.T) {
		rep := AuditSource(src, "bad_fp64.metal", AuditConfig{
			Waivers: []Waiver{{
				Kernel:        "bad_fp64",
				RuleID:        RuleFP64Banned,
				Justification: "synthetic test waiver",
			}},
		})
		if !rep.Passed {
			t.Fatalf("expected waived audit to pass, got %s", rep.FormatText())
		}
		if rep.WaivedCount != 1 || rep.ErrorCount != 0 {
			t.Fatalf("unexpected counts: waived=%d errors=%d", rep.WaivedCount, rep.ErrorCount)
		}
	})

	t.Run("ignores_comments_and_strings", func(t *testing.T) {
		clean := `
kernel void clean_fp32(device const float* x [[buffer(0)]], constant int& n [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    // double in comment is ignored
    /* double4 in block comment */
    float v = x[tid];
    (void)v;
}
`
		rep := AuditSource(clean, "clean.metal", AuditConfig{})
		if !rep.Passed || len(rep.Findings) != 0 {
			t.Fatalf("expected clean pass, got %s", rep.FormatText())
		}
	})
}

func TestAuditHighGPRPressure(t *testing.T) {
	heavy := `
inline float heavy_gemv(device const float4* x, uint n) {
    float4 acc = 0;
    float4x4 a;
    float4x4 b;
    float4 xa0 = x[0], xa1 = x[1], xa2 = x[2], xa3 = x[3];
    float4 xb0 = x[4], xb1 = x[5], xb2 = x[6], xb3 = x[7];
    return acc.x + xa0.x + xb0.x;
}
`
	rep := AuditSource(heavy, "heavy.metal", AuditConfig{FailOnWarning: true})
	if rep.Passed {
		t.Fatalf("expected warning failure on high GPR pressure")
	}
	if !hasRule(rep.Findings, "heavy_gemv", RuleHighGPRPressure) {
		t.Fatalf("expected AGX_HIGH_GPR_PRESSURE, got %+v", rep.Findings)
	}
	if len(rep.Kernels) != 1 || rep.Kernels[0].EstFP32Regs < 64 {
		t.Fatalf("expected EstFP32Regs >= 64, got %+v", rep.Kernels)
	}

	light := `
inline half light_gemv(device const half4* x, uint n) {
    half4 a = x[0], b = x[1];
    half4 c = fma(a, b, half4(0));
    return c.x + c.y + c.z + c.w;
}
`
	cleanRep := AuditSource(light, "light.metal", AuditConfig{FailOnWarning: true})
	if !cleanRep.Passed || len(cleanRep.Findings) != 0 {
		t.Fatalf("expected clean half4 helper, got %s", cleanRep.FormatText())
	}
}

func TestAuditMissingConstantHoist(t *testing.T) {
	src := `
struct KernelParams { uint rows; uint cols; };

kernel void bad_params(
    device const float* X [[buffer(0)]],
    device const int& M [[buffer(1)]],
    int N [[buffer(2)]],
    device const KernelParams* params [[buffer(3)]],
    constant int& ok_k [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    (void)X; (void)M; (void)N; (void)params; (void)ok_k; (void)tid;
}
`
	rep := AuditSource(src, "params.metal", AuditConfig{})
	count := 0
	for _, f := range rep.Findings {
		if f.RuleID == RuleMissingConstantHoist {
			count++
		}
	}
	if count != 3 {
		t.Fatalf("expected 3 AGX_MISSING_CONSTANT_HOIST findings, got %d: %s", count, rep.FormatText())
	}
}

func TestAuditScalarInnerDequant(t *testing.T) {
	scalar := `
inline float scalar_q4(device const uchar* q, device const float* xs) {
    float acc = 0.0f;
    for (int l = 0; l < 32; l++) {
        acc += (float)(q[l] & 0x0f) * xs[l];
    }
    return acc;
}
`
	rep := AuditSource(scalar, "scalar.metal", AuditConfig{})
	if !hasRule(rep.Findings, "scalar_q4", RuleScalarInnerDequant) {
		t.Fatalf("expected AGX_SCALAR_INNER_DEQUANT, got %+v", rep.Findings)
	}

	vectorized := `
inline float vec_q4(device const packed_uchar4* q, device const float4* xs) {
    float4 acc = 0.0f;
    for (int l = 0; l < 16; l++) {
        uint4 b = uint4(uchar4(q[l]));
        acc += float4(b & 0x0fu) * xs[l];
    }
    return acc.x + acc.y + acc.z + acc.w;
}
`
	cleanRep := AuditSource(vectorized, "vec.metal", AuditConfig{})
	if hasRule(cleanRep.Findings, "vec_q4", RuleScalarInnerDequant) {
		t.Fatalf("unexpected AGX_SCALAR_INNER_DEQUANT on vectorized loop: %+v", cleanRep.Findings)
	}
}

func TestAuditSIMDAlignment(t *testing.T) {
	src := `
#define BAD_THREADS 48
#define GOOD_THREADS 128

[[max_total_threads_per_threadgroup(40)]]
kernel void unaligned_attr(device float* y [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    y[tid] = 0.0f;
}

kernel void unaligned_cfg(device float* y [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    y[tid] = 0.0f;
}
`
	rep := AuditSource(src, "simd.metal", AuditConfig{
		ThreadgroupSizes: map[string]int{
			"unaligned_cfg": 24,
		},
	})
	if rep.Passed {
		t.Fatalf("expected failure on SIMD misalignment")
	}
	if rep.ErrorCount != 3 {
		t.Fatalf("ErrorCount = %d, want 3: %s", rep.ErrorCount, rep.FormatText())
	}
	if !hasRule(rep.Findings, "<module>", RuleSIMDAlignment) ||
		!hasRule(rep.Findings, "unaligned_attr", RuleSIMDAlignment) ||
		!hasRule(rep.Findings, "unaligned_cfg", RuleSIMDAlignment) {
		t.Fatalf("missing expected SIMD alignment findings: %+v", rep.Findings)
	}
}

func TestAuditTGMemLimit(t *testing.T) {
	src := `
#define BIG_TILE 10240
#define OK_TILE 4096

kernel void tg_overflow(device float* y [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    threadgroup float slab[BIG_TILE];
    slab[tid] = 0.0f;
    y[tid] = slab[tid];
}

kernel void tg_ok(device float* y [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    threadgroup float4 xs[OK_TILE / 4];
    xs[tid] = float4(0.0f);
    y[tid] = xs[tid].x;
}
`
	rep := AuditSource(src, "tg.metal", AuditConfig{})
	if rep.Passed {
		t.Fatalf("expected failure on TG mem overflow")
	}
	if !hasRule(rep.Findings, "tg_overflow", RuleTGMemLimit) {
		t.Fatalf("expected AGX_TG_MEM_LIMIT on tg_overflow: %+v", rep.Findings)
	}
	if hasRule(rep.Findings, "tg_ok", RuleTGMemLimit) {
		t.Fatalf("unexpected AGX_TG_MEM_LIMIT on tg_ok: %+v", rep.Findings)
	}
	for _, k := range rep.Kernels {
		if k.Name == "tg_overflow" && k.StaticTGBytes != 40960 {
			t.Fatalf("tg_overflow StaticTGBytes = %d, want 40960", k.StaticTGBytes)
		}
		if k.Name == "tg_ok" && k.StaticTGBytes != 16384 {
			t.Fatalf("tg_ok StaticTGBytes = %d, want 16384", k.StaticTGBytes)
		}
	}
}

func TestAuditEmbeddedObjCMSL(t *testing.T) {
	objc := `
typedef struct {
    double host_ms;
} host_timing;

static NSString *kSrc = @R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void embedded_k(device float* y [[buffer(0)]], constant int& n [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    float a[20], b[20];
    y[tid] = a[0] + b[0];
}
)MSL";
`
	rep := AuditSource(objc, "host.m", AuditConfig{})
	if !rep.Passed {
		t.Fatalf("host Obj-C double should not fail MSL audit: %s", rep.FormatText())
	}
	if hasRule(rep.Findings, "<module>", RuleFP64Banned) {
		t.Fatalf("host double leaked into MSL audit: %+v", rep.Findings)
	}
	if !hasRule(rep.Findings, "embedded_k", RuleHighGPRPressure) {
		t.Fatalf("expected AGX_HIGH_GPR_PRESSURE inside embedded MSL: %+v", rep.Findings)
	}
	if len(rep.Kernels) != 1 || rep.Kernels[0].StartLine != 10 {
		t.Fatalf("expected StartLine=10 for embedded_k, got %+v", rep.Kernels)
	}
}

func TestAuditMetalgemmCorpusWitness(t *testing.T) {
	metalgemmDir := filepath.Join("..", "..", "metalgemm")

	t.Run("ink2_dec_gemv", func(t *testing.T) {
		rep, err := AuditFile(filepath.Join(metalgemmDir, "ink2_dec_gemv.metal"), AuditConfig{})
		if err != nil {
			t.Fatalf("AuditFile failed: %v", err)
		}
		if !rep.Passed {
			t.Fatalf("expected zero hard errors in ink2_dec_gemv.metal, got %s", rep.FormatText())
		}
		if !hasRule(rep.Findings, "ink2_dec_dot_nvfp4u", RuleHighGPRPressure) {
			t.Fatalf("expected AGX_HIGH_GPR_PRESSURE on ink2_dec_dot_nvfp4u, got %s", rep.FormatText())
		}
	})

	t.Run("fused_swiglu", func(t *testing.T) {
		rep, err := AuditFile(filepath.Join(metalgemmDir, "fused_swiglu.metal"), AuditConfig{})
		if err != nil {
			t.Fatalf("AuditFile failed: %v", err)
		}
		if !rep.Passed {
			t.Fatalf("expected zero hard errors in fused_swiglu.metal, got %s", rep.FormatText())
		}
		if !hasRule(rep.Findings, "q4k_dual_block_dot", RuleScalarInnerDequant) ||
			!hasRule(rep.Findings, "q8_fused_gemv_swiglu", RuleScalarInnerDequant) {
			t.Fatalf("expected AGX_SCALAR_INNER_DEQUANT in fused_swiglu.metal, got %s", rep.FormatText())
		}
	})

	t.Run("splitk_gemm", func(t *testing.T) {
		rep, err := AuditFile(filepath.Join(metalgemmDir, "splitk_gemm.metal"), AuditConfig{})
		if err != nil {
			t.Fatalf("AuditFile failed: %v", err)
		}
		if !rep.Passed {
			t.Fatalf("expected zero hard errors in splitk_gemm.metal, got %s", rep.FormatText())
		}
		if !hasRule(rep.Findings, "splitk_gemv_q8_0", RuleScalarInnerDequant) ||
			!hasRule(rep.Findings, "splitk_gemv_q4_0", RuleScalarInnerDequant) {
			t.Fatalf("expected AGX_SCALAR_INNER_DEQUANT in splitk_gemm.metal, got %s", rep.FormatText())
		}
	})

	t.Run("flash_decode_split", func(t *testing.T) {
		rep, err := AuditFile(filepath.Join(metalgemmDir, "flash_decode_split.metal"), AuditConfig{})
		if err != nil {
			t.Fatalf("AuditFile failed: %v", err)
		}
		if !rep.Passed {
			t.Fatalf("expected zero hard errors in flash_decode_split.metal, got %s", rep.FormatText())
		}
		if len(rep.Kernels) < 2 {
			t.Fatalf("expected >=2 kernels in flash_decode_split.metal, got %d", len(rep.Kernels))
		}
	})

	t.Run("audit_dir_metalgemm", func(t *testing.T) {
		rep, err := AuditDir(metalgemmDir, AuditConfig{})
		if err != nil {
			t.Fatalf("AuditDir failed: %v", err)
		}
		if !rep.Passed {
			t.Fatalf("expected zero hard errors across internal/metalgemm, got %s", rep.FormatText())
		}
		if len(rep.Kernels) < 10 {
			t.Fatalf("expected >=10 parsed units in internal/metalgemm, got %d", len(rep.Kernels))
		}
		t.Logf("metalgemm corpus: units=%d errors=%d warnings=%d", len(rep.Kernels), rep.ErrorCount, rep.WarningCount)
	})
}

func hasRule(findings []Finding, kernel string, rule RuleID) bool {
	for _, f := range findings {
		if f.Kernel == kernel && f.RuleID == rule {
			return true
		}
	}
	return false
}
