package compute

import (
	"errors"
	"os"
	"strings"
	"testing"
)

// fak-test:runtime fast est=1ms lane=default
func TestResolveCUDAQ6KDecodeArm(t *testing.T) {
	for _, tc := range []struct {
		env     string
		sm      int
		want    CUDAQ6KDecodeArm
		wantErr error
	}{
		{"", 0, CUDAQ6KDecodeF32, nil},
		{"", 75, CUDAQ6KDecodeF32, nil},
		{"", 80, CUDAQ6KDecodeMMVQ, nil},
		{"", 89, CUDAQ6KDecodeMMVQ, nil},
		{"", 103, CUDAQ6KDecodeMMVQ, nil},
		{"", 120, CUDAQ6KDecodeMMVQ, nil},
		{"f32", 103, CUDAQ6KDecodeF32, nil},
		{"mmvq", 0, CUDAQ6KDecodeMMVQ, nil},
		{"mmvq", 86, CUDAQ6KDecodeMMVQ, nil},
		{"mmvq", 75, CUDAQ6KDecodeF32, ErrCUDAQ6KDecodeArmArch},
		{"cublas", 103, CUDAQ6KDecodeF32, ErrCUDAQ6KDecodeArmUnknown},
	} {
		got, err := resolveCUDAQ6KDecodeArm(tc.env, tc.sm)
		if got != tc.want || !errors.Is(err, tc.wantErr) || (tc.wantErr == nil) != (err == nil) {
			t.Errorf("resolve(%q, sm_%d) = %q, %v; want %q, %v", tc.env, tc.sm, got, err, tc.want, tc.wantErr)
		}
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestCUDAQ6KDecodeMMVQEligible(t *testing.T) {
	for _, tc := range []struct {
		arm  CUDAQ6KDecodeArm
		dt   Dtype
		p    int
		qual bool
		want bool
	}{
		{CUDAQ6KDecodeMMVQ, Q6_K, 1, false, true},
		{CUDAQ6KDecodeMMVQ, Q6_K, 2, false, true},
		{CUDAQ6KDecodeMMVQ, Q6_K, 3, false, true},
		{CUDAQ6KDecodeMMVQ, Q6_K, 0, false, false},
		{CUDAQ6KDecodeMMVQ, Q6_K, 4, false, false},
		{CUDAQ6KDecodeMMVQ, Q6_K, 1, true, false},
		{CUDAQ6KDecodeMMVQ, Q5_K, 1, false, false},
		{CUDAQ6KDecodeMMVQ, Q4_K, 1, false, false},
		{CUDAQ6KDecodeF32, Q6_K, 1, false, false},
	} {
		if got := cudaQ6KDecodeMMVQEligible(tc.arm, tc.dt, tc.p, tc.qual); got != tc.want {
			t.Errorf("eligible(%s, %s, P=%d, qual=%v) = %v; want %v", tc.arm, tc.dt, tc.p, tc.qual, got, tc.want)
		}
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestCUDAQ6KDecodeNativeConstantsAgree(t *testing.T) {
	mmvqBytes, err := os.ReadFile("cuda/q4k_mmvq.cuh")
	if err != nil {
		t.Fatal(err)
	}
	mmvqSrc := string(mmvqBytes)
	dotIdx := strings.Index(mmvqSrc, "struct dot_q6 {")
	qualIdx := strings.Index(mmvqSrc, "#ifdef FAK_CUDA_Q56K_MMVQ_QUALIFICATION")
	if dotIdx < 0 || qualIdx < 0 || dotIdx > qualIdx {
		t.Fatal("struct dot_q6 must be compiled unconditionally ahead of #ifdef FAK_CUDA_Q56K_MMVQ_QUALIFICATION")
	}
	for _, marker := range []string{
		"fcuda_q6k_mmvq_launch_count(void)",
		"static int fcuda_q6k_mmvq_matmul(",
		`FCUDA_TS("k_q6k_mmvq_gemv", grid, mul_mat_vec_q<1, dot_q6><<<grid, block, 0, g_stream>>>(dQ6K, g_q4k_mmvq_y, dY, in, out));`,
		"if (g_capture_open) return FCUDA_Q4K_MMVQ_REFUSED;",
	} {
		if !strings.Contains(mmvqSrc, marker) {
			t.Fatalf("cuda/q4k_mmvq.cuh missing %q", marker)
		}
	}
	quantBytes, err := os.ReadFile("cuda/quant_matmul.cuh")
	if err != nil {
		t.Fatal(err)
	}
	quantSrc := string(quantBytes)
	for _, marker := range []string{
		"extern \"C\" void fcuda_set_q6k_decode_arm(int arm)",
		"if (p < 4 && g_q6k_decode_arm == 1)",
		"fcuda_q6k_mmvq_matmul(w, x, y, out, in, p)",
	} {
		if !strings.Contains(quantSrc, marker) {
			t.Fatalf("cuda/quant_matmul.cuh missing %q", marker)
		}
	}
	hdrBytes, err := os.ReadFile("cuda_backend.h")
	if err != nil {
		t.Fatal(err)
	}
	for _, marker := range []string{
		"void fcuda_set_q6k_decode_arm(int arm);",
		"unsigned long long fcuda_q6k_mmvq_launch_count(void);",
	} {
		if !strings.Contains(string(hdrBytes), marker) {
			t.Fatalf("cuda_backend.h missing %q", marker)
		}
	}
	if cudaQ6KDecodeArmCodes[CUDAQ6KDecodeF32] != 0 || cudaQ6KDecodeArmCodes[CUDAQ6KDecodeMMVQ] != 1 {
		t.Fatal("arm codes disagree with g_q6k_decode_arm (1 = mmvq)")
	}
}
