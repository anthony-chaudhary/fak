package compute

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The prefill attend is instantiated per query-group size (3 for Inkling-2 Mini, 6 for
// Inkling-2 Small), the expert-IQ prefill accepts IQ4_XS on the float kernel, and the MMQ
// v2 path is bypassed for IQ4_XS. These invariants run without CUDA; the CUDA-tagged
// test cuda_inkling2_prefill_group_test.go exercises the same ratios on hardware.
// fak-test:runtime fast est=10ms lane=default
func TestInkling2PrefillGroupRatioAndIQ4XSSource(t *testing.T) {
	read := func(parts ...string) string {
		t.Helper()
		b, err := os.ReadFile(filepath.Join(parts...))
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	attn := read("cuda", "inkling2_prefill_attn.cuh")
	for _, want := range []string{
		"heads == 6 * kvHeads",
		"heads == 3 * kvHeads",
		"ink2p_attend_v2_launch<QW, KT, REL, PIPE, E, NVFP4, AsymK8V4, 6>",
		"ink2p_attend_v2_launch<QW, KT, REL, PIPE, E, NVFP4, AsymK8V4, 3>",
		"__launch_bounds__(32 * G * QW) k_ink2p_attend_v2(",
	} {
		if !strings.Contains(attn, want) {
			t.Errorf("inkling2_prefill_attn.cuh lost the group-ratio dispatch %q", want)
		}
	}
	for _, banned := range []string{"kG = 3", "heads == kG * kvHeads", "ink2pa::kG"} {
		if strings.Contains(attn, banned) {
			t.Errorf("inkling2_prefill_attn.cuh still hard-codes the Mini group size: %q", banned)
		}
	}

	prefill := read("cuda", "inkling2_prefill.cuh")
	for _, want := range []string{
		"case INK2_IQ4XS: INK2P_IQ_LAUNCH(INK2_IQ4XS); break;",
		"case INK2_Q4K: INK2P_IQ_LAUNCH(INK2_Q4K); break;",
		"case INK2_Q5K: INK2P_IQ_LAUNCH(INK2_Q5K); break;",
		"case INK2_Q6K: INK2P_IQ_LAUNCH(INK2_Q6K); break;",
		"case INK2_Q2K: INK2P_IQ_LAUNCH(INK2_Q2K); break;",
		"fcuda_ink2p_expert_q8(",
		"Ink2ExpertSB<FMT>::SB;",
		"FMT == INK2_IQ4NL || FMT == INK2_IQ4XS",
		"FMT == INK2_Q4K",
		"FMT == INK2_Q5K",
		"FMT == INK2_Q6K",
		"FMT == INK2_Q2K",
	} {
		if !strings.Contains(prefill, want) {
			t.Errorf("inkling2_prefill.cuh missing indexed expert prefill %q", want)
		}
	}

	loop := read("cuda", "inkling2_loop.cuh")
	for _, want := range []string{
		"INK2_Q4K, INK2_Q5K, INK2_Q6K, INK2_Q2K, INK2_Q8_0",
		"case INK2_Q4K:",
		"case INK2_Q5K:",
		"case INK2_Q6K:",
		"case INK2_Q2K:",
		"case INK2_Q8_0:",
		"k_ink2_expert_q8",
	} {
		if !strings.Contains(loop, want) {
			t.Errorf("inkling2_loop.cuh missing indexed expert decode %q", want)
		}
	}

	hdr := read("cuda_inkling2_prefill.h")
	if !strings.Contains(hdr, "fcuda_ink2p_expert_q8(") {
		t.Error("cuda_inkling2_prefill.h missing fcuda_ink2p_expert_q8 declaration")
	}

	goSrc := read("cuda_inkling2_prefill.go")
	if !strings.Contains(goSrc, "ink2PrefillFast(\"iq\") && ink2PExpertMMQ(stack.Dtype)") {
		t.Error("cuda_inkling2_prefill.go must route IQ4_XS expert GEMMs past the MMQ v2 kernel, which has no IQ4_XS decode")
	}
	if !strings.Contains(goSrc, "fcuda_ink2p_expert_q8(") {
		t.Error("cuda_inkling2_prefill.go missing Q8_0 grouped expert dispatch")
	}
	if !strings.Contains(goSrc, "case Q2_K:") {
		t.Error("cuda_inkling2_prefill.go missing Q2_K prefill matmul dispatch")
	}

	cudaGo := read("cuda_inkling2.go")
	for _, want := range []string{"Q4_K: 12", "Q5_K: 13", "Q6_K: 14", "Q2_K: 15", "Q8_0: 16", "case Q2_K:"} {
		if !strings.Contains(cudaGo, want) {
			t.Errorf("cuda_inkling2.go missing %q", want)
		}
	}
}
