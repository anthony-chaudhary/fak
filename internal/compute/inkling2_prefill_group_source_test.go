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
		"FMT == INK2_IQ4XS ? 136 : 144;",
		"FMT == INK2_IQ4NL || FMT == INK2_IQ4XS",
	} {
		if !strings.Contains(prefill, want) {
			t.Errorf("inkling2_prefill.cuh lost the IQ4_XS expert prefill %q", want)
		}
	}

	goSrc := read("cuda_inkling2_prefill.go")
	if !strings.Contains(goSrc, "ink2PrefillFast(\"iq\") && stack.Dtype != IQ4_XS") {
		t.Error("cuda_inkling2_prefill.go must route IQ4_XS expert GEMMs past the MMQ v2 kernel, which has no IQ4_XS decode")
	}
}
