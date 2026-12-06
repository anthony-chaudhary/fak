package compute

import (
	"os"
	"strings"
	"testing"
)

func TestGLMKDAShadersPreserveMatchedOneLeverContract(t *testing.T) {
	read := func(name string) string {
		raw, err := os.ReadFile("shaders/" + name)
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		return string(raw)
	}
	parent := read("glm_kda_recurrent_reread.comp")
	candidate := read("glm_kda_recurrent_wave32.comp")
	for name, src := range map[string]string{"parent": parent, "candidate": candidate} {
		for _, token := range []string{
			"layout(local_size_x = 128", "const int D = 128", "int h = int(gl_WorkGroupID.x)",
			"int j = int(gl_LocalInvocationID.x)", "stateBase + i * D + j",
			"outputData[vectorBase + j] = acc", "for (int i = 0; i < D; ++i)",
		} {
			if !strings.Contains(src, token) {
				t.Errorf("%s shader missing contract token %q", name, token)
			}
		}
		if strings.Contains(src, "barrier()") {
			t.Errorf("%s shader contains an unnecessary cross-invocation barrier", name)
		}
	}
	if !strings.Contains(parent, "state[si] = decayed") {
		t.Error("matched parent does not materialize the decayed state before reread")
	}
	if !strings.Contains(candidate, "float decayed[D]") || strings.Contains(candidate, "state[si] = decayed") {
		t.Error("candidate does not isolate private decayed-column retention")
	}
}

func TestGLMKDAVariantValuesMatchCABI(t *testing.T) {
	if VulkanGLMKDAReread != 0 || VulkanGLMKDAWave32Retain != 1 {
		t.Fatalf("variant values=(%d,%d), want C ABI values (0,1)", VulkanGLMKDAReread, VulkanGLMKDAWave32Retain)
	}
}

func TestGLMKDABuildKernelFullSubgroupsContract(t *testing.T) {
	raw, err := os.ReadFile("vulkan_shim.cpp")
	if err != nil {
		t.Fatalf("read vulkan_shim.cpp: %v", err)
	}
	src := string(raw)
	for _, token := range []string{
		"bool buildKernel(Kernel& k, const std::string& spvPath, int nbuf, uint32_t pcsize, uint32_t subgroupSize = 0, bool requireFullSubgroups = false)",
		"VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT",
		"if (subgroupSize == 0 || !g_have_compute_full_subgroups)",
		"subgroupFeatures.computeFullSubgroups == VK_TRUE",
		"esubgroup.computeFullSubgroups = g_have_compute_full_subgroups ? VK_TRUE : VK_FALSE;",
		"computeFullSubgroupsAllowed && haveSubgroupBasic",
		"buildKernel(g_kern[K_V41_SHARED_ATTENTION_FAST], P(\"v41_shared_attention_fast.spv\"), 5, 24, 32, true)",
		"buildKernel(g_kern[K_V41_SHARED_ATTENTION_SPLIT], P(\"v41_shared_attention_split.spv\"), 6, 28, 32, true)",
		"buildKernel(g_kern[K_Q8_MATMUL], P(\"q8_matmul.spv\"), 4, 3 * sizeof(int), 32)",
	} {
		if !strings.Contains(src, token) {
			t.Errorf("Vulkan shim missing full-subgroups contract token %q", token)
		}
	}
}
