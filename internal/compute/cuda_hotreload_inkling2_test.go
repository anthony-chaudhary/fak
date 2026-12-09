package compute

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCUDAHotReloadGraphGenerationBumpAndUndo(t *testing.T) {
	base := CUDAHotReloadGraphGeneration()
	next, undo := BumpCUDAHotReloadGraphGenerationForTest()
	if next != base+1 {
		undo()
		t.Fatalf("bumped generation = %d, want %d", next, base+1)
	}
	if got := CUDAHotReloadGraphGeneration(); got != base+1 {
		undo()
		t.Fatalf("CUDAHotReloadGraphGeneration() = %d, want %d", got, base+1)
	}
	undo()
	if got := CUDAHotReloadGraphGeneration(); got != base {
		t.Fatalf("restored generation = %d, want %d", got, base)
	}
}

func TestInkling2HotReloadGraphResetAndSlotWiringContract(t *testing.T) {
	specSrc, err := os.ReadFile(filepath.Join("cuda", "spec_graph.cuh"))
	if err != nil {
		t.Fatalf("read cuda/spec_graph.cuh: %v", err)
	}
	resetBody := cudaFunctionBody(t, string(specSrc), "fcuda_graph_reset")
	if !strings.Contains(resetBody, "fcuda_ink2_graph_reset();") {
		t.Fatal("fcuda_graph_reset missing fcuda_ink2_graph_reset() call")
	}

	loopSrc, err := os.ReadFile(filepath.Join("cuda", "inkling2_loop.cuh"))
	if err != nil {
		t.Fatalf("read cuda/inkling2_loop.cuh: %v", err)
	}
	loopText := string(loopSrc)
	for _, fn := range []string{
		"fcuda_ink2_graph_end",
		"fcuda_ink2_graph_launch",
		"fcuda_ink2_graph_end_slot",
		"fcuda_ink2_graph_launch_slot",
	} {
		body := cudaFunctionBody(t, loopText, fn)
		if !strings.Contains(body, "fcuda_hotreload_graph_generation()") {
			t.Fatalf("%s missing fcuda_hotreload_graph_generation() check", fn)
		}
	}
	for fn, wantCall := range map[string]string{
		"fcuda_ink2_rms_rows":       "fcuda_hotreload_try_rmsnorm(",
		"fcuda_ink2_q8_matvec":      "fcuda_hotreload_try_q8_0_gemv(",
		"fcuda_ink2_add":            "fcuda_hotreload_try_add(",
		"fcuda_ink2_softcap_argmax": "fcuda_hotreload_try_argmax(",
	} {
		body := cudaFunctionBody(t, loopText, fn)
		if !strings.Contains(body, wantCall) {
			t.Fatalf("%s missing %s dispatch", fn, wantCall)
		}
	}

	expSrc, err := os.ReadFile(filepath.Join("cuda", "inkling2_expert_gemv.cuh"))
	if err != nil {
		t.Fatalf("read cuda/inkling2_expert_gemv.cuh: %v", err)
	}
	nv2Body := cudaFunctionBody(t, string(expSrc), "static bool ink2_expert_nvfp4_v2")
	if !strings.Contains(nv2Body, "!slab && fcuda_hotreload_try_routed_expert_gemv(") {
		t.Fatal("ink2_expert_nvfp4_v2 must guard fcuda_hotreload_try_routed_expert_gemv with !slab")
	}
	iq3Body := cudaFunctionBody(t, string(expSrc), "static bool ink2_expert_iq_v3")
	if !strings.Contains(iq3Body, "!Wptrs && fcuda_hotreload_try_inkling2_iq_expert_gemv(") {
		t.Fatal("ink2_expert_iq_v3 must guard fcuda_hotreload_try_inkling2_iq_expert_gemv with !Wptrs")
	}
	attendSeqBody := cudaFunctionBody(t, loopText, "static int ink2_attend_seq")
	if !strings.Contains(attendSeqBody, "fcuda_hotreload_try_inkling2_attend_decode(") {
		t.Fatal("ink2_attend_seq missing fcuda_hotreload_try_inkling2_attend_decode dispatch")
	}
}
