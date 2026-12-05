//go:build cuda

package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestCUDAGLMDsaCPUOffloadHybrid(t *testing.T) {
	be, ok := compute.Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered (no reachable CUDA device)")
	}
	if _, ok := be.(compute.DSASparseBackend); !ok {
		t.Fatalf("cuda backend does not implement DSASparseBackend — DSA sparse attention would run host-resident")
	}
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true /*tied*/, false /*omitSharedIndexer*/, true /*withMoE*/, true /*withSharedExperts*/)
	lean, err := LoadSafetensorsQuant(path, cfg) // q8-resident GLM-DSA: dense -> k_q8_gemm, experts -> host qMatRows
	if err != nil {
		t.Fatalf("LoadSafetensorsQuant: %v", err)
	}
	if !lean.Cfg.isGLMMoeDsa() || !lean.Cfg.IsMoE() {
		t.Fatalf("fixture family=%q IsMoE=%v, want glm_moe_dsa MoE", lean.Cfg.archFamilyKey(), lean.Cfg.IsMoE())
	}
	prompt := []int{3, 17, 5, 23}
	I, H := cfg.IntermediateSize, cfg.HiddenSize

	sCPU := lean.NewSession()
	sCPU.Quant = true
	lCPU := sCPU.Prefill(prompt)

	recAll := newRecordingBackend(be)
	sAll := lean.NewBackendSession(recAll)
	sAll.Quant = true
	_ = sAll.Prefill(prompt)
	sAll.Close()
	baseGateUp, baseDown := recAll.count(I, H), recAll.count(H, I)
	if baseGateUp == 0 || baseDown == 0 {
		t.Fatalf("all-device baseline did not run expert GEMMs on the GPU (gate/up [%d,%d] count=%d, down [%d,%d] count=%d) - probe is broken",
			I, H, baseGateUp, H, I, baseDown)
	}

	recOff := newRecordingBackend(be)
	sHy := lean.NewBackendSession(recOff)
	sHy.Quant = true
	sHy.CPUOffloadExperts = true
	lHy := sHy.Prefill(prompt)
	sHy.Close()

	hyGateUp, hyDown := recOff.count(I, H), recOff.count(H, I)
	if hyGateUp >= baseGateUp || hyDown >= baseDown {
		t.Errorf("CPU-offload hybrid ran as many expert GEMMs on the GPU as the all-device baseline (gate/up %d vs %d, down %d vs %d) - routed experts did NOT offload to host",
			hyGateUp, baseGateUp, hyDown, baseDown)
	}
	if hyGateUp == 0 || hyDown == 0 {
		t.Errorf("CPU-offload hybrid ran NO expert-shaped GEMM on the GPU (gate/up=%d down=%d) - the always-on shared expert must stay DEVICE-resident (#1304)", hyGateUp, hyDown)
	}
	if !recOff.saw(cfg.QLoraRank, H) {
		t.Errorf("CPU-offload hybrid did not run q_a_proj [%d,%d] on the GPU - attention wrongly offloaded", cfg.QLoraRank, H)
	}
	if !recOff.saw(cfg.NumExperts, H) {
		t.Errorf("CPU-offload hybrid did not run the router [%d,%d] on the GPU - dense path wrongly offloaded", cfg.NumExperts, H)
	}
	if calls, sel := recOff.sparse(); calls == 0 || sel == 0 {
		t.Errorf("CPU-offload hybrid: DSA sparse attention did not run on the GPU (calls=%d sel=%d) - should stay on the device", calls, sel)
	}

	if len(lCPU) != cfg.VocabSize || len(lHy) != cfg.VocabSize {
		t.Fatalf("logits shape cpu=%d hybrid=%d want vocab=%d", len(lCPU), len(lHy), cfg.VocabSize)
	}
	c := glmDsaCosine(lCPU, lHy)
	const floor = 0.99 // tiny synthetic + Q8-on-device dense vs Q8-on-host reduction-order Approx
	if c < floor {
		t.Fatalf("GLM-DSA CPU-offload hybrid forward cosine %.6f < %.4f vs CPU Q8", c, floor)
	}
	aCPU, aHy := glmDsaArgmax(lCPU), glmDsaArgmax(lHy)
	t.Logf("GLM-DSA --n-cpu-moe hybrid on cuda: experts host-offloaded (OFF the GPU); router+MLA projections+DSA sparse attention on k_q8_gemm/k_dsa_sparse_attend; cosine=%.6f argmax cpu=%d hybrid=%d tier=%s class=%s",
		c, aCPU, aHy, be.Tier(), be.Class())
	if aCPU != aHy {
		t.Fatalf("GLM-DSA CPU-offload hybrid argmax %d != CPU Q8 argmax %d (cosine=%.6f)", aHy, aCPU, c)
	}
}
