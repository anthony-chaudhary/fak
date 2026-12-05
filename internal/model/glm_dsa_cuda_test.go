//go:build cuda

package model

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestCUDAGLMMoeDsaBackendForward(t *testing.T) {
	be, ok := compute.Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered (no reachable CUDA device)")
	}
	if _, ok := be.(compute.DSASparseBackend); !ok {
		t.Fatalf("cuda backend does not implement DSASparseBackend — GLM-DSA sparse attention would run host-resident, not on k_dsa_sparse_attend")
	}
	path, cfg := writeTinyGLMDsaSafetensors(t)
	lean, err := LoadSafetensorsQuant(path, cfg) // q8-resident GLM-DSA -> k_q8_gemm on the backend
	if err != nil {
		t.Fatalf("LoadSafetensorsQuant: %v", err)
	}
	if !lean.Cfg.isGLMMoeDsa() {
		t.Fatalf("family = %q, want glm_moe_dsa", lean.Cfg.archFamilyKey())
	}
	prompt := []int{3, 17, 5, 23}

	sCPU := lean.NewSession()
	sCPU.Quant = true
	lCPU := sCPU.Prefill(prompt)

	sCu := lean.NewBackendSession(be)
	sCu.Quant = true
	lCu := sCu.Prefill(prompt)
	sCu.Close()

	if len(lCPU) != cfg.VocabSize || len(lCu) != cfg.VocabSize {
		t.Fatalf("logits shape cpu=%d cu=%d want vocab=%d", len(lCPU), len(lCu), cfg.VocabSize)
	}
	c := glmDsaCosine(lCPU, lCu)
	const floor = 0.99 // tiny synthetic + Q8-on-device vs Q8-on-host reduction-order Approx
	if c < floor {
		t.Fatalf("GLM-MoE-DSA cuda-backend forward cosine %.6f < %.4f vs CPU Q8", c, floor)
	}
	aCPU, aCu := glmDsaArgmax(lCPU), glmDsaArgmax(lCu)
	t.Logf("GLM-MoE-DSA forward with MoE/FFN+head + DSA attention projections (k_q8_gemm) + DSA sparse attention (k_dsa_sparse_attend) on cuda backend: cosine=%.6f argmax cpu=%d cuda=%d tier=%s class=%s",
		c, aCPU, aCu, be.Tier(), be.Class())
	if aCPU != aCu {
		t.Fatalf("GLM-MoE-DSA cuda-backend argmax %d != CPU Q8 argmax %d (cosine=%.6f)", aCu, aCPU, c)
	}
}

func TestCUDAGLMMoeDsaIndexSelectMatches(t *testing.T) {
	be, ok := compute.Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered (no reachable CUDA device)")
	}
	if _, ok := be.(compute.DSAIndexBackend); !ok {
		t.Fatalf("cuda backend does not implement DSAIndexBackend — GLM-DSA index selection would run host-resident, not on k_dsa_index_score + k_dsa_index_topk")
	}
	path, cfg := writeTinyGLMDsaSafetensors(t)
	lean, err := LoadSafetensorsQuant(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensorsQuant: %v", err)
	}
	if !lean.Cfg.isGLMMoeDsa() {
		t.Fatalf("family = %q, want glm_moe_dsa", lean.Cfg.archFamilyKey())
	}
	prompt := []int{3, 17, 5, 23}
	const next = 11 // the token decoded after the prompt (this is where glmDsaIndexStep runs)

	sCPU := lean.NewSession()
	sCPU.Quant = true
	sCPU.Prefill(prompt)
	lCPU := sCPU.Step(next)

	sCu := lean.NewBackendSession(be)
	sCu.Quant = true
	sCu.Prefill(prompt)
	lCu := sCu.Step(next)
	sCu.Close()

	if len(lCPU) != cfg.VocabSize || len(lCu) != cfg.VocabSize {
		t.Fatalf("logits shape cpu=%d cu=%d want vocab=%d", len(lCPU), len(lCu), cfg.VocabSize)
	}
	c := glmDsaCosine(lCPU, lCu)
	const floor = 0.99
	if c < floor {
		t.Fatalf("GLM-MoE-DSA cuda-backend decode cosine %.6f < %.4f vs CPU Q8 — index selection may have flipped a key", c, floor)
	}
	aCPU, aCu := glmDsaArgmax(lCPU), glmDsaArgmax(lCu)
	t.Logf("GLM-MoE-DSA decode with index SELECTION on cuda backend (k_dsa_index_score + k_dsa_index_topk, f64-accumulated): cosine=%.6f argmax cpu=%d cuda=%d tier=%s class=%s",
		c, aCPU, aCu, be.Tier(), be.Class())
	if aCPU != aCu {
		t.Fatalf("GLM-MoE-DSA cuda-backend decode argmax %d != CPU Q8 argmax %d — the device selection picked a different key set (NOT selection-stable)", aCu, aCPU)
	}
}

func glmDsaCosine(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}
