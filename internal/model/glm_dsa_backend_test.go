package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestGLMMoeDsaBackendGEMMMatchesCPU(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensors(t)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	if !m.Cfg.isGLMMoeDsa() {
		t.Fatalf("model family = %q, want glm_moe_dsa", m.Cfg.archFamilyKey())
	}
	prompt := []int{3, 17, 5, 23}

	lCPU := m.NewSession().Prefill(prompt)

	be := compute.Default()
	sBE := m.NewBackendSession(be)
	if sBE.Backend == nil {
		t.Fatalf("NewBackendSession produced a nil-backend session")
	}
	lBE := sBE.Prefill(prompt)

	if len(lCPU) != cfg.VocabSize || len(lBE) != cfg.VocabSize {
		t.Fatalf("logits shape cpu=%d be=%d want vocab=%d", len(lCPU), len(lBE), cfg.VocabSize)
	}
	aCPU, aBE := glmDsaArgmax(lCPU), glmDsaArgmax(lBE)
	if aCPU != aBE {
		t.Fatalf("GLM-MoE-DSA backend-GEMM argmax %d != CPU argmax %d (routing diverged, not just f32 order)", aBE, aCPU)
	}
	d, at := maxAbsDiff(lCPU, lBE)
	if d > 1e-3 {
		t.Fatalf("GLM-MoE-DSA backend-GEMM max|Δ|=%.3e at %d (> 1e-3 f32-order floor) — routing bug", d, at)
	}
	t.Logf("GLM-MoE-DSA forward with MoE/FFN+head GEMMs on compute backend %q: argmax-exact (%d), max|Δ|=%.3e vs all-host CPU",
		be.Name(), aBE, d)
}

func glmDsaArgmax(v []float32) int {
	bi, bv := 0, float32(-1e38)
	for i, x := range v {
		if x > bv {
			bv, bi = x, i
		}
	}
	return bi
}
