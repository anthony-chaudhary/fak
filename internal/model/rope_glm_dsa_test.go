package model

import (
	"math"
	"testing"
)

func TestGLMDsaInvFreqUsesQKRopeDenominator(t *testing.T) {
	const (
		theta  = 10000.0
		headD  = 576 // attention.key_length on the real GLM-5.2 GGUF (the MLA latent key dim)
		qkRope = 64  // the actual rotary width
	)
	cfg := Config{
		ModelType:     "glm_moe_dsa",
		Architectures: []string{"GlmMoeDsaForCausalLM"},
		HeadDim:       headD,
		QKRopeHeadDim: qkRope,
		RopeTheta:     theta,
	}
	if !cfg.isGLMMoeDsa() {
		t.Fatal("cfg is not glm_moe_dsa")
	}

	inv := invFreq(cfg, 0)
	half := qkRope / 2 // glmDsaApplyInterleavedRoPE consumes inv[0..half)
	if len(inv) < half {
		t.Fatalf("invFreq returned %d entries, need at least %d (qkRope/2)", len(inv), half)
	}

	for j := 0; j < half; j++ {
		want := 1.0 / math.Pow(theta, float64(2*j)/float64(qkRope))
		if rel := math.Abs(inv[j]-want) / want; rel > 1e-9 {
			t.Fatalf("inv[%d] = %.6e, want %.6e (denom must be qkRope=%d, not HeadDim=%d) — rel err %.2e",
				j, inv[j], want, qkRope, headD, rel)
		}
	}

	buggy31 := 1.0 / math.Pow(theta, float64(2*(half-1))/float64(headD))
	if ratio := buggy31 / inv[half-1]; ratio < 100 {
		t.Fatalf("inv[%d]=%.6e is only %.1fx below the BUGGY denom=HeadDim value %.6e — the qkRope denom is not active (expect ~2780x)",
			half-1, inv[half-1], ratio, buggy31)
	}
	t.Logf("GLM-DSA inv_freq: inv[%d]=%.6e (qkRope=64 denom), buggy HeadDim=576 would give %.6e (~%.0fx larger)",
		half-1, inv[half-1], buggy31, buggy31/inv[half-1])
}
