package model

import "testing"

func epForwardTestIDs() []int { return []int{3, 17, 5, 23} } // all < VocabSize(41)

func TestForwardEPMatchesForward(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	cfg.NumExpertsPerTok = 2 // top-2 over the fixture's 2 experts -> both fire -> genuine multi-partial reduce
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	if !cfg.isGLMMoeDsa() || !cfg.IsMoE() {
		t.Fatalf("fixture not glm_moe_dsa MoE: isGLMMoeDsa=%v IsMoE=%v", cfg.isGLMMoeDsa(), cfg.IsMoE())
	}

	ids := epForwardTestIDs()
	ref := m.Forward(ids) // the monolith reference (HF-oracle-gated on this path)

	for _, ranks := range []int{1, 2} {
		act, err := m.ForwardEP(ids, EPConfig{Ranks: ranks, Coll: LocalCollective{}})
		if err != nil {
			t.Fatalf("ranks=%d: ForwardEP: %v", ranks, err)
		}
		if len(act.Logits) != len(ref.Logits) {
			t.Fatalf("ranks=%d: ForwardEP returned %d logit rows, want %d", ranks, len(act.Logits), len(ref.Logits))
		}
		for pos := range ref.Logits {
			if ranks == 1 {
				if mx := epMaxAbs(act.Logits[pos], ref.Logits[pos]); mx != 0 {
					t.Fatalf("ForwardEP(ranks=1) logits[%d] != Forward: max|Δ|=%.3e (want bit-exact 0)", pos, mx)
				}
				continue
			}
			if argmaxF32(act.Logits[pos]) != argmaxF32(ref.Logits[pos]) {
				t.Fatalf("ForwardEP(ranks=%d) argmax[%d]=%d != Forward argmax=%d",
					ranks, pos, argmaxF32(act.Logits[pos]), argmaxF32(ref.Logits[pos]))
			}
			if cos := epCosine(act.Logits[pos], ref.Logits[pos]); cos < 0.99999 {
				t.Fatalf("ForwardEP(ranks=%d) logits[%d] vs Forward cosine=%.8f, want ≥ 0.99999 (reassociation only)", ranks, pos, cos)
			}
		}
		t.Logf("ForwardEP(ranks=%d) over glm_moe_dsa: ranks=1 bit-exact / ranks>1 argmax-stable vs Forward", ranks)
	}
}

func TestForwardEPViaBackendCollective(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true, true)
	cfg.NumExpertsPerTok = 2
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	ids := epForwardTestIDs()
	bc := mustBackendColl(t) // cpu-ref CollectiveBackend behind the HAL bridge (the device-collective drop-in seam)

	for _, ranks := range []int{1, 2} {
		refAct, err := m.ForwardEP(ids, EPConfig{Ranks: ranks, Coll: LocalCollective{}})
		if err != nil {
			t.Fatalf("ranks=%d: ForwardEP via Local: %v", ranks, err)
		}
		gotAct, err := m.ForwardEP(ids, EPConfig{Ranks: ranks, Coll: bc})
		if err != nil {
			t.Fatalf("ranks=%d: ForwardEP via BackendCollective: %v", ranks, err)
		}
		for pos := range refAct.Logits {
			if mx := epMaxAbs(gotAct.Logits[pos], refAct.Logits[pos]); mx != 0 {
				t.Fatalf("ranks=%d: ForwardEP via BackendCollective != via LocalCollective at logits[%d]: max|Δ|=%.3e, want 0", ranks, pos, mx)
			}
		}
	}
	t.Logf("ForwardEP via BackendCollective == via LocalCollective, bit-exact (the device-collective drop-in seam)")
}

func TestForwardEPFailsClosed(t *testing.T) {
	ids := epForwardTestIDs()

	densePath, denseCfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, false /*withMoE*/, false)
	dense, err := LoadSafetensors(densePath, denseCfg)
	if err != nil {
		t.Fatalf("LoadSafetensors(dense glm): %v", err)
	}
	if dense.Cfg.IsMoE() {
		t.Fatalf("test setup: dense glm fixture should not be MoE")
	}
	if _, err := dense.ForwardEP(ids, EPConfig{Ranks: 1, Coll: LocalCollective{}}); err == nil {
		t.Fatalf("ForwardEP should reject a dense (non-MoE) glm_moe_dsa config")
	}

	gen := epGenMoeModel(8, 4)
	if gen.Cfg.isGLMMoeDsa() {
		t.Fatalf("test setup: generic MoE should not be glm_moe_dsa")
	}
	if _, err := gen.ForwardEP(ids, EPConfig{Ranks: 2, Coll: LocalCollective{}}); err == nil {
		t.Fatalf("ForwardEP should reject a non-glm_moe_dsa MoE model")
	}
}
